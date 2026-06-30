"""
Multi-Agent Root Cause Analysis
File: src/agents/rca_agent.py
"""

import os
import json
import pickle
import hashlib
import numpy as np
from typing import TypedDict, List, Dict, Any, Optional
from datetime import datetime
from langgraph.graph import StateGraph, END
from sentence_transformers import SentenceTransformer


GROQ_API_KEY: str = ""   

import re

def clean_llm_output(text: str) -> str:
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)

    text = re.sub(r"\*", "", text)

    text = text.replace("→", " -> ")

    text = re.sub(r"\n\s*\n", "\n\n", text)

    return text.strip()
def _load_groq_key() -> str:
    """
    Priority order:
      1. Argument passed in to run_rca()
      2. OS environment variable GROQ_API_KEY
      3. .env file in project root (loaded by python-dotenv if available)
    """
    key = os.environ.get("GROQ_API_KEY", "")
    if not key:
        # Try loading .env from common locations
        for dotenv_path in [".env", "../.env", "../../.env"]:
            if os.path.exists(dotenv_path):
                try:
                    from dotenv import load_dotenv
                    load_dotenv(dotenv_path)
                    key = os.environ.get("GROQ_API_KEY", "")
                    if key:
                        break
                except ImportError:
                    pass
    return key


# ── Retry wrapper for Groq rate limits ───────────────────────────────────────

def _make_retry_llm_call(llm_instance, prompt: str) -> str:
    """
    Call LLM with exponential backoff on 429 / transient errors.
    Requires `tenacity` (pip install tenacity).
    Falls back gracefully if tenacity is not installed.
    """
    try:
        from tenacity import retry, stop_after_attempt, wait_exponential, \
                             retry_if_exception_type
        import httpx

        @retry(
            stop=stop_after_attempt(4),
            wait=wait_exponential(multiplier=1, min=2, max=30),
            retry=retry_if_exception_type((Exception,)),
            reraise=True,
        )
        def _call():
            return llm_instance._llm.invoke(prompt).content

        return _call()

    except ImportError:
        # tenacity not installed — call directly
        return llm_instance._llm.invoke(prompt).content
    except Exception as e:
        return f"[LLM call failed after retries: {e}]"


# ── LLM Setup ─────────────────────────────────────────────────────────────────

def get_llm(backend="groq", api_key=None):
    key = api_key or _load_groq_key()

    if not key:
        print("[LLM] No GROQ_API_KEY found in environment. Using MockLLM.")
        print("[LLM] Set GROQ_API_KEY in your .env file to enable real LLM analysis.")
        return MockLLM(reason="No API key in environment")

    try:
        from langchain_groq import ChatGroq
        llm = ChatGroq(
            model="llama-3.1-8b-instant",
            groq_api_key=key,
            temperature=0.2,
            max_tokens=800
        )
        # Lightweight connectivity test
        llm.invoke("respond with the single word: ok")
        print("[LLM] Groq connected — LLaMA 3.1-8b ready.")
        return GroqLLM(llm)
    except Exception as e:
        print(f"[LLM] Groq connection failed: {e}  →  Using MockLLM.")
        return MockLLM(reason=str(e))


class GroqLLM:
    """Groq ChatGroq wrapper with retry on rate-limit errors."""

    def __init__(self, llm):
        self._llm = llm

    def invoke(self, prompt: str) -> str:
        return _make_retry_llm_call(self, prompt)

    def __call__(self, prompt: str) -> str:
        return self.invoke(prompt)


class MockLLM:
    """
    Template responses for when no LLM API key is configured.
    All numerical values (risk score, anomaly counts, SHAP) remain real.
    Only the textual interpretation is templated.
    """

    def __init__(self, reason=None):
        if reason:
            print(f"[MockLLM] Active. Reason: {reason}")

    def invoke(self, prompt: str) -> str:
        p = prompt.lower()
        if "root cause" in p:
            return (
                "PRIMARY ROOT CAUSE:\n"
                "Resource exhaustion or network partition in the affected component(s). "
                "The failure pattern indicates an upstream I/O bottleneck that cascaded "
                "to dependent services.\n\n"
                "CONTRIBUTING FACTORS:\n"
                "1. Elevated reconstruction error on semantic embeddings signals a "
                "structural shift in log vocabulary — new error types not seen in baseline.\n"
                "2. KL divergence spike confirms the distribution of log templates changed "
                "significantly, consistent with a mode change in system behaviour.\n"
                "3. Majority-vote anomaly detector consensus (≥2 of IF / LOF / AE) "
                "rules out statistical noise as the cause.\n\n"
                "CAUSAL CHAIN:\n"
                "Upstream resource pressure → novel error templates → embedding drift "
                "→ anomaly cluster → cascading failures across dependent components\n\n"
                "AFFECTED COMPONENTS:\n"
                "See cluster_id and node fields in anomalous log entries above."
            )
        elif "analysis" in p:
            return (
                "ANOMALY TYPE: Clustered semantic deviation from normal log baseline\n\n"
                "AFFECTED COMPONENTS:\n"
                "  Identified from highest-frequency anomalous templates in this run.\n\n"
                "SEVERITY: HIGH — Multiple detectors reached consensus; anomaly density "
                "exceeds expected contamination threshold.\n\n"
                "URGENCY: Immediate investigation recommended. "
                "Drift events indicate the pattern is not self-resolving."
            )
        elif "recommend" in p:
            return (
                "1. Inspect CPU, memory, and disk I/O on the flagged nodes immediately.\n"
                "2. Review recent deployments or configuration changes in the 2-hour window "
                "before the first anomaly cluster.\n"
                "3. Check for network partitions between the components identified in the "
                "causal chain above.\n"
                "4. Increase log verbosity on the affected component to capture fine-grained "
                "state transitions.\n"
                "5. Set up automated alerting when the Isolation Forest anomaly score "
                "drops below -0.15 on the affected cluster template."
            )
        return "Anomalous behaviour detected. Multiple correlated failures identified."

    def __call__(self, prompt: str) -> str:
        return self.invoke(prompt)


# ── Vector Store (with file-hash caching) ────────────────────────────────────

class LogVectorStore:
    """
    Stores log templates as SBERT embeddings; retrieves similar ones via cosine.
    Caches by content hash — only rebuilds when templates actually change.
    """

    def __init__(self, persist_dir="./vector_store"):
        self.persist_dir   = persist_dir
        self.persist_path  = os.path.join(persist_dir, "log_store.pkl")
        self.hash_path     = os.path.join(persist_dir, "log_store.hash")
        os.makedirs(persist_dir, exist_ok=True)
        self.model         = SentenceTransformer("all-MiniLM-L6-v2")
        self.documents: List[str]   = []
        self.embeddings: np.ndarray = np.array([])

    @staticmethod
    def _hash_templates(templates: List[str]) -> str:
        content = "\n".join(templates)
        return hashlib.md5(content.encode()).hexdigest()

    def _load_if_cached(self, templates: List[str]) -> bool:
        """Return True and populate self if a valid cache exists for these templates."""
        if not os.path.exists(self.persist_path) or not os.path.exists(self.hash_path):
            return False
        with open(self.hash_path) as f:
            cached_hash = f.read().strip()
        if cached_hash != self._hash_templates(templates):
            return False
        with open(self.persist_path, "rb") as f:
            data = pickle.load(f)
        self.documents  = data["documents"]
        self.embeddings = data["embeddings"]
        print(f"[VectorStore] Cache hit — loaded {len(self.documents)} templates.")
        return True

    def build(self, log_templates: List[str]):
        """Build (or load from cache) the vector store for the given templates."""
        if not log_templates:
            return
        if self._load_if_cached(log_templates):
            return

        self.documents  = log_templates
        self.embeddings = self.model.encode(
            log_templates, batch_size=64,
            normalize_embeddings=True, show_progress_bar=False
        ).astype(np.float32)

        with open(self.persist_path, "wb") as f:
            pickle.dump({"documents": self.documents, "embeddings": self.embeddings}, f)
        with open(self.hash_path, "w") as f:
            f.write(self._hash_templates(log_templates))
        print(f"[VectorStore] Built and saved {len(self.documents)} templates.")

    def retrieve(self, query: str, k: int = 5) -> List[str]:
        if len(self.documents) == 0:
            return []
        q   = self.model.encode([query], normalize_embeddings=True).astype(np.float32)
        sim = (self.embeddings @ q.T).squeeze()
        top = np.argsort(sim)[::-1][:min(k, len(self.documents))]
        return [self.documents[i] for i in top]


# ── Agent State ───────────────────────────────────────────────────────────────

class RCAState(TypedDict):
    anomaly_logs:         List[str]
    risk_summary:         Dict[str, Any]
    drift_summary:        Dict[str, Any]
    correlation_results:  List[Dict]
    shap_explanation:     str
    top_shap_dims:        List[Dict]      # [{dim, importance}]
    cluster_context:      List[Dict]      # [{cluster_id, count, template}]
    context_docs:         List[str]
    anomaly_analysis:     str
    root_cause:           str
    recommendations:      List[str]
    incident_report:      str
    error:                Optional[str]


# ── Agent Functions ────────────────────────────────────────────────────────────

def context_agent(state: RCAState, vector_store: LogVectorStore) -> RCAState:
    """Retrieve historically similar log templates for grounding the LLM."""
    query = " ".join(state["anomaly_logs"][:3]) if state["anomaly_logs"] else "system error"
    docs  = vector_store.retrieve(query, k=5)
    return {**state, "context_docs": docs}


def _format_shap_dims(top_shap: List[Dict], n: int = 5) -> str:
    """Format SHAP feature list for prompt insertion."""
    if not top_shap:
        return "N/A"
    lines = []
    for item in top_shap[:n]:
        lines.append(f"  {item['dim']}: importance={item['importance']:.4f}")
    return "\n".join(lines)


def _format_clusters(cluster_ctx: List[Dict], n: int = 4) -> str:
    """Format cluster context for prompt insertion."""
    if not cluster_ctx:
        return "N/A"
    lines = []
    for c in cluster_ctx[:n]:
        lines.append(f"  cluster_id={c.get('cluster_id','?')}  "
                     f"count={c.get('count','?')}  "
                     f"template=\"{str(c.get('template',''))[:80]}\"")
    return "\n".join(lines)


def analysis_agent(state: RCAState, llm) -> RCAState:
    """Structured anomaly analysis with cluster, node, SHAP context."""
    risk      = state.get("risk_summary", {})
    clusters  = _format_clusters(state.get("cluster_context", []))
    shap_dims = _format_shap_dims(state.get("top_shap_dims", []))

    prompt = f"""You are an AIOps expert. Analyse these anomalous log entries from a distributed system.Respond in plain text only. Do NOT use ** or markdown symbols.

ANOMALOUS LOG SAMPLES (top 5):
{chr(10).join(state["anomaly_logs"][:5])}

ANOMALOUS DRAIN3 CLUSTERS (most frequent):
{clusters}

SIMILAR HISTORICAL BASELINE LOGS:
{chr(10).join(state.get("context_docs", [])[:3])}

RISK METRICS:
- Risk Level : {risk.get("peak_level", "N/A")}
- Risk Score : {risk.get("peak_score", "N/A")} / 100
- Trend      : {risk.get("trend", "N/A")}
- High-risk windows: {risk.get("high_risk_windows", "N/A")}

TOP ANOMALOUS EMBEDDING DIMENSIONS (SHAP):
{shap_dims}

SHAP SUMMARY: {state.get("shap_explanation", "N/A")[:300]}

Respond in under 180 words:
ANOMALY TYPE: <one line>
AFFECTED COMPONENTS: <bullet list from cluster/log evidence>
SEVERITY: <HIGH/MEDIUM/LOW with brief justification>
URGENCY: <immediate/monitor/low with brief reasoning>"""

    analysis = llm.invoke(prompt)
    analysis = clean_llm_output(str(analysis))
    print("[AnalysisAgent] Done.")
    return {**state, "anomaly_analysis": str(analysis)}


def rca_agent_fn(state: RCAState, llm) -> RCAState:
    """Structured root cause identification with drift + cluster + SHAP evidence."""
    drift     = state.get("drift_summary", {})
    corr      = state.get("correlation_results", [])
    corr_text = (
        "\n".join(
            f"  {r.get('causal_direction','?')}  lag={r.get('lag','?')}  "
            f"corr={r.get('correlation','?'):.3f}"
            for r in corr[:3]
        ) if corr else "N/A (single node or correlator not wired)"
    )

    prompt = f"""You are a senior SRE. Based on the anomaly analysis, identify the root cause.Respond in plain text only. Do NOT use ** or markdown symbols.

ANOMALY ANALYSIS:
{state.get("anomaly_analysis", "N/A")}

DRIFT DATA:
- KL Drift Events : {drift.get("kl_drift_events", "N/A")}
- Max KL Score    : {drift.get("max_kl_score", "N/A")}
- ADWIN Alerts    : {drift.get("adwin_drift_points", "N/A")}

CROSS-NODE CAUSALITY:
{corr_text}

SHAP TOP DIMENSIONS:
{_format_shap_dims(state.get("top_shap_dims", []))}

Respond in under 220 words:
PRIMARY ROOT CAUSE: <one paragraph>
CONTRIBUTING FACTORS:
1. <factor>
2. <factor>
3. <factor>
CAUSAL CHAIN: <A → B → C format>
AFFECTED COMPONENTS: <comma-separated list from evidence above>"""

    rca = llm.invoke(prompt)
    rca = clean_llm_output(str(rca))
    print("[RCAAgent] Done.")
    return {**state, "root_cause": str(rca)}


def recommendations_agent(state: RCAState, llm) -> RCAState:
    """
    Generate actionable recommendations from actual incident data — not a hardcoded list.
    """
    risk     = state.get("risk_summary", {})
    clusters = _format_clusters(state.get("cluster_context", []))

    prompt = f"""You are an SRE writing a runbook entry. Based on the root cause below,
provide 5 specific, actionable remediation steps. Each step must reference the actual
component names, cluster patterns, or metrics from this incident — no generic advice.Respond in plain text only. Do NOT use ** or markdown symbols.

ROOT CAUSE:
{state.get("root_cause", "N/A")}

ANOMALOUS CLUSTERS:
{clusters}

PEAK RISK SCORE: {risk.get("peak_score", "N/A")} / 100
RISK TREND: {risk.get("trend", "N/A")}

Output exactly 5 numbered steps. Each step: 1 sentence, specific and actionable."""

    rec_text = llm.invoke(prompt)
    rec_text = clean_llm_output(str(rec_text))
    print("[RecommendationsAgent] Done.")

    # Parse numbered list from LLM output
    import re
    lines = rec_text.strip().split("\n")
    recs  = []
    for line in lines:
        m = re.match(r"^\s*\d+[.)]\s*(.+)", line)
        if m:
            recs.append(m.group(1).strip())
    if not recs:
        # Fallback: each non-empty line
        recs = [l.strip() for l in lines if l.strip()][:5]

    return {**state, "recommendations": recs[:5]}


def report_agent(state: RCAState) -> RCAState:
    """Assemble the final structured incident report."""
    risk   = state.get("risk_summary", {})
    report = {
        "incident_report": {
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "severity":     risk.get("peak_level", "UNKNOWN"),
            "risk_score":   risk.get("peak_score", 0),
            "trend":        risk.get("trend", "unknown"),
            "summary": {
                "anomaly_analysis": state.get("anomaly_analysis", ""),
                "root_cause":       state.get("root_cause", ""),
                "shap_explanation": state.get("shap_explanation", ""),
            },
            "evidence": {
                "anomalous_log_count": len(state.get("anomaly_logs", [])),
                "drift_events":        state.get("drift_summary", {}).get("kl_drift_events", 0),
                "sample_logs":         state.get("anomaly_logs", [])[:3],
                "top_shap_dims":       state.get("top_shap_dims", [])[:5],
                "anomalous_clusters":  state.get("cluster_context", [])[:4],
            },
            "recommendations": state.get("recommendations", []),
        }
    }
    print("[ReportAgent] Done.")
    return {**state, "incident_report": json.dumps(report, indent=2)}


# ── Pipeline ──────────────────────────────────────────────────────────────────

def run_rca(
    anomaly_logs:        List[str],
    risk_summary:        Dict[str, Any],
    drift_summary:       Dict[str, Any],
    correlation_results: List[Dict],
    shap_explanation:    str,
    vector_store:        LogVectorStore,
    llm_backend:         str = "groq",
    groq_api_key:        Optional[str] = None,
    top_shap_dims:       Optional[List[Dict]] = None,
    cluster_context:     Optional[List[Dict]] = None,
):
    """
    Run the 4-agent LangGraph RCA pipeline.

    New params vs v1:
      top_shap_dims  — [{dim, importance}] from explainer  (enriches prompts)
      cluster_context — [{cluster_id, count, template}]    (enriches prompts)
    """
    # Key priority: argument > environment
    effective_key = groq_api_key or _load_groq_key()
    llm   = get_llm(backend=llm_backend, api_key=effective_key)
    graph = StateGraph(RCAState)

    graph.add_node("context",         lambda s: context_agent(s, vector_store))
    graph.add_node("analysis",        lambda s: analysis_agent(s, llm))
    graph.add_node("rca",             lambda s: rca_agent_fn(s, llm))
    graph.add_node("recommendation_node", lambda s: recommendations_agent(s, llm))
    graph.add_node("report",          lambda s: report_agent(s))

    graph.set_entry_point("context")
    graph.add_edge("context",         "analysis")
    graph.add_edge("analysis",        "rca")
    graph.add_edge("rca",             "recommendation_node")
    graph.add_edge("recommendation_node", "report")
    graph.add_edge("report",          END)

    return graph.compile().invoke({
        "anomaly_logs":        anomaly_logs,
        "risk_summary":        risk_summary,
        "drift_summary":       drift_summary,
        "correlation_results": correlation_results,
        "shap_explanation":    shap_explanation,
        "top_shap_dims":       top_shap_dims or [],
        "cluster_context":     cluster_context or [],
        "context_docs":        [],
        "anomaly_analysis":    "",
        "root_cause":          "",
        "recommendations":     [],
        "incident_report":     "",
        "error":               None,
    })