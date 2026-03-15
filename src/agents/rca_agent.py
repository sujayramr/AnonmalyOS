"""
Step 8: Multi-Agent Root Cause Analysis
File: src/agents/rca_agent.py

Uses Groq free API (LLaMA 3.1) — key is hardcoded below.
Get your free key at: https://console.groq.com (30 seconds to sign up)
Replace the GROQ_API_KEY value below with your key.
"""

import os
import json
import pickle
import numpy as np
from typing import TypedDict, List, Dict, Any, Optional
from datetime import datetime
from langgraph.graph import StateGraph, END
from sentence_transformers import SentenceTransformer

# ── YOUR GROQ API KEY — paste it here ────────────────────────────────────────
# Free key from: https://console.groq.com
GROQ_API_KEY = "YOUR_GROQ_API_KEY_HERE"
# ─────────────────────────────────────────────────────────────────────────────


# ── LLM Setup ────────────────────────────────────────────────────────────────

def get_llm(backend="groq", api_key=None):
    key = api_key or GROQ_API_KEY or os.environ.get("GROQ_API_KEY", "")

    if not key or key == "YOUR_GROQ_API_KEY_HERE":
        print("[LLM] No API key set. Using mock.")
        return MockLLM(reason="No API key set")

    try:
        from langchain_groq import ChatGroq
        llm = ChatGroq(
            model="llama-3.1-8b-instant",
            groq_api_key=key,
            temperature=0.2,
            max_tokens=600
        )
        # Test call to confirm it actually works
        test = llm.invoke("ping")
        print("[LLM] Groq connected — LLaMA 3.1-8b ready.")
        return GroqLLM(llm)
    except Exception as e:
        print(f"[LLM] Groq failed: {e}")
        return MockLLM(reason=str(e))


class GroqLLM:
    """Wrapper for Groq ChatGroq with clean error handling."""

    def __init__(self, llm):
        self._llm = llm

    def invoke(self, prompt):
        try:
            response = self._llm.invoke(prompt)
            return response.content if hasattr(response, "content") else str(response)
        except Exception as e:
            return f"[Groq error: {e}]"

    def __call__(self, prompt):
        return self.invoke(prompt)


class MockLLM:
    """
    Pre-written template responses — used when no LLM is configured.
    All numbers (risk scores, SHAP values, anomaly counts) are still real.
    Only this text is template-based.
    """

    def __init__(self, reason=None):
        if reason:
            print(f"[MockLLM] Active. Reason: {reason}")

    def invoke(self, prompt):
        p = prompt.lower()
        if "root cause" in p:
            return (
                "PRIMARY ROOT CAUSE:\n"
                "Resource exhaustion or network partition in the affected node(s). "
                "The failure pattern suggests an upstream I/O bottleneck that cascaded "
                "to dependent services.\n\n"
                "CONTRIBUTING FACTORS:\n"
                "1. DataNode I/O saturation causing block transfer failures\n"
                "2. Failed block replication triggering retry storms\n"
                "3. Network instability between NameNode and DataNodes\n\n"
                "CAUSAL CHAIN:\n"
                "Disk I/O overload → Block receive failures → PacketResponder timeouts "
                "→ NameNode marks blocks corrupt → Cascading failures across nodes\n\n"
                "AFFECTED COMPONENTS:\n"
                "DataNode DataXceiver, PacketResponder threads, FSNameSystem"
            )
        elif "analysis" in p:
            return (
                "ANOMALY TYPE: Clustered I/O and network communication failures\n\n"
                "AFFECTED COMPONENTS:\n"
                "  DataNode$DataXceiver (block receive failures)\n"
                "  DataNode$PacketResponder (timeouts, exceptions)\n"
                "  FSNamesystem (block corruption events)\n\n"
                "SEVERITY: HIGH — Multiple ERROR/WARN events with significant "
                "semantic drift from normal baseline.\n\n"
                "URGENCY: Immediate investigation required. "
                "Anomaly density is escalating, not self-resolving."
            )
        return "Anomalous behaviour detected. Multiple correlated failures identified."

    def __call__(self, prompt):
        return self.invoke(prompt)


# ── Vector Store ─────────────────────────────────────────────────────────────

class LogVectorStore:
    """
    Stores log templates as SBERT embeddings, retrieves similar ones via cosine similarity.
    Pure NumPy — no ChromaDB, no C++ compilation needed.
    """

    def __init__(self, persist_dir="./vector_store"):
        self.persist_dir  = persist_dir
        self.persist_path = os.path.join(persist_dir, "log_store.pkl")
        os.makedirs(persist_dir, exist_ok=True)
        self.model        = SentenceTransformer("all-MiniLM-L6-v2")
        self.documents: List[str]   = []
        self.embeddings: np.ndarray = np.array([])

    def build(self, log_templates: List[str]):
        if not log_templates:
            return
        self.documents  = log_templates
        self.embeddings = self.model.encode(
            log_templates, batch_size=64,
            normalize_embeddings=True, show_progress_bar=False
        ).astype(np.float32)
        with open(self.persist_path, "wb") as f:
            pickle.dump({"documents": self.documents, "embeddings": self.embeddings}, f)
        print(f"[VectorStore] {len(self.documents)} templates saved.")

    def retrieve(self, query: str, k: int = 5) -> List[str]:
        if len(self.documents) == 0:
            return []
        q   = self.model.encode([query], normalize_embeddings=True).astype(np.float32)
        sim = (self.embeddings @ q.T).squeeze()
        top = np.argsort(sim)[::-1][:min(k, len(self.documents))]
        return [self.documents[i] for i in top]


# ── Agent State ───────────────────────────────────────────────────────────────

class RCAState(TypedDict):
    anomaly_logs:        List[str]
    risk_summary:        Dict[str, Any]
    drift_summary:       Dict[str, Any]
    correlation_results: List[Dict]
    shap_explanation:    str
    context_docs:        List[str]
    anomaly_analysis:    str
    root_cause:          str
    incident_report:     str
    error:               Optional[str]


# ── Agent Functions ───────────────────────────────────────────────────────────

def context_agent(state: RCAState, vector_store: LogVectorStore) -> RCAState:
    query = " ".join(state["anomaly_logs"][:3]) if state["anomaly_logs"] else "system error"
    docs  = vector_store.retrieve(query, k=5)
    return {**state, "context_docs": docs}


def analysis_agent(state: RCAState, llm) -> RCAState:
    risk   = state.get("risk_summary", {})
    prompt = f"""You are an AIOps expert. Analyse these anomalous log entries from a distributed system.

ANOMALOUS LOGS:
{chr(10).join(state["anomaly_logs"][:5])}

SIMILAR HISTORICAL LOGS:
{chr(10).join(state.get("context_docs", [])[:3])}

RISK METRICS:
- Risk Level: {risk.get("peak_level", "N/A")}
- Risk Score: {risk.get("peak_score", "N/A")} / 100
- Trend: {risk.get("trend", "N/A")}

SHAP EXPLANATION: {state.get("shap_explanation", "N/A")}

In under 150 words, describe:
1. What type of failure is happening
2. Which components are affected
3. Severity and urgency"""

    try:
        analysis = llm.invoke(prompt)
    except Exception as e:
        analysis = f"Analysis error: {e}"

    print("[AnalysisAgent] Done.")
    return {**state, "anomaly_analysis": str(analysis)}


def rca_agent(state: RCAState, llm) -> RCAState:
    drift  = state.get("drift_summary", {})
    prompt = f"""You are a senior SRE. Based on the anomaly analysis below, identify the root cause.

ANOMALY ANALYSIS:
{state.get("anomaly_analysis", "N/A")}

DRIFT DATA:
- KL Drift Events: {drift.get("kl_drift_events", "N/A")}
- Max KL Score: {drift.get("max_kl_score", "N/A")}

In under 200 words provide:
1. Primary root cause
2. Contributing factors (2-3 bullet points)
3. Step-by-step causal chain
4. Affected components"""

    try:
        rca = llm.invoke(prompt)
    except Exception as e:
        rca = f"RCA error: {e}"

    print("[RCAAgent] Done.")
    return {**state, "root_cause": str(rca)}


def report_agent(state: RCAState) -> RCAState:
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
                "anomalous_log_count":   len(state.get("anomaly_logs", [])),
                "drift_events":          state.get("drift_summary", {}).get("kl_drift_events", 0),
                "sample_logs":           state.get("anomaly_logs", [])[:3],
            },
            "recommendations": [
                "Check CPU, memory, and disk I/O on affected DataNodes immediately.",
                "Review network connectivity between NameNode and DataNodes.",
                "Check for recent deployments or configuration changes.",
                "Increase replication factor for critical data blocks.",
                "Set up alerting on block failure rate exceeding 1% per hour.",
            ]
        }
    }
    print("[ReportAgent] Done.")
    return {**state, "incident_report": json.dumps(report, indent=2)}


# ── Pipeline ──────────────────────────────────────────────────────────────────

def run_rca(anomaly_logs, risk_summary, drift_summary,
            correlation_results, shap_explanation,
            vector_store, llm_backend="groq", groq_api_key=None):

    # Key priority: argument passed in > hardcoded GROQ_API_KEY above
    llm   = get_llm(backend=llm_backend, api_key=groq_api_key or GROQ_API_KEY)
    graph = StateGraph(RCAState)

    graph.add_node("context",  lambda s: context_agent(s, vector_store))
    graph.add_node("analysis", lambda s: analysis_agent(s, llm))
    graph.add_node("rca",      lambda s: rca_agent(s, llm))
    graph.add_node("report",   lambda s: report_agent(s))

    graph.set_entry_point("context")
    graph.add_edge("context",  "analysis")
    graph.add_edge("analysis", "rca")
    graph.add_edge("rca",      "report")
    graph.add_edge("report",   END)

    return graph.compile().invoke({
        "anomaly_logs":        anomaly_logs,
        "risk_summary":        risk_summary,
        "drift_summary":       drift_summary,
        "correlation_results": correlation_results,
        "shap_explanation":    shap_explanation,
        "context_docs":        [],
        "anomaly_analysis":    "",
        "root_cause":          "",
        "incident_report":     "",
        "error":               None,
    })
