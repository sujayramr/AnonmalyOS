"""
AnomalyOS — Python ML Backend (FastAPI)
Runs the full 7-step pipeline and serves results to Node.js
Start: uvicorn main:app --host 0.0.0.0 --port 8000 --reload

UPGRADES (v2):
  - FastAPI lifespan event preloads all models at startup → no cold-start lag
  - asyncio.Lock prevents concurrent uploads from corrupting shared model state
  - Correlator wired into pipeline and passed to run_rca()
  - Enum validator for log_format (rejects unknown strings)
  - Cleanup job: deletes output dirs older than 7 days on startup
  - top_shap_dims + cluster_context passed to run_rca() for structured prompts
  - contamination auto-estimated from KL drift score
"""

import os, sys, json, shutil, traceback, asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from datetime import datetime, timedelta
from enum import Enum
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
import uvicorn
from dotenv import load_dotenv
import os

load_dotenv()

print("DEBUG KEY:", os.environ.get("GROQ_API_KEY"))
# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT   = Path(__file__).parent.parent
SRC    = ROOT / "src"
MODELS = ROOT / "models"
OUTPUT = ROOT / "output"
sys.path.insert(0, str(SRC))
OUTPUT.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

# ── Concurrency guard ─────────────────────────────────────────────────────────
_pipeline_lock = asyncio.Lock()

# ── Preloaded module cache ────────────────────────────────────────────────────
_modules: dict = {}


# ── Log format enum ───────────────────────────────────────────────────────────
class LogFormat(str, Enum):
    HDFS    = "HDFS"
    BGL     = "BGL"
    SYSLOG  = "SYSLOG"
    WINDOWS = "WINDOWS"
    APACHE  = "APACHE"


# ── Startup / Shutdown (lifespan) ─────────────────────────────────────────────

def _load_all_modules():
    """Import every ML module once at startup. Slow imports happen here, not per-request."""
    global _modules
    if _modules:
        return
    print("[Startup] Preloading ML modules...")
    from log_parser       import LogParser
    from embedder         import LogEmbedder
    from drift_detector   import DriftDetector
    from anomaly_detector import AnomalyDetector
    from risk_scorer      import RiskScorer
    from explainer        import AnomalyExplainer
    from correlator       import CrossNodeCorrelator
    from agents.rca_agent import LogVectorStore, run_rca
    _modules.update({
        "LogParser":          LogParser,
        "LogEmbedder":        LogEmbedder,
        "DriftDetector":      DriftDetector,
        "AnomalyDetector":    AnomalyDetector,
        "RiskScorer":         RiskScorer,
        "AnomalyExplainer":   AnomalyExplainer,
        "CrossNodeCorrelator": CrossNodeCorrelator,
        "LogVectorStore":     LogVectorStore,
        "run_rca":            run_rca,
    })
    print("[Startup] All ML modules loaded.")


def _cleanup_old_runs(max_age_days: int = 7):
    """Delete output directories older than max_age_days."""
    cutoff = datetime.now() - timedelta(days=max_age_days)
    removed = 0
    for d in OUTPUT.iterdir():
        if not d.is_dir():
            continue
        mtime = datetime.fromtimestamp(d.stat().st_mtime)
        if mtime < cutoff:
            try:
                shutil.rmtree(d)
                removed += 1
            except Exception as e:
                print(f"[Cleanup] Could not remove {d}: {e}")
    if removed:
        print(f"[Cleanup] Removed {removed} output dir(s) older than {max_age_days} days.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # ── Startup ──────────────────────────────────────────────────────────────
    _load_all_modules()
    _cleanup_old_runs(max_age_days=7)
    yield
    # ── Shutdown ─────────────────────────────────────────────────────────────
    print("[Shutdown] FastAPI shutting down.")


app = FastAPI(title="AnomalyOS ML API", version="2.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Model helpers ─────────────────────────────────────────────────────────────

def has_models() -> bool:
    """True if a full baseline model set exists on disk."""
    return (
        (MODELS / "iso_forest.pkl").exists() and
        (MODELS / "lof.pkl").exists() and
        (MODELS / "autoencoder.pth").exists()
    )


# ── Pipeline ──────────────────────────────────────────────────────────────────

def run_pipeline(log_path: str, log_format: str, max_lines: int, run_id: str) -> dict:
    m   = _modules
    out = OUTPUT / run_id
    out.mkdir(exist_ok=True)
    result: dict = {"run_id": run_id, "steps": {}}

    # ── Step 1: Parse ────────────────────────────────────────────────────────
    parser = m["LogParser"](log_format=log_format,
                             config_path=str(ROOT / "drain3.ini"))
    df = parser.parse_file(log_path, max_lines=max_lines)
    result["steps"]["parse"] = {
        "templates":   int(df["template"].nunique()),
        "total_lines": len(df),
    }

    # ── Step 2: Embed ────────────────────────────────────────────────────────
    embedder   = m["LogEmbedder"](model_name="all-MiniLM-L6-v2")
    df         = embedder.embed_dataframe(df, text_col="template")
    embeddings = m["LogEmbedder"].get_embedding_matrix(df)
    np.save(str(out / "embeddings.npy"), embeddings)
    result["steps"]["embed"] = {
        "dim":     int(embeddings.shape[1]),
        "vectors": int(embeddings.shape[0]),
    }

    # ── Step 3: Drift ────────────────────────────────────────────────────────
    window_size = max(50, len(df) // 20)
    dd          = m["DriftDetector"](window_size=window_size, kl_threshold=0.5)
    kl_scores, _ = dd.detect_drift_kl(embeddings)
    dd.detect_drift_adwin(embeddings)
    drift_summary = dd.get_drift_summary()
    result["steps"]["drift"] = drift_summary
    result["kl_scores"] = (
        kl_scores.tolist() if hasattr(kl_scores, "tolist") else list(kl_scores)
    )

    # ── Step 4: Anomaly Detection ────────────────────────────────────────────
    # Auto-estimate contamination from KL drift score
    max_kl        = drift_summary.get("max_kl_score", 0.5)
    bgl_alert_rate = float(df["is_alert"].mean()) if "is_alert" in df.columns else 0.0

    ad = m["AnomalyDetector"](embedding_dim=embeddings.shape[1])

    if has_models():
        ad.load_models(str(MODELS))
        # If LOF was not saved (upgrade path), fit it now and persist
        if ad.lof is None:
            print("[Pipeline] LOF not in saved models — fitting on current data (one-time upgrade).")
            ad.fit_lof(embeddings, contamination=ad.contamination)
            ad.save_models(str(MODELS))
    else:
        # First run — fit on current data, save as baseline
        ad.fit_all(embeddings, kl_drift_score=max_kl, bgl_alert_rate=bgl_alert_rate)
        ad.save_models(str(out / "models"))
        shutil.copytree(str(out / "models"), str(MODELS), dirs_exist_ok=True)

    anom  = ad.predict_combined(embeddings)
    flags = anom["combined_flags"]
    df["is_anomaly"]    = flags
    df["anomaly_score"] = anom["iso_scores"]
    df["ae_error"]      = anom["ae_errors"]
    df.to_csv(str(out / "parsed_logs.csv"), index=False)

    result["steps"]["anomaly"] = {
        "anomaly_count":       int(flags.sum()),
        "anomaly_rate":        round(float(flags.mean()) * 100, 2),
        "iso_scores":          anom["iso_scores"].tolist(),
        "detector_agreement":  anom.get("detector_agreement", {}),
        "contamination_used":  round(ad.contamination, 4),
    }

    # ── Step 5: Risk Scoring ─────────────────────────────────────────────────
    scorer  = m["RiskScorer"](window_size=max(25, len(df) // 20))
    risk_df = scorer.score_windows(df, flags, kl_scores)
    overall = scorer.get_overall_risk(risk_df)
    risk_df.to_csv(str(out / "risk_scores.csv"), index=False)
    result["risk_windows"] = risk_df[
        ["window_start", "window_end", "risk_score", "risk_level"]
    ].to_dict(orient="records")
    result["overall_risk"] = overall

    # ── Step 6: Cross-Node Correlation ──────────────────────────────────────
    node_col = "node" if "node" in df.columns else None
    correlator        = m["CrossNodeCorrelator"](max_lag=20, min_correlation=0.3)
    correlation_results, corr_summary = correlator.correlate_nodes(
        df, flags, node_col=node_col or "node"
    )
    rca_candidates = correlator.get_root_cause_candidates()
    result["steps"]["correlation"] = {
        "pairs_found":   len(correlation_results),
        "rca_candidates": [{"node": n, "cause_count": c} for n, c in rca_candidates[:3]],
    }

    # ── Step 7: SHAP ─────────────────────────────────────────────────────────
    bg_n    = min(500, max(200, len(embeddings) // 2))
    bg_idx  = np.random.choice(len(embeddings), bg_n, replace=False)
    exp     = m["AnomalyExplainer"](ad.iso_forest, ad.scaler,
                                     embedding_dim=embeddings.shape[1])
    exp.fit_explainer(embeddings[bg_idx])

    anom_idx  = anom["anomaly_indices"]
    shap_data = {"available": False, "text": "No anomalies detected."}

    if anom_idx:
        e_idx    = anom_idx[:min(50, len(anom_idx))]
        svals    = exp.explain(embeddings[e_idx])
        worst    = int(np.argmin(anom["iso_scores"][e_idx]))
        shap_txt = exp.generate_text_explanation(
            svals[worst], anom["iso_scores"][e_idx[worst]])
        shap_img = str(out / "shap_summary.png")

        try:
            from explainer_shap import generate_shap_beeswarm
            generate_shap_beeswarm(svals, embeddings[e_idx], save_path=shap_img)
        except Exception as _se:
            print(f"[SHAP] Beeswarm failed ({_se}), using default")
            exp.plot_summary(embeddings[e_idx], save_path=shap_img)

        mean_abs   = np.abs(svals).mean(axis=0)
        top10_idx  = np.argsort(mean_abs)[::-1][:10]
        top10_vals = mean_abs[top10_idx]

        sample_shap = svals[worst]
        top_pos = [{"dim": f"emb_{i}", "value": float(sample_shap[i])}
                   for i in np.argsort(sample_shap)[::-1][:5]]
        top_neg = [{"dim": f"emb_{i}", "value": float(sample_shap[i])}
                   for i in np.argsort(sample_shap)[:5]]

        top_features = [
            {"dim": f"emb_{int(i)}", "importance": float(v)}
            for i, v in zip(top10_idx, top10_vals)
        ]

        # Per-cluster SHAP mean (grouped by Drain3 cluster_id)
        cluster_shap = []
        if "cluster_id" in df.columns:
            anom_df = df.iloc[e_idx].copy()
            anom_df["_shap_mean_abs"] = np.abs(svals).mean(axis=1)
            for cid, grp in anom_df.groupby("cluster_id"):
                cluster_shap.append({
                    "cluster_id": int(cid) if str(cid).isdigit() else cid,
                    "count":      int(len(grp)),
                    "mean_shap":  round(float(grp["_shap_mean_abs"].mean()), 6),
                })
            cluster_shap.sort(key=lambda x: x["mean_shap"], reverse=True)

        shap_data = {
            "available":        True,
            "text":             shap_txt,
            "image_path":       shap_img,
            "top_features":     top_features,
            "worst_score":      float(anom["iso_scores"][e_idx[worst]]),
            "sample_positive":  top_pos,
            "sample_negative":  top_neg,
            "cluster_shap":     cluster_shap[:6],
        }

    result["shap"] = shap_data

    # ── Step 8: RCA Agents ───────────────────────────────────────────────────
    templates = df["template"].dropna().unique().tolist()[:500]
    vs        = m["LogVectorStore"](persist_dir=str(out / "vector_store"))
    vs.build(log_templates=templates)

    anom_logs = df[df["is_anomaly"]]["raw_log"].dropna().tolist()[:20]
    if not anom_logs:
        anom_logs = df["raw_log"].dropna().tolist()[:5]

    # Build cluster context for structured prompts
    cluster_ctx: list = []
    if "cluster_id" in df.columns and "template" in df.columns:
        anom_df2 = df[df["is_anomaly"] == True]
        if not anom_df2.empty:
            grp = (anom_df2.groupby("cluster_id")["template"]
                            .agg(lambda x: x.mode().iloc[0] if len(x) > 0 else "")
                            .reset_index())
            cnt = anom_df2["cluster_id"].value_counts().rename("count")
            grp = grp.merge(cnt, on="cluster_id")
            grp = grp.sort_values("count", ascending=False)
            cluster_ctx = grp.head(6).rename(
                columns={"cluster_id": "cluster_id", "template": "template"}
            ).to_dict(orient="records")

    rca = m["run_rca"](
        anomaly_logs=anom_logs,
        risk_summary=overall,
        drift_summary=drift_summary,
        correlation_results=correlation_results,
        shap_explanation=shap_data.get("text", ""),
        vector_store=vs,
        llm_backend="groq",
        groq_api_key=None,       # loaded from .env inside run_rca
        top_shap_dims=shap_data.get("top_features", []),
        cluster_context=cluster_ctx,
    )

    ir_raw  = rca.get("incident_report", "{}")
    ir      = json.loads(ir_raw) if isinstance(ir_raw, str) else ir_raw
    result["incident_report"] = ir

    with open(str(out / "incident_report.json"), "w") as f:
        json.dump(ir, f, indent=2)

    # ── Aggregated extras ────────────────────────────────────────────────────
    if "level" in df.columns:
        lv = df["level"].value_counts().to_dict()
        result["log_levels"] = [{"level": k, "count": int(v)} for k, v in lv.items()]
    else:
        result["log_levels"] = []

    wsz = max(50, len(df) // 40)
    result["anomaly_windows"] = [
        {
            "window": i,
            "count": int(df.iloc[i:i+wsz]["is_anomaly"].sum()
                         if "is_anomaly" in df.columns else 0)
        }
        for i in range(0, len(df), wsz)
    ]

    if "template" in df.columns and "is_anomaly" in df.columns:
        adf2 = df[df["is_anomaly"] == True]
        if not adf2.empty:
            tt = adf2["template"].value_counts().head(6).reset_index()
            tt.columns = ["template", "count"]
            result["top_templates"] = tt.to_dict(orient="records")
        else:
            result["top_templates"] = []

    result["sample_logs"] = df[df["is_anomaly"] == True]["raw_log"].dropna().tolist()[:5]

    result["meta"] = {
        "run_id":         run_id,
        "timestamp":      datetime.now().isoformat(),
        "log_format":     log_format,
        "total_logs":     len(df),
        "anomaly_count":  int(flags.sum()),
        "anomaly_rate":   round(float(flags.mean()) * 100, 2),
        "models_trained": not has_models(),
    }

    with open(str(out / "result.json"), "w") as f:
        json.dump(result, f, indent=2, default=str)

    return result


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "models_ready": has_models()}


@app.post("/analyse")
async def analyse(
    file:       UploadFile = File(...),
    log_format: LogFormat  = Form(LogFormat.HDFS),
    max_lines:  int        = Form(10000),
):
    """
    Main analysis endpoint.
    Protected by asyncio.Lock — concurrent uploads queue rather than corrupt state.
    """
    run_id   = datetime.now().strftime("%Y%m%d_%H%M%S")
    tmp_path = str(OUTPUT / f"upload_{run_id}.log")

    try:
        with open(tmp_path, "wb") as f:
            f.write(await file.read())

        async with _pipeline_lock:
            # Run the CPU-bound pipeline in a thread pool so we don't block the event loop
            loop   = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None,
                run_pipeline,
                tmp_path, log_format.value, max_lines, run_id
            )

        return JSONResponse(content=result)

    except Exception as e:
        raise HTTPException(status_code=500, detail={
            "error":     str(e),
            "traceback": traceback.format_exc(),
        })
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass


@app.get("/shap-image/{run_id}")
def get_shap_image(run_id: str):
    path = OUTPUT / run_id / "shap_summary.png"
    if not path.exists():
        raise HTTPException(status_code=404, detail="SHAP image not found")
    return FileResponse(str(path), media_type="image/png")


@app.get("/runs")
def list_runs():
    runs = []
    for d in OUTPUT.iterdir():
        rj = d / "result.json"
        if rj.exists():
            with open(rj) as f:
                data = json.load(f)
            runs.append(data.get("meta", {}))
    return sorted(runs, key=lambda x: x.get("timestamp", ""), reverse=True)[:20]


@app.get("/runs/{run_id}")
def get_run(run_id: str):
    rj = OUTPUT / run_id / "result.json"
    if not rj.exists():
        raise HTTPException(status_code=404, detail="Run not found")
    with open(rj) as f:
        return json.load(f)


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)