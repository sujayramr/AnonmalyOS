"""
AnomalyOS — Python ML Backend (FastAPI)
Runs the full 7-step pipeline and serves results to Node.js
Start: uvicorn main:app --host 0.0.0.0 --port 8000 --reload
"""

import os, sys, json, shutil, traceback
from pathlib import Path
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
import uvicorn

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT    = Path(__file__).parent.parent
SRC     = ROOT / "src"
MODELS  = ROOT / "models"
OUTPUT  = ROOT / "output"
sys.path.insert(0, str(SRC))
OUTPUT.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

app = FastAPI(title="AnomalyOS ML API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Lazy module loader ────────────────────────────────────────────────────────
_modules = {}

def get_modules():
    if _modules:
        return _modules
    from log_parser       import LogParser
    from embedder         import LogEmbedder
    from drift_detector   import DriftDetector
    from anomaly_detector import AnomalyDetector
    from risk_scorer      import RiskScorer
    from explainer        import AnomalyExplainer
    from agents.rca_agent import LogVectorStore, run_rca
    _modules.update({
        "LogParser": LogParser, "LogEmbedder": LogEmbedder,
        "DriftDetector": DriftDetector, "AnomalyDetector": AnomalyDetector,
        "RiskScorer": RiskScorer, "AnomalyExplainer": AnomalyExplainer,
        "LogVectorStore": LogVectorStore, "run_rca": run_rca,
    })
    return _modules

def has_models():
    return (MODELS / "iso_forest.pkl").exists()

# ── Pipeline ──────────────────────────────────────────────────────────────────
def run_pipeline(log_path: str, log_format: str, max_lines: int, run_id: str):
    m = get_modules()
    out = OUTPUT / run_id
    out.mkdir(exist_ok=True)
    result = {"run_id": run_id, "steps": {}}

    # Step 1 — Parse
    parser = m["LogParser"](log_format=log_format,
                             config_path=str(ROOT / "drain3.ini"))
    df = parser.parse_file(log_path, max_lines=max_lines)
    result["steps"]["parse"] = {"templates": int(df["template"].nunique()),
                                 "total_lines": len(df)}

    # Step 2 — Embed
    embedder   = m["LogEmbedder"](model_name="all-MiniLM-L6-v2")
    df         = embedder.embed_dataframe(df, text_col="template")
    embeddings = m["LogEmbedder"].get_embedding_matrix(df)
    np.save(str(out / "embeddings.npy"), embeddings)
    result["steps"]["embed"] = {"dim": int(embeddings.shape[1]),
                                 "vectors": int(embeddings.shape[0])}

    # Step 3 — Drift
    window_size = max(50, len(df)//20)
    dd = m["DriftDetector"](window_size=window_size, kl_threshold=0.5)
    kl_scores, _ = dd.detect_drift_kl(embeddings)
    dd.detect_drift_adwin(embeddings)
    drift_summary = dd.get_drift_summary()
    result["steps"]["drift"] = drift_summary
    result["kl_scores"] = kl_scores.tolist() if hasattr(kl_scores, "tolist") else list(kl_scores)

    # Step 4 — Anomaly Detection
    ad = m["AnomalyDetector"](embedding_dim=embeddings.shape[1], contamination=0.05)
    if has_models():
        ad.load_models(str(MODELS))
    else:
        ad.fit_isolation_forest(embeddings)
        ad.train_autoencoder(embeddings, epochs=15)
        ad.save_models(str(out / "models"))
        shutil.copytree(str(out / "models"), str(MODELS), dirs_exist_ok=True)

    anom  = ad.predict_combined(embeddings)
    flags = anom["combined_flags"]
    df["is_anomaly"]    = flags
    df["anomaly_score"] = anom["iso_scores"]
    df["ae_error"]      = anom["ae_errors"]
    df.to_csv(str(out / "parsed_logs.csv"), index=False)
    result["steps"]["anomaly"] = {
        "anomaly_count": int(flags.sum()),
        "anomaly_rate":  round(float(flags.mean())*100, 2),
        "iso_scores":    anom["iso_scores"].tolist(),
    }

    # Step 5 — Risk Scoring
    scorer  = m["RiskScorer"](window_size=max(25, len(df)//20))
    risk_df = scorer.score_windows(df, flags, kl_scores)
    overall = scorer.get_overall_risk(risk_df)
    risk_df.to_csv(str(out / "risk_scores.csv"), index=False)
    result["risk_windows"] = risk_df[
        ["window_start","window_end","risk_score","risk_level"]
    ].to_dict(orient="records")
    result["overall_risk"] = overall

    # Step 6 — SHAP
    exp    = m["AnomalyExplainer"](ad.iso_forest, ad.scaler,
                                    embedding_dim=embeddings.shape[1])
    bg_idx = np.random.choice(len(embeddings), min(200, len(embeddings)), replace=False)
    exp.fit_explainer(embeddings[bg_idx])
    anom_idx = anom["anomaly_indices"]
    shap_data = {"available": False, "text": "No anomalies detected."}
    if anom_idx:
        e_idx = anom_idx[:min(50, len(anom_idx))]
        svals = exp.explain(embeddings[e_idx])
        worst = int(np.argmin(anom["iso_scores"][e_idx]))
        shap_txt = exp.generate_text_explanation(
                       svals[worst], anom["iso_scores"][e_idx[worst]])
        shap_img = str(out / "shap_summary.png")
        # Use improved dark-themed beeswarm
        try:
            from explainer_shap import generate_shap_beeswarm
            generate_shap_beeswarm(svals, embeddings[e_idx], save_path=shap_img)
        except Exception as _se:
            print(f"[SHAP] Beeswarm failed ({_se}), using default")
            exp.plot_summary(embeddings[e_idx], save_path=shap_img)

        # Top 10 SHAP feature importances for frontend bar chart
        mean_abs = np.abs(svals).mean(axis=0)
        top10_idx  = np.argsort(mean_abs)[::-1][:10]
        top10_vals = mean_abs[top10_idx]
        # per-anomaly positive/negative split for the first anomaly
        sample_shap = svals[worst]
        top_pos = [(f"emb_{i}", float(sample_shap[i]))
                   for i in np.argsort(sample_shap)[::-1][:5]]
        top_neg = [(f"emb_{i}", float(sample_shap[i]))
                   for i in np.argsort(sample_shap)[:5]]

        shap_data = {
            "available":    True,
            "text":         shap_txt,
            "image_path":   shap_img,
            "top_features": [{"dim": f"emb_{int(i)}", "importance": float(v)}
                             for i, v in zip(top10_idx, top10_vals)],
            "worst_score":  float(anom["iso_scores"][e_idx[worst]]),
            "sample_positive": [{"dim": d, "value": v} for d,v in top_pos],
            "sample_negative": [{"dim": d, "value": v} for d,v in top_neg],
        }
    result["shap"] = shap_data

    # Step 7 — RCA Agents
    templates = df["template"].dropna().unique().tolist()[:500]
    vs = m["LogVectorStore"](persist_dir=str(out / "vector_store"))
    vs.build(log_templates=templates)
    anom_logs = df[df["is_anomaly"]]["raw_log"].dropna().tolist()[:20]
    if not anom_logs:
        anom_logs = df["raw_log"].dropna().tolist()[:5]

    from agents.rca_agent import GROQ_API_KEY
    rca = m["run_rca"](
        anomaly_logs=anom_logs, risk_summary=overall,
        drift_summary=drift_summary, correlation_results=[],
        shap_explanation=shap_data.get("text",""), vector_store=vs,
        llm_backend="groq", groq_api_key=GROQ_API_KEY
    )
    ir_raw  = rca.get("incident_report", "{}")
    ir      = json.loads(ir_raw) if isinstance(ir_raw, str) else ir_raw
    result["incident_report"] = ir

    with open(str(out / "incident_report.json"), "w") as f:
        json.dump(ir, f, indent=2)

    # Log level distribution
    if "level" in df.columns:
        lv = df["level"].value_counts().to_dict()
        result["log_levels"] = [{"level": k, "count": int(v)} for k, v in lv.items()]
    else:
        result["log_levels"] = []

    # Anomaly window series
    wsz = max(50, len(df)//40)
    result["anomaly_windows"] = [
        {"window": i, "count": int(df.iloc[i:i+wsz]["is_anomaly"].sum()
                                   if "is_anomaly" in df.columns else 0)}
        for i in range(0, len(df), wsz)
    ]

    # Top anomalous templates
    if "template" in df.columns and "is_anomaly" in df.columns:
        adf2 = df[df["is_anomaly"]==True]
        if not adf2.empty:
            tt = adf2["template"].value_counts().head(6).reset_index()
            tt.columns = ["template","count"]
            result["top_templates"] = tt.to_dict(orient="records")
        else:
            result["top_templates"] = []

    # Sample anomalous logs
    result["sample_logs"] = df[df["is_anomaly"]==True]["raw_log"].dropna().tolist()[:5]

    result["meta"] = {
        "run_id":        run_id,
        "timestamp":     datetime.now().isoformat(),
        "log_format":    log_format,
        "total_logs":    len(df),
        "anomaly_count": int(flags.sum()),
        "anomaly_rate":  round(float(flags.mean())*100, 2),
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
    log_format: str        = Form("HDFS"),
    max_lines:  int        = Form(10000),
):
    run_id   = datetime.now().strftime("%Y%m%d_%H%M%S")
    tmp_path = str(OUTPUT / f"upload_{run_id}.log")

    try:
        with open(tmp_path, "wb") as f:
            f.write(await file.read())

        result = run_pipeline(tmp_path, log_format, max_lines, run_id)
        return JSONResponse(content=result)

    except Exception as e:
        raise HTTPException(status_code=500, detail={
            "error":     str(e),
            "traceback": traceback.format_exc()
        })
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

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
    return sorted(runs, key=lambda x: x.get("timestamp",""), reverse=True)[:20]

@app.get("/runs/{run_id}")
def get_run(run_id: str):
    rj = OUTPUT / run_id / "result.json"
    if not rj.exists():
        raise HTTPException(status_code=404, detail="Run not found")
    with open(rj) as f:
        return json.load(f)

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)