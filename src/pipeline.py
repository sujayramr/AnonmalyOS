"""
Main Pipeline Orchestrator
File: src/pipeline.py

Runs all steps end-to-end:
  Step 1: Log Parsing
  Step 2: Semantic Embedding
  Step 3: Drift Detection
  Step 4: Anomaly Detection
  Step 5: Risk Scoring
  Step 6: Cross-Node Correlation
  Step 7: SHAP Explainability
  Step 8: Multi-Agent RCA
"""

import os
import json
import numpy as np
import pandas as pd
from datetime import datetime

from log_parser import LogParser
from embedder import LogEmbedder
from drift_detector import DriftDetector
from anomaly_detector import AnomalyDetector
from risk_scorer import RiskScorer
from correlator import CrossNodeCorrelator
from explainer import AnomalyExplainer
from agents.rca_agent import LogVectorStore, run_rca


class AnomalyOSPipeline:
    """
    End-to-end AIOps pipeline orchestrator.
    """

    def __init__(self, config):
        """
        config: dict with all pipeline parameters
        """
        self.cfg = config
        self.output_dir = config.get("output_dir", "./output")
        os.makedirs(self.output_dir, exist_ok=True)

        print("=" * 60)
        print("  AnomalyOS: Multi-Agent Explainable AIOps Framework")
        print("=" * 60)

    def run(self, log_file, log_format="HDFS", model_dir=None, llm_backend="mock"):
        """
        Run the complete pipeline on a log file.

        Parameters
        ----------
        log_file   : path to input log file
        log_format : "HDFS" or "BGL"
        model_dir  : path to pre-trained models (None = train from scratch)
        llm_backend: "mock" or "ollama"

        Returns
        -------
        result     : dict with all pipeline outputs
        """
        result = {}

        # ── Step 1: Log Parsing ──────────────────────────────────────────────
        print("\n[Step 1] Log Parsing...")
        parser = LogParser(log_format=log_format)
        df = parser.parse_file(log_file, max_lines=self.cfg.get("max_lines", 10000))
        parsed_path = os.path.join(self.output_dir, "parsed_logs.csv")
        parser.save_parsed(df, parsed_path)
        result["parsed_df"] = df
        result["parsed_path"] = parsed_path

        # ── Step 2: Semantic Embedding ───────────────────────────────────────
        print("\n[Step 2] Generating Semantic Embeddings...")
        embedder = LogEmbedder(model_name=self.cfg.get("sbert_model", "all-MiniLM-L6-v2"))
        df = embedder.embed_dataframe(df, text_col="template")
        embeddings = LogEmbedder.get_embedding_matrix(df)

        emb_path = os.path.join(self.output_dir, "embeddings.npy")
        embedder.save_embeddings(embeddings, emb_path)
        result["embeddings"] = embeddings
        result["embedding_path"] = emb_path

        # ── Step 3: Drift Detection ──────────────────────────────────────────
        print("\n[Step 3] Detecting Semantic Drift...")
        detector = DriftDetector(
            window_size=self.cfg.get("window_size", 100),
            kl_threshold=self.cfg.get("kl_threshold", 0.5)
        )
        kl_scores, drift_flags = detector.detect_drift_kl(embeddings)
        adwin_alerts = detector.detect_drift_adwin(embeddings)
        drift_summary = detector.get_drift_summary()
        result["drift_summary"] = drift_summary
        result["kl_scores"] = kl_scores
        result["adwin_alerts"] = adwin_alerts
        print(f"  Drift Summary: {drift_summary}")

        # ── Step 4: Anomaly Detection ────────────────────────────────────────
        print("\n[Step 4] Detecting Anomalies...")
        anomaly_detector = AnomalyDetector(
            embedding_dim=embeddings.shape[1],
            contamination=self.cfg.get("contamination", 0.05)
        )

        if model_dir and os.path.exists(os.path.join(model_dir, "iso_forest.pkl")):
            print("  Loading pre-trained models...")
            anomaly_detector.load_models(model_dir)
        else:
            print("  Training models on current data...")
            anomaly_detector.fit_isolation_forest(embeddings)
            anomaly_detector.train_autoencoder(
                embeddings,
                epochs=self.cfg.get("ae_epochs", 20)
            )
            model_save_dir = os.path.join(self.output_dir, "models")
            anomaly_detector.save_models(model_save_dir)

        anomaly_results = anomaly_detector.predict_combined(embeddings)
        combined_flags = anomaly_results["combined_flags"]
        anomaly_indices = anomaly_results["anomaly_indices"]

        df["is_anomaly"] = combined_flags
        df["anomaly_score"] = anomaly_results["iso_scores"]
        df["ae_error"] = anomaly_results["ae_errors"]

        result["anomaly_results"] = anomaly_results
        result["anomaly_df"] = df[df["is_anomaly"]]
        print(f"  Total anomalies: {combined_flags.sum()} / {len(df)} "
              f"({combined_flags.mean()*100:.2f}%)")

        # ── Step 5: Risk Scoring ─────────────────────────────────────────────
        print("\n[Step 5] Computing Risk Scores...")
        scorer = RiskScorer(window_size=self.cfg.get("risk_window", 50))
        risk_df = scorer.score_windows(df, combined_flags, kl_scores)
        overall_risk = scorer.get_overall_risk(risk_df)
        result["risk_df"] = risk_df
        result["overall_risk"] = overall_risk
        print(f"  Overall Risk: {overall_risk}")

        risk_path = os.path.join(self.output_dir, "risk_scores.csv")
        risk_df.to_csv(risk_path, index=False)

        # ── Step 6: Cross-Node Correlation ───────────────────────────────────
        print("\n[Step 6] Cross-Node Correlation Analysis...")
        correlator = CrossNodeCorrelator(max_lag=self.cfg.get("max_lag", 20))
        node_col = "node" if "node" in df.columns else "component"
        corr_results, corr_summary = correlator.correlate_nodes(
            df, combined_flags, node_col=node_col
        )
        root_cause_candidates = correlator.get_root_cause_candidates()
        result["correlation_results"] = corr_results
        result["root_cause_candidates"] = root_cause_candidates
        print(f"  Root cause candidates: {root_cause_candidates[:3]}")

        # ── Step 7: SHAP Explainability ──────────────────────────────────────
        print("\n[Step 7] SHAP Explainability...")
        explainer = AnomalyExplainer(
            anomaly_detector.iso_forest,
            anomaly_detector.scaler,
            embedding_dim=embeddings.shape[1]
        )

        bg_size = min(200, len(embeddings))
        background_idx = np.random.choice(len(embeddings), bg_size, replace=False)
        explainer.fit_explainer(embeddings[background_idx])

        # Explain anomalous samples
        if len(anomaly_indices) > 0:
            explain_idx = anomaly_indices[:min(50, len(anomaly_indices))]
            shap_values = explainer.explain(embeddings[explain_idx])

            # Get explanation for worst anomaly
            worst_idx = np.argmin(anomaly_results["iso_scores"][explain_idx])
            worst_score = anomaly_results["iso_scores"][explain_idx[worst_idx]]
            shap_text = explainer.generate_text_explanation(
                shap_values[worst_idx], worst_score
            )

            # Save plots
            plot_path = os.path.join(self.output_dir, "shap_summary.png")
            explainer.plot_summary(embeddings[explain_idx], save_path=plot_path)
        else:
            shap_text = "No anomalies detected to explain."

        result["shap_explanation"] = shap_text
        print(f"  SHAP explanation generated.")

        # ── Step 8: Multi-Agent RCA ──────────────────────────────────────────
        print("\n[Step 8] Multi-Agent Root Cause Analysis...")

        # Build/load vector store with log templates
        templates = df["template"].dropna().unique().tolist()[:500]
        vs = LogVectorStore(persist_dir=os.path.join(self.output_dir, "vector_store"))
        vs.build(log_templates=templates)

        # Collect anomalous log lines for the agents
        anomaly_logs = df[df["is_anomaly"]]["raw_log"].dropna().tolist()[:20]
        if not anomaly_logs:
            anomaly_logs = df["raw_log"].dropna().tolist()[:5]

        rca_result = run_rca(
            anomaly_logs=anomaly_logs,
            risk_summary=overall_risk,
            drift_summary=drift_summary,
            correlation_results=corr_results,
            shap_explanation=shap_text,
            vector_store=vs,
            llm_backend=llm_backend
        )

        incident_report = rca_result.get("incident_report", "{}")
        result["incident_report"] = incident_report

        # Save incident report
        report_path = os.path.join(self.output_dir, "incident_report.json")
        with open(report_path, "w") as f:
            f.write(incident_report)
        result["report_path"] = report_path
        print(f"  Incident report saved to {report_path}")

        # ── Save full results summary ────────────────────────────────────────
        summary = {
            "run_timestamp": datetime.now().isoformat(),
            "log_file": log_file,
            "total_logs": len(df),
            "anomaly_count": int(combined_flags.sum()),
            "anomaly_rate_pct": round(combined_flags.mean() * 100, 2),
            "drift_summary": drift_summary,
            "overall_risk": overall_risk,
            "root_cause_candidates": root_cause_candidates[:3],
            "output_dir": self.output_dir
        }
        summary_path = os.path.join(self.output_dir, "pipeline_summary.json")
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2, default=str)

        print("\n" + "=" * 60)
        print(f"  Pipeline complete! Outputs saved to: {self.output_dir}")
        print(f"  Risk Level: {overall_risk.get('peak_level', 'N/A')} "
              f"(score: {overall_risk.get('peak_score', 0)})")
        print("=" * 60)

        return result


# ── Default config ──────────────────────────────────────────────────────────

DEFAULT_CONFIG = {
    "max_lines": 10000,
    "sbert_model": "all-MiniLM-L6-v2",
    "window_size": 100,
    "kl_threshold": 0.5,
    "contamination": 0.05,
    "ae_epochs": 20,
    "risk_window": 50,
    "max_lag": 20,
    "output_dir": "./output"
}


if __name__ == "__main__":
    import sys

    log_file    = sys.argv[1] if len(sys.argv) > 1 else "../data/raw/sample_hdfs.log"
    log_format  = sys.argv[2] if len(sys.argv) > 2 else "HDFS"
    llm_backend = sys.argv[3] if len(sys.argv) > 3 else "mock"

    # Auto-detect models directory (one level up from src/)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir  = os.path.join(script_dir, "..", "models")
    if not os.path.exists(os.path.join(model_dir, "iso_forest.pkl")):
        print(f"[Pipeline] No pre-trained models found at {model_dir}. Will train from scratch.")
        model_dir = None
    else:
        print(f"[Pipeline] Found pre-trained models at {model_dir}. Will load them.")

    config = DEFAULT_CONFIG.copy()
    config["output_dir"] = os.path.join(script_dir, "..", "output")

    pipeline = AnomalyOSPipeline(config)
    results  = pipeline.run(log_file, log_format=log_format,
                            model_dir=model_dir, llm_backend=llm_backend)
    print("\nDone. Check ./output for all results.")
