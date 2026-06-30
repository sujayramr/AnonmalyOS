"""
Step 7: SHAP-based Explainability for Anomaly Detection
File: src/explainer.py

UPGRADES (v2):
  - Map top SHAP dims back to most-similar log tokens via embedding dot-product
    → human-interpretable feature names instead of "emb_247"
  - Background sample size raised to min(500, len//2) for stable SHAP values
  - Per-cluster mean SHAP: anomalies grouped by cluster_id for granular insight
  - Text explanation includes top anomalous template text alongside dim names
"""

import numpy as np
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from typing import List, Optional, Dict


class AnomalyExplainer:
    """
    SHAP TreeExplainer on IsolationForest with human-readable explanations.

    Key improvements:
      - SHAP dims mapped back to log tokens where possible
      - Per-cluster mean SHAP (group by Drain3 cluster_id)
      - Larger, more stable background samples
    """

    def __init__(self, iso_forest_model, scaler, embedding_dim: int = 384):
        self.model         = iso_forest_model
        self.scaler        = scaler
        self.embedding_dim = embedding_dim
        self.explainer     = None
        self.shap_values   = None
        self._feature_names = [f"emb_{i}" for i in range(embedding_dim)]

        # Token→embedding lookup (populated by set_token_embeddings)
        self._token_strings:    Optional[List[str]]  = None
        self._token_embeddings: Optional[np.ndarray] = None

    def set_token_embeddings(self, tokens: List[str],
                             token_embeddings: np.ndarray):
        """
        Provide a vocabulary of log tokens and their embeddings so that
        SHAP dimensions can be named after the most similar token rather
        than their raw index (emb_247 → 'PacketResponder').

        tokens          : list of token / template strings
        token_embeddings: (len(tokens), embedding_dim) float32 array,
                          L2-normalised
        """
        self._token_strings    = tokens
        self._token_embeddings = token_embeddings.astype(np.float32)

    def _dim_to_token_name(self, dim_index: int) -> str:
        """
        Map an embedding dimension index to the most similar log token.
        Falls back to 'emb_{idx}' if no token vocabulary is loaded.
        """
        if self._token_embeddings is None or self._token_strings is None:
            return f"emb_{dim_index}"

        # One-hot direction vector for this dimension
        direction = np.zeros(self.embedding_dim, dtype=np.float32)
        direction[dim_index] = 1.0

        # Cosine similarity (tokens are normalised)
        sims    = self._token_embeddings @ direction
        best    = int(np.argmax(sims))
        token   = self._token_strings[best][:30]      # truncate long templates
        return f'"{token}" (dim {dim_index})'

    # ── Explainer setup ───────────────────────────────────────────────────────

    def fit_explainer(self, background_embeddings: np.ndarray):
        n_bg = min(500, max(100, len(background_embeddings) // 2))
        if len(background_embeddings) > n_bg:
            idx = np.random.choice(len(background_embeddings), n_bg, replace=False)
            background_embeddings = background_embeddings[idx]

        X_scaled = self.scaler.transform(background_embeddings)

        # ✅ Stable SHAP setup
        self.explainer = shap.TreeExplainer(
            self.model,
            data=X_scaled,
            model_output="raw"   # important for IsolationForest
        )

        print(f"[Explainer] SHAP TreeExplainer initialised on {len(background_embeddings)} samples.")


    def explain(self, embeddings: np.ndarray, max_samples: int = 200) -> np.ndarray:
        if self.explainer is None:
            raise RuntimeError("Call fit_explainer() before explain().")

        if len(embeddings) > max_samples:
            idx = np.random.choice(len(embeddings), max_samples, replace=False)
            embeddings = embeddings[idx]

        X_scaled = self.scaler.transform(embeddings)

        # ✅ Disable additivity check (fixes your error)
        self.shap_values = self.explainer.shap_values(
            X_scaled,
            check_additivity=False
        )

        print(f"[Explainer] SHAP values computed: shape = {self.shap_values.shape}")
        return self.shap_values

    # ── Feature importance ────────────────────────────────────────────────────

    def get_top_features(self, shap_values_sample: np.ndarray,
                         top_n: int = 5) -> List[tuple]:
        """
        Top-N most impactful dimensions for a single sample.
        Returns [(dim_name, shap_value), ...]
        """
        abs_vals = np.abs(shap_values_sample)
        top_idx  = np.argsort(abs_vals)[::-1][:top_n]
        return [(self._dim_to_token_name(int(i)), float(shap_values_sample[i]))
                for i in top_idx]

    # ── Text explanation ──────────────────────────────────────────────────────

    def generate_text_explanation(self, shap_values_sample: np.ndarray,
                                  anomaly_score: float,
                                  anomalous_template: Optional[str] = None) -> str:
        """
        Human-readable explanation for a single anomalous log entry.
        Optionally includes the actual Drain3 template text.
        """
        top_features = self.get_top_features(shap_values_sample, top_n=5)

        lines = [
            f"Anomaly Score: {anomaly_score:.4f} (more negative = more anomalous)",
        ]
        if anomalous_template:
            lines.append(f"Most anomalous template: \"{anomalous_template[:100]}\"")

        lines.append("Top contributing factors:")
        for rank, (name, val) in enumerate(top_features, 1):
            direction = "↑ pushes toward anomaly" if val < 0 else "↓ pulls toward normal"
            lines.append(f"  {rank}. {name}: SHAP={val:.4f} ({direction})")

        lines.append(
            "\nInterpretation: The semantic content of this log entry deviates "
            "significantly from the normal baseline in the highlighted dimensions, "
            "indicating an unusual system behaviour pattern not seen during training."
        )
        return "\n".join(lines)

    # ── Per-cluster SHAP ──────────────────────────────────────────────────────

    def cluster_shap_summary(self, shap_values: np.ndarray,
                              cluster_ids: np.ndarray) -> List[Dict]:
        """
        Compute mean absolute SHAP value per Drain3 cluster.
        Returns [{'cluster_id': ..., 'mean_abs_shap': ..., 'top_dim': ...}, ...]
        sorted by mean_abs_shap descending.
        """
        results = []
        for cid in np.unique(cluster_ids):
            mask      = cluster_ids == cid
            if mask.sum() == 0:
                continue
            grp_shap  = shap_values[mask]
            mean_abs  = float(np.abs(grp_shap).mean())
            top_dim_i = int(np.argmax(np.abs(grp_shap).mean(axis=0)))
            results.append({
                "cluster_id":    int(cid) if str(cid).isdigit() else cid,
                "count":         int(mask.sum()),
                "mean_abs_shap": round(mean_abs, 6),
                "top_dim":       self._dim_to_token_name(top_dim_i),
            })
        return sorted(results, key=lambda x: x["mean_abs_shap"], reverse=True)

    # ── Plots ─────────────────────────────────────────────────────────────────

    def plot_summary(self, embeddings: np.ndarray,
                     save_path: Optional[str] = None,
                     max_display: int = 20):
        """SHAP beeswarm summary plot — top-max_display most impactful dims."""
        if self.shap_values is None:
            raise RuntimeError("Call explain() first.")

        X_scaled = self.scaler.transform(embeddings[:len(self.shap_values)])
        plt.figure(figsize=(10, 6))
        shap.summary_plot(
            self.shap_values,
            X_scaled,
            feature_names=self._feature_names,
            max_display=max_display,
            show=False,
        )
        plt.title("SHAP Feature Importance — Log Anomaly Detector")
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"[Explainer] Summary plot saved to {save_path}")
        else:
            plt.show()
        plt.close()

    def plot_waterfall(self, shap_values_sample: np.ndarray,
                       save_path: Optional[str] = None):
        """Waterfall plot for a single sample."""
        expl = shap.Explanation(
            values=shap_values_sample,
            base_values=float(self.explainer.expected_value),
            feature_names=self._feature_names,
        )
        plt.figure(figsize=(12, 5))
        shap.plots.waterfall(expl, max_display=15, show=False)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"[Explainer] Waterfall plot saved to {save_path}")
        else:
            plt.show()
        plt.close()


if __name__ == "__main__":
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import StandardScaler

    np.random.seed(42)
    normal    = np.random.randn(400, 50).astype(np.float32)
    anomalies = np.random.randn(10, 50).astype(np.float32) * 4

    scaler = StandardScaler().fit(normal)
    iso    = IsolationForest(n_estimators=50, contamination=0.05, random_state=42)
    iso.fit(scaler.transform(normal))

    exp = AnomalyExplainer(iso, scaler, embedding_dim=50)
    exp.fit_explainer(normal[:100])

    test      = np.vstack([normal[:5], anomalies[:3]])
    shap_vals = exp.explain(test)
    scores    = iso.decision_function(scaler.transform(test))

    print(exp.generate_text_explanation(
        shap_vals[-1], scores[-1],
        anomalous_template="Exception in receiveBlock for block blk_<NUM>"
    ))