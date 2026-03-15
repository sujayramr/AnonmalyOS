"""
Step 7: SHAP-based Explainability for Anomaly Detection
File: src/explainer.py

Explains WHY a log entry was flagged as anomalous using SHAP values
on the Isolation Forest model (tree-based SHAP is efficient).
"""

import numpy as np
import shap
import matplotlib
matplotlib.use("Agg")   # non-interactive backend for server use
import matplotlib.pyplot as plt


class AnomalyExplainer:
    """
    Uses SHAP TreeExplainer on IsolationForest to explain anomaly scores.
    Provides:
      - Per-sample SHAP values (which embedding dims drove the anomaly)
      - Summary plot for global feature importance
      - Natural-language explanation of top contributing factors
    """

    def __init__(self, iso_forest_model, scaler, embedding_dim=384):
        """
        iso_forest_model : trained sklearn IsolationForest instance
        scaler           : fitted StandardScaler used before prediction
        embedding_dim    : dimensionality of input embeddings
        """
        self.model = iso_forest_model
        self.scaler = scaler
        self.embedding_dim = embedding_dim
        self.explainer = None
        self.shap_values = None
        self._feature_names = [f"emb_{i}" for i in range(embedding_dim)]

    def fit_explainer(self, background_embeddings):
        """
        Initialise SHAP TreeExplainer with background data.
        background_embeddings: representative sample (100–500 entries)
        """
        X_scaled = self.scaler.transform(background_embeddings)
        self.explainer = shap.TreeExplainer(
            self.model,
            data=X_scaled,
            feature_perturbation="interventional"
        )
        print(f"[Explainer] SHAP TreeExplainer initialised on "
              f"{len(background_embeddings)} background samples.")

    def explain(self, embeddings, max_samples=200):
        """
        Compute SHAP values for given embeddings.
        max_samples: limit for speed on large inputs.
        Returns np.ndarray of shape (N, embedding_dim)
        """
        if self.explainer is None:
            raise RuntimeError("Call fit_explainer() before explain().")

        if len(embeddings) > max_samples:
            idx = np.random.choice(len(embeddings), max_samples, replace=False)
            embeddings = embeddings[idx]

        X_scaled = self.scaler.transform(embeddings)
        self.shap_values = self.explainer.shap_values(X_scaled)
        print(f"[Explainer] SHAP values computed: shape = {self.shap_values.shape}")
        return self.shap_values

    def get_top_features(self, shap_values_sample, top_n=5):
        """
        For a single sample, return indices of the top-N most impactful
        embedding dimensions (by absolute SHAP value).
        """
        abs_vals = np.abs(shap_values_sample)
        top_idx = np.argsort(abs_vals)[::-1][:top_n]
        return [(int(i), float(shap_values_sample[i])) for i in top_idx]

    def generate_text_explanation(self, shap_values_sample, anomaly_score):
        """
        Produce a human-readable explanation for a single anomalous log entry.
        """
        top_features = self.get_top_features(shap_values_sample, top_n=5)
        lines = [
            f"Anomaly Score: {anomaly_score:.4f} (more negative = more anomalous)",
            "Top contributing embedding dimensions:"
        ]
        for rank, (dim, val) in enumerate(top_features, 1):
            direction = "↑ increases" if val > 0 else "↓ decreases"
            lines.append(f"  {rank}. Dimension emb_{dim}: SHAP={val:.4f} "
                         f"({direction} anomaly score)")

        lines.append(
            "\nInterpretation: The semantic content of this log entry deviates "
            "significantly from the normal baseline in the highlighted dimensions, "
            "suggesting an unusual system behaviour pattern."
        )
        return "\n".join(lines)

    def plot_summary(self, embeddings, save_path=None, max_display=20):
        """
        Generate and optionally save a SHAP beeswarm summary plot.
        Shows the top-max_display most impactful embedding dimensions globally.
        """
        if self.shap_values is None:
            raise RuntimeError("Call explain() first.")

        X_scaled = self.scaler.transform(embeddings[:len(self.shap_values)])

        plt.figure(figsize=(10, 6))
        shap.summary_plot(
            self.shap_values,
            X_scaled,
            feature_names=self._feature_names,
            max_display=max_display,
            show=False
        )
        plt.title("SHAP Feature Importance — Log Anomaly Detector")
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"[Explainer] Summary plot saved to {save_path}")
        else:
            plt.show()
        plt.close()

    def plot_waterfall(self, shap_values_sample, save_path=None):
        """
        Waterfall plot for a single sample — shows each feature's contribution.
        """
        expl = shap.Explanation(
            values=shap_values_sample,
            base_values=float(self.explainer.expected_value),
            feature_names=self._feature_names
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
    normal = np.random.randn(400, 50).astype(np.float32)
    anomalies = np.random.randn(10, 50).astype(np.float32) * 4

    scaler = StandardScaler().fit(normal)
    iso = IsolationForest(n_estimators=50, contamination=0.05, random_state=42)
    iso.fit(scaler.transform(normal))

    explainer = AnomalyExplainer(iso, scaler, embedding_dim=50)
    explainer.fit_explainer(normal[:100])

    test = np.vstack([normal[:5], anomalies[:3]])
    shap_vals = explainer.explain(test)

    scores = iso.decision_function(scaler.transform(test))
    print(explainer.generate_text_explanation(shap_vals[-1], scores[-1]))
