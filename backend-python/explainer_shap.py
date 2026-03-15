"""
AnomalyOS — Improved SHAP Visualization
Generates a proper beeswarm plot styled for dark background
Place this in: src/explainer.py (replace the plot_summary method)
Or call generate_shap_plot() directly from main.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import shap


def generate_shap_beeswarm(
    shap_values: np.ndarray,
    embeddings: np.ndarray,
    save_path: str,
    max_display: int = 12,
):
    """
    Generates a publication-quality SHAP beeswarm plot on a dark background.

    shap_values : shape (n_samples, n_features) — from TreeExplainer
    embeddings  : shape (n_samples, n_features) — the actual embedding values
    save_path   : where to save the PNG
    max_display : how many top features to show
    """

    n_samples, n_features = shap_values.shape

    # ── Pick top features by mean |SHAP| ─────────────────────────────────────
    mean_abs = np.abs(shap_values).mean(axis=0)
    top_idx  = np.argsort(mean_abs)[::-1][:max_display]
    # Reverse so most important is on top
    top_idx  = top_idx[::-1]

    top_shap = shap_values[:, top_idx]   # (n_samples, max_display)
    top_emb  = embeddings[:, top_idx]    # (n_samples, max_display) — for color

    # ── Normalize embedding values to [0,1] per feature for colormap ─────────
    emb_norm = np.zeros_like(top_emb)
    for i in range(top_emb.shape[1]):
        col = top_emb[:, i]
        mn, mx = col.min(), col.max()
        if mx > mn:
            emb_norm[:, i] = (col - mn) / (mx - mn)
        else:
            emb_norm[:, i] = 0.5

    # ── Figure setup — dark background ───────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 6))
    fig.patch.set_facecolor("#0c1018")
    ax.set_facecolor("#0c1018")

    # ── Beeswarm: jitter dots along y-axis per feature row ───────────────────
    cmap = plt.cm.RdBu_r   # blue=low value, red=high value

    for row_i, feat_i in enumerate(range(max_display)):
        sv  = top_shap[:, feat_i]       # SHAP values for this feature
        ev  = emb_norm[:, feat_i]       # normalized embedding values for color

        # Jitter y position so dots don't overlap
        np.random.seed(feat_i)
        jitter = np.random.uniform(-0.3, 0.3, size=len(sv))
        y      = np.full(len(sv), row_i) + jitter

        colors = cmap(ev)

        ax.scatter(
            sv, y,
            c=colors,
            s=18,
            alpha=0.75,
            linewidths=0,
            zorder=3,
        )

    # ── Zero line ─────────────────────────────────────────────────────────────
    ax.axvline(0, color="#3d4f63", linewidth=1.0, linestyle="-", zorder=2)

    # ── Y-axis labels = feature names ─────────────────────────────────────────
    feature_names = [f"emb_{top_idx[::-1][i]}" for i in range(max_display)]
    ax.set_yticks(range(max_display))
    ax.set_yticklabels(
        feature_names,
        fontsize=9,
        fontfamily="monospace",
        color="#8496aa",
    )

    # ── X-axis ────────────────────────────────────────────────────────────────
    ax.set_xlabel(
        "SHAP value  (impact on anomaly score)",
        fontsize=9,
        fontfamily="monospace",
        color="#8496aa",
        labelpad=10,
    )
    ax.tick_params(axis="x", colors="#8496aa", labelsize=8)
    ax.tick_params(axis="y", length=0)

    # ── Spine styling ─────────────────────────────────────────────────────────
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.xaxis.grid(True, color="#1a2130", linewidth=0.6, linestyle="--", zorder=1)
    ax.set_axisbelow(True)

    # ── Title ─────────────────────────────────────────────────────────────────
    ax.set_title(
        "SHAP Feature Contribution — Top Embedding Dimensions",
        fontsize=10,
        fontfamily="monospace",
        color="#d4dde8",
        pad=14,
        loc="left",
    )

    # ── Colorbar — shows what dot color means ─────────────────────────────────
    sm  = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.015, pad=0.02)
    cbar.ax.tick_params(labelsize=7, colors="#8496aa")
    cbar.set_label(
        "Feature value\n(low → high)",
        fontsize=7,
        fontfamily="monospace",
        color="#8496aa",
    )
    cbar.outline.set_visible(False)
    cbar.ax.yaxis.set_tick_params(color="#3d4f63")

    # ── Annotation: explain left vs right ─────────────────────────────────────
    x_min, x_max = ax.get_xlim()
    ax.text(
        x_min + abs(x_max - x_min) * 0.02, -0.8,
        "← more normal",
        fontsize=7.5, fontfamily="monospace", color="#4d9ef7", alpha=0.7,
    )
    ax.text(
        x_max - abs(x_max - x_min) * 0.02, -0.8,
        "more anomalous →",
        fontsize=7.5, fontfamily="monospace", color="#f56565", alpha=0.7,
        ha="right",
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor="#0c1018", edgecolor="none")
    plt.close(fig)
    print(f"[SHAP] Beeswarm saved → {save_path}")


# ── Drop-in patch for AnomalyExplainer.plot_summary() ────────────────────────
# In your src/explainer.py, replace the plot_summary method body with:
#
#   def plot_summary(self, embeddings, save_path):
#       from explainer_shap import generate_shap_beeswarm
#       shap_values = self.explain(embeddings)
#       generate_shap_beeswarm(shap_values, embeddings, save_path)
#
# OR call generate_shap_beeswarm directly from main.py after exp.explain()