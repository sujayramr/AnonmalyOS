"""
Step 3: Semantic Drift Detection using KL Divergence + ADWIN
File: src/drift_detector.py
"""

import numpy as np
from scipy.special import kl_div
from river.drift import ADWIN


class DriftDetector:
    """
    Detects semantic drift in log embeddings over time using:
    1. KL Divergence - measures distribution shift between time windows
    2. ADWIN       - online adaptive windowing for real-time drift alerts
    """

    def __init__(self, window_size=100, kl_threshold=0.5, adwin_delta=0.002):
        """
        window_size  : number of log entries per time window
        kl_threshold : KL divergence score above which drift is flagged
        adwin_delta  : sensitivity of ADWIN (lower = more sensitive)
        """
        self.window_size = window_size
        self.kl_threshold = kl_threshold
        self.adwin = ADWIN(delta=adwin_delta)
        self.drift_points = []   # indices where drift was detected
        self.kl_scores = []      # KL score per window

    def _softmax_histogram(self, embeddings, bins=50):
        """
        Project embeddings to 1D (mean of all dims), then histogram to
        create a probability distribution for KL divergence.
        """
        projection = embeddings.mean(axis=1)  # (N,)
        hist, _ = np.histogram(projection, bins=bins, density=True)
        hist = hist + 1e-10   # avoid log(0)
        hist = hist / hist.sum()
        return hist

    def compute_kl_divergence(self, p_dist, q_dist):
        """
        Compute symmetric KL divergence between two distributions.
        KL(P||Q) + KL(Q||P) / 2
        """
        kl_pq = np.sum(kl_div(p_dist, q_dist))
        kl_qp = np.sum(kl_div(q_dist, p_dist))
        return (kl_pq + kl_qp) / 2.0

    def detect_drift_kl(self, embeddings):
        """
        Slide a window over embeddings and compute KL divergence
        between consecutive windows.

        Returns:
            kl_scores   : list of KL scores per window boundary
            drift_flags : list of booleans, True where KL > threshold
        """
        n = len(embeddings)
        kl_scores = []
        drift_flags = []

        for i in range(0, n - self.window_size, self.window_size // 2):
            win1 = embeddings[i: i + self.window_size]
            win2_start = i + self.window_size // 2
            win2 = embeddings[win2_start: win2_start + self.window_size]

            if len(win1) < 10 or len(win2) < 10:
                continue

            p = self._softmax_histogram(win1)
            q = self._softmax_histogram(win2)
            kl = self.compute_kl_divergence(p, q)
            kl_scores.append({"window_start": i, "kl_score": float(kl)})
            drift_flags.append(kl > self.kl_threshold)

        self.kl_scores = kl_scores
        print(f"[DriftDetector] KL analysis: {len(kl_scores)} windows, "
              f"{sum(drift_flags)} drift events detected.")
        return kl_scores, drift_flags

    def detect_drift_adwin(self, embeddings):
        """
        Feed the mean embedding value per log entry into ADWIN.
        ADWIN alerts when it detects a change in the data stream mean.

        Returns:
            adwin_alerts : list of indices where ADWIN flagged drift
        """
        adwin_alerts = []
        scalar_stream = embeddings.mean(axis=1)  # 1 value per log entry

        for idx, val in enumerate(scalar_stream):
            self.adwin.update(float(val))
            if self.adwin.drift_detected:
                adwin_alerts.append(idx)

        self.drift_points = adwin_alerts
        print(f"[DriftDetector] ADWIN drift alerts: {len(adwin_alerts)} points")
        return adwin_alerts

    def get_drift_summary(self):
        """Return a consolidated drift summary dict."""
        kl_max = max([k["kl_score"] for k in self.kl_scores], default=0.0)
        return {
            "total_kl_windows": len(self.kl_scores),
            "kl_drift_events": sum(1 for k in self.kl_scores if k["kl_score"] > self.kl_threshold),
            "max_kl_score": round(kl_max, 4),
            "adwin_drift_points": len(self.drift_points),
            "drift_detected": len(self.drift_points) > 0 or kl_max > self.kl_threshold
        }


if __name__ == "__main__":
    # Simulate: first half normal, second half drifted
    np.random.seed(42)
    normal_embs = np.random.randn(300, 384) * 0.1
    drifted_embs = np.random.randn(300, 384) * 0.5 + 2.0   # mean shifted
    embeddings = np.vstack([normal_embs, drifted_embs])

    detector = DriftDetector(window_size=100)
    kl_scores, drift_flags = detector.detect_drift_kl(embeddings)
    adwin_alerts = detector.detect_drift_adwin(embeddings)

    print("\nDrift Summary:")
    for k, v in detector.get_drift_summary().items():
        print(f"  {k}: {v}")
