"""
Step 5: Pre-Failure Risk Scoring
File: src/risk_scorer.py

Combines:
  - Anomaly density (from anomaly detector)
  - Semantic drift magnitude (from drift detector)
  - Error log proportion
into a single 0–100 risk score per time window.
"""

import numpy as np
import pandas as pd


class RiskScorer:
    """
    Computes a composite risk score indicating pre-failure likelihood.
    Score range: 0 (healthy) → 100 (critical risk)
    """

    # Risk level thresholds
    LEVELS = {
        "CRITICAL": 75,
        "HIGH":     50,
        "MEDIUM":   25,
        "LOW":       0
    }

    def __init__(self, window_size=50,
                 w_anomaly=0.5, w_drift=0.3, w_error=0.2):
        """
        window_size : log entries per scoring window
        w_anomaly   : weight for anomaly density component
        w_drift     : weight for drift score component
        w_error     : weight for error/warning log proportion
        """
        assert abs(w_anomaly + w_drift + w_error - 1.0) < 1e-6, "Weights must sum to 1"
        self.window_size = window_size
        self.w_anomaly = w_anomaly
        self.w_drift = w_drift
        self.w_error = w_error

    def _anomaly_density_score(self, anomaly_flags_window):
        """Fraction of anomalous entries in the window, scaled 0–100."""
        if len(anomaly_flags_window) == 0:
            return 0.0
        return float(np.mean(anomaly_flags_window)) * 100.0

    def _drift_score(self, kl_scores_window, kl_threshold=0.5):
        """
        Normalise max KL score in the window to 0–100.
        Capped at 5*threshold for scaling.
        """
        if not kl_scores_window:
            return 0.0
        max_kl = max(kl_scores_window)
        cap = 5.0 * kl_threshold
        return min(max_kl / cap, 1.0) * 100.0

    def _error_proportion_score(self, log_levels_window):
        """Fraction of ERROR/WARN/FATAL lines, scaled 0–100."""
        if len(log_levels_window) == 0:
            return 0.0
        error_keywords = {"ERROR", "WARN", "WARNING", "FATAL", "CRITICAL"}
        error_count = sum(1 for lvl in log_levels_window
                          if str(lvl).upper() in error_keywords)
        return (error_count / len(log_levels_window)) * 100.0

    def compute_risk_score(self, anomaly_score, drift_score, error_score):
        """Weighted combination of the three component scores."""
        score = (self.w_anomaly * anomaly_score +
                 self.w_drift    * drift_score    +
                 self.w_error    * error_score)
        return min(round(score, 2), 100.0)

    def get_risk_level(self, score):
        """Convert numerical score to categorical risk level."""
        if score >= self.LEVELS["CRITICAL"]:
            return "CRITICAL"
        elif score >= self.LEVELS["HIGH"]:
            return "HIGH"
        elif score >= self.LEVELS["MEDIUM"]:
            return "MEDIUM"
        return "LOW"

    def score_windows(self, df, anomaly_flags, kl_scores):
        """
        Slide a window over the dataframe and compute risk per window.

        Parameters
        ----------
        df            : parsed log DataFrame (needs 'level' column)
        anomaly_flags : boolean array, length = len(df)
        kl_scores     : list of {'window_start': int, 'kl_score': float}

        Returns
        -------
        risk_df : DataFrame with one row per window
        """
        records = []
        kl_lookup = {k["window_start"]: k["kl_score"] for k in kl_scores}

        for start in range(0, len(df) - self.window_size + 1, self.window_size // 2):
            end = start + self.window_size
            window_df = df.iloc[start:end]
            window_flags = anomaly_flags[start:end]

            # Get KL scores for windows overlapping this region
            relevant_kl = [v for k, v in kl_lookup.items()
                           if start <= k < end]

            a_score = self._anomaly_density_score(window_flags)
            d_score = self._drift_score(relevant_kl)
            e_score = self._error_proportion_score(
                window_df.get("level", pd.Series([])).tolist()
            )
            risk = self.compute_risk_score(a_score, d_score, e_score)
            level = self.get_risk_level(risk)

            records.append({
                "window_start": start,
                "window_end": end,
                "anomaly_score": round(a_score, 2),
                "drift_score": round(d_score, 2),
                "error_score": round(e_score, 2),
                "risk_score": risk,
                "risk_level": level
            })

        risk_df = pd.DataFrame(records)
        print(f"[RiskScorer] Computed {len(risk_df)} risk windows.")
        if len(risk_df):
            print(f"  Max risk: {risk_df['risk_score'].max():.1f} "
                  f"({risk_df.loc[risk_df['risk_score'].idxmax(), 'risk_level']})")
        return risk_df

    def get_overall_risk(self, risk_df):
        """Return a single summary risk assessment for the full log file."""
        if risk_df.empty:
            return {"score": 0, "level": "LOW", "trend": "stable"}

        peak = risk_df["risk_score"].max()
        avg = risk_df["risk_score"].mean()

        # Simple trend: is risk increasing?
        mid = len(risk_df) // 2
        first_half_avg = risk_df.iloc[:mid]["risk_score"].mean() if mid > 0 else 0
        second_half_avg = risk_df.iloc[mid:]["risk_score"].mean()
        trend = "increasing" if second_half_avg > first_half_avg + 5 else \
                "decreasing" if second_half_avg < first_half_avg - 5 else "stable"

        return {
            "peak_score": round(peak, 2),
            "avg_score": round(avg, 2),
            "peak_level": self.get_risk_level(peak),
            "trend": trend,
            "high_risk_windows": int((risk_df["risk_score"] >= 50).sum())
        }


if __name__ == "__main__":
    np.random.seed(42)
    n = 300
    df = pd.DataFrame({
        "level": np.random.choice(
            ["INFO", "INFO", "INFO", "WARN", "ERROR"], size=n,
            p=[0.6, 0.15, 0.1, 0.1, 0.05]
        )
    })
    anomaly_flags = np.random.rand(n) < 0.08

    kl_scores = [
        {"window_start": 0,   "kl_score": 0.2},
        {"window_start": 50,  "kl_score": 0.7},
        {"window_start": 100, "kl_score": 1.5},
        {"window_start": 150, "kl_score": 0.3},
    ]

    scorer = RiskScorer()
    risk_df = scorer.score_windows(df, anomaly_flags, kl_scores)
    print(risk_df.to_string())
    print("\nOverall:", scorer.get_overall_risk(risk_df))
