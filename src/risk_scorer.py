"""
Step 5: Pre-Failure Risk Scoring
File: src/risk_scorer.py

UPGRADES (v2):
  - Severity-weighted error score: FATAL=1.0, ERROR=0.7, WARN=0.3, INFO=0.0
  - Exponential moving average (alpha=0.3) across windows for trend smoothing
  - burst_score: rate-of-increase of anomaly density per window (derivative)
    gives early-warning signal before absolute density crosses threshold
  - Weights rationalised: anomaly=0.45, drift=0.30, error=0.15, burst=0.10
"""

import numpy as np
import pandas as pd


# Severity weights — replaces treating WARN == ERROR/FATAL
_SEVERITY_WEIGHTS = {
    "FATAL":    1.0,
    "CRITICAL": 1.0,
    "ERROR":    0.7,
    "WARN":     0.3,
    "WARNING":  0.3,
    "INFO":     0.0,
    "DEBUG":    0.0,
    "UNKNOWN":  0.0,
}


class RiskScorer:
    """
    Composite risk score indicating pre-failure likelihood.
    Score range: 0 (healthy) → 100 (critical risk).

    Components
    ----------
    anomaly_score : density of ML-flagged anomalies in window
    drift_score   : KL divergence magnitude (distribution shift)
    error_score   : severity-weighted proportion of error-level logs
    burst_score   : derivative of anomaly density (early escalation signal)
    """

    LEVELS = {
        "CRITICAL": 75,
        "HIGH":     50,
        "MEDIUM":   25,
        "LOW":       0,
    }

    def __init__(self, window_size: int = 50,
                 w_anomaly: float = 0.45,
                 w_drift:   float = 0.30,
                 w_error:   float = 0.15,
                 w_burst:   float = 0.10,
                 ema_alpha: float = 0.3):
        """
        window_size : log entries per scoring window
        w_*         : component weights (must sum to 1.0)
        ema_alpha   : EMA smoothing factor (0=no smoothing, 1=no memory)
        """
        total = w_anomaly + w_drift + w_error + w_burst
        assert abs(total - 1.0) < 1e-6, \
            f"Weights must sum to 1.0 (got {total:.4f})"

        self.window_size = window_size
        self.w_anomaly   = w_anomaly
        self.w_drift     = w_drift
        self.w_error     = w_error
        self.w_burst     = w_burst
        self.ema_alpha   = ema_alpha

    # ── Component scorers ─────────────────────────────────────────────────────

    def _anomaly_density_score(self, anomaly_flags_window) -> float:
        """Fraction of anomalous entries in the window, scaled 0–100."""
        if len(anomaly_flags_window) == 0:
            return 0.0
        return float(np.mean(anomaly_flags_window)) * 100.0

    def _drift_score(self, kl_scores_window: list, kl_threshold: float = 0.5) -> float:
        """Normalise max KL score in window to 0–100. Capped at 5×threshold."""
        if not kl_scores_window:
            return 0.0
        max_kl = max(kl_scores_window)
        cap    = 5.0 * kl_threshold
        return min(max_kl / cap, 1.0) * 100.0

    def _error_severity_score(self, log_levels_window: list) -> float:
        """
        Severity-weighted proportion of log levels.
        FATAL/CRITICAL=1.0, ERROR=0.7, WARN=0.3, INFO/DEBUG=0.0
        Scaled 0–100.
        """
        if len(log_levels_window) == 0:
            return 0.0
        total_weight = sum(
            _SEVERITY_WEIGHTS.get(str(lvl).upper(), 0.0)
            for lvl in log_levels_window
        )
        # Maximum possible weight (if all entries were FATAL)
        max_possible = len(log_levels_window) * 1.0
        return (total_weight / max_possible) * 100.0

    def _burst_score(self, prev_anomaly_density: float,
                     curr_anomaly_density: float) -> float:
        """
        Rate of increase of anomaly density between consecutive windows.
        Positive derivative → escalating situation → early warning.
        Clamped to 0–100.
        """
        delta = curr_anomaly_density - prev_anomaly_density
        # Scale: +20 pp jump in density → 100 burst score
        return float(np.clip(delta * 5.0, 0.0, 100.0))

    # ── Combined score ────────────────────────────────────────────────────────

    def compute_risk_score(self, anomaly_score: float, drift_score: float,
                           error_score: float, burst_score: float) -> float:
        score = (self.w_anomaly * anomaly_score +
                 self.w_drift   * drift_score   +
                 self.w_error   * error_score   +
                 self.w_burst   * burst_score)
        return min(round(score, 2), 100.0)

    def get_risk_level(self, score: float) -> str:
        if score >= self.LEVELS["CRITICAL"]:
            return "CRITICAL"
        elif score >= self.LEVELS["HIGH"]:
            return "HIGH"
        elif score >= self.LEVELS["MEDIUM"]:
            return "MEDIUM"
        return "LOW"

    # ── Window scoring ────────────────────────────────────────────────────────

    def score_windows(self, df: pd.DataFrame,
                      anomaly_flags, kl_scores: list) -> pd.DataFrame:
        """
        Slide a half-overlapping window over the dataframe.

        Parameters
        ----------
        df            : parsed log DataFrame (needs 'level' column)
        anomaly_flags : boolean array, length = len(df)
        kl_scores     : list of {'window_start': int, 'kl_score': float}

        Returns
        -------
        risk_df : DataFrame with one row per window, EMA-smoothed risk scores
        """
        records   = []
        kl_lookup = {k["window_start"]: k["kl_score"] for k in kl_scores}
        prev_a_score = 0.0    # for burst derivative

        for start in range(0, len(df) - self.window_size + 1,
                           self.window_size // 2):
            end          = start + self.window_size
            window_df    = df.iloc[start:end]
            window_flags = anomaly_flags[start:end]

            relevant_kl = [v for k, v in kl_lookup.items()
                           if start <= k < end]

            a_score = self._anomaly_density_score(window_flags)
            d_score = self._drift_score(relevant_kl)
            e_score = self._error_severity_score(
                window_df.get("level", pd.Series([])).tolist()
            )
            b_score = self._burst_score(prev_a_score, a_score)
            prev_a_score = a_score

            risk  = self.compute_risk_score(a_score, d_score, e_score, b_score)
            level = self.get_risk_level(risk)

            records.append({
                "window_start":  start,
                "window_end":    end,
                "anomaly_score": round(a_score, 2),
                "drift_score":   round(d_score, 2),
                "error_score":   round(e_score, 2),
                "burst_score":   round(b_score, 2),
                "risk_score":    risk,
                "risk_level":    level,
            })

        risk_df = pd.DataFrame(records)

        # Apply EMA smoothing to raw risk scores
        if not risk_df.empty and self.ema_alpha > 0:
            risk_df["risk_score"] = (
                risk_df["risk_score"]
                .ewm(alpha=self.ema_alpha, adjust=False)
                .mean()
                .round(2)
            )
            # Re-compute levels after smoothing
            risk_df["risk_level"] = risk_df["risk_score"].apply(self.get_risk_level)

        n = len(risk_df)
        print(f"[RiskScorer] Computed {n} risk windows (EMA α={self.ema_alpha}).")
        if n:
            peak_row = risk_df.loc[risk_df["risk_score"].idxmax()]
            print(f"  Peak: {peak_row['risk_score']:.1f} ({peak_row['risk_level']}) "
                  f"at window {peak_row['window_start']}")
        return risk_df

    def get_overall_risk(self, risk_df: pd.DataFrame) -> dict:
        """Return a single summary risk assessment for the full log file."""
        if risk_df.empty:
            return {"score": 0, "level": "LOW", "trend": "stable"}

        peak = risk_df["risk_score"].max()
        avg  = risk_df["risk_score"].mean()

        mid             = len(risk_df) // 2
        first_half_avg  = risk_df.iloc[:mid]["risk_score"].mean() if mid > 0 else 0
        second_half_avg = risk_df.iloc[mid:]["risk_score"].mean()
        trend = ("increasing" if second_half_avg > first_half_avg + 5 else
                 "decreasing" if second_half_avg < first_half_avg - 5 else "stable")

        return {
            "peak_score":        round(float(peak), 2),
            "avg_score":         round(float(avg),  2),
            "peak_level":        self.get_risk_level(peak),
            "trend":             trend,
            "high_risk_windows": int((risk_df["risk_score"] >= 50).sum()),
        }


if __name__ == "__main__":
    np.random.seed(42)
    n  = 300
    df = pd.DataFrame({
        "level": np.random.choice(
            ["INFO", "WARN", "ERROR", "FATAL"], size=n,
            p=[0.70, 0.15, 0.10, 0.05]
        )
    })
    anomaly_flags = np.random.rand(n) < 0.08
    kl_scores = [
        {"window_start": 0,   "kl_score": 0.2},
        {"window_start": 50,  "kl_score": 0.7},
        {"window_start": 100, "kl_score": 1.5},
        {"window_start": 150, "kl_score": 0.3},
    ]

    scorer  = RiskScorer()
    risk_df = scorer.score_windows(df, anomaly_flags, kl_scores)
    print(risk_df.to_string())
    print("\nOverall:", scorer.get_overall_risk(risk_df))