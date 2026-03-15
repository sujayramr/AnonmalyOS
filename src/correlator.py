"""
Step 6: Cross-Node Causal Correlation via Time-Lag Analysis
File: src/correlator.py

Uses cross-correlation on anomaly signals from different nodes
to identify which node's anomalies precede others (potential root cause).
"""

import numpy as np
import pandas as pd
from scipy.signal import correlate


class CrossNodeCorrelator:
    """
    Performs time-lag correlation between anomaly signals of different nodes.
    A positive lag means node A's anomalies precede node B's → A may cause B.
    """

    def __init__(self, max_lag=20, min_correlation=0.3):
        """
        max_lag         : maximum lag (in log windows) to consider
        min_correlation : minimum correlation coefficient to report
        """
        self.max_lag = max_lag
        self.min_correlation = min_correlation
        self.correlation_results = []

    def _extract_node_signal(self, df, anomaly_flags, node_col="node"):
        """
        Build a time-series anomaly signal per node.
        Each entry: 1.0 if anomalous, 0.0 otherwise.
        Returns: dict {node_id: np.array}
        """
        if node_col not in df.columns:
            # Single-node fallback: treat whole dataset as "node_0"
            return {"node_0": anomaly_flags.astype(float)}

        signals = {}
        for node in df[node_col].unique():
            mask = df[node_col] == node
            node_flags = anomaly_flags[mask.values]
            signals[str(node)] = node_flags.astype(float)
        return signals

    def _cross_correlate(self, sig_a, sig_b):
        """
        Compute normalised cross-correlation between two signals.
        Returns: (best_lag, best_corr)
        """
        # Zero-pad to same length
        max_len = max(len(sig_a), len(sig_b))
        a = np.zeros(max_len)
        b = np.zeros(max_len)
        a[:len(sig_a)] = sig_a - sig_a.mean()
        b[:len(sig_b)] = sig_b - sig_b.mean()

        if a.std() < 1e-10 or b.std() < 1e-10:
            return 0, 0.0   # constant signal → no correlation

        corr = correlate(a, b, mode="full")
        # Normalise
        corr = corr / (max_len * a.std() * b.std())
        lags = np.arange(-max_len + 1, max_len)

        # Focus on lags within ±max_lag
        valid = np.abs(lags) <= self.max_lag
        corr_valid = corr[valid]
        lags_valid = lags[valid]

        best_idx = np.argmax(np.abs(corr_valid))
        return int(lags_valid[best_idx]), float(corr_valid[best_idx])

    def correlate_nodes(self, df, anomaly_flags, node_col="node"):
        """
        Compute pairwise cross-correlation between all nodes.

        Returns:
            results : list of dicts with node pair info
            summary : DataFrame of significant correlations
        """
        signals = self._extract_node_signal(df, anomaly_flags, node_col)
        nodes = list(signals.keys())
        results = []

        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                node_a, node_b = nodes[i], nodes[j]
                lag, corr = self._cross_correlate(signals[node_a], signals[node_b])

                if abs(corr) < self.min_correlation:
                    continue

                # Interpret causal direction
                if lag > 0:
                    cause, effect = node_a, node_b
                    direction = f"{node_a} → {node_b}"
                elif lag < 0:
                    cause, effect = node_b, node_a
                    direction = f"{node_b} → {node_a}"
                else:
                    cause = effect = "simultaneous"
                    direction = f"{node_a} ↔ {node_b}"

                results.append({
                    "node_a": node_a,
                    "node_b": node_b,
                    "lag": lag,
                    "correlation": round(corr, 4),
                    "causal_direction": direction,
                    "likely_cause": cause,
                    "likely_effect": effect
                })

        self.correlation_results = results

        if results:
            summary = pd.DataFrame(results).sort_values(
                "correlation", ascending=False, key=abs
            )
        else:
            summary = pd.DataFrame(columns=["node_a", "node_b", "lag",
                                            "correlation", "causal_direction"])

        print(f"[Correlator] Found {len(results)} significant node correlations.")
        return results, summary

    def get_root_cause_candidates(self):
        """
        Identify nodes that appear most often as the cause in correlations.
        Returns: list of (node, cause_count) sorted descending
        """
        if not self.correlation_results:
            return []

        cause_counts = {}
        for r in self.correlation_results:
            if r["likely_cause"] not in ("simultaneous",):
                cause_counts[r["likely_cause"]] = cause_counts.get(r["likely_cause"], 0) + 1

        return sorted(cause_counts.items(), key=lambda x: x[1], reverse=True)


if __name__ == "__main__":
    np.random.seed(42)
    n = 200

    # Simulate 3 nodes where node_0 causes anomalies 5 steps before node_1
    base_signal = (np.random.rand(n) < 0.1).astype(float)
    node0 = base_signal.copy()
    node1 = np.roll(base_signal, 5)  # lagged by 5
    node2 = (np.random.rand(n) < 0.1).astype(float)  # independent

    df = pd.DataFrame({
        "node": (["node_0"] * n + ["node_1"] * n + ["node_2"] * n),
        "level": "INFO"
    })
    anomaly_flags = np.concatenate([node0, node1, node2]).astype(bool)

    correlator = CrossNodeCorrelator(max_lag=20)
    results, summary = correlator.correlate_nodes(df, anomaly_flags, node_col="node")
    print(summary.to_string())
    print("\nRoot cause candidates:", correlator.get_root_cause_candidates())
