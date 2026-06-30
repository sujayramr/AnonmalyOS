"""
Step 4: Anomaly Detection using Isolation Forest + Autoencoder + LOF
File: src/anomaly_detector.py

"""

import os
import json
import numpy as np
import joblib
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler


# ─────────────────────────── Autoencoder Architecture ───────────────────────

class LogAutoencoder(nn.Module):
    """
    Lightweight autoencoder for log embedding reconstruction.
    High reconstruction error → anomaly.
    """

    def __init__(self, input_dim=384, latent_dim=32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, input_dim)
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)

    def reconstruction_error(self, x):
        """MSE reconstruction error per sample."""
        with torch.no_grad():
            recon = self.forward(x)
            errors = torch.mean((x - recon) ** 2, dim=1)
        return errors.numpy()
    


# ─────────────────────────── Detector Class ─────────────────────────────────

class AnomalyDetector:
    """
    Triple anomaly detection ensemble:
      1. Isolation Forest  — fast, sparse-anomaly detection
      2. Autoencoder       — learns normal pattern; flags high reconstruction error
      3. LOF              — neighbourhood-based; catches local density anomalies

    A sample is flagged ONLY if ≥ 2 of the 3 detectors agree (majority vote).
    This replaces the previous OR logic which caused high false-positive rates.

    Train/inference separation:
      - First run (no saved models): fits on embeddings, saves to disk.
      - Subsequent runs: loads from disk — NO retraining on incoming data.
    """

    def __init__(self, embedding_dim=384, contamination=0.05, ae_threshold_pct=95):
        self.embedding_dim    = embedding_dim
        self.contamination    = contamination          # overridden by auto-estimate
        self.ae_threshold_pct = ae_threshold_pct

        self.scaler      = StandardScaler()
        self.iso_forest  = None
        self.lof         = None
        self.autoencoder = LogAutoencoder(input_dim=embedding_dim)

        # Autoencoder thresholding (z-score based, not raw percentile)
        self.ae_error_mean  = None
        self.ae_error_std   = None
        self.ae_zscore_thr  = 2.5      # flag if reconstruction error > mean + 2.5*std
        self.ae_threshold   = None     # kept for backward compat (percentile fallback)

        self.is_trained = False

    # ── Contamination Auto-Estimation ────────────────────────────────────────

    @staticmethod
    def estimate_contamination(kl_drift_score: float,
                               bgl_alert_rate: float = 0.0) -> float:
        """
        Auto-estimate contamination from:
          - KL drift severity  (higher drift → more anomalies expected)
          - BGL is_alert rate  (weak supervision signal if labels available)

        Clamps result to [0.01, 0.20] for IsolationForest safety.
        """
        # KL drift → approximate anomaly fraction
        # Empirically: KL < 0.5 → ~2%, KL 0.5–2 → ~5-10%, KL > 2 → ~15%
        kl_based = min(kl_drift_score / 15.0, 0.20)

        if bgl_alert_rate > 0:
            # Average KL estimate with label-based estimate
            estimated = (kl_based + bgl_alert_rate) / 2.0
        else:
            estimated = kl_based

        return float(np.clip(estimated, 0.01, 0.20))

    # ── Isolation Forest ────────────────────────────────────────────────────

    def fit_isolation_forest(self, embeddings, contamination=None):
        cont = contamination or self.contamination
        X    = self.scaler.fit_transform(embeddings)
        self.iso_forest = IsolationForest(
            n_estimators=150,
            contamination=cont,
            random_state=42,
            n_jobs=-1
        )
        self.iso_forest.fit(X)
        print(f"[AnomalyDetector] IsolationForest fitted on {len(X)} samples "
              f"(contamination={cont:.3f}).")

    def predict_isolation_forest(self, embeddings):
        """
        Returns labels (1=normal, -1=anomaly) and scores (lower=more anomalous).
        """
        X      = self.scaler.transform(embeddings)
        labels = self.iso_forest.predict(X)
        scores = self.iso_forest.decision_function(X)
        return labels, scores

    # ── LOF ─────────────────────────────────────────────────────────────────

    def fit_lof(self, embeddings, contamination=None):
        """
        Fit LOF in novelty=True mode so it can score new data at inference.
        """
        cont = contamination or self.contamination
        X    = self.scaler.transform(embeddings)   # reuse already-fitted scaler
        self.lof = LocalOutlierFactor(
            n_neighbors=20,
            contamination=cont,
            novelty=True,
            n_jobs=-1
        )
        self.lof.fit(X)
        print(f"[AnomalyDetector] LOF fitted on {len(X)} samples.")

    def predict_lof(self, embeddings):
        """Returns labels (1=normal, -1=anomaly) and negative outlier factors."""
        X      = self.scaler.transform(embeddings)
        labels = self.lof.predict(X)
        scores = self.lof.decision_function(X)     # positive = normal
        return labels, scores

    # ── Autoencoder ─────────────────────────────────────────────────────────

    def train_autoencoder(self, embeddings, epochs=30, lr=1e-3, batch_size=128):
        """
        Train on clean (non-anomalous) embeddings.
        Threshold set via z-score of reconstruction error on training data.
        """
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[AnomalyDetector] Training autoencoder on {device}...")

        self.autoencoder = LogAutoencoder(input_dim=self.embedding_dim).to(device)
        optimizer = torch.optim.Adam(self.autoencoder.parameters(), lr=lr)
        criterion = nn.MSELoss()

        X_tensor = torch.FloatTensor(embeddings).to(device)
        dataset  = torch.utils.data.TensorDataset(X_tensor)
        loader   = torch.utils.data.DataLoader(
            dataset, batch_size=batch_size, shuffle=True)

        self.autoencoder.train()
        for epoch in range(epochs):
            epoch_loss = 0.0
            for (batch,) in loader:
                optimizer.zero_grad()
                recon = self.autoencoder(batch)
                loss  = criterion(recon, batch)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            if (epoch + 1) % 5 == 0:
                print(f"  Epoch [{epoch+1}/{epochs}] "
                      f"Loss: {epoch_loss/len(loader):.6f}")

        # Compute z-score threshold on training data
        self.autoencoder.eval()
        self.autoencoder.to("cpu")
        train_errors = self.autoencoder.reconstruction_error(
            torch.FloatTensor(embeddings))
        self.ae_error_mean = float(train_errors.mean())
        self.ae_error_std  = float(train_errors.std()) + 1e-8

        # Fallback percentile threshold (backward compat)
        self.ae_threshold = float(
            np.percentile(train_errors, self.ae_threshold_pct))

        print(f"[AnomalyDetector] AE z-score threshold: "
              f"mean={self.ae_error_mean:.6f}, std={self.ae_error_std:.6f}, "
              f"z_thr={self.ae_zscore_thr} → "
              f"cutoff={self.ae_error_mean + self.ae_zscore_thr*self.ae_error_std:.6f}")
        self.is_trained = True

    def predict_autoencoder(self, embeddings):
        """
        Returns (reconstruction_errors, anomaly_flags) using z-score threshold.
        """
        if not self.is_trained:
            raise RuntimeError("Autoencoder not trained. Call train_autoencoder() first.")
        self.autoencoder.eval()
        X_tensor = torch.FloatTensor(embeddings)
        errors   = self.autoencoder.reconstruction_error(X_tensor)
        z_scores = (errors - self.ae_error_mean) / self.ae_error_std
        flags    = z_scores > self.ae_zscore_thr
        return errors, flags

    # ── Combined Prediction (Majority Voting) ────────────────────────────────

    def predict_combined(self, embeddings):
        """
        Majority vote: flag only if ≥ 2 of 3 detectors agree.
        Also retains per-detector flags for transparency.

        Returns a dict with full per-detector and combined results.
        """
        iso_labels, iso_scores = self.predict_isolation_forest(embeddings)
        lof_labels, lof_scores = self.predict_lof(embeddings)
        ae_errors,  ae_flags   = self.predict_autoencoder(embeddings)

        iso_flags = iso_labels == -1
        lof_flags = lof_labels == -1

        # Majority vote (at least 2 of 3 must agree)
        vote_count     = iso_flags.astype(int) + lof_flags.astype(int) + ae_flags.astype(int)
        combined_flags = vote_count >= 2

        anomaly_pct = combined_flags.mean() * 100
        iso_only    = int((iso_flags & ~lof_flags & ~ae_flags).sum())
        lof_only    = int((~iso_flags & lof_flags & ~ae_flags).sum())
        ae_only     = int((~iso_flags & ~lof_flags & ae_flags).sum())
        agreed_all  = int((iso_flags & lof_flags & ae_flags).sum())

        print(f"[AnomalyDetector] Majority-vote anomaly rate: {anomaly_pct:.2f}%")
        print(f"  All-3 agree: {agreed_all}  |  ISO-only: {iso_only}  "
              f"|  LOF-only: {lof_only}  |  AE-only: {ae_only}  (all discarded by vote)")

        return {
            "iso_labels":      iso_labels,
            "iso_scores":      iso_scores,
            "iso_flags":       iso_flags,
            "lof_labels":      lof_labels,
            "lof_scores":      lof_scores,
            "lof_flags":       lof_flags,
            "ae_errors":       ae_errors,
            "ae_flags":        ae_flags,
            "vote_count":      vote_count,
            "combined_flags":  combined_flags,
            "anomaly_indices": np.where(combined_flags)[0].tolist(),
            "detector_agreement": {
                "all_three":  agreed_all,
                "iso_only":   iso_only,
                "lof_only":   lof_only,
                "ae_only":    ae_only,
            }
        }

    # ── Training Entry Point ─────────────────────────────────────────────────

    def fit_all(self, embeddings, contamination=None, bgl_alert_rate=0.0,
                kl_drift_score=0.5):
        """
        Fit all three detectors on clean baseline embeddings.
        Auto-estimates contamination if not explicitly provided.
        """
        cont = contamination or self.estimate_contamination(
            kl_drift_score, bgl_alert_rate)
        self.contamination = cont
        print(f"[AnomalyDetector] Auto-contamination estimate: {cont:.4f}")

        self.fit_isolation_forest(embeddings, contamination=cont)
        self.fit_lof(embeddings, contamination=cont)
        self.train_autoencoder(embeddings)

    # ── Persistence ──────────────────────────────────────────────────────────

    def save_models(self, output_dir):
        """Save all three models to disk."""
        os.makedirs(output_dir, exist_ok=True)
        joblib.dump(self.iso_forest, os.path.join(output_dir, "iso_forest.pkl"))
        joblib.dump(self.lof,        os.path.join(output_dir, "lof.pkl"))
        joblib.dump(self.scaler,     os.path.join(output_dir, "scaler.pkl"))
        torch.save(self.autoencoder.state_dict(),
                   os.path.join(output_dir, "autoencoder.pth"))
        meta = {
            "ae_threshold":     self.ae_threshold,
            "ae_error_mean":    self.ae_error_mean,
            "ae_error_std":     self.ae_error_std,
            "ae_zscore_thr":    self.ae_zscore_thr,
            "embedding_dim":    self.embedding_dim,
            "ae_threshold_pct": self.ae_threshold_pct,
            "contamination":    self.contamination,
        }
        with open(os.path.join(output_dir, "ae_meta.json"), "w") as f:
            json.dump(meta, f)
        print(f"[AnomalyDetector] Models saved to {output_dir}")

    def load_models(self, model_dir):
        """Load all three models from disk (no retraining on new data)."""
        self.iso_forest = joblib.load(os.path.join(model_dir, "iso_forest.pkl"))
        self.scaler     = joblib.load(os.path.join(model_dir, "scaler.pkl"))

        lof_path = os.path.join(model_dir, "lof.pkl")
        if os.path.exists(lof_path):
            self.lof = joblib.load(lof_path)
        else:
            print("[AnomalyDetector] LOF model not found in saved dir — "
                  "will fit fresh from current data (upgrade path).")
            self.lof = None

        with open(os.path.join(model_dir, "ae_meta.json")) as f:
            meta = json.load(f)

        self.ae_threshold     = meta.get("ae_threshold")
        self.ae_error_mean    = meta.get("ae_error_mean")
        self.ae_error_std     = meta.get("ae_error_std", 1e-8)
        self.ae_zscore_thr    = meta.get("ae_zscore_thr", 2.5)
        self.embedding_dim    = meta["embedding_dim"]
        self.contamination    = meta.get("contamination", 0.05)

        self.autoencoder = LogAutoencoder(input_dim=self.embedding_dim)
        self.autoencoder.load_state_dict(
            torch.load(os.path.join(model_dir, "autoencoder.pth"),
                       map_location="cpu"))
        self.autoencoder.eval()
        self.is_trained = True
        print(f"[AnomalyDetector] Models loaded from {model_dir}")

    def has_all_models(self):
        """True only when all three detectors are ready to infer."""
        return (self.iso_forest is not None and
                self.lof        is not None and
                self.is_trained)


# ── Self-Test ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    np.random.seed(42)
    normal_embs  = np.random.randn(500, 384).astype(np.float32) * 0.1
    anomaly_embs = np.random.randn(20,  384).astype(np.float32) * 3.0
    all_embs     = np.vstack([normal_embs, anomaly_embs])

    detector = AnomalyDetector(embedding_dim=384)
    detector.fit_all(normal_embs, kl_drift_score=1.2)

    results = detector.predict_combined(all_embs)
    print(f"\nAnomaly indices (first 10): {results['anomaly_indices'][:10]}")
    print(f"Detector agreement: {results['detector_agreement']}")