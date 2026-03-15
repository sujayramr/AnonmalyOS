"""
Step 4: Anomaly Detection using Isolation Forest + Autoencoder
File: src/anomaly_detector.py
"""

import os
import numpy as np
import joblib
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest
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
    Dual anomaly detection:
    1. Isolation Forest  - fast, no training needed, good for sparse anomalies
    2. Autoencoder       - learns normal pattern, flags high reconstruction error
    """

    def __init__(self, embedding_dim=384, contamination=0.05, ae_threshold_pct=95):
        """
        contamination   : expected fraction of anomalies (for IsolationForest)
        ae_threshold_pct: percentile of reconstruction error used as threshold
        """
        self.embedding_dim = embedding_dim
        self.contamination = contamination
        self.ae_threshold_pct = ae_threshold_pct

        self.scaler = StandardScaler()
        self.iso_forest = IsolationForest(
            n_estimators=100,
            contamination=contamination,
            random_state=42,
            n_jobs=-1
        )
        self.autoencoder = LogAutoencoder(input_dim=embedding_dim)
        self.ae_threshold = None
        self.is_trained = False

    # ── Isolation Forest ────────────────────────────────────────────────────

    def fit_isolation_forest(self, embeddings):
        """Fit IsolationForest on the given embeddings."""
        X = self.scaler.fit_transform(embeddings)
        self.iso_forest.fit(X)
        print(f"[AnomalyDetector] IsolationForest fitted on {len(X)} samples.")

    def predict_isolation_forest(self, embeddings):
        """
        Returns anomaly labels: 1 = normal, -1 = anomaly (sklearn convention).
        Also returns anomaly scores (lower = more anomalous).
        """
        X = self.scaler.transform(embeddings)
        labels = self.iso_forest.predict(X)       # 1 or -1
        scores = self.iso_forest.decision_function(X)  # negative = anomaly
        return labels, scores

    # ── Autoencoder ─────────────────────────────────────────────────────────

    def train_autoencoder(self, embeddings, epochs=30, lr=1e-3, batch_size=128):
        """
        Train autoencoder on normal log embeddings.
        Use only non-anomalous data for best results.
        """
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[AnomalyDetector] Training autoencoder on {device}...")

        self.autoencoder = LogAutoencoder(input_dim=self.embedding_dim).to(device)
        optimizer = torch.optim.Adam(self.autoencoder.parameters(), lr=lr)
        criterion = nn.MSELoss()

        X_tensor = torch.FloatTensor(embeddings).to(device)
        dataset = torch.utils.data.TensorDataset(X_tensor)
        loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

        self.autoencoder.train()
        for epoch in range(epochs):
            epoch_loss = 0.0
            for (batch,) in loader:
                optimizer.zero_grad()
                recon = self.autoencoder(batch)
                loss = criterion(recon, batch)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            if (epoch + 1) % 5 == 0:
                print(f"  Epoch [{epoch+1}/{epochs}] Loss: {epoch_loss/len(loader):.6f}")

        # Set threshold on training data
        self.autoencoder.eval()
        self.autoencoder.to("cpu")
        errors = self.autoencoder.reconstruction_error(torch.FloatTensor(embeddings))
        self.ae_threshold = float(np.percentile(errors, self.ae_threshold_pct))
        print(f"[AnomalyDetector] AE threshold set at {self.ae_threshold_pct}th pct: {self.ae_threshold:.6f}")
        self.is_trained = True

    def predict_autoencoder(self, embeddings):
        """
        Returns reconstruction errors and anomaly flags.
        """
        if not self.is_trained:
            raise RuntimeError("Autoencoder not trained. Call train_autoencoder() first.")
        self.autoencoder.eval()
        X_tensor = torch.FloatTensor(embeddings)
        errors = self.autoencoder.reconstruction_error(X_tensor)
        flags = errors > self.ae_threshold
        return errors, flags

    # ── Combined Prediction ──────────────────────────────────────────────────

    def predict_combined(self, embeddings):
        """
        Run both detectors. An entry is anomalous if EITHER flags it.
        Returns a dict with full results.
        """
        iso_labels, iso_scores = self.predict_isolation_forest(embeddings)
        ae_errors, ae_flags = self.predict_autoencoder(embeddings)

        iso_flags = iso_labels == -1
        combined_flags = iso_flags | ae_flags

        anomaly_pct = combined_flags.mean() * 100
        print(f"[AnomalyDetector] Combined anomaly rate: {anomaly_pct:.2f}%")

        return {
            "iso_labels": iso_labels,
            "iso_scores": iso_scores,
            "iso_flags": iso_flags,
            "ae_errors": ae_errors,
            "ae_flags": ae_flags,
            "combined_flags": combined_flags,
            "anomaly_indices": np.where(combined_flags)[0].tolist()
        }

    # ── Persistence ──────────────────────────────────────────────────────────

    def save_models(self, output_dir):
        """Save both models to disk."""
        os.makedirs(output_dir, exist_ok=True)
        joblib.dump(self.iso_forest, os.path.join(output_dir, "iso_forest.pkl"))
        joblib.dump(self.scaler, os.path.join(output_dir, "scaler.pkl"))
        torch.save(self.autoencoder.state_dict(),
                   os.path.join(output_dir, "autoencoder.pth"))
        # Save AE metadata
        import json
        meta = {"ae_threshold": self.ae_threshold, "embedding_dim": self.embedding_dim,
                "ae_threshold_pct": self.ae_threshold_pct}
        with open(os.path.join(output_dir, "ae_meta.json"), "w") as f:
            json.dump(meta, f)
        print(f"[AnomalyDetector] Models saved to {output_dir}")

    def load_models(self, model_dir):
        """Load both models from disk."""
        import json
        self.iso_forest = joblib.load(os.path.join(model_dir, "iso_forest.pkl"))
        self.scaler = joblib.load(os.path.join(model_dir, "scaler.pkl"))

        with open(os.path.join(model_dir, "ae_meta.json")) as f:
            meta = json.load(f)
        self.ae_threshold = meta["ae_threshold"]
        self.embedding_dim = meta["embedding_dim"]

        self.autoencoder = LogAutoencoder(input_dim=self.embedding_dim)
        self.autoencoder.load_state_dict(
            torch.load(os.path.join(model_dir, "autoencoder.pth"),
                       map_location="cpu"))
        self.autoencoder.eval()
        self.is_trained = True
        print(f"[AnomalyDetector] Models loaded from {model_dir}")


if __name__ == "__main__":
    np.random.seed(42)
    normal_embs = np.random.randn(500, 384).astype(np.float32) * 0.1
    anomaly_embs = np.random.randn(20, 384).astype(np.float32) * 3.0
    all_embs = np.vstack([normal_embs, anomaly_embs])

    detector = AnomalyDetector(embedding_dim=384)
    detector.fit_isolation_forest(normal_embs)
    detector.train_autoencoder(normal_embs, epochs=10)

    results = detector.predict_combined(all_embs)
    print(f"Anomaly indices (first 10): {results['anomaly_indices'][:10]}")
