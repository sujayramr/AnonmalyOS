"""
Step 2: Semantic Embedding using Sentence-BERT
File: src/embedder.py
"""

import os
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


class LogEmbedder:
    """
    Converts log templates/messages to dense semantic vectors
    using a pre-trained Sentence-BERT model.
    """

    def __init__(self, model_name="all-MiniLM-L6-v2", batch_size=64, device=None):
        """
        model_name: lightweight SBERT model (384-dim), fast on CPU
        batch_size: number of sentences per encoding batch
        """
        print(f"[Embedder] Loading model: {model_name}")
        self.model = SentenceTransformer(model_name, device=device)
        self.batch_size = batch_size
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        print(f"[Embedder] Embedding dimension: {self.embedding_dim}")

    def embed_texts(self, texts):
        """
        Encode a list of strings to numpy array of shape (N, dim).
        Uses templates if available (better for semantic grouping).
        """
        if not texts:
            return np.array([])
        texts = [str(t) if t else "unknown" for t in texts]
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=True,
            normalize_embeddings=True   # L2 normalize for cosine similarity
        )
        return embeddings.astype(np.float32)

    def embed_dataframe(self, df, text_col="template"):
        """
        Add an 'embedding' column to the dataframe.
        Falls back to 'raw_log' if text_col is missing.
        Returns df with new 'embedding' column (each cell = 1D np array).
        """
        if text_col not in df.columns:
            text_col = "raw_log"
            print(f"[Embedder] 'template' column not found, using 'raw_log'")

        texts = df[text_col].tolist()
        embeddings = self.embed_texts(texts)
        df = df.copy()
        df["embedding"] = list(embeddings)
        return df

    def save_embeddings(self, embeddings, path):
        """Save embeddings as .npy file."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.save(path, embeddings)
        print(f"[Embedder] Saved embeddings: {embeddings.shape} → {path}")

    def load_embeddings(self, path):
        """Load embeddings from .npy file."""
        embeddings = np.load(path)
        print(f"[Embedder] Loaded embeddings: {embeddings.shape}")
        return embeddings

    @staticmethod
    def get_embedding_matrix(df):
        """
        Extract embedding matrix from dataframe column.
        Returns np.ndarray of shape (N, dim).
        """
        if "embedding" not in df.columns:
            raise ValueError("DataFrame does not have 'embedding' column.")
        return np.vstack(df["embedding"].values).astype(np.float32)


if __name__ == "__main__":
    embedder = LogEmbedder()

    sample_texts = [
        "Receiving block blk_<NUM> data packet of size <NUM>",
        "PacketResponder for block blk_<NUM> terminating",
        "Exception in receiveBlock for block blk_<NUM>",
        "IOException in receiveBlock for block blk_<NUM>",
        "NameSystem.allocateBlock: /user/root/rand<NUM>",
    ]

    embs = embedder.embed_texts(sample_texts)
    print(f"Shape: {embs.shape}")
    print(f"Sample norm: {np.linalg.norm(embs[0]):.4f}")  # Should be ~1.0

    # Cosine similarity (dot product since normalized)
    sim = embs @ embs.T
    print("Similarity matrix:")
    print(np.round(sim, 2))
