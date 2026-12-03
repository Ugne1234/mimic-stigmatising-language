"""
Embedding back-ends. Pluggable so the pipeline (and the smoke test) can run with
a real biomedical sentence-transformer OR a lightweight fake embedder offline.

get_embedder(name) returns an object with .encode(list[str]) -> np.ndarray
(L2-normalised rows).
"""
from __future__ import annotations
import hashlib
import numpy as np


def _l2(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return x / n


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, batch_size: int = 32):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)
        self.batch_size = batch_size

    def encode(self, texts):
        emb = self.model.encode(
            list(texts), batch_size=self.batch_size,
            show_progress_bar=False, normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return emb


class HashingEmbedder:
    """Deterministic offline embedder (hashed char n-grams).

    NOT for real analysis - only so the pipeline/tests run without downloading a
    model or hitting the network. Captures crude lexical overlap, nothing more.
    """
    def __init__(self, dim: int = 256, ngram: int = 3):
        self.dim = dim
        self.ngram = ngram

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        t = text.lower()
        grams = [t[i:i + self.ngram] for i in range(max(len(t) - self.ngram + 1, 1))]
        for g in grams:
            h = int(hashlib.md5(g.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0
        return v

    def encode(self, texts):
        arr = np.vstack([self._vec(t) for t in texts])
        return _l2(arr)


def get_embedder(name: str, batch_size: int = 32):
    if name == "__hashing__":
        return HashingEmbedder()
    return SentenceTransformerEmbedder(name, batch_size=batch_size)
