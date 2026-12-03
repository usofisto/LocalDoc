"""FAISS vector store with multilingual E5 embeddings."""

from __future__ import annotations

import time
from dataclasses import dataclass

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.chunker import TextChunk


DEFAULT_EMBED_MODEL = "intfloat/multilingual-e5-small"


@dataclass
class RetrievedChunk:
    chunk: TextChunk
    score: float


class VectorRetriever:
    """In-memory FAISS index for local document chunks."""

    def __init__(self, model_name: str = DEFAULT_EMBED_MODEL) -> None:
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device="cpu")
        self.chunks: list[TextChunk] = []
        self.index: faiss.IndexFlatIP | None = None

    def _is_e5(self) -> bool:
        return "e5" in self.model_name.lower()

    def build_index(self, chunks: list[TextChunk]) -> float:
        """Embed all chunks and build a cosine-similarity FAISS index. Returns elapsed ms."""
        if not chunks:
            raise ValueError("Cannot build index from empty chunk list.")

        t0 = time.perf_counter()
        self.chunks = chunks
        texts = [
            f"passage: {c.text}" if self._is_e5() else c.text
            for c in chunks
        ]
        embeddings = self.model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        vectors = np.asarray(embeddings, dtype=np.float32)
        dim = vectors.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(vectors)
        return (time.perf_counter() - t0) * 1000.0

    def search(self, query: str, top_k: int = 4) -> tuple[list[RetrievedChunk], float]:
        """Search top-k relevant chunks for a query. Returns (results, elapsed_ms)."""
        if self.index is None or not self.chunks:
            return [], 0.0

        t0 = time.perf_counter()
        q_text = f"query: {query}" if self._is_e5() else query
        q_vec = self.model.encode(
            [q_text],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        q_vec = np.asarray(q_vec, dtype=np.float32)

        k = min(top_k, len(self.chunks))
        scores, indices = self.index.search(q_vec, k)
        results: list[RetrievedChunk] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:
                results.append(RetrievedChunk(chunk=self.chunks[idx], score=float(score)))

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return results, elapsed_ms
