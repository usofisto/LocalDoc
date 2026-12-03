"""End-to-end offline RAG pipeline with page citations and stage timings."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from src.chunker import TextChunk, chunk_pages
from src.llm_client import LlamaServerClient
from src.pdf_loader import load_pdfs
from src.retriever import RetrievedChunk, VectorRetriever


SYSTEM_PROMPT = (
    "You are LocalDoc, a precise offline document assistant. "
    "Answer the user's question ONLY using the provided context excerpts. "
    "Always cite the source filename and page number in brackets, e.g. [contract.pdf, p. 3]. "
    "If the answer is not present in the context, state clearly that the document does not contain this information. "
    "Respond in the same language as the user's question."
)


@dataclass
class PipelineTimings:
    chunking_ms: float = 0.0
    indexing_ms: float = 0.0
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    total_ms: float = 0.0
    tokens_per_sec: float = 0.0
    completion_tokens: int = 0


@dataclass
class RAGResponse:
    answer: str
    sources: list[RetrievedChunk]
    timings: PipelineTimings


class LocalDocRAG:
    """Coordinates PDF loading, C++ chunking, FAISS retrieval, and llama.cpp generation."""

    def __init__(
        self,
        llm_client: LlamaServerClient | None = None,
        embed_model: str = "intfloat/multilingual-e5-small",
        chunk_size: int = 600,
        overlap: int = 120,
    ) -> None:
        self.llm = llm_client or LlamaServerClient()
        self.retriever = VectorRetriever(model_name=embed_model)
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.chunks: list[TextChunk] = []
        self.chunking_ms: float = 0.0
        self.indexing_ms: float = 0.0

    def ingest_pdfs(self, pdf_paths: list[str | Path]) -> dict:
        """Load, chunk (via C++), and index PDF files."""
        pages = load_pdfs(pdf_paths)
        if not pages:
            raise ValueError("No readable text found in the provided PDF files.")

        self.chunks, self.chunking_ms = chunk_pages(
            pages,
            chunk_size=self.chunk_size,
            overlap=self.overlap,
        )
        self.indexing_ms = self.retriever.build_index(self.chunks)
        return {
            "files": len(pdf_paths),
            "pages": len(pages),
            "chunks": len(self.chunks),
            "chunking_ms": round(self.chunking_ms, 2),
            "indexing_ms": round(self.indexing_ms, 2),
        }

    def ask(self, question: str, top_k: int = 4, max_tokens: int = 512) -> RAGResponse:
        """Retrieve relevant chunks and generate a grounded answer."""
        if not self.chunks:
            raise RuntimeError("No documents indexed yet. Call ingest_pdfs() first.")

        t_total = time.perf_counter()
        retrieved, retrieval_ms = self.retriever.search(question, top_k=top_k)

        context_blocks = [
            f"[{item.chunk.source}, p. {item.chunk.page}] (score={item.score:.3f}):\n{item.chunk.text}"
            for item in retrieved
        ]
        user_prompt = (
            "Context:\n"
            + "\n\n---\n\n".join(context_blocks)
            + f"\n\nQuestion: {question}\n\nAnswer concisely with page citations:"
        )

        gen = self.llm.chat(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.2,
            max_tokens=max_tokens,
        )
        total_ms = (time.perf_counter() - t_total) * 1000.0

        timings = PipelineTimings(
            chunking_ms=self.chunking_ms,
            indexing_ms=self.indexing_ms,
            retrieval_ms=retrieval_ms,
            generation_ms=gen.elapsed_ms,
            total_ms=total_ms,
            tokens_per_sec=gen.tokens_per_sec,
            completion_tokens=gen.completion_tokens,
        )
        return RAGResponse(answer=gen.text, sources=retrieved, timings=timings)
