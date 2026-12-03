"""Python wrapper for the C++ UTF-8 text chunker shared library."""

from __future__ import annotations

import ctypes
import time
from dataclasses import dataclass
from pathlib import Path


class _ChunkSpan(ctypes.Structure):
    _fields_ = [
        ("start", ctypes.c_int),
        ("end", ctypes.c_int),
    ]


@dataclass
class TextChunk:
    text: str
    source: str
    page: int
    chunk_id: int


def _load_library() -> ctypes.CDLL:
    lib_path = Path(__file__).resolve().parent.parent / "cpp" / "libchunker.so"
    if not lib_path.exists():
        raise FileNotFoundError(
            f"C++ chunker library not found at {lib_path}. "
            "Compile it with: g++ -O3 -shared -fPIC cpp/chunker.cpp -o cpp/libchunker.so"
        )
    lib = ctypes.CDLL(str(lib_path))
    lib.chunk_utf8_text.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(_ChunkSpan),
        ctypes.c_int,
    ]
    lib.chunk_utf8_text.restype = ctypes.c_int
    return lib


_LIB = _load_library()


def chunk_text(text: str, chunk_size: int = 600, overlap: int = 120) -> list[str]:
    """Split a UTF-8 string into overlapping chunks using the C++ engine."""
    if not text or not text.strip():
        return []

    encoded = text.encode("utf-8")
    text_len = len(encoded)
    step = max(1, chunk_size - overlap)
    max_spans = max(64, (len(text) // step) + 16)
    spans = (_ChunkSpan * max_spans)()

    count = _LIB.chunk_utf8_text(
        encoded,
        text_len,
        chunk_size,
        overlap,
        spans,
        max_spans,
    )
    if count < 0:
        raise ValueError(f"chunk_utf8_text failed with code {count}")

    return [
        encoded[spans[i].start : spans[i].end].decode("utf-8", errors="replace")
        for i in range(count)
    ]


def chunk_pages(
    pages: list[dict],
    chunk_size: int = 600,
    overlap: int = 120,
) -> tuple[list[TextChunk], float]:
    """Chunk extracted PDF pages while preserving source filename and page number.

    Returns (chunks, elapsed_ms).
    """
    t0 = time.perf_counter()
    chunks: list[TextChunk] = []
    idx = 0
    for page_info in pages:
        page_chunks = chunk_text(
            page_info["text"],
            chunk_size=chunk_size,
            overlap=overlap,
        )
        for text in page_chunks:
            chunks.append(
                TextChunk(
                    text=text,
                    source=page_info["source"],
                    page=page_info["page"],
                    chunk_id=idx,
                )
            )
            idx += 1
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return chunks, elapsed_ms
