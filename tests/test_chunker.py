"""Unit tests for the C++ UTF-8 text chunker."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunker import chunk_pages, chunk_text


def test_chunk_text_english_and_russian() -> None:
    text = (
        "ACME Bank tariffs: standard checking account is free when balance exceeds $1,500. "
        "Тарифы банка: обслуживание счёта бесплатно при остатке свыше 1500 долларов. "
        "Международные переводы SWIFT облагаются комиссией 1.0%."
    )
    chunks = chunk_text(text, chunk_size=80, overlap=20)
    assert len(chunks) >= 2
    for c in chunks:
        assert len(c) <= 85
        assert isinstance(c, str)
    # Ensure no broken UTF-8 replacement characters
    assert all("\ufffd" not in c for c in chunks)


def test_chunk_pages_preserves_metadata() -> None:
    pages = [
        {"source": "doc.pdf", "page": 1, "text": "Alpha beta gamma delta epsilon " * 10},
        {"source": "doc.pdf", "page": 2, "text": "Zeta eta theta iota kappa " * 10},
    ]
    chunks, elapsed_ms = chunk_pages(pages, chunk_size=100, overlap=20)
    assert elapsed_ms >= 0.0
    assert any(c.page == 1 and c.source == "doc.pdf" for c in chunks)
    assert any(c.page == 2 and c.source == "doc.pdf" for c in chunks)


if __name__ == "__main__":
    test_chunk_text_english_and_russian()
    test_chunk_pages_preserves_metadata()
    print("All C++ chunker tests passed!")
