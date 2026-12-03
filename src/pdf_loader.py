"""PDF text extraction preserving page numbers."""

from __future__ import annotations

from pathlib import Path
import pymupdf


def load_pdf(pdf_path: str | Path) -> list[dict]:
    """Extract non-empty pages from a single PDF file."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    pages: list[dict] = []
    with pymupdf.open(path) as doc:
        for page_num in range(len(doc)):
            text = doc[page_num].get_text("text").strip()
            if text:
                pages.append(
                    {
                        "source": path.name,
                        "page": page_num + 1,
                        "text": text,
                    }
                )
    return pages


def load_pdfs(paths: list[str | Path]) -> list[dict]:
    """Extract pages from multiple PDF files."""
    all_pages: list[dict] = []
    for p in paths:
        all_pages.extend(load_pdf(p))
    return all_pages
