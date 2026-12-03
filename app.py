"""Gradio web interface for LocalDoc offline RAG assistant."""

from __future__ import annotations

import atexit
import os
from pathlib import Path

import gradio as gr

from src.llm_client import LlamaServerClient, LlamaServerProcess
from src.rag import LocalDocRAG


DATA_DIR = Path(__file__).resolve().parent / "data"
PORT = int(os.environ.get("LOCALDOC_LLM_PORT", "8086"))

_server_proc: LlamaServerProcess | None = None
_client = LlamaServerClient(f"http://127.0.0.1:{PORT}")
_rag: LocalDocRAG | None = None


def _ensure_llm_server() -> None:
    global _server_proc
    if _client.is_healthy():
        return
    _server_proc = LlamaServerProcess(port=PORT)
    _server_proc.start(wait_seconds=120.0)
    atexit.register(_server_proc.stop)


def _get_rag() -> LocalDocRAG:
    global _rag
    if _rag is None:
        _rag = LocalDocRAG(llm_client=_client)
        sample_pdfs = sorted(DATA_DIR.glob("*.pdf"))
        if sample_pdfs:
            _rag.ingest_pdfs(sample_pdfs)
    return _rag


def index_documents(files: list[str] | None) -> str:
    rag = _get_rag()
    if files:
        paths = [Path(f) for f in files]
    else:
        paths = sorted(DATA_DIR.glob("*.pdf"))

    if not paths:
        return "No PDF files selected or found in data/."

    stats = rag.ingest_pdfs(paths)
    names = ", ".join(p.name for p in paths)
    return (
        f"Indexed **{stats['files']}** file(s): `{names}`\n"
        f"- Pages: **{stats['pages']}** | Chunks (C++): **{stats['chunks']}**\n"
        f"- C++ chunking: **{stats['chunking_ms']} ms** | FAISS indexing: **{stats['indexing_ms']} ms**"
    )


def answer_question(question: str, top_k: int) -> tuple[str, str, str]:
    if not question.strip():
        return "Please enter a question.", "", ""

    _ensure_llm_server()
    rag = _get_rag()
    if not rag.chunks:
        return "Please index at least one PDF document first.", "", ""

    res = rag.ask(question.strip(), top_k=int(top_k))

    sources_md = "\n\n".join(
        f"### {i + 1}. `{s.chunk.source}` — Page {s.chunk.page} (similarity: `{s.score:.3f}`)\n"
        f"> {s.chunk.text}"
        for i, s in enumerate(res.sources)
    )

    timings_md = (
        f"| Stage | Value |\n"
        f"|---|---|\n"
        f"| C++ Chunking (ingest) | {res.timings.chunking_ms:.1f} ms |\n"
        f"| FAISS Retrieval | {res.timings.retrieval_ms:.1f} ms |\n"
        f"| LLM Generation ({res.timings.completion_tokens} tok) | {res.timings.generation_ms:.0f} ms |\n"
        f"| Throughput | **{res.timings.tokens_per_sec:.1f} tok/s** |\n"
        f"| Total Query Time | **{res.timings.total_ms:.0f} ms** |"
    )

    return res.answer, sources_md, timings_md


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="LocalDoc — Offline RAG on llama.cpp") as demo:
        gr.Markdown(
            "# LocalDoc — Offline Document Assistant\n"
            "100% local RAG running on **Ternary-Bonsai-2-9B (PTQ1_0)** via `llama.cpp` + "
            "**C++ UTF-8 Chunker** + **FAISS** + **multilingual-e5-small**."
        )

        with gr.Row():
            with gr.Column(scale=1):
                pdf_input = gr.File(
                    label="Upload PDFs (leave empty to use data/ samples)",
                    file_count="multiple",
                    file_types=[".pdf"],
                )
                index_btn = gr.Button("Index Documents", variant="secondary")
                index_status = gr.Markdown("Ready. Sample PDFs in `data/` will be indexed automatically.")
                top_k = gr.Slider(minimum=1, maximum=8, value=4, step=1, label="Top-K retrieved chunks")

            with gr.Column(scale=2):
                question_box = gr.Textbox(
                    label="Ask a question about your documents",
                    placeholder="e.g., What is the fee for international wire transfers?",
                    lines=2,
                )
                ask_btn = gr.Button("Ask LocalDoc", variant="primary")
                answer_out = gr.Markdown(label="Answer")
                timings_out = gr.Markdown(label="Pipeline Timings")
                with gr.Accordion("Retrieved Source Pages", open=True):
                    sources_out = gr.Markdown()

        index_btn.click(index_documents, inputs=[pdf_input], outputs=[index_status])
        ask_btn.click(answer_question, inputs=[question_box, top_k], outputs=[answer_out, sources_out, timings_out])
        question_box.submit(answer_question, inputs=[question_box, top_k], outputs=[answer_out, sources_out, timings_out])

    return demo


if __name__ == "__main__":
    ui = build_ui()
    ui.launch(server_name="127.0.0.1", server_port=7860, theme=gr.themes.Soft())
