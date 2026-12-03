# LocalDoc — Offline RAG Assistant on `llama.cpp` + C++ Chunker

[English](README.md) | [Русский](README.ru.md) | [Кыргызча](README.ky.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**100% offline document Q&A assistant** with page-level citations, a custom **C++ UTF-8 text chunker**, **FAISS** vector search, and a **quantization benchmark** running **Ternary-Bonsai-2-9B (1-bit `PTQ1_0`, 1.9 GB)** on a 4 GB VRAM GPU (`GTX 1050 Ti`).

---

## Problem
Teams spend hours searching for answers inside long PDFs (bank tariffs, contracts, internal policies), while uploading confidential documents to cloud LLM APIs is often prohibited. **LocalDoc** runs completely offline on local hardware and answers in seconds with exact `[filename, p. X]` citations.

---

## Architecture

```mermaid
flowchart LR
    A["PDF Documents"] --> B["PyMuPDF Page Extractor"]
    B --> C["C++ UTF-8 Chunker (libchunker.so)"]
    C --> D["multilingual-e5-small + FAISS"]
    D --> E["llama.cpp Server (Bonsai-9B PTQ1_0)"]
    E --> F["Gradio UI + Page Citations"]
```

---

## Tech Stack
- **Local LLM Inference:** `llama.cpp` (`llama-server` with Vulkan flash-attention)
- **Models Benchmarked:**
  - `Ternary-Bonsai-2-9B-PTQ1_0` (1.9 GB, 1-bit ternary)
  - `Ternary-Bonsai-2-2B-Q2_0` (521 MB, 2-bit)
  - `Ternary-Bonsai-2-2B-PTQ1_0` (409 MB, 1-bit ternary)
- **Custom C++ Module:** [`cpp/chunker.cpp`](cpp/chunker.cpp) — UTF-8 codepoint-aware overlapping text chunker with whitespace boundary snapping, compiled to `libchunker.so` and called from Python via `ctypes`.
- **Embeddings & Vector Store:** `intfloat/multilingual-e5-small` + `FAISS` (`IndexFlatIP`)
- **UI:** `Gradio`

---

## Project Structure

```text
LocalDoc/
├── cpp/
│   └── chunker.cpp             # C++ UTF-8 overlapping chunker (compiled to libchunker.so)
├── src/
│   ├── pdf_loader.py           # PyMuPDF page-by-page extractor
│   ├── chunker.py              # ctypes bindings + stage timing
│   ├── retriever.py            # E5 embeddings + FAISS cosine index
│   ├── model_manager.py        # Auto-resolves local GGUF or downloads from HuggingFace
│   ├── llm_client.py           # llama-server HTTP client & process manager
│   └── rag.py                  # Grounded RAG pipeline with page citations
├── scripts/
│   └── create_sample_pdfs.py   # Generates sample bank tariff & infosec PDFs
├── benchmarks/
│   └── run_benchmark.py        # 10-question quantization benchmark & chart generator
├── app.py                      # Gradio web interface
└── requirements.txt
```

---

## Quick Start

```bash
# 1. Compile the C++ chunker
g++ -O3 -Wall -Wextra -shared -fPIC cpp/chunker.cpp -o cpp/libchunker.so

# 2. Install Python dependencies
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 3. Generate sample PDFs (or drop your own PDFs into data/)
python scripts/create_sample_pdfs.py

# 4. Launch the Gradio UI (auto-downloads default GGUF from HuggingFace if none in models/ and starts llama-server)
python app.py
```

> **Zero-setup auto-download:**
> - On first run, if no `.gguf` model is found in `models/` (or `LOCALDOC_MODEL_PATH`), `LocalDoc` automatically downloads `Qwen/Qwen2.5-3B-Instruct-GGUF` (`qwen2.5-3b-instruct-q4_k_m.gguf`) from HuggingFace into `models/`.
> - If `llama-server` is not in `PATH` or `LOCALDOC_SERVER_BIN`, `LocalDoc` automatically downloads the latest prebuilt `llama.cpp` release binary into `bin/`.
> - Override defaults anytime via `LOCALDOC_HF_REPO`, `LOCALDOC_HF_FILE`, `LOCALDOC_MODEL_PATH`, or `LOCALDOC_SERVER_BIN`.

---

## Quantization Benchmark

Evaluated across **10 identical RAG queries** on **NVIDIA GTX 1050 Ti (4 GB VRAM)** with C++ chunking (`~0.1–0.3 ms`) and FAISS retrieval (`35–83 ms`):

| Model & Quantization | GGUF Size | Avg Speed | Peak VRAM | Server RAM | Answer Quality |
|---|---:|---:|---:|---:|---|
| `Bonsai-2-2B (PTQ1_0)` | 409 MB | 54.7 tok/s | 615 MB | 1,259 MB | Good (misses minor fee details) |
| `Bonsai-2-2B (Q2_0)` | 521 MB | **71.2 tok/s** | 716 MB | 1,297 MB | Good (fastest response ~2.0s) |
| `Bonsai-2-9B (PTQ1_0)` | 1,905 MB | 17.2 tok/s | 2,220 MB | 1,789 MB | **Best** (exact numbers & citations) |

![Quantization Benchmark](benchmarks/quantization_benchmark.png)

Re-run the benchmark anytime:

```bash
python benchmarks/run_benchmark.py
```

Output artifacts:
- `benchmarks/results.json`
- `benchmarks/quantization_benchmark.png`

---

## License

This project is licensed under the [MIT License](LICENSE).
