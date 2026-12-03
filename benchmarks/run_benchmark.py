"""Benchmark local GGUF models/quantizations across 10 RAG questions and plot results."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import psutil

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.llm_client import LlamaServerProcess
from src.rag import LocalDocRAG


MODELS_TO_BENCHMARK = [
    {
        "label": "Bonsai-2-2B (PTQ1_0)",
        "path": Path("/home/aura/phone_files/Ternary-Bonsai-2-2B-PTQ1_0.gguf"),
    },
    {
        "label": "Bonsai-2-2B (Q2_0)",
        "path": Path("/home/aura/phone_files/Ternary-Bonsai-2-2B-Q2_0.gguf"),
    },
    {
        "label": "Bonsai-2-9B (PTQ1_0)",
        "path": Path("/home/aura/phone_files/Ternary-Bonsai-2-9B-PTQ1_0.gguf"),
    },
]

BENCHMARK_QUESTIONS = [
    "When is standard checking account maintenance free of charge?",
    "What is the fee for ATM cash withdrawals above $3,000 per month?",
    "What is the commission for international SWIFT wire transfers?",
    "What is the currency conversion spread for Premium accounts?",
    "How long is the credit card grace period on POS purchases?",
    "Is there any penalty for early loan repayment?",
    "Can employees upload Confidential Data to external cloud LLM APIs?",
    "How long must local query audit trails be retained?",
    "Within how many hours must a suspected data leak be reported to SOC?",
    "After how many minutes of inactivity must workstations auto-lock?",
]


def get_gpu_vram_mb() -> float:
    """Query used GPU VRAM in MB via nvidia-smi."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=3,
        )
        return float(out.strip().splitlines()[0])
    except Exception:
        return 0.0


def benchmark_model(model_cfg: dict, rag: LocalDocRAG) -> dict | None:
    model_path: Path = model_cfg["path"]
    if not model_path.exists():
        print(f"[SKIP] Model not found: {model_path}")
        return None

    label = model_cfg["label"]
    size_mb = model_path.stat().st_size / (1024 * 1024)
    print(f"\n=== Benchmarking {label} ({size_mb:.0f} MB) ===")

    vram_before = get_gpu_vram_mb()
    tps_list: list[float] = []
    gen_ms_list: list[float] = []
    ret_ms_list: list[float] = []
    peak_vram = vram_before
    peak_ram_mb = 0.0
    sample_answers: list[dict] = []

    with LlamaServerProcess(model_path=model_path, port=8087, ctx_size=4096) as client:
        rag.llm = client
        proc = psutil.Process()
        server_pid = None
        for p in psutil.process_iter(["pid", "name"]):
            if "llama-server" in (p.info["name"] or ""):
                server_pid = p.info["pid"]
                break

        for idx, q in enumerate(BENCHMARK_QUESTIONS, start=1):
            res = rag.ask(q, top_k=3, max_tokens=160)
            tps_list.append(res.timings.tokens_per_sec)
            gen_ms_list.append(res.timings.generation_ms)
            ret_ms_list.append(res.timings.retrieval_ms)
            peak_vram = max(peak_vram, get_gpu_vram_mb())
            if server_pid:
                try:
                    rss_mb = psutil.Process(server_pid).memory_info().rss / (1024 * 1024)
                    peak_ram_mb = max(peak_ram_mb, rss_mb)
                except psutil.NoSuchProcess:
                    pass
            sample_answers.append({"q": q, "a": res.answer, "tps": round(res.timings.tokens_per_sec, 1)})
            print(f"  Q{idx:02d}: {res.timings.tokens_per_sec:5.1f} tok/s | {res.timings.generation_ms:6.0f} ms")
            time.sleep(0.1)

    avg_tps = sum(tps_list) / len(tps_list)
    avg_gen_ms = sum(gen_ms_list) / len(gen_ms_list)
    avg_ret_ms = sum(ret_ms_list) / len(ret_ms_list)

    return {
        "label": label,
        "file_size_mb": round(size_mb, 1),
        "avg_tokens_per_sec": round(avg_tps, 2),
        "avg_generation_ms": round(avg_gen_ms, 1),
        "avg_retrieval_ms": round(avg_ret_ms, 2),
        "peak_vram_mb": round(peak_vram, 1),
        "peak_server_ram_mb": round(peak_ram_mb, 1),
        "sample_answers": sample_answers[:3],
    }


def plot_results(results: list[dict], out_path: Path) -> None:
    labels = [r["label"] for r in results]
    tps = [r["avg_tokens_per_sec"] for r in results]
    vram = [r["peak_vram_mb"] for r in results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    fig.suptitle("LocalDoc Quantization Benchmark (GTX 1050 Ti 4GB VRAM, 10 RAG Queries)", fontsize=13, fontweight="bold")

    colors = ["#2563eb", "#16a34a", "#0d9488", "#ea580c"][: len(results)]

    bars1 = ax1.bar(labels, tps, color=colors, width=0.55)
    ax1.set_title("Generation Throughput (tokens/sec)")
    ax1.set_ylabel("Tokens / sec (higher is better)")
    ax1.tick_params(axis="x", rotation=18)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    for b in bars1:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 0.4, f"{h:.1f}", ha="center", va="bottom", fontweight="bold")

    bars2 = ax2.bar(labels, vram, color=colors, width=0.55)
    ax2.set_title("Peak GPU VRAM Usage (MB)")
    ax2.set_ylabel("VRAM (MB)")
    ax2.axhline(4096, color="red", linestyle="--", linewidth=1.2, label="GTX 1050 Ti 4GB limit")
    ax2.tick_params(axis="x", rotation=18)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend()
    for b in bars2:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 40, f"{h:.0f} MB", ha="center", va="bottom", fontweight="bold")

    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"\nSaved benchmark chart to {out_path}")


def main() -> None:
    pdf_paths = sorted((ROOT / "data").glob("*.pdf"))
    if not pdf_paths:
        raise RuntimeError("No PDFs found in data/. Run scripts/create_sample_pdfs.py first.")

    rag = LocalDocRAG()
    ingest_stats = rag.ingest_pdfs(pdf_paths)
    print(f"Ingested {ingest_stats['chunks']} chunks in {ingest_stats['chunking_ms']} ms (C++)")

    results: list[dict] = []
    for cfg in MODELS_TO_BENCHMARK:
        try:
            res = benchmark_model(cfg, rag)
            if res is not None:
                results.append(res)
        except Exception as exc:
            print(f"[SKIP] {cfg['label']} failed: {exc}")

    if not results:
        print("No models benchmarked.")
        return

    out_json = ROOT / "benchmarks" / "results.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"Saved raw results to {out_json}")

    out_png = ROOT / "benchmarks" / "quantization_benchmark.png"
    plot_results(results, out_png)


if __name__ == "__main__":
    main()
