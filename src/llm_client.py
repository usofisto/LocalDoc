"""Client and process manager for local llama.cpp server."""

from __future__ import annotations

import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import requests

from src.model_manager import resolve_model_path, resolve_server_bin


@dataclass
class GenerationResult:
    text: str
    completion_tokens: int
    prompt_tokens: int
    tokens_per_sec: float
    elapsed_ms: float


class LlamaServerClient:
    """HTTP client for llama-server OpenAI-compatible chat completions."""

    def __init__(self, base_url: str = "http://127.0.0.1:8086") -> None:
        self.base_url = base_url.rstrip("/")

    def is_healthy(self, timeout: float = 2.0) -> bool:
        try:
            resp = requests.get(f"{self.base_url}/health", timeout=timeout)
            return resp.status_code == 200
        except requests.RequestException:
            return False

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 512,
        timeout: float = 120.0,
    ) -> GenerationResult:
        t0 = time.perf_counter()
        payload = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        resp = requests.post(
            f"{self.base_url}/v1/chat/completions",
            json=payload,
            timeout=timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        wall_ms = (time.perf_counter() - t0) * 1000.0

        text = data["choices"][0]["message"]["content"].strip()
        usage = data.get("usage", {})
        timings = data.get("timings", {})

        completion_tokens = int(timings.get("predicted_n") or usage.get("completion_tokens") or 0)
        prompt_tokens = int(timings.get("prompt_n") or usage.get("prompt_tokens") or 0)
        tokens_per_sec = float(timings.get("predicted_per_second") or 0.0)
        if tokens_per_sec <= 0.0 and completion_tokens > 0 and wall_ms > 0:
            tokens_per_sec = completion_tokens / (wall_ms / 1000.0)

        return GenerationResult(
            text=text,
            completion_tokens=completion_tokens,
            prompt_tokens=prompt_tokens,
            tokens_per_sec=tokens_per_sec,
            elapsed_ms=wall_ms,
        )


class LlamaServerProcess:
    """Context manager to start and stop a local llama-server instance."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        server_bin: str | Path | None = None,
        port: int = 8086,
        ctx_size: int = 4096,
        ngl: int = 99,
        threads: int = 3,
    ) -> None:
        self.model_path = Path(model_path) if model_path else resolve_model_path(auto_download=True)
        self.server_bin = Path(server_bin) if server_bin else resolve_server_bin()
        self.port = port
        self.ctx_size = ctx_size
        self.ngl = ngl
        self.threads = threads
        self.proc: subprocess.Popen | None = None
        self.client = LlamaServerClient(f"http://127.0.0.1:{port}")

    def start(self, wait_seconds: float = 45.0) -> LlamaServerClient:
        if not self.server_bin.exists():
            raise FileNotFoundError(f"llama-server binary not found: {self.server_bin}")
        if not self.model_path.exists():
            raise FileNotFoundError(f"GGUF model not found: {self.model_path}")

        env = os.environ.copy()
        bin_dir = str(self.server_bin.parent)
        env["LD_LIBRARY_PATH"] = f"{bin_dir}:{env.get('LD_LIBRARY_PATH', '')}"

        cmd = [
            str(self.server_bin),
            "-m",
            str(self.model_path),
            "-c",
            str(self.ctx_size),
            "-ngl",
            str(self.ngl),
            "-fa",
            "on",
            "-t",
            str(self.threads),
            "--reasoning",
            "off",
            "--port",
            str(self.port),
            "--host",
            "127.0.0.1",
        ]
        self.proc = subprocess.Popen(
            cmd,
            cwd=bin_dir,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        deadline = time.monotonic() + wait_seconds
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early with code {self.proc.returncode}")
            if self.client.is_healthy(timeout=1.0):
                return self.client
            time.sleep(0.5)

        self.stop()
        raise TimeoutError(f"llama-server did not become healthy within {wait_seconds}s")

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        self.proc = None

    def __enter__(self) -> LlamaServerClient:
        return self.start()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()
