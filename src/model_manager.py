"""Automatic model and llama-server discovery / HuggingFace download."""

from __future__ import annotations

import os
import platform
import shutil
import stat
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import requests
from huggingface_hub import hf_hub_download


ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
BIN_DIR = ROOT_DIR / "bin"

DEFAULT_HF_REPO = os.environ.get("LOCALDOC_HF_REPO", "Qwen/Qwen2.5-3B-Instruct-GGUF")
DEFAULT_HF_FILE = os.environ.get("LOCALDOC_HF_FILE", "qwen2.5-3b-instruct-q4_k_m.gguf")

_LOCAL_MODEL_CANDIDATES = [
    MODELS_DIR / DEFAULT_HF_FILE,
    Path("/home/aura/phone_files/Ternary-Bonsai-2-9B-PTQ1_0.gguf"),
]

_LOCAL_SERVER_CANDIDATES = [
    BIN_DIR / "llama-server",
    Path("/home/aura/bonsai9b/vulkan/llama-prism-b12128-d7b2896/llama-server"),
]


def resolve_model_path(auto_download: bool = True) -> Path:
    """Find a local GGUF model or download the default model from HuggingFace."""
    env_path = os.environ.get("LOCALDOC_MODEL_PATH")
    if env_path:
        p = Path(env_path).expanduser()
        if p.exists():
            return p

    # Check any .gguf already placed in LocalDoc/models/
    if MODELS_DIR.exists():
        existing = sorted(MODELS_DIR.glob("*.gguf"))
        if existing:
            return existing[0]

    for candidate in _LOCAL_MODEL_CANDIDATES:
        if candidate.exists():
            return candidate

    if not auto_download:
        raise FileNotFoundError(
            f"No GGUF model found in {MODELS_DIR}. "
            "Set LOCALDOC_MODEL_PATH or run with auto_download=True."
        )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {DEFAULT_HF_REPO}/{DEFAULT_HF_FILE} from HuggingFace...")
    downloaded = hf_hub_download(
        repo_id=DEFAULT_HF_REPO,
        filename=DEFAULT_HF_FILE,
        local_dir=str(MODELS_DIR),
    )
    return Path(downloaded)


def _download_llama_server() -> Path:
    """Download the latest prebuilt llama-server binary from ggml-org/llama.cpp releases."""
    sys_name = platform.system().lower()
    arch = platform.machine().lower()

    if sys_name == "linux" and arch in ("x86_64", "amd64"):
        asset_hint = "bin-ubuntu-x64"
    elif sys_name == "darwin" and arch == "arm64":
        asset_hint = "bin-macos-arm64"
    elif sys_name == "darwin" and arch in ("x86_64", "amd64"):
        asset_hint = "bin-macos-x64"
    elif sys_name == "windows" and arch in ("x86_64", "amd64"):
        asset_hint = "bin-win-cpu-x64"
    else:
        raise RuntimeError(f"Unsupported OS/arch for auto-download: {sys_name}/{arch}")

    print("Fetching latest llama.cpp release metadata from GitHub...")
    rel = requests.get(
        "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest",
        timeout=20,
    ).json()
    assets = rel.get("assets", [])
    match = next((a for a in assets if asset_hint in a.get("name", "")), None)
    if not match:
        raise RuntimeError(f"Could not find release asset matching '{asset_hint}'.")

    BIN_DIR.mkdir(parents=True, exist_ok=True)
    url = match["browser_download_url"]
    name = match["name"]
    print(f"Downloading {name}...")

    with tempfile.TemporaryDirectory() as tmp:
        archive_path = Path(tmp) / name
        urllib.request.urlretrieve(url, archive_path)
        if name.endswith(".zip"):
            with zipfile.ZipFile(archive_path) as zf:
                zf.extractall(BIN_DIR)
        else:
            with tarfile.open(archive_path, "r:*") as tf:
                tf.extractall(BIN_DIR)

    # Locate llama-server inside extracted directory (may be nested in build/bin)
    exe_name = "llama-server.exe" if sys_name == "windows" else "llama-server"
    for found in BIN_DIR.rglob(exe_name):
        if found.is_file():
            if sys_name != "windows":
                found.chmod(found.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP)
            return found

    raise FileNotFoundError(f"Downloaded {name}, but {exe_name} was not found in {BIN_DIR}.")


def resolve_server_bin(auto_download: bool = True) -> Path:
    """Locate llama-server in env, PATH, LocalDoc/bin, or download it automatically."""
    env_bin = os.environ.get("LOCALDOC_SERVER_BIN")
    if env_bin:
        p = Path(env_bin).expanduser()
        if p.exists():
            return p

    which_bin = shutil.which("llama-server")
    if which_bin:
        return Path(which_bin)

    for candidate in _LOCAL_SERVER_CANDIDATES:
        if candidate.exists():
            return candidate

    for found in BIN_DIR.rglob("llama-server*"):
        if found.is_file() and found.name in ("llama-server", "llama-server.exe"):
            return found

    if auto_download:
        return _download_llama_server()

    raise FileNotFoundError(
        "llama-server binary not found. Set LOCALDOC_SERVER_BIN or run with auto_download=True."
    )
