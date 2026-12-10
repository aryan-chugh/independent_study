"""Pick the compute device once, the same way everywhere.

``ISDUB_DEVICE`` overrides detection (e.g. ``cpu`` to reproduce laptop numbers
on a GPU node). Torch is imported lazily so CPU-only paths never pay for it.
"""
from __future__ import annotations

import os
import sys

FRESH_ENV = "ISDUB_FRESH_PROCESS"


def cuda_context_open() -> bool:
    """True when this process holds a torch CUDA context (it cannot be released in-process)."""
    torch = sys.modules.get("torch")
    try:
        return bool(torch is not None and torch.cuda.is_initialized())
    except Exception:  # noqa: BLE001 - a broken torch install means no context either
        return False


def restart_for_gpu_child(used_gpu: bool | None = None) -> None:
    """Re-exec this script in a fresh process so a GPU child (Parler-TTS) can open the card.

    ADA's GPUs run in exclusive-process mode. Once this process has a CUDA context (an LLM,
    Whisper), a child process gets "CUDA unknown error" and silently runs on the CPU, about
    40 s per clip instead of about 1 s (job 75900). Callers save their GPU results to disk first.
    The re-executed run finds them cached and opens no CUDA context before it starts the child.
    ``used_gpu`` covers GPU users outside torch (CTranslate2 Whisper); by default only a torch context
    counts. Runs at most once per invocation (``ISDUB_FRESH_PROCESS`` marks the second run).
    """
    if used_gpu is None:
        used_gpu = cuda_context_open()
    if not used_gpu or os.environ.get(FRESH_ENV):
        return
    os.environ[FRESH_ENV] = "1"
    print("[gpu] restarting in a fresh process so the TTS child can use the GPU", flush=True)
    sys.stderr.flush()
    os.execv(sys.executable, [sys.executable, *sys.argv])


def default_device() -> str:
    forced = os.environ.get("ISDUB_DEVICE")
    if forced:
        return forced
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"
