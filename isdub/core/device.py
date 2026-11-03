"""Pick the compute device once, the same way everywhere.

``ISDUB_DEVICE`` overrides detection (e.g. ``cpu`` to reproduce laptop numbers
on a GPU node). Torch is imported lazily so CPU-only paths never pay for it.
"""
from __future__ import annotations

import os


def default_device() -> str:
    forced = os.environ.get("ISDUB_DEVICE")
    if forced:
        return forced
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"
