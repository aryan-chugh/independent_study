"""P6 Path A - ambient stem extraction.

Keep the *real* classroom: separate the lecturer's voice from the recording and
lay what remains (room tone, chalk, distant coughs) under the dub.

* ``demucs``  - Hybrid Transformer Demucs, two-stem (vocals vs. rest). Best
                separation, but ~1x real time on CPU and it can leave faint
                vocal residue that sounds like a ghost lecturer under the dub.
* ``gated``   - no deep learning: keep the recording where nobody is speaking
                and, inside speech regions (plus a reverb tail), replace it
                with a granular re-synthesis of the neighbouring non-speech
                audio. Zero voice leakage by construction, ~100x real time.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.types import Segment
from .common import detect_speech, speech_mask


@dataclass
class AmbienceResult:
    bed: np.ndarray
    sr: int
    method: str
    speech: list[Segment] = field(default_factory=list)


def granular_texture(pool: np.ndarray, n: int, sr: int, grain_s: float = 0.4,
                     rng: np.random.Generator | None = None) -> np.ndarray:
    """Overlap-add random grains of ``pool`` into ``n`` samples of stationary texture.

    Sine windows at 50% overlap sum to unit *power* for uncorrelated grains, so
    the texture has the pool's level and spectrum without amplitude ripple.
    """
    rng = rng or np.random.default_rng(0)
    g = max(16, min(int(grain_s * sr), len(pool)))
    hop = g // 2
    w = np.sin(np.pi * (np.arange(g) + 0.5) / g)
    out = np.zeros(n + g)
    for start in range(0, n + hop, hop):
        off = rng.integers(0, len(pool) - g + 1)
        out[start : start + g] += pool[off : off + g] * w
    return out[hop : hop + n]


def gated_ambience(
    y: np.ndarray,
    sr: int,
    speech: list[Segment] | None = None,
    *,
    pre_s: float = 0.05,
    tail_s: float = 0.3,
    fade_s: float = 0.05,
    grain_s: float = 0.4,
    seed: int = 0,
) -> AmbienceResult:
    """Speech-gated residual with granular in-fill (see module docstring)."""
    y = np.asarray(y, np.float64)
    speech = speech if speech is not None else detect_speech(y.astype(np.float32), sr)
    m = speech_mask(len(y), sr, speech, pre_s, tail_s)
    pool = y[~m]
    if len(pool) < int(grain_s * sr):
        # Wall-to-wall speech: fall back to the quietest 10% of 20 ms frames.
        f = int(0.02 * sr)
        frames = y[: len(y) // f * f].reshape(-1, f)
        quiet = np.argsort((frames**2).mean(axis=1))[: max(1, len(frames) // 10)]
        pool = frames[np.sort(quiet)].ravel()
    tex = granular_texture(pool, len(y), sr, grain_s, np.random.default_rng(seed))
    # Smooth the gate so the switch between real and synthetic room tone is inaudible.
    k = max(1, int(fade_s * sr))
    ramp = np.clip(np.convolve(m.astype(np.float64), np.ones(k) / k, mode="same"), 0.0, 1.0)
    bed = np.sqrt(1 - ramp) * y + np.sqrt(ramp) * tex
    return AmbienceResult(bed.astype(np.float32), sr, "gated", speech)


def demucs_ambience(y: np.ndarray, sr: int, model: str = "htdemucs", device: str = "cpu") -> AmbienceResult:
    """Everything except the ``vocals`` stem of Demucs, back at ``sr``, mono."""
    try:
        import torch
        from demucs.apply import apply_model
        from demucs.pretrained import get_model
    except ImportError as e:  # pragma: no cover - optional dependency
        raise ImportError("Path A (demucs) needs `pip install demucs`") from e
    from math import gcd

    from scipy.signal import resample_poly

    net = get_model(model)
    net.eval()
    msr = net.samplerate
    g = gcd(sr, msr)
    x = resample_poly(np.asarray(y, np.float64), msr // g, sr // g).astype(np.float32)
    wav = torch.from_numpy(np.stack([x, x]))
    ref = wav.mean(0)
    mu, sd = ref.mean(), ref.std() + 1e-8
    with torch.no_grad():
        src = apply_model(net, ((wav - mu) / sd)[None], device=device, split=True, overlap=0.25, progress=False)[0]
    src = src * sd + mu
    keep = [i for i, name in enumerate(net.sources) if name != "vocals"]
    bed = src[keep].sum(0).mean(0).numpy()
    bed = resample_poly(bed.astype(np.float64), sr // g, msr // g)[: len(y)]
    return AmbienceResult(bed.astype(np.float32), sr, f"demucs[{model}]")


def extract_ambience(y: np.ndarray, sr: int, method: str = "gated", **kw) -> AmbienceResult:
    if method == "gated":
        return gated_ambience(y, sr, **kw)
    if method == "demucs":
        return demucs_ambience(y, sr, **kw)
    raise ValueError(f"unknown ambience method {method!r}")
