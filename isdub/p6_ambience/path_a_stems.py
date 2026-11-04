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

from ..core.device import default_device
from ..core.types import Segment
from .common import detect_speech, prepare, speech_mask


@dataclass
class AmbienceResult:
    bed: np.ndarray
    sr: int
    method: str
    speech: list[Segment] = field(default_factory=list)
    info: dict = field(default_factory=dict)


def granular_texture(pool: np.ndarray, n: int, sr: int, grain_s: float = 0.4,
                     rng: np.random.Generator | None = None) -> np.ndarray:
    """Overlap-add random grains of ``pool`` into ``n`` samples of stationary texture.

    Sine windows at 50% overlap sum to unit *power* for uncorrelated grains, so
    the texture has the pool's level and spectrum without amplitude ripple.
    """
    rng = rng or np.random.default_rng(0)
    pool = np.asarray(pool, np.float64)
    if len(pool) < 2:
        return np.zeros(n)
    # The grain can never be longer than the pool (a 2.5 s clip used to crash here).
    g = max(2, min(int(grain_s * sr), len(pool)))
    hop = max(1, g // 2)
    w = np.sin(np.pi * (np.arange(g) + 0.5) / g)
    out = np.zeros(n + 2 * g)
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
    min_pool_s: float = 1.0,
    seed: int = 0,
) -> AmbienceResult:
    """Speech-gated residual with granular in-fill (see module docstring).

    Stereo input is folded to mono and DC is removed first. With less than
    ``min_pool_s`` of non-speech audio (wall-to-wall speech) there is no real room
    tone to reuse: the in-fill is then noise shaped by a minimum-statistics floor
    estimate (as in Path B) instead of the old "quietest 10% of frames", which
    were inter-syllable dips still carrying the lecturer's voice.
    """
    y = prepare(y, sr)
    speech = speech if speech is not None else detect_speech(y.astype(np.float32), sr)
    m = speech_mask(len(y), sr, speech, pre_s, tail_s)
    pool = y[~m]
    method = "gated"
    if len(pool) >= min_pool_s * sr:
        tex = granular_texture(pool, len(y), sr, grain_s, np.random.default_rng(seed))
    else:
        from .path_b_room_tone import noise_profile, synth_room_tone

        tex = synth_room_tone(noise_profile(y, sr, speech), len(y), seed=seed).astype(np.float64)
        method = "gated(min-stats in-fill)"
    # Smooth the gate so the switch between real and synthetic room tone is inaudible.
    k = max(1, min(int(fade_s * sr), len(y)))
    ramp = np.clip(np.convolve(m.astype(np.float64), np.ones(k) / k, mode="same"), 0.0, 1.0)
    bed = np.sqrt(1 - ramp) * y + np.sqrt(ramp) * tex
    return AmbienceResult(bed.astype(np.float32), sr, method, speech)


def demucs_ambience(y: np.ndarray, sr: int, model: str = "htdemucs", device: str | None = None) -> AmbienceResult:
    """Everything except the ``vocals`` stem of Demucs, back at ``sr``, mono."""
    try:
        import torch
        from demucs.apply import apply_model
        from demucs.pretrained import get_model
    except ImportError as e:  # pragma: no cover - optional dependency
        raise ImportError("Path A (demucs) needs `pip install demucs`") from e
    from math import gcd

    from scipy.signal import resample_poly

    y = prepare(y, sr)
    net = get_model(model)
    net.eval()
    msr = net.samplerate
    g = gcd(sr, msr)
    x = resample_poly(y, msr // g, sr // g).astype(np.float32)
    wav = torch.from_numpy(np.stack([x, x]))
    ref = wav.mean(0)
    mu, sd = ref.mean(), ref.std() + 1e-8
    with torch.no_grad():
        src = apply_model(net, ((wav - mu) / sd)[None], device=device or default_device(), split=True, overlap=0.25, progress=False)[0]
    src = src.cpu() * sd + mu
    keep = [i for i, name in enumerate(net.sources) if name != "vocals"]
    bed = src[keep].sum(0).mean(0).numpy()
    bed = resample_poly(bed.astype(np.float64), sr // g, msr // g)[: len(y)]
    # Share of the signal Demucs called "vocals". Near zero means it did not hear a voice at
    # all (e.g. synthetic test speech), and then the bed still contains the lecturer.
    voc = [i for i, name in enumerate(net.sources) if name == "vocals"]
    v = float(src[voc].pow(2).mean().sqrt()) if voc else 0.0
    total = float(src.sum(0).pow(2).mean().sqrt()) + 1e-12
    return AmbienceResult(bed.astype(np.float32), sr, f"demucs[{model}]", info={"vocals_fraction": v / total})


def extract_ambience(y: np.ndarray, sr: int, method: str = "gated", **kw) -> AmbienceResult:
    if method == "gated":
        return gated_ambience(y, sr, **kw)
    if method == "demucs":
        return demucs_ambience(y, sr, **kw)
    raise ValueError(f"unknown ambience method {method!r}")
