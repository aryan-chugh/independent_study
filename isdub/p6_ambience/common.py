"""Masks, levels, looping and ducked mixing shared by both P6 paths."""
from __future__ import annotations

import numpy as np

from ..core.audio import frame_rms, vad
from ..core.types import Segment


def speech_mask(n: int, sr: int, speech: list[Segment], pre_s: float = 0.0, post_s: float = 0.0) -> np.ndarray:
    """Boolean per-sample mask of speech, optionally widened (e.g. by a reverb tail)."""
    m = np.zeros(n, dtype=bool)
    for s in speech:
        m[max(0, int((s.start - pre_s) * sr)) : min(n, int((s.end + post_s) * sr))] = True
    return m


def detect_speech(y: np.ndarray, sr: int) -> list[Segment]:
    return vad(y, sr, backend="auto")


def active_rms(x: np.ndarray, sr: int, range_db: float = 30.0) -> float:
    """RMS over frames within ``range_db`` of the loudest: a speech-activity level
    that ignores pauses (a crude stand-in for ITU-T P.56 active level)."""
    r, _ = frame_rms(x, sr, 20.0)
    db = 20 * np.log10(r)
    act = r[db > db.max() - range_db]
    return float(np.sqrt(np.mean(act**2))) if act.size else 0.0


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-20))


def loop_to_length(x: np.ndarray, n: int, sr: int, xfade_s: float = 0.5) -> np.ndarray:
    """Repeat ``x`` to ``n`` samples with equal-power crossfades at the seams."""
    if len(x) >= n:
        return x[:n].copy()
    f = min(int(xfade_s * sr), len(x) // 4)
    if f < 2:
        return np.resize(x, n)
    fade_in = np.sin(np.linspace(0, np.pi / 2, f))
    fade_out = np.cos(np.linspace(0, np.pi / 2, f))
    out = x.astype(np.float64).copy()
    while len(out) < n:
        head = x[:f] * fade_in
        out[-f:] = out[-f:] * fade_out + head
        out = np.concatenate([out, x[f:]])
    return out[:n]


def envelope(x: np.ndarray, sr: int, attack_s: float = 0.02, release_s: float = 0.3, frame_ms: float = 10.0) -> np.ndarray:
    """Peak-normalised attack/release envelope follower, per sample in [0, 1]."""
    r, hop = frame_rms(x, sr, frame_ms)
    a = np.exp(-hop / max(attack_s, 1e-4))
    rel = np.exp(-hop / max(release_s, 1e-4))
    env = np.empty_like(r)
    e = 0.0
    for i, v in enumerate(r):
        c = a if v > e else rel
        e = c * e + (1 - c) * v
        env[i] = e
    env = env / (env.max() + 1e-12)
    t_frames = np.arange(len(env)) * hop + hop / 2
    return np.interp(np.arange(len(x)) / sr, t_frames, env)


def mix_under(
    voice: np.ndarray,
    bed: np.ndarray,
    sr: int,
    *,
    bed_level_db: float = -20.0,
    duck_db: float = 4.0,
    attack_s: float = 0.05,
    release_s: float = 0.4,
) -> tuple[np.ndarray, np.ndarray]:
    """Place ``bed`` under ``voice``: set its level relative to the voice's active
    level, then duck it by ``duck_db`` while the voice is speaking.

    Returns ``(mix, bed_as_mixed)``. The bed is looped/trimmed to the voice length.
    """
    bed = loop_to_length(np.asarray(bed, np.float64), len(voice), sr)
    target = active_rms(voice, sr) * 10 ** (bed_level_db / 20)
    bed = bed * (target / max(rms(bed), 1e-12))
    if duck_db > 0:
        env = envelope(voice, sr, attack_s, release_s)
        bed = bed * (1 - (1 - 10 ** (-duck_db / 20)) * env)
    mix = voice + bed
    peak = np.abs(mix).max()
    if peak > 0.99:
        mix, bed = mix * 0.99 / peak, bed * 0.99 / peak
    return mix.astype(np.float32), bed.astype(np.float32)


def source_snr_db(y: np.ndarray, sr: int, speech: list[Segment], tail_s: float = 0.3) -> float:
    """Active speech level vs. non-speech level in the original: the bed level that
    keeps the dub's speech-to-ambience balance the same as the lecture's."""
    m = speech_mask(len(y), sr, speech, post_s=tail_s)
    if m.all() or not m.any():
        return 20.0
    return float(20 * np.log10(active_rms(y[m], sr) / max(rms(y[~m]), 1e-9)))
