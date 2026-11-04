"""Masks, levels, looping and ducked mixing shared by both P6 paths."""
from __future__ import annotations

import numpy as np

from ..core.audio import frame_rms, vad
from ..core.types import Segment


def to_mono(x: np.ndarray) -> np.ndarray:
    """1-D float64. Accepts (n,), (n, ch) as soundfile returns, or (ch, n) as torch/librosa do."""
    x = np.asarray(x, np.float64)
    if x.ndim == 1:
        return x
    if x.ndim != 2:
        raise ValueError(f"expected mono or (n, ch) / (ch, n) audio, got shape {x.shape}")
    ch_axis = 1 if x.shape[1] <= x.shape[0] else 0
    return x.mean(axis=ch_axis)


def resample(x: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    """Polyphase resampling (identity when the rates match)."""
    if sr_from == sr_to:
        return np.asarray(x, np.float64)
    from math import gcd

    from scipy.signal import resample_poly

    g = gcd(int(sr_from), int(sr_to))
    return resample_poly(np.asarray(x, np.float64), sr_to // g, sr_from // g)


def dc_block(x: np.ndarray, sr: int, fc: float = 20.0) -> np.ndarray:
    """Remove DC and subsonic rumble: an offset in the source would otherwise be copied into
    the bed (Path A) or into the noise PSD's DC bin (Path B) and ride under the whole dub."""
    from scipy import signal

    if len(x) < 64:
        return x - np.mean(x)
    sos = signal.butter(2, fc, "high", fs=sr, output="sos")
    return signal.sosfiltfilt(sos, x - np.mean(x))


def prepare(x: np.ndarray, sr: int) -> np.ndarray:
    """Mono, DC-free float64: what every P6 path works on."""
    return dc_block(to_mono(x), sr)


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
    bed_sr: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Place ``bed`` under ``voice``: set its level relative to the voice's active
    level, then duck it by ``duck_db`` while the voice is speaking.

    ``sr`` is the voice's (= the deliverable's) rate; a bed at another rate
    (``bed_sr``) is resampled first, and stereo inputs are folded to mono.
    Returns ``(mix, bed_as_mixed)``. The bed is looped/trimmed to the voice length.
    """
    voice = to_mono(voice)
    bed = dc_block(resample(to_mono(bed), bed_sr or sr, sr), sr)
    bed = loop_to_length(bed, len(voice), sr)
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
