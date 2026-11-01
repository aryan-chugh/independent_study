"""P6 metrics: does the bed sound like the room, and is the lecturer gone from it?

* ``lsd_db``        - log-spectral distance between the reference ambience and
                      the bed (Welch PSDs, 60 Hz - 8 kHz); ``lsd_shape_db`` ignores
                      the overall level difference
* ``leak_db``       - bed power inside source-speech regions vs. outside; ~0 dB
                      means no lecturer voice in the bed, +10 dB or more is audible
* ``leak_env_corr`` - correlation of bed and source envelopes inside speech regions
* ``mix_snr_db``    - dub active level vs. bed level in the final mix
* ``rt60_err``      - |estimated - true| RT60 in seconds (synthetic only)
"""
from __future__ import annotations

import numpy as np
from scipy import signal

from ..core.audio import frame_rms
from .common import active_rms, rms, speech_mask


def log_spectral_distance(ref: np.ndarray, est: np.ndarray, sr: int, *, n_fft: int = 1024,
                          fmin: float = 60.0, fmax: float = 8000.0) -> tuple[float, float]:
    """(absolute LSD, level-normalised LSD) in dB."""
    f, p1 = signal.welch(np.asarray(ref, np.float64), sr, nperseg=n_fft)
    _, p2 = signal.welch(np.asarray(est, np.float64), sr, nperseg=n_fft)
    band = (f >= fmin) & (f <= min(fmax, sr / 2))
    d = 10 * np.log10(p1[band] + 1e-20) - 10 * np.log10(p2[band] + 1e-20)
    return float(np.sqrt(np.mean(d**2))), float(np.sqrt(np.mean((d - d.mean()) ** 2)))


def leakage(bed: np.ndarray, source: np.ndarray, sr: int, speech, tail_s: float = 0.3) -> dict[str, float]:
    n = min(len(bed), len(source))
    bed, source = np.asarray(bed[:n], np.float64), np.asarray(source[:n], np.float64)
    m = speech_mask(n, sr, speech, post_s=tail_s)
    core = speech_mask(n, sr, speech)
    out = {"leak_db": float("nan"), "leak_env_corr": float("nan")}
    if m.any() and (~m).any():
        out["leak_db"] = float(20 * np.log10(rms(bed[m]) / rms(bed[~m])))
    rb, hop = frame_rms(bed, sr, 20.0)
    rs, _ = frame_rms(source, sr, 20.0)
    idx = np.minimum((np.arange(len(rb)) * hop * sr).astype(int), n - 1)
    sel = core[idx]
    if sel.sum() > 5:
        a, b = 20 * np.log10(rb[sel]), 20 * np.log10(rs[sel])
        out["leak_env_corr"] = float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-6 and b.std() > 1e-6 else 0.0
    return out


def mix_snr_db(voice: np.ndarray, bed: np.ndarray, sr: int) -> float:
    return float(20 * np.log10(active_rms(voice, sr) / max(rms(bed), 1e-12)))


def evaluate_bed(bed: np.ndarray, sr: int, *, reference: np.ndarray, source: np.ndarray, speech,
                 voice: np.ndarray | None = None) -> dict[str, float]:
    lsd, lsd_shape = log_spectral_distance(reference, bed, sr)
    out = {"lsd_db": lsd, "lsd_shape_db": lsd_shape, **leakage(bed, source, sr, speech)}
    if voice is not None:
        out["mix_snr_db"] = mix_snr_db(voice, bed, sr)
    return out
