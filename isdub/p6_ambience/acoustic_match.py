"""Put the dry dub in the lecturer's room: timbre EQ, matched reverb level, and a "same room?" score.

Path B used a fixed wet level (-8 dB) and left the TTS voice's studio timbre untouched.
Amazon's dubbing pipeline (Federico et al. 2020) and the survey's P6 recommendation 2
match both to the original recording. This module does that without learned models:

* **Timbre** - the long-term average speech spectrum (LTASS) of the lecturer vs the dub,
  smoothed to 1/3 octave; a linear-phase FIR moves the dub ``strength`` of the way
  towards the lecturer, clamped to +-``max_db`` (a lapel mic's low-cut and presence
  peak, not the lecturer's voice).
* **Reverb level** - after each speech offset the room's tail carries a characteristic
  share of the speech energy (``tail_ratio_db``). The wet level of the synthetic reverb
  is chosen so that the dub's tail ratio matches the lecturer's, instead of a fixed -8 dB.
* **Score** - ``match_report`` compares lecturer and processed dub on LTASS shape
  distance (dB), RT60 and tail ratio. Lower gaps mean the dub sounds recorded in the
  same room. This is the objective half of the survey's A/B "same room?" test.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

from ..core.audio import frame_rms
from ..core.types import Segment
from .common import detect_speech, speech_mask, to_mono

_BAND = (500.0, 4000.0)


def ltass(y: np.ndarray, sr: int, speech: list[Segment], n_fft: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """Long-term average spectrum (dB) of the speech regions, 1/3-octave smoothed."""
    y = to_mono(y).astype(np.float64)
    m = speech_mask(len(y), sr, speech)
    x = y[m] if m.sum() > n_fft * 4 else y
    f, p = signal.welch(x, sr, nperseg=n_fft)
    db = 10 * np.log10(p + 1e-20)
    out = np.empty_like(db)
    for i, fc in enumerate(f):
        lo, hi = fc / 2 ** (1 / 6), fc * 2 ** (1 / 6)
        sel = (f >= lo) & (f <= hi)
        out[i] = 10 * np.log10(np.mean(10 ** (db[sel] / 10))) if sel.any() else db[i]
    return f, out


def _content(db: np.ndarray, sel: np.ndarray, range_db: float) -> np.ndarray:
    return db >= db[sel].max() - range_db


def ltass_distance(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray],
                   fmin: float = 100.0, fmax: float = 7000.0, range_db: float = 40.0) -> float:
    """RMS difference of two LTASS curves after removing the level offset (shape only), dB.

    Only bins where both curves are within ``range_db`` of their own peak count: a bin
    where one signal has no speech at all (a band-limited TTS above its cut-off) is
    a bandwidth difference that no EQ can fix, and would dominate the score.
    """
    f, da = a
    db = np.interp(f, b[0], b[1])
    sel = (f >= fmin) & (f <= min(fmax, f[-1]))
    sel &= _content(da, sel, range_db) & _content(db, sel, range_db)
    if sel.sum() < 3:
        return float("nan")
    d = da[sel] - db[sel]
    return float(np.sqrt(np.mean((d - d.mean()) ** 2)))


def match_eq(dub: np.ndarray, sr: int, src: np.ndarray, src_speech: list[Segment],
             dub_speech: list[Segment] | None = None, *, strength: float = 0.7, max_db: float = 8.0,
             fmin: float = 80.0, fmax: float = 7000.0, taps: int = 1023) -> tuple[np.ndarray, np.ndarray]:
    """Dub filtered towards the lecturer's LTASS; returns (filtered dub, gain curve in dB on its own grid)."""
    dub = to_mono(dub).astype(np.float64)
    dub_speech = dub_speech if dub_speech is not None else detect_speech(dub.astype(np.float32), sr)
    fs_, ls = ltass(src, sr, src_speech)
    fd, ld = ltass(dub, sr, dub_speech)
    ld = np.interp(fs_, fd, ld)
    diff = ls - ld
    band = (fs_ >= fmin) & (fs_ <= min(fmax, sr / 2 - 1))
    band &= _content(ls, band, 40.0) & _content(ld, band, 40.0)  # never boost a band the dub does not have
    if band.sum() < 3:
        return dub.astype(np.float32), np.zeros_like(diff)
    diff -= np.median(diff[band])  # shape only: level is set by the mixer
    gain = np.clip(strength * diff, -max_db, max_db)
    gain[~band] = np.interp(fs_[~band], fs_[band], gain[band])  # hold the edge values outside the band
    grid = np.concatenate([[0.0], fs_[1:-1], [sr / 2]])
    h = signal.firwin2(taps, grid, 10 ** (np.concatenate([[gain[0]], gain[1:-1], [gain[-1]]]) / 20), fs=sr)
    out = signal.fftconvolve(dub, h)[taps // 2 : taps // 2 + len(dub)]
    return out.astype(np.float32), gain


def _offsets(env: np.ndarray, hop: float, speech: list[Segment]) -> list[int]:
    """Frame of each real speech offset: the last frame within 6 dB of the peak before the VAD end."""
    out = []
    for s in speech:
        e = int(s.end / hop)
        if e < 4 or e >= len(env) - 2:
            continue
        lo = max(0, e - int(0.4 / hop))
        top = env[lo : e + 1].max()
        out.append(lo + int(np.flatnonzero(env[lo : e + 1] >= top - 6.0)[-1]))
    return out


def tail_ratio_db(y: np.ndarray, sr: int, speech: list[Segment] | None = None, *, rt60: float = 0.5,
                  frame_ms: float = 5.0, delay_s: float = 0.03) -> float:
    """Median energy of the decay tail after speech offsets relative to the 150 ms before them, dB.

    The window starts ``delay_s`` after the offset (past the direct sound) and lasts
    ``clip(rt60 / 2, 0.08, 0.3)`` seconds. NaN when no usable offset exists.
    """
    y = to_mono(y).astype(np.float64)
    speech = speech if speech is not None else detect_speech(y.astype(np.float32), sr)
    hi = min(_BAND[1], 0.45 * sr)
    yb = signal.sosfiltfilt(signal.butter(4, [_BAND[0], hi], btype="band", fs=sr, output="sos"), y)
    r, hop = frame_rms(yb, sr, frame_ms)
    env = 20 * np.log10(r + 1e-12)
    pw = r**2
    win = float(np.clip(rt60 / 2, 0.08, 0.3))
    vals = []
    for a in _offsets(env, hop, speech):
        pre = pw[max(0, a - int(0.15 / hop)) : a + 1]
        t0, t1 = a + int(delay_s / hop), a + int((delay_s + win) / hop)
        if t1 >= len(pw) or not pre.size:
            continue
        vals.append(10 * np.log10(np.mean(pw[t0:t1]) / max(np.mean(pre), 1e-20)))
    return float(np.median(vals)) if vals else float("nan")


def fit_wet_db(dub: np.ndarray, sr: int, rt60: float, target_tail_db: float, *, seed: int = 0,
               grid: np.ndarray | None = None, dub_speech: list[Segment] | None = None) -> tuple[float, float]:
    """Wet level (dB) whose reverberated dub has the tail ratio closest to ``target_tail_db``.

    Returns (wet_db, achieved tail ratio). The search is a coarse grid; tail ratio rises
    monotonically with the wet level, so this is enough at 1 dB resolution.
    """
    from .path_b_room_tone import add_reverb

    grid = np.arange(-24.0, 1.0, 1.0) if grid is None else grid
    dub = to_mono(dub).astype(np.float32)
    dub_speech = dub_speech if dub_speech is not None else detect_speech(dub, sr)
    best = (float(grid[0]), float("nan"), float("inf"))
    for w in grid:
        t = tail_ratio_db(add_reverb(dub, sr, rt60, wet_db=float(w), seed=seed), sr, dub_speech, rt60=rt60)
        if np.isfinite(t) and abs(t - target_tail_db) < best[2]:
            best = (float(w), t, abs(t - target_tail_db))
    return best[0], best[1]


def match_report(src: np.ndarray, voice: np.ndarray, sr: int, src_speech: list[Segment],
                 voice_speech: list[Segment] | None = None) -> dict[str, float]:
    """How far the processed dub voice is from sounding like the lecturer's room."""
    from .path_b_room_tone import estimate_rt60, offset_t20_rt60

    voice = to_mono(voice).astype(np.float32)
    voice_speech = voice_speech if voice_speech is not None else detect_speech(voice, sr)

    def rt(y, sp):
        e = estimate_rt60(y, sr).rt60
        return e if np.isfinite(e) else offset_t20_rt60(y, sr, sp)

    rs, rv = rt(to_mono(src), src_speech), rt(voice, voice_speech)
    ref_rt = rs if np.isfinite(rs) else 0.5
    ts = tail_ratio_db(src, sr, src_speech, rt60=ref_rt)
    tv = tail_ratio_db(voice, sr, voice_speech, rt60=ref_rt)
    return {"ltass_dist_db": round(ltass_distance(ltass(src, sr, src_speech), ltass(voice, sr, voice_speech)), 3),
            "rt60_src": round(rs, 3), "rt60_dub": round(rv, 3),
            "rt60_gap": round(abs(rs - rv), 3) if np.isfinite(rs) and np.isfinite(rv) else float("nan"),
            "tail_src_db": round(ts, 2), "tail_dub_db": round(tv, 2),
            "tail_gap_db": round(abs(ts - tv), 2) if np.isfinite(ts) and np.isfinite(tv) else float("nan")}
