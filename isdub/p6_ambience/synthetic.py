"""A synthetic 'classroom' with known room noise, reverb and speech regions."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

from ..core.types import Segment
from .path_b_room_tone import synth_ir


@dataclass
class Classroom:
    sr: int
    source: np.ndarray          # reverberant lecturer + room noise
    noise: np.ndarray           # the true ambience alone (room tone + chalk)
    speech: list[Segment]       # dry speech bursts (ground truth)
    rt60: float
    dub: np.ndarray             # dry dubbed voice, different timing


def pink_noise(n: int, rng: np.random.Generator, sr: int) -> np.ndarray:
    X = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / sr)
    X /= np.sqrt(np.maximum(f, 20.0))
    x = np.fft.irfft(X, n)
    return x / np.std(x)


def speechlike(dur: float, sr: int, rng: np.random.Generator, f0: float = 120.0) -> np.ndarray:
    """Harmonic voice with ~4 Hz syllable modulation and an abrupt (10 ms) offset."""
    n = int(dur * sr)
    t = np.arange(n) / sr
    f = f0 * 2 ** (rng.normal(0, 1) * np.sin(2 * np.pi * 0.8 * t) / 12)
    ph = 2 * np.pi * np.cumsum(f) / sr
    x = sum(np.sin(k * ph) / k for k in range(1, 25) if k * f0 < sr / 2 - 300)
    x = signal.sosfilt(signal.butter(2, [200, 3800], "band", fs=sr, output="sos"), x)
    syl = 0.55 + 0.45 * np.sin(2 * np.pi * rng.uniform(3.5, 5) * t) ** 2
    ramp = np.minimum(1, np.minimum(t, t[::-1]) / 0.01)
    return x / (np.abs(x).max() + 1e-9) * syl * ramp


def music_bed(n: int, rng: np.random.Generator, sr: int) -> np.ndarray:
    """Slow sustained chords: tonal, non-stationary 'ambience' (a lecture with music behind it)."""
    t = np.arange(n) / sr
    out = np.zeros(n)
    L = int(2.0 * sr)
    for a in range(0, n, L):
        sl = slice(a, min(n, a + L))
        root = 110 * 2 ** (rng.integers(0, 12) / 12)
        env = np.sin(np.pi * np.linspace(0, 1, sl.stop - sl.start)) ** 0.5
        for semis in (0, 4, 7):
            for h in range(1, 5):
                f = root * 2 ** (semis / 12) * h
                if f < sr / 2 - 200:
                    out[sl] += env * np.sin(2 * np.pi * f * t[sl]) / h
    return out / (np.std(out) + 1e-12)


def make_classroom(sr: int = 16000, seconds: float = 10.0, rt60: float = 0.6, noise_db: float = -50.0,
                   seed: int = 0, *, gap: tuple[float, float] = (0.7, 1.1), room_kind: str = "pink",
                   dub_seconds: float | None = None) -> Classroom:
    """``gap`` is the pause range between speech bursts ((0.02, 0.06) = wall-to-wall speech);
    ``room_kind="music"`` replaces room tone with chords; ``dub_seconds`` makes the dub longer/shorter."""
    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    dry = np.zeros(n)
    speech = []
    t = 0.6 if gap[0] > 0.1 else 0.1
    while t < seconds - (1.6 if gap[0] > 0.1 else 0.3):
        d = rng.uniform(0.8, 1.5)
        x = speechlike(d, sr, rng)
        i = int(t * sr)
        x = x[: max(0, n - i)]
        dry[i : i + len(x)] += 0.3 * x
        speech.append(Segment(t, t + len(x) / sr))
        t += d + rng.uniform(*gap)
    wet = signal.fftconvolve(dry, synth_ir(rt60, sr, seed=seed + 7, band_scale=None))[:n]
    wet *= np.sqrt(np.sum(dry**2) / max(np.sum(wet**2), 1e-12)) * 10 ** (-6 / 20)
    base = music_bed(n, rng, sr) if room_kind == "music" else pink_noise(n, rng, sr)
    room = base * 10 ** (noise_db / 20)
    room += 10 ** ((noise_db - 12) / 20) * np.sin(2 * np.pi * 50 * np.arange(n) / sr)  # mains hum
    # one chalk squeak in the first pause
    sq_t = speech[0].end + 0.4 if speech else 0.3
    i = int(sq_t * sr)
    L = min(int(0.08 * sr), max(0, n - i))
    tt = np.arange(L) / sr
    room[i : i + L] += 10 ** ((noise_db + 25) / 20) * np.sin(2 * np.pi * (2400 + 4000 * tt) * tt) * np.hanning(L)
    source = dry + wet + room
    # the dub: same voice model, different (longer) phrasing, completely dry
    dub_s = dub_seconds or seconds
    n_dub = int(dub_s * sr)
    dub = np.zeros(n_dub)
    t = 0.4
    while t < dub_s - 1.8:
        d = rng.uniform(1.0, 1.8)
        x = speechlike(d, sr, rng, f0=110)
        i = int(t * sr)
        x = x[: max(0, n_dub - i)]
        dub[i : i + len(x)] += 0.3 * x
        t += d + rng.uniform(0.3, 0.6)
    return Classroom(sr, source.astype(np.float32), room.astype(np.float32), speech, rt60, dub.astype(np.float32))
