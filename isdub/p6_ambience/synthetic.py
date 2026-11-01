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


def make_classroom(sr: int = 16000, seconds: float = 10.0, rt60: float = 0.6, noise_db: float = -50.0,
                   seed: int = 0) -> Classroom:
    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    dry = np.zeros(n)
    speech = []
    t = 0.6
    while t < seconds - 1.6:
        d = rng.uniform(0.8, 1.5)
        x = speechlike(d, sr, rng)
        i = int(t * sr)
        dry[i : i + len(x)] += 0.3 * x
        speech.append(Segment(t, t + d))
        t += d + rng.uniform(0.7, 1.1)
    wet = signal.fftconvolve(dry, synth_ir(rt60, sr, seed=seed + 7, band_scale=None))[:n]
    wet *= np.sqrt(np.sum(dry**2) / max(np.sum(wet**2), 1e-12)) * 10 ** (-6 / 20)
    room = pink_noise(n, rng, sr) * 10 ** (noise_db / 20)
    room += 10 ** ((noise_db - 12) / 20) * np.sin(2 * np.pi * 50 * np.arange(n) / sr)  # mains hum
    # one chalk squeak in the first pause
    sq_t = speech[0].end + 0.4
    i = int(sq_t * sr)
    L = int(0.08 * sr)
    tt = np.arange(L) / sr
    room[i : i + L] += 10 ** ((noise_db + 25) / 20) * np.sin(2 * np.pi * (2400 + 4000 * tt) * tt) * np.hanning(L)
    source = dry + wet + room
    # the dub: same voice model, different (longer) phrasing, completely dry
    dub = np.zeros(n)
    t = 0.4
    while t < seconds - 1.8:
        d = rng.uniform(1.0, 1.8)
        x = speechlike(d, sr, rng, f0=110)
        i = int(t * sr)
        dub[i : i + len(x)] += 0.3 * x
        t += d + rng.uniform(0.3, 0.6)
    return Classroom(sr, source.astype(np.float32), room.astype(np.float32), speech, rt60, dub.astype(np.float32))
