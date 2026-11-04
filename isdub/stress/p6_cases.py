"""P6 stress cases: classrooms built to break ambience extraction and room re-creation.

Every case keeps the true ambience (``noise``), the true speech regions and the true
RT60, so beds can be scored against what the room really sounded like:

wall-to-wall speech (no pause to learn room tone from), loud HVAC hum, very
reverberant halls, a dry studio, an overdriven (clipped) recording, music instead
of room tone, stereo input, source/dub sample-rate mismatches, a 2.5 s clip, a dub
twice as long as the source, a DC offset; plus an RT60 sweep for the blind estimator.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import resample_poly

from ..core.types import Segment
from ..p6_ambience.synthetic import Classroom, make_classroom


@dataclass
class P6Case:
    name: str
    tags: tuple[str, ...]
    source: np.ndarray          # may be 2-D (stereo) or at a different rate than the dub
    sr: int                     # source sample rate
    dub: np.ndarray
    dub_sr: int
    noise: np.ndarray           # true ambience, mono, at ``sr``
    speech: list[Segment]
    rt60: float
    expect: dict = field(default_factory=dict)


def _resample(x: np.ndarray, a: int, b: int) -> np.ndarray:
    from math import gcd

    if a == b:
        return x
    g = gcd(a, b)
    return resample_poly(np.asarray(x, np.float64), b // g, a // g).astype(np.float32)


def _from_room(name, tags, room: Classroom, **expect) -> P6Case:
    return P6Case(name, tags, room.source, room.sr, room.dub, room.sr, room.noise, room.speech, room.rt60, expect)


def hum(n: int, sr: int, level_db: float) -> np.ndarray:
    t = np.arange(n) / sr
    x = sum(np.sin(2 * np.pi * 50 * k * t + k) / k ** 0.7 for k in range(1, 9) if 50 * k < sr / 2)
    return (x / np.std(x) * 10 ** (level_db / 20)).astype(np.float32)


def stress_cases(quick: bool = False, sr: int = 16000) -> list[P6Case]:
    out = [_from_room("reference", ("reference",), make_classroom(sr=sr, seed=0))]
    out.append(_from_room("continuous-speech", ("no-silence",),
                          make_classroom(sr=sr, seconds=10, gap=(0.02, 0.06), seed=1), no_pause=True))
    room = make_classroom(sr=sr, seed=2)
    h = hum(len(room.source), sr, -38.0)  # 12 dB above the -50 dB room tone
    out.append(P6Case("hvac-hum", ("tonal",), room.source + h, sr, room.dub, sr, room.noise + h, room.speech, room.rt60))
    for rt in ((1.6,) if quick else (1.2, 2.0)):
        out.append(_from_room(f"reverberant-{rt}s", ("reverb",), make_classroom(sr=sr, seconds=16, rt60=rt, seed=3)))
    out.append(_from_room("dry-studio", ("reverb", "dry"), make_classroom(sr=sr, rt60=0.1, seed=4), dry=True))
    room = make_classroom(sr=sr, seed=5)
    gain = 6.0
    clipped = np.clip(room.source * gain, -1.0, 1.0).astype(np.float32)
    out.append(P6Case("clipped-source", ("overdriven",), clipped, sr, room.dub, sr, room.noise * gain, room.speech,
                      room.rt60, {"clipped_input": True}))
    out.append(_from_room("music-ambience", ("non-stationary",), make_classroom(sr=sr, seed=6, room_kind="music",
                                                                                 noise_db=-35.0)))
    room = make_classroom(sr=sr, seed=7)
    stereo = np.stack([room.source, 0.8 * np.roll(room.source, 12)], axis=1)  # (n, 2), soundfile layout
    out.append(P6Case("stereo-source", ("format",), stereo, sr, room.dub, sr, room.noise, room.speech, room.rt60))
    rates = [(8000, 16000), (44100, 16000)] if quick else [(8000, 16000), (44100, 16000), (48000, 44100), (16000, 48000)]
    for s_sr, d_sr in rates:
        room = make_classroom(sr=s_sr, seed=8)
        out.append(P6Case(f"rate-src{s_sr}-dub{d_sr}", ("format", "sample-rate"), room.source, s_sr,
                          _resample(room.dub, s_sr, d_sr), d_sr, room.noise, room.speech, room.rt60))
    out.append(_from_room("short-2.5s", ("short",), make_classroom(sr=sr, seconds=2.5, seed=9)))
    out.append(_from_room("dub-2x-longer", ("length",), make_classroom(sr=sr, seconds=8, seed=10, dub_seconds=16)))
    room = make_classroom(sr=sr, seed=11)
    out.append(P6Case("dc-offset", ("dc",), room.source + 0.05, sr, room.dub, sr, room.noise, room.speech, room.rt60,
                      {"dc": True}))
    return out


def rt60_sweep(quick: bool = False, sr: int = 16000) -> list[P6Case]:
    rts = (0.3, 0.8, 1.6) if quick else (0.2, 0.3, 0.5, 0.8, 1.2, 1.6, 2.0)
    seeds = (0,) if quick else (0, 1)
    return [_from_room(f"rt60-{rt}-s{sd}", ("rt60-sweep",), make_classroom(sr=sr, seconds=16, rt60=rt, seed=40 + sd))
            for rt in rts for sd in seeds]
