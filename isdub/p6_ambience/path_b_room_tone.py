"""P6 Path B - generative room tone and matched reverberation.

Instead of reusing the recording, measure the room and re-create it:

1. **noise floor** - median STFT power over non-speech frames (median, so a
   chalk squeak does not colour the estimate) -> spectrally shaped noise with a
   slow random amplitude drift so it does not sound like a static hiss;
2. **RT60** - blind estimate from free decays after speech offsets: on a
   500-4000 Hz band envelope, find runs that fall steadily by >= 15 dB and fit
   a line from -3 dB down to just above the noise floor (a T10-T30 measured
   on the speech itself);
3. **reverb** - a synthetic exponentially decaying noise impulse response with
   that RT60 (slower decay in the lows, faster in the highs, a short
   pre-delay) is convolved with the dry dub and blended in.

The dry TTS then sits in the same room as the lecturer instead of in a vocal booth.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

from ..core.audio import frame_rms
from ..core.types import Segment
from .common import detect_speech, mix_under, rms, source_snr_db, speech_mask


@dataclass
class NoiseProfile:
    freqs: np.ndarray
    psd: np.ndarray
    rms: float
    sr: int


def noise_profile(y: np.ndarray, sr: int, speech: list[Segment] | None = None, n_fft: int = 1024,
                  tail_s: float = 0.3) -> NoiseProfile:
    y = np.asarray(y, np.float64)
    speech = speech if speech is not None else detect_speech(y.astype(np.float32), sr)
    m = speech_mask(len(y), sr, speech, 0.05, tail_s)
    f, _, Z = signal.stft(y, sr, nperseg=n_fft, noverlap=n_fft // 2, boundary=None, padded=False)
    hop = n_fft // 2
    centres = np.arange(Z.shape[1]) * hop + n_fft // 2
    quiet = ~m[np.minimum(centres, len(m) - 1)]
    P = np.abs(Z) ** 2
    if quiet.sum() < 4:  # wall-to-wall speech: quietest 10% of frames
        e = P.sum(axis=0)
        quiet = e <= np.percentile(e, 10)
    psd = np.median(P[:, quiet], axis=1)
    level = rms(y[~m]) if (~m).sum() > n_fft else float(np.sqrt(np.mean(y**2)) * 0.1)
    return NoiseProfile(f, psd, level, sr)


def synth_room_tone(profile: NoiseProfile, n: int, *, seed: int = 0, mod_depth: float = 0.12,
                    mod_rates: tuple[float, float] = (0.1, 0.5)) -> np.ndarray:
    """``n`` samples of noise with the profile's spectrum and level."""
    rng = np.random.default_rng(seed)
    X = np.fft.rfft(rng.standard_normal(n))
    fb = np.fft.rfftfreq(n, 1 / profile.sr)
    X *= np.sqrt(np.interp(fb, profile.freqs, profile.psd))
    x = np.fft.irfft(X, n)
    t = np.arange(n) / profile.sr
    drift = np.ones(n)
    for _ in range(2):
        rate = rng.uniform(*mod_rates)
        drift += mod_depth / 2 * np.sin(2 * np.pi * rate * t + rng.uniform(0, 2 * np.pi))
    x *= drift
    return (x * profile.rms / max(rms(x), 1e-12)).astype(np.float32)


@dataclass
class RT60Estimate:
    rt60: float
    n_decays: int
    values: np.ndarray


def estimate_rt60(y: np.ndarray, sr: int, *, band: tuple[float, float] = (500.0, 4000.0), frame_ms: float = 10.0,
                  min_drop_db: float = 15.0, min_fit_db: float = 10.0, min_r2: float = 0.95,
                  percentile: float = 50.0) -> RT60Estimate:
    """Blind RT60 from free decays in running speech (see module docstring).

    Speech envelopes can never fall faster than the room lets them, so slow
    "decays" are gradual speech, not reverberation; requiring a steady fall of
    ``min_drop_db`` with a near-perfect linear fit over at least ``min_fit_db``
    (a T10 when the lecture's SNR allows no more) keeps mostly free decays.
    """
    hi = min(band[1], 0.45 * sr)
    sos = signal.butter(4, [band[0], hi], btype="band", fs=sr, output="sos")
    yb = signal.sosfiltfilt(sos, np.asarray(y, np.float64))
    r, hop = frame_rms(yb, sr, frame_ms)
    # Smooth in the power domain (~50 ms): a noise-like reverb tail fluctuates by
    # several dB frame to frame, which would break up the decay runs.
    env = 10 * np.log10(np.convolve(r**2, np.ones(5) / 5, mode="same") + 1e-20)
    floor = np.percentile(env, 5)
    vals = []
    i = 0
    n = len(env)
    while i < n - 1:
        j = i
        while j + 1 < n and env[j + 1] < env[j] + 0.5:
            j += 1
        top = env[i]
        if j - i >= 10 and top - env[j] >= min_drop_db:
            lo_lim = max(top - 35.0, floor + 5.0)
            seg = np.arange(i, j + 1)
            sel = seg[(env[seg] <= top - 3) & (env[seg] >= lo_lim)]
            if sel.size >= 6 and env[sel[0]] - env[sel[-1]] >= min_fit_db:
                t = sel * hop
                slope, icpt = np.polyfit(t, env[sel], 1)
                pred = slope * t + icpt
                ss = np.sum((env[sel] - env[sel].mean()) ** 2)
                r2 = 1 - np.sum((env[sel] - pred) ** 2) / max(ss, 1e-12)
                if slope < 0 and r2 >= min_r2:
                    vals.append(-60.0 / slope)
        i = j + 1
    v = np.clip(np.array(vals), 0.1, 3.0)
    return RT60Estimate(float(np.percentile(v, percentile)) if v.size else float("nan"), int(v.size), v)


def synth_ir(rt60: float, sr: int, *, seed: int = 0, predelay_ms: float = 8.0,
             band_scale: tuple[float, float, float] | None = (1.25, 1.0, 0.7)) -> np.ndarray:
    """Reverberant tail (no direct path), unit energy.

    With ``band_scale`` the low (<500 Hz), mid and high (>2 kHz) bands decay with
    RT60 x 1.25 / 1.0 / 0.7, the usual shape of a furnished lecture room.
    """
    rng = np.random.default_rng(seed)
    n = int(sr * (predelay_ms / 1000 + 1.2 * rt60))
    t = np.arange(n) / sr
    pre = int(predelay_ms / 1000 * sr)
    if band_scale is None:
        ir = rng.standard_normal(n) * np.exp(-6.908 * t / rt60)
    else:
        ir = np.zeros(n)
        filt = [signal.butter(4, 500, "low", fs=sr, output="sos"),
                signal.butter(4, [500, 2000], "band", fs=sr, output="sos"),
                signal.butter(4, min(2000, 0.45 * sr), "high", fs=sr, output="sos")]
        for sos, k in zip(filt, band_scale):
            ir += signal.sosfilt(sos, rng.standard_normal(n)) * np.exp(-6.908 * t / (rt60 * k))
    ir[:pre] = 0.0
    if pre < n:
        ir[pre:] *= np.minimum(1.0, np.arange(n - pre) / max(1, int(0.002 * sr)))  # soft onset
    return ir / (np.sqrt(np.sum(ir**2)) + 1e-12)


def add_reverb(dry: np.ndarray, sr: int, rt60: float, *, wet_db: float = -8.0, seed: int = 0) -> np.ndarray:
    """Dry + reverberant tail at ``wet_db`` relative to the dry energy (same length as dry)."""
    dry = np.asarray(dry, np.float64)
    wet = signal.fftconvolve(dry, synth_ir(rt60, sr, seed=seed))[: len(dry)]
    wet *= rms(dry) / max(rms(wet), 1e-12) * 10 ** (wet_db / 20)
    return (dry + wet).astype(np.float32)


@dataclass
class RoomToneResult:
    mix: np.ndarray
    bed: np.ndarray             # as mixed: levelled and ducked
    raw_bed: np.ndarray         # generated room tone at the source's own level
    wet_voice: np.ndarray
    rt60: RT60Estimate
    profile: NoiseProfile
    bed_level_db: float


def room_tone_ambience(source: np.ndarray, sr: int, dub: np.ndarray, *, speech: list[Segment] | None = None,
                       wet_db: float = -8.0, bed_level_db: float | None = None, duck_db: float = 3.0,
                       default_rt60: float = 0.5, seed: int = 0) -> RoomToneResult:
    """Full Path B: measure the lecture room, re-create it around the dry dub."""
    speech = speech if speech is not None else detect_speech(np.asarray(source, np.float32), sr)
    prof = noise_profile(source, sr, speech)
    rt = estimate_rt60(source, sr)
    rt60 = rt.rt60 if np.isfinite(rt.rt60) else default_rt60
    wet = add_reverb(dub, sr, rt60, wet_db=wet_db, seed=seed)
    bed = synth_room_tone(prof, len(dub), seed=seed)
    level = -source_snr_db(source, sr, speech) if bed_level_db is None else bed_level_db
    mix, bed_mixed = mix_under(wet, bed, sr, bed_level_db=level, duck_db=duck_db)
    return RoomToneResult(mix, bed_mixed, bed, wet, rt, prof, level)
