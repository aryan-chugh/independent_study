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
from .common import detect_speech, mix_under, prepare, resample, rms, source_snr_db, speech_mask, to_mono


@dataclass
class NoiseProfile:
    freqs: np.ndarray
    psd: np.ndarray
    rms: float
    sr: int
    method: str = "pauses"


# Minimum statistics (Martin 2001): per frequency, the low quantile of the
# time-smoothed periodogram follows the noise floor even while someone talks,
# because speech energy at any one frequency comes and goes between syllables.
_MS_SMOOTH = 5
_MS_Q = 5.0


def _min_stats(P: np.ndarray) -> np.ndarray:
    k = min(_MS_SMOOTH, P.shape[1])
    S = signal.lfilter(np.ones(k) / k, [1.0], P, axis=1)[:, k - 1 :] if P.shape[1] >= k else P
    return np.percentile(S, _MS_Q, axis=1)


def noise_profile(y: np.ndarray, sr: int, speech: list[Segment] | None = None, n_fft: int = 1024,
                  tail_s: float = 0.3, min_pause_s: float = 1.0) -> NoiseProfile:
    """Noise-floor spectrum and level of the room.

    With at least ``min_pause_s`` of pauses the median spectrum of the pauses is
    used. Wall-to-wall speech used to fall back to the quietest 10% of frames,
    which are inter-syllable dips still full of voice and reverb (the stress suite
    measured an 8 dB spectral-shape error); minimum statistics over all frames is
    used instead, with its level calibrated by applying the same statistic to
    noise of the estimated shape.
    """
    y = prepare(y, sr)
    n_fft = int(min(n_fft, 2 ** np.floor(np.log2(max(len(y), 64)))))
    speech = speech if speech is not None else detect_speech(y.astype(np.float32), sr)
    m = speech_mask(len(y), sr, speech, 0.05, tail_s)
    f, _, Z = signal.stft(y, sr, nperseg=n_fft, noverlap=n_fft // 2, boundary=None, padded=False)
    hop = n_fft // 2
    centres = np.arange(Z.shape[1]) * hop + n_fft // 2
    quiet = ~m[np.minimum(centres, len(m) - 1)]
    P = np.abs(Z) ** 2
    if (~m).sum() >= min_pause_s * sr and quiet.sum() >= 4:
        return NoiseProfile(f, np.median(P[:, quiet], axis=1), rms(y[~m]), sr, "pauses")
    psd = _min_stats(P)
    # Calibrate the level: the same statistic on unit-RMS noise of this shape.
    probe = synth_room_tone(NoiseProfile(f, psd, 1.0, sr), max(len(y), 4 * n_fft), seed=123, mod_depth=0.0)
    _, _, Zp = signal.stft(probe, sr, nperseg=n_fft, noverlap=n_fft // 2, boundary=None, padded=False)
    ratio = np.median(psd[1:] / np.maximum(_min_stats(np.abs(Zp) ** 2)[1:], 1e-30))
    return NoiseProfile(f, psd, float(np.sqrt(ratio)), sr, "minimum-statistics")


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
    yb = signal.sosfiltfilt(sos, to_mono(y))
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


def offset_t20_rt60(y: np.ndarray, sr: int, speech: list[Segment], *, band: tuple[float, float] = (500.0, 4000.0),
                    frame_ms: float = 5.0, max_s: float = 1.0) -> float:
    """RT60 = 3 x the median time the band envelope takes to fall 20 dB after a speech offset.

    The fallback for rooms too dry for :func:`estimate_rt60` (a 0.1 s room decays in
    ~30 ms, shorter than the 100 ms run it requires). Without it the old code
    assumed 0.5 s and put a hall reverb on a dry studio recording. NaN when no
    offset falls 20 dB within ``max_s`` (wall-to-wall speech, music).
    """
    hi = min(band[1], 0.45 * sr)
    yb = signal.sosfiltfilt(signal.butter(4, [band[0], hi], btype="band", fs=sr, output="sos"), y)
    r, hop = frame_rms(yb, sr, frame_ms)
    env = 20 * np.log10(r + 1e-12)
    t20 = []
    for s in speech:
        e = int(s.end / hop)
        if e < 4 or e >= len(env) - 2:
            continue
        # VAD ends lag the real offset by its hangover (~0.1-0.2 s, longer than a dry
        # room's whole decay), so find the offset itself: the last frame within 6 dB
        # of the loudest point in the 0.4 s before the VAD end.
        lo = max(0, e - int(0.4 / hop))
        top = env[lo : e + 1].max()
        a = lo + int(np.flatnonzero(env[lo : e + 1] >= top - 6.0)[-1])
        tail = env[a : min(len(env), a + int(max_s / hop))]
        below = np.flatnonzero(tail <= top - 20.0)
        if below.size:
            t20.append((below[0] + 1) * hop)
    return float(3 * np.median(t20)) if t20 else float("nan")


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
    raw_bed: np.ndarray         # generated room tone at the source's own level (dub rate)
    wet_voice: np.ndarray
    rt60: RT60Estimate
    profile: NoiseProfile
    bed_level_db: float
    rt60_used: float = 0.0      # what the reverb was built with (0 = no reverb added)
    rt60_source: str = ""       # "decays" | "offsets" | "default"
    wet_db_used: float = float("nan")
    matched: bool = False       # timbre EQ + tail-matched wet level applied


def room_tone_ambience(source: np.ndarray, sr: int, dub: np.ndarray, *, speech: list[Segment] | None = None,
                       wet_db: float = -8.0, bed_level_db: float | None = None, duck_db: float = 3.0,
                       default_rt60: float = 0.5, dry_rt60: float = 0.15, seed: int = 0,
                       dub_sr: int | None = None, match: bool = False) -> RoomToneResult:
    """Full Path B: measure the lecture room, re-create it around the dry dub.

    ``source`` and ``dub`` may be stereo and may have different rates (``dub_sr``);
    the result is at the dub's rate. RT60 comes from free decays, else from
    offset T20s, else ``default_rt60``; a room measured below ``dry_rt60`` gets no
    reverb at all. ``match=True`` also EQs the dub towards the lecturer's long-term
    spectrum and picks the wet level that reproduces the lecturer's decay-tail ratio
    (:mod:`acoustic_match`) instead of using ``wet_db``.
    """
    dub_sr = dub_sr or sr
    src = prepare(source, sr)
    dub = to_mono(dub)
    speech = speech if speech is not None else detect_speech(src.astype(np.float32), sr)
    prof = noise_profile(src, sr, speech)
    rt = estimate_rt60(src, sr)
    if np.isfinite(rt.rt60):
        rt60, how = rt.rt60, "decays"
    else:
        t = offset_t20_rt60(src, sr, speech)
        rt60, how = (t, "offsets") if np.isfinite(t) else (default_rt60, "default")
    if match:
        from .acoustic_match import fit_wet_db, match_eq, tail_ratio_db

        src_d = resample(src, sr, dub_sr) if dub_sr != sr else src  # speech segments are in seconds: unchanged
        dub = match_eq(dub, dub_sr, src_d, speech)[0]
        if rt60 >= dry_rt60:
            target = tail_ratio_db(src, sr, speech, rt60=rt60)
            if np.isfinite(target):
                wet_db = fit_wet_db(dub, dub_sr, rt60, target, seed=seed)[0]
    wet = dub.astype(np.float32) if rt60 < dry_rt60 else add_reverb(dub, dub_sr, rt60, wet_db=wet_db, seed=seed)
    n_src = int(np.ceil(len(dub) * sr / dub_sr)) + 1
    bed = resample(synth_room_tone(prof, n_src, seed=seed), sr, dub_sr)[: len(dub)]
    bed = np.pad(bed, (0, len(dub) - len(bed)))
    level = -source_snr_db(src, sr, speech) if bed_level_db is None else bed_level_db
    mix, bed_mixed = mix_under(wet, bed, dub_sr, bed_level_db=level, duck_db=duck_db)
    return RoomToneResult(mix, bed_mixed, bed.astype(np.float32), wet, rt, prof, level,
                          0.0 if rt60 < dry_rt60 else float(rt60), how,
                          float("nan") if rt60 < dry_rt60 else float(wet_db), match)
