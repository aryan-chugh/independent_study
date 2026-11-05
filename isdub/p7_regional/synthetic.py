"""Parametric speech-like signals with *known* prosody, for ground-truth testing of P7.

Each synthetic "language" is a :class:`SynthProfile`: articulation rate, rhythm
alternation (-> nPVI), declination, boundary-tone probabilities, accent size, pause
statistics. The generator emits consonant-vowel syllables (noise burst + voiced
harmonic vowel through two formants) whose durations and F0 contour follow the
profile exactly, and returns the ground truth next to the waveform. That lets us
check that

* the feature extractor recovers rate / nPVI / declination / boundary tones,
* a fingerprint built from a synthetic corpus recovers the generating profile,
* a transplant moves a flat signal toward the right profile.

The profile names (``synA`` ...) are deliberately not real languages: nothing here
claims to describe how any community speaks.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.signal import lfilter

SR = 16000


@dataclass(frozen=True)
class SynthProfile:
    name: str
    art_rate: float = 5.5            # syllables / s while speaking
    npvi_v: float = 40.0             # rhythm alternation of vowel durations
    declination_st_s: float = -1.0   # F0 drift inside a phrase
    accent_std_st: float = 1.5       # syllable-level pitch accents
    final_probs: tuple = (0.1, 0.8, 0.1)   # P(rise), P(fall), P(level)
    final_rise_st: float = 3.0
    final_fall_st: float = -3.5
    final_lengthening: float = 1.4   # last vowel duration factor
    syll_per_phrase: tuple = (6, 12)
    pause_mean_s: float = 0.35
    n_phrases: tuple = (1, 3)


SYNTH_LANGS = {
    "synA": SynthProfile("synA", art_rate=6.2, npvi_v=30.0, declination_st_s=-1.0, accent_std_st=1.2,
                         final_probs=(0.1, 0.8, 0.1), final_lengthening=1.2, pause_mean_s=0.30),
    "synB": SynthProfile("synB", art_rate=4.8, npvi_v=62.0, declination_st_s=-3.0, accent_std_st=3.0,
                         final_probs=(0.65, 0.25, 0.1), final_lengthening=1.7, pause_mean_s=0.45),
    "synC": SynthProfile("synC", art_rate=7.0, npvi_v=45.0, declination_st_s=-0.3, accent_std_st=1.8,
                         final_probs=(0.2, 0.3, 0.5), final_lengthening=1.0, pause_mean_s=0.25),
    "synD": SynthProfile("synD", art_rate=5.4, npvi_v=22.0, declination_st_s=-2.0, accent_std_st=0.7,
                         final_probs=(0.05, 0.9, 0.05), final_lengthening=1.5, pause_mean_s=0.40),
}
# What a flat commercial TTS is assumed to produce: little pitch movement, even rhythm.
FLAT_TTS = SynthProfile("flat_tts", art_rate=5.5, npvi_v=38.0, declination_st_s=-0.2, accent_std_st=0.25,
                        final_probs=(0.0, 0.1, 0.9), final_lengthening=1.0, pause_mean_s=0.30, n_phrases=(2, 3))


@dataclass
class SynthClip:
    y: np.ndarray
    sr: int
    speaker: str
    profile: str
    truth: dict = field(default_factory=dict)


def _alternation_ratio(npvi: float) -> float:
    """Long/short ratio whose alternating sequence has the requested nPVI."""
    npvi = float(np.clip(npvi, 0.0, 120.0))
    return (200.0 + npvi) / (200.0 - npvi)


def synth_clip(profile: SynthProfile, *, base_f0: float = 120.0, seed: int = 0, speaker: str = "s0",
               formant_scale: float = 1.0, sr: int = SR, noise_db: float | None = None,
               h2_boost: float = 1.0, voicing: float = 1.0) -> SynthClip:
    """``h2_boost`` > 1 strengthens the 2nd harmonic and weakens the fundamental (an octave-error trap for F0
    trackers); ``voicing`` < 1 mixes noise into the vowels (breathy/whispered speech, 0 = fully unvoiced)."""
    rng = np.random.default_rng(seed)
    n_ph = int(rng.integers(profile.n_phrases[0], profile.n_phrases[1] + 1))
    rho = _alternation_ratio(profile.npvi_v)
    period = 1.0 / profile.art_rate
    segs: list[np.ndarray] = []
    voiced_f0: list[np.ndarray] = []
    truth = {"phrases": [], "v_durations": [], "syllables": 0, "final_classes": [], "pauses": [], "declination_st_s": []}
    t_cursor = 0.0
    classes = ["rise", "fall", "level"]
    for p in range(n_ph):
        n_syl = int(rng.integers(profile.syll_per_phrase[0], profile.syll_per_phrase[1] + 1))
        sign = 1 if rng.random() < 0.5 else -1
        v_dur, c_dur = [], []
        for k in range(n_syl):
            # alternate long/short vowels around the syllable's vowel share, with a little jitter
            v_mean = 0.55 * period
            long_v = v_mean * 2 * rho / (rho + 1)
            short_v = v_mean * 2 / (rho + 1)
            v = (long_v if (k + (sign > 0)) % 2 else short_v) * float(np.exp(rng.normal(0, 0.06)))
            c = 0.45 * period * float(np.exp(rng.normal(0, 0.12)))
            v_dur.append(v)
            c_dur.append(c)
        v_dur[-1] *= profile.final_lengthening
        cls = str(rng.choice(classes, p=np.asarray(profile.final_probs) / np.sum(profile.final_probs)))
        # sample-level timeline
        dur = float(sum(v_dur) + sum(c_dur))
        n = int(round(dur * sr))
        t = np.arange(n) / sr
        starts = np.concatenate([[0.0], np.cumsum(np.array(c_dur) + np.array(v_dur))[:-1]])
        centres = starts + np.array(c_dur) + np.array(v_dur) / 2
        accents = rng.normal(0, profile.accent_std_st, n_syl)
        st = np.interp(t, centres, accents) + profile.declination_st_s * t + rng.normal(0, 0.8)
        ramp_len = 0.25
        r = np.clip((t - (dur - ramp_len)) / ramp_len, 0, 1)
        delta = {"rise": profile.final_rise_st, "fall": profile.final_fall_st, "level": 0.0}[cls]
        st = st + delta * (0.5 - 0.5 * np.cos(np.pi * r))
        f0 = base_f0 * 2 ** (st / 12)
        voiced = np.zeros(n, bool)
        amp = np.zeros(n)
        for k in range(n_syl):
            a = int(round((starts[k] + c_dur[k]) * sr))
            b = min(n, int(round((starts[k] + c_dur[k] + v_dur[k]) * sr)))
            voiced[a:b] = True
            m = b - a
            if m > 16:
                ramp = min(m // 4, int(0.012 * sr))
                env = np.ones(m)
                env[:ramp] = 0.5 - 0.5 * np.cos(np.pi * np.arange(ramp) / ramp)
                env[-ramp:] = env[-ramp:][::-1] if False else 0.5 + 0.5 * np.cos(np.pi * np.arange(ramp) / ramp)
                amp[a:b] = env
        phase = 2 * np.pi * np.cumsum(f0) / sr
        h = int(min(30, (sr / 2 - 500) / np.max(f0)))
        src = sum(np.sin(k * phase) / (k ** 1.4) * ((h2_boost if k == 2 else 1.0) / (h2_boost if (k == 1 and h2_boost > 1) else 1.0))
                  for k in range(1, max(h, 2)))
        if voicing < 1.0:
            src = voicing * src / (np.std(src) + 1e-9) + (1 - voicing) * lfilter([1, -0.9], [1], rng.normal(0, 1, n))
        # two formants (resonators) shared by the phrase
        sig = src
        for fc, bw in ((600 * formant_scale, 90), (1500 * formant_scale, 120)):
            rr = np.exp(-np.pi * bw / sr)
            th = 2 * np.pi * fc / sr
            sig = lfilter([1 - rr], [1, -2 * rr * np.cos(th), rr * rr], sig)
        sig = sig / (np.max(np.abs(sig)) + 1e-9) * amp
        noise = rng.normal(0, 1, n)
        noise = lfilter([1, -0.95], [1], noise)  # tilt up: fricative-ish
        cons = (~voiced) * 0.06 * noise / (np.max(np.abs(noise)) + 1e-9) * 3.0
        # soften consonant edges with the same envelope smoothing
        k5 = int(0.004 * sr)
        cons = np.convolve(cons, np.ones(k5) / k5, mode="same")
        phrase_wav = 0.5 * sig + cons
        voiced_f0.append(f0[voiced])
        segs.append(phrase_wav)
        truth["phrases"].append((t_cursor, t_cursor + dur))
        truth["v_durations"].append(v_dur)
        truth["syllables"] += n_syl
        truth["final_classes"].append(cls)
        truth["declination_st_s"].append(profile.declination_st_s)
        t_cursor += dur
        if p < n_ph - 1:
            gap = max(0.2, float(rng.normal(profile.pause_mean_s, 0.05)))
            segs.append(np.zeros(int(gap * sr)))
            truth["pauses"].append(gap)
            t_cursor += gap
    lead = np.zeros(int(0.15 * sr))
    y = np.concatenate([lead] + segs + [lead])
    truth["phrases"] = [(a + 0.15, b + 0.15) for a, b in truth["phrases"]]
    speech_time = sum(b - a for a, b in truth["phrases"])
    truth["art_rate"] = truth["syllables"] / speech_time
    truth["npvi_v"] = _npvi_from_groups(truth["v_durations"])
    truth["profile"] = asdict(profile)
    truth["median_f0_hz"] = float(np.median(np.concatenate(voiced_f0))) if voiced_f0 else float(base_f0)
    if noise_db is not None:
        sigma = np.sqrt(np.mean(y ** 2) + 1e-12) * 10 ** (-noise_db / 20)
        y = y + rng.normal(0, sigma, len(y))
    return SynthClip(y.astype(np.float32), sr, speaker, profile.name, truth)


def _npvi_from_groups(groups: list[list[float]]) -> float:
    acc, n = 0.0, 0
    for d in groups:
        d = np.asarray(d, float)
        a, b = d[:-1], d[1:]
        acc += float(np.sum(np.abs(a - b) / ((a + b) / 2)))
        n += len(a)
    return 100 * acc / n if n else float("nan")


def synth_corpus(profile: SynthProfile, n_clips: int = 20, n_speakers: int = 6, seed: int = 0) -> list[SynthClip]:
    """``n_clips`` utterances spread over ``n_speakers`` speakers (alternating low / high voices)."""
    rng = np.random.default_rng(seed)
    speakers = []
    for i in range(n_speakers):
        female = i % 2 == 1
        speakers.append((f"{profile.name}_spk{i}", float(rng.uniform(175, 240) if female else rng.uniform(95, 140)),
                         float(rng.uniform(1.1, 1.25) if female else rng.uniform(0.9, 1.05))))
    out = []
    for k in range(n_clips):
        spk, f0, fs = speakers[k % n_speakers]
        out.append(synth_clip(profile, base_f0=f0, seed=int(rng.integers(1 << 30)), speaker=spk, formant_scale=fs))
    return out


def flat_tts_clip(seed: int = 0, base_f0: float = 120.0, **kw) -> SynthClip:
    return synth_clip(FLAT_TTS, base_f0=base_f0, seed=seed, speaker="flat_tts", **kw)
