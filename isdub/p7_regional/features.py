"""Training-free prosody measurement: F0, phrases, syllable nuclei, rhythm, boundary tones.

Everything here is classical signal processing (WORLD F0, energy envelopes, peak
picking), so a clip's "prosodic fingerprint" can be measured on any machine without
a model download. Pitch is expressed in semitones relative to the clip's own median
F0, which removes speaker register (gender, age) and leaves the *shape* of the
intonation.

Accuracy limits that matter for interpreting results
----------------------------------------------------
* ``V`` intervals are *sonorant voiced* stretches (voiced and within 20 dB of the
  clip's loud-speech level), not phoneme-labelled vowels: voiced consonants such as
  nasals and laterals are counted as ``V``. Rhythm metrics derived from them
  (``npvi_v``, ``percent_v``, ``delta_c``, ``varco_v``) are therefore *proxies*, good
  for comparing like with like (the same extractor on every corpus), not for
  quoting against phonetic-literature values. ``npvi_syl`` (inter-nucleus
  intervals) is the more robust companion.
* Syllable nuclei come from energy-envelope peaks (de Jong & Wempe 2009 style);
  expect a few percent of misses/insertions on clean read speech and more on
  noisy audio. ``tests/test_p7_regional.py`` measures the error on synthetic speech
  whose syllable count is known.
* Boundary-tone classes use a fixed +/-1 semitone threshold on the F0 movement at
  the end of a phrase; short phrases and creaky endings are dropped, not guessed.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FEATURE_VERSION = 4   # bump when feature definitions change (invalidates cached corpus records)
HOP_S = 0.005          # WORLD frame period
N_CONTOUR = 20         # points per phrase contour
FINAL_RISE_ST = 1.0    # boundary-tone thresholds (semitones)
FINAL_FALL_ST = -1.0
MIN_PAUSE_S = 0.15     # silences shorter than this stay inside a phrase
MIN_PHRASE_S = 0.35
F0_FLOOR, F0_CEIL = 60.0, 450.0
_EPS = 1e-9


# --------------------------------------------------------------------------- F0 / energy


def to_mono(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    return y.mean(axis=1) if y.ndim == 2 else y


def resample(y: np.ndarray, sr: int, target: int) -> np.ndarray:
    if sr == target:
        return y
    from math import gcd

    from scipy.signal import resample_poly

    g = gcd(int(sr), int(target))
    return resample_poly(y, target // g, sr // g)


def fix_octave_errors(f0: np.ndarray, win: int = 41, thresh_st: float = 7.0) -> np.ndarray:
    """Pull octave-jump outliers back toward the running median (+/-12 st shifts only)."""
    out = f0.copy()
    v = np.isfinite(out) & (out > 0)
    if v.sum() < 5:
        return out
    st = np.full_like(out, np.nan)
    st[v] = 12 * np.log2(out[v])
    idx = np.where(v)[0]
    vals = st[idx]
    k = min(win, len(vals) | 1)
    pad = np.pad(vals, (k // 2, k // 2), mode="edge")
    med = np.array([np.median(pad[i : i + k]) for i in range(len(vals))])
    dev = vals - med
    for shift in (12.0, -12.0):
        fix = (np.abs(dev) > thresh_st) & (np.abs(dev - shift) < np.abs(dev)) & (np.abs(dev - shift) < 0.85 * thresh_st)
        vals = np.where(fix, vals - shift, vals)
        dev = vals - med
    st[idx] = vals
    out[v] = 2 ** (st[v] / 12)
    return out


def extract_f0(y: np.ndarray, sr: int, method: str = "dio", floor: float = F0_FLOOR, ceil: float = F0_CEIL) -> np.ndarray:
    """F0 in Hz on a 5 ms grid; 0 where unvoiced. ``method``: ``dio`` (fast) or ``harvest`` (accurate)."""
    import pyworld as pw

    x = np.ascontiguousarray(y, dtype=np.float64)
    if method == "harvest":
        f0, t = pw.harvest(x, sr, f0_floor=floor, f0_ceil=ceil, frame_period=HOP_S * 1000)
    elif method == "dio":
        f0, t = pw.dio(x, sr, f0_floor=floor, f0_ceil=ceil, frame_period=HOP_S * 1000)
        f0 = pw.stonemask(x, f0, t, sr)
    else:
        raise ValueError(f"unknown F0 method {method!r}")
    f0 = np.where(f0 > 0, f0, 0.0)
    return fix_octave_errors(np.where(f0 > 0, f0, np.nan)).astype(np.float64)  # NaN = unvoiced


def frame_energy_db(y: np.ndarray, sr: int, n_frames: int, win_s: float = 0.025) -> np.ndarray:
    """RMS dB on the same 5 ms grid as the F0 track (centred windows)."""
    hop = HOP_S * sr
    win = max(8, int(win_s * sr))
    c = np.cumsum(np.concatenate([[0.0], np.asarray(y, dtype=np.float64) ** 2]))
    centres = (np.arange(n_frames) * hop).astype(int)
    a = np.clip(centres - win // 2, 0, len(y))
    b = np.clip(centres + win // 2, 0, len(y))
    rms = np.sqrt((c[b] - c[a]) / np.maximum(b - a, 1) + _EPS)
    return 20 * np.log10(rms + _EPS)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    if not mask.any():
        return []
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def _close_gaps(mask: np.ndarray, max_gap: int) -> np.ndarray:
    out = mask.copy()
    for a, b in _runs(~mask):
        if a > 0 and b < len(mask) and b - a <= max_gap:
            out[a:b] = True
    return out


def _drop_short(mask: np.ndarray, min_len: int) -> np.ndarray:
    out = mask.copy()
    for a, b in _runs(mask):
        if b - a < min_len:
            out[a:b] = False
    return out


# --------------------------------------------------------------------------- clip analysis


@dataclass
class ClipProsody:
    """Measured prosody of one clip. Frame arrays share a 5 ms grid."""

    sr: int
    duration_s: float
    f0_hz: np.ndarray                  # NaN where unvoiced
    energy_db: np.ndarray
    speech: np.ndarray                 # bool: above the silence threshold
    median_f0: float
    phrases: list[tuple[int, int]]     # frame spans separated by pauses >= MIN_PAUSE_S
    pauses_s: list[float]              # internal pause durations
    nuclei: np.ndarray                 # frame indices of syllable nuclei
    v_runs: list[tuple[int, int]]      # sonorant-voiced intervals
    c_runs: list[tuple[int, int]]      # in-phrase gaps between them
    phrase_shapes: list[np.ndarray] = field(default_factory=list)   # mean-removed, N_CONTOUR points (st)
    phrase_levels: list[float] = field(default_factory=list)        # phrase mean re clip median (st)
    phrase_spans: list[float] = field(default_factory=list)         # p95 - p5 of F0 inside the phrase (st)
    phrase_slopes: list[float] = field(default_factory=list)        # declination (st/s)
    final_deltas: list[float] = field(default_factory=list)         # F0 movement at phrase end (st)
    final_lengthening: list[float] = field(default_factory=list)    # last nucleus interval / phrase mean
    dynamism: float = float("nan")                                  # mean |frame-to-frame F0 change| in phrases (st)
    quality: dict = field(default_factory=dict)

    @property
    def voiced(self) -> np.ndarray:
        return np.isfinite(self.f0_hz)

    def semitones(self) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            return 12 * np.log2(self.f0_hz / self.median_f0)

    # --- scalar summaries -------------------------------------------------

    def final_tone_classes(self) -> list[str]:
        return ["rise" if d > FINAL_RISE_ST else "fall" if d < FINAL_FALL_ST else "level" for d in self.final_deltas]

    def features(self) -> dict[str, float]:
        """Scalar features of the clip; NaN when not measurable (e.g. no phrase long enough)."""
        st = self.semitones()
        sp_frames = np.concatenate([np.arange(a, b) for a, b in self.phrases]) if self.phrases else np.array([], int)
        voiced_in = st[sp_frames][np.isfinite(st[sp_frames])] if len(sp_frames) else np.array([])
        speech_time = len(sp_frames) * HOP_S
        span = (self.phrases[-1][1] - self.phrases[0][0]) * HOP_S if self.phrases else 0.0
        n_nuc = len(self.nuclei)
        v_d = np.array([b - a for a, b in self.v_runs], float) * HOP_S
        c_d = np.array([b - a for a, b in self.c_runs], float) * HOP_S
        f: dict[str, float] = {
            "f0_std_st": float(np.std(voiced_in)) if len(voiced_in) > 10 else np.nan,
            "f0_range_st": float(np.percentile(voiced_in, 95) - np.percentile(voiced_in, 5)) if len(voiced_in) > 10 else np.nan,
            "phrase_span_st": _nanmean(self.phrase_spans),
            "f0_dynamism_st": self.dynamism,
            "phrase_level_std_st": float(np.std(self.phrase_levels)) if len(self.phrase_levels) > 2 else np.nan,
            "declination_st_s": _nanmean(self.phrase_slopes),
            "final_delta_st": _nanmean(self.final_deltas),
            "final_rise": _share(self.final_tone_classes(), "rise"),
            "final_fall": _share(self.final_tone_classes(), "fall"),
            "final_level": _share(self.final_tone_classes(), "level"),
            "art_rate": n_nuc / speech_time if speech_time > 0.5 and n_nuc >= 3 else np.nan,
            "speech_rate": n_nuc / span if span > 0.5 and n_nuc >= 3 else np.nan,
            "pause_rate": len(self.pauses_s) / span if span > 0.5 else np.nan,
            "pause_mean_s": float(np.mean(self.pauses_s)) if self.pauses_s else np.nan,
            "final_lengthening": _nanmean(self.final_lengthening),
            "percent_v": 100 * v_d.sum() / (v_d.sum() + c_d.sum()) if len(v_d) and len(c_d) and (v_d.sum() + c_d.sum()) > 0 else np.nan,
            "delta_c_ms": 1000 * float(np.std(c_d)) if len(c_d) > 3 else np.nan,
            "varco_v": 100 * float(np.std(v_d) / np.mean(v_d)) if len(v_d) > 3 and np.mean(v_d) > 0 else np.nan,
            "npvi_v": npvi(_interval_groups(self.v_runs, self.phrases)),
            "npvi_syl": npvi(_nucleus_interval_groups(self.nuclei, self.phrases)),
        }
        return f


def _nanmean(x) -> float:
    a = np.asarray(x, dtype=float)
    a = a[np.isfinite(a)]
    return float(a.mean()) if len(a) else float("nan")


def _share(classes: list[str], label: str) -> float:
    return classes.count(label) / len(classes) if classes else float("nan")


def npvi(groups: list[np.ndarray]) -> float:
    """Normalised pairwise variability index (Grabe & Low 2002) over successive durations, per phrase."""
    acc, n = 0.0, 0
    for d in groups:
        d = np.asarray(d, float)
        if len(d) < 2:
            continue
        a, b = d[:-1], d[1:]
        acc += float(np.sum(np.abs(a - b) / ((a + b) / 2 + _EPS)))
        n += len(a)
    return 100 * acc / n if n else float("nan")


def _interval_groups(runs: list[tuple[int, int]], phrases: list[tuple[int, int]]) -> list[np.ndarray]:
    out = []
    for pa, pb in phrases:
        d = [b - a for a, b in runs if a >= pa and b <= pb + 1]
        if d:
            out.append(np.asarray(d, float) * HOP_S)
    return out


def _nucleus_interval_groups(nuclei: np.ndarray, phrases: list[tuple[int, int]]) -> list[np.ndarray]:
    out = []
    for pa, pb in phrases:
        n = nuclei[(nuclei >= pa) & (nuclei < pb)]
        if len(n) >= 3:
            out.append(np.diff(n) * HOP_S)
    return out


def analyse_clip(y: np.ndarray, sr: int, *, f0_method: str = "dio", analysis_sr: int = 16000) -> ClipProsody:
    """Measure one clip. ``y`` may be stereo and any sample rate; it is mixed down and resampled to 16 kHz."""
    y = to_mono(y)
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    y = resample(y, sr, analysis_sr)
    sr = analysis_sr
    dur = len(y) / sr
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if len(y) < int(0.2 * sr) or peak < 1e-5:
        n = max(1, int(dur / HOP_S))
        return ClipProsody(sr, dur, np.full(n, np.nan), np.full(n, -120.0), np.zeros(n, bool), 120.0, [], [],
                           np.array([], int), [], [], quality={"usable": False, "reason": "too short or silent"})
    y = y / max(peak, 1e-9) * 0.9
    f0 = extract_f0(y, sr, f0_method)
    n = len(f0)
    e = frame_energy_db(y, sr, n)
    ref = np.percentile(e, 98)
    floor = np.percentile(e, 10)
    thr = max(floor + 10.0, ref - 35.0)
    # A clip with no pauses (AGC'd / normalised) has floor ~ ref; floor + 10 dB would then lie above every
    # frame and the whole clip would be classed as non-speech, so never demand more than 12 dB below the peak.
    thr = min(thr, ref - 12.0)
    speech = _drop_short(_close_gaps(e > thr, int(0.05 / HOP_S)), int(0.08 / HOP_S))
    voiced = np.isfinite(f0) & speech
    f0 = np.where(voiced, f0, np.nan)
    median = float(np.nanmedian(f0)) if voiced.sum() > 10 else 120.0

    # phrases = speech runs separated by pauses of at least MIN_PAUSE_S
    phrase_mask = _close_gaps(speech, int(MIN_PAUSE_S / HOP_S))
    phrases = [(int(a), int(b)) for a, b in _runs(phrase_mask) if (b - a) * HOP_S >= MIN_PHRASE_S]
    pauses = []
    for (a0, b0), (a1, b1) in zip(phrases[:-1], phrases[1:]):
        pauses.append((a1 - b0) * HOP_S)

    # syllable nuclei: peaks of the smoothed mid-band envelope that fall on voiced speech
    from scipy.signal import find_peaks

    k = max(3, int(0.05 / HOP_S) | 1)
    env = np.convolve(e, np.ones(k) / k, mode="same")
    pk, _ = find_peaks(env, prominence=2.0, distance=max(2, int(0.06 / HOP_S)), height=thr + 6.0)
    near_voiced = np.convolve(voiced.astype(float), np.ones(7), mode="same") > 0
    nuclei = np.array([p for p in pk if near_voiced[p] and any(a <= p < b for a, b in phrases)], dtype=int)

    # sonorant-voiced (V) intervals and the gaps between them (C), inside phrases only
    speech_ref = np.percentile(e[speech], 90) if speech.any() else ref
    vmask = _close_gaps(voiced & (e > speech_ref - 20.0), 2)
    vmask = _drop_short(vmask, 3)
    v_runs = [(int(a), int(b)) for a, b in _runs(vmask)]
    c_runs = []
    for pa, pb in phrases:
        inside = [(a, b) for a, b in v_runs if a >= pa and b <= pb + 1]
        for (a0, b0), (a1, b1) in zip(inside[:-1], inside[1:]):
            if a1 > b0:
                c_runs.append((b0, a1))

    cp = ClipProsody(sr, dur, f0, e, speech, median, phrases, pauses, nuclei, v_runs, c_runs)
    _phrase_measures(cp)
    st_all = cp.semitones()
    steps = []
    for pa, pb in phrases:
        seg = st_all[pa:pb]
        ok = np.isfinite(seg[1:]) & np.isfinite(seg[:-1])
        steps.append(np.abs(np.diff(seg))[ok])
    steps = np.concatenate(steps) if steps else np.array([])
    cp.dynamism = float(np.mean(steps)) if len(steps) > 20 else float("nan")
    # Voiced speech is periodic at its F0; the "pitch" DIO reports on noise is not. Normalised
    # autocorrelation at the F0 lag, median over voiced frames: ~0.8+ for speech, ~0.2 for noise.
    periodicity = _periodicity(y, sr, f0)
    cp.quality = {"usable": bool(phrases) and int(voiced.sum()) >= 30 and not (np.isfinite(periodicity) and periodicity < 0.4),
                  "periodicity": periodicity, "voiced_fraction": float(voiced.sum() / max(speech.sum(), 1)),
                  "snr_db": float(np.percentile(e[speech], 75) - np.percentile(e[~speech], 50)) if (~speech).sum() > 10 and speech.any() else float("nan"),
                  "peak": peak, "n_phrases": len(phrases), "n_nuclei": int(len(nuclei))}
    return cp


def _periodicity(y: np.ndarray, sr: int, f0: np.ndarray, win_s: float = 0.03) -> float:
    """Median normalised autocorrelation of ``y`` at the F0 lag over voiced frames (NaN if none)."""
    vals = []
    half = int(win_s * sr / 2)
    for j in np.where(np.isfinite(f0) & (f0 > 0))[0][::2]:
        c = int(j * HOP_S * sr)
        lag = int(round(sr / f0[j]))
        a, b = c - half, c + half
        if a < 0 or b + lag > len(y):
            continue
        u, v = y[a:b], y[a + lag:b + lag]
        den = np.sqrt(np.dot(u, u) * np.dot(v, v)) + 1e-12
        vals.append(float(np.dot(u, v) / den))
    return float(np.median(vals)) if len(vals) >= 10 else float("nan")


def phrase_contour(st: np.ndarray, a: int, b: int, n_points: int = N_CONTOUR) -> tuple[np.ndarray | None, float]:
    """Resample the voiced F0 (semitones) of frames [a, b) to ``n_points``; unvoiced gaps are interpolated."""
    seg = st[a:b]
    v = np.isfinite(seg)
    if v.sum() < max(8, int(0.3 * len(seg))):
        return None, float("nan")
    x = np.arange(len(seg))
    filled = np.interp(x, x[v], seg[v])
    k = 5
    sm = np.convolve(np.pad(filled, (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid")
    pts = np.interp(np.linspace(0, len(sm) - 1, n_points), np.arange(len(sm)), sm)
    return pts, float(np.mean(seg[v]))


def _phrase_measures(cp: ClipProsody) -> None:
    st = cp.semitones()
    for pa, pb in cp.phrases:
        pts, level = phrase_contour(st, pa, pb)
        if pts is None:
            continue
        seg = st[pa:pb]
        v = np.isfinite(seg)
        cp.phrase_shapes.append(pts - pts.mean())
        cp.phrase_levels.append(level)
        cp.phrase_spans.append(float(np.percentile(seg[v], 95) - np.percentile(seg[v], 5)))
        dur = (pb - pa) * HOP_S
        # declination is fitted without the last 300 ms so the boundary tone (a separate
        # feature) cannot masquerade as a steeper or shallower drift
        body = v & (np.arange(len(seg)) < len(seg) - int(0.3 / HOP_S))
        if dur >= 1.1 and body.sum() > 20:
            t = np.arange(len(seg))[body] * HOP_S
            cp.phrase_slopes.append(float(np.polyfit(t, seg[body], 1)[0]))
        # boundary tone: last 150 ms of voiced F0 versus the 150-400 ms before it
        vi = np.where(v)[0]
        if dur >= 0.6 and len(vi) > 30:
            t_end = vi[-1]
            last = seg[(np.arange(len(seg)) > t_end - int(0.15 / HOP_S)) & (np.arange(len(seg)) <= t_end) & v]
            prev = seg[(np.arange(len(seg)) > t_end - int(0.40 / HOP_S)) & (np.arange(len(seg)) <= t_end - int(0.15 / HOP_S)) & v]
            if len(last) >= 8 and len(prev) >= 12:
                cp.final_deltas.append(float(np.mean(last) - np.mean(prev)))
        n = cp.nuclei[(cp.nuclei >= pa) & (cp.nuclei < pb)]
        if len(n) >= 5:
            d = np.diff(n) * HOP_S
            cp.final_lengthening.append(float(d[-1] / (np.mean(d[:-1]) + _EPS)))
