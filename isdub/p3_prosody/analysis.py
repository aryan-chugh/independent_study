"""Acoustic prosody analysis shared by every P3 path and by the metrics.

The source lecturer's prosody is described at three levels:

* frame level   - F0 (pYIN) and energy every ~10 ms (:class:`ProsodyTrack`);
* word level    - pitch peak, loudness, lengthening and preceding pause, fused
                  into one speaker-normalised *emphasis score* (:class:`WordProsody`);
* sentence level - pitch level/range, speaking rate and the final contour
                  (:class:`SentenceProsody`), which drive SSML ``<prosody>``.

All pitch values are in semitones relative to the speaker's median F0, so a
deep and a high voice with the same intonation produce the same numbers. That
normalisation is what lets features transfer from the English lecturer to a
TTS voice of a different register.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.text import english_syllables
from ..core.types import Word

# Function words rarely carry pedagogical emphasis; they can still be loud
# (sentence-initial "so") so they are excluded from the emphasised set.
STOPWORDS = frozenset(
    "a an the and or but if so of to in on at by for with from as is are was were be been being "
    "it its this that these those we you i he she they our your their my me us them do does did "
    "will would can could should shall may might must have has had not no yes then than there here "
    "what which who whom whose how why when where very just also into over under about up down out".split()
)


@dataclass
class ProsodyTrack:
    """Frame-level F0 (Hz, NaN when unvoiced) and energy (dB) on a common grid."""

    times: np.ndarray
    f0_hz: np.ndarray
    energy_db: np.ndarray
    hop_s: float
    median_f0: float

    @property
    def voiced(self) -> np.ndarray:
        return np.isfinite(self.f0_hz)

    def semitones(self, ref_hz: float | None = None) -> np.ndarray:
        """F0 in semitones re ``ref_hz`` (default: speaker median). NaN when unvoiced."""
        ref = ref_hz or self.median_f0
        with np.errstate(invalid="ignore", divide="ignore"):
            return 12.0 * np.log2(self.f0_hz / ref)

    def frames(self, start: float, end: float) -> slice:
        a = int(np.floor(start / self.hop_s))
        b = int(np.ceil(end / self.hop_s))
        return slice(max(a, 0), max(min(b, len(self.times)), max(a, 0)))


def extract_prosody(
    y: np.ndarray,
    sr: int,
    *,
    fmin: float = 65.0,
    fmax: float = 400.0,
    hop_s: float = 0.01,
    method: str = "pyin",
) -> ProsodyTrack:
    """F0 + RMS energy on a shared frame grid.

    ``method="pyin"`` (probabilistic YIN with HMM voicing) is the accurate
    default (note: the first call in a process pays a ~10 s numba JIT warm-up);
    ``"yin"`` (librosa) and ``"fastyin"`` (pure NumPy, no JIT) are much faster
    and gate voicing on energy instead, which is adequate for long-form
    screening and for tests.
    """
    hop = max(1, int(round(sr * hop_s)))
    # At least two periods of fmin must fit in a frame.
    frame = int(2 ** np.ceil(np.log2(max(2.2 * sr / fmin, 256))))
    y = np.asarray(y, dtype=np.float32)
    if method in ("pyin", "yin"):
        import librosa
    if method == "pyin":
        # 20 thresholds / 0.2 st resolution is ~5x faster than librosa's defaults and
        # indistinguishable at the semitone granularity prosody transfer works at.
        f0, voiced_flag, _ = librosa.pyin(y, fmin=fmin, fmax=fmax, sr=sr, frame_length=frame, hop_length=hop,
                                          n_thresholds=20, resolution=0.2)
        f0 = np.where(voiced_flag, f0, np.nan)
    elif method == "yin":
        f0 = librosa.yin(y, fmin=fmin, fmax=fmax, sr=sr, frame_length=frame, hop_length=hop)
    elif method == "fastyin":
        f0 = numpy_yin(y, sr, fmin=fmin, fmax=fmax, frame_length=frame, hop_length=hop)
    else:
        raise ValueError(f"unknown F0 method {method!r}")
    rms = _frame_rms(y, frame, hop)
    n = min(len(f0), len(rms))
    f0, rms = f0[:n].astype(np.float64), rms[:n]
    energy_db = 20 * np.log10(rms + 1e-8)
    if method in ("yin", "fastyin"):
        # YIN reports a pitch everywhere; keep frames that are loud enough to be speech.
        gate = min(np.percentile(energy_db, 10) + 15, energy_db.max() - 20)
        f0 = np.where(energy_db > gate, f0, np.nan)
    times = np.arange(n) * hop / sr
    voiced = np.isfinite(f0)
    median = float(np.nanmedian(f0)) if voiced.any() else 120.0
    return ProsodyTrack(times=times, f0_hz=f0, energy_db=energy_db, hop_s=hop / sr, median_f0=median)


def _frame_rms(y: np.ndarray, frame: int, hop: int) -> np.ndarray:
    """Centred frame RMS on the same grid as librosa (without importing it)."""
    pad = np.pad(y.astype(np.float64), frame // 2, mode="constant")
    n = 1 + (len(pad) - frame) // hop
    c = np.cumsum(np.concatenate([[0.0], pad**2]))
    starts = hop * np.arange(n)
    return np.sqrt((c[starts + frame] - c[starts]) / frame)


def numpy_yin(y: np.ndarray, sr: int, *, fmin: float = 65.0, fmax: float = 400.0, frame_length: int = 1024,
              hop_length: int = 160, threshold: float = 0.15) -> np.ndarray:
    """Vectorised YIN (de Cheveigne & Kawahara 2002) in plain NumPy.

    Frames are centred like librosa's so the grid matches ``feature.rms``.
    Unvoiced frames (no CMND dip below 0.35) are NaN.
    """
    min_lag = max(2, int(sr / fmax))
    max_lag = min(int(sr / fmin), frame_length // 2 - 1)
    w = frame_length - max_lag
    pad = np.pad(y.astype(np.float64), frame_length // 2, mode="reflect")
    n = 1 + (len(pad) - frame_length) // hop_length
    idx = np.arange(frame_length)[None, :] + hop_length * np.arange(n)[:, None]
    frames = pad[idx]
    nfft = 1 << int(np.ceil(np.log2(2 * frame_length)))
    head = np.zeros_like(frames)
    head[:, :w] = frames[:, :w]
    r = np.fft.irfft(np.conj(np.fft.rfft(head, nfft)) * np.fft.rfft(frames, nfft), nfft)[:, : max_lag + 1]
    sq = np.cumsum(np.pad(frames**2, ((0, 0), (1, 0))), axis=1)
    e0 = sq[:, w][:, None]
    lags = np.arange(max_lag + 1)
    etau = sq[:, lags + w] - sq[:, lags]
    d = np.maximum(e0 + etau - 2 * r, 0.0)
    cum = np.cumsum(d[:, 1:], axis=1)
    cmnd = np.ones_like(d)
    cmnd[:, 1:] = d[:, 1:] * lags[1:] / np.maximum(cum, 1e-12)
    search = cmnd[:, min_lag : max_lag + 1]
    below = search < threshold
    first = np.where(below.any(axis=1), below.argmax(axis=1), search.argmin(axis=1))
    # walk to the bottom of the first dip
    rows = np.arange(n)
    for _ in range(max_lag):
        nxt = np.minimum(first + 1, search.shape[1] - 1)
        step = search[rows, nxt] < search[rows, first]
        if not step.any():
            break
        first = np.where(step, nxt, first)
    tau = first + min_lag
    best = cmnd[rows, tau]
    lo, hi = cmnd[rows, np.maximum(tau - 1, 1)], cmnd[rows, np.minimum(tau + 1, max_lag)]
    denom = lo - 2 * best + hi
    shift = np.where(np.abs(denom) > 1e-12, 0.5 * (lo - hi) / denom, 0.0)
    f0 = sr / (tau + np.clip(shift, -1, 1))
    return np.where(best < 0.35, f0, np.nan)


# --------------------------------------------------------------------------- words


@dataclass
class WordProsody:
    word: Word
    index: int
    f0_mean_st: float
    f0_max_st: float
    energy_db: float
    duration_z: float = 0.0
    pause_before: float = 0.0
    emphasis: float = 0.0
    emphasised: bool = False

    @property
    def text(self) -> str:
        return self.word.text


def _z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    ok = np.isfinite(x)
    out = np.zeros_like(x)
    if ok.sum() < 2:
        return out
    mu, sd = x[ok].mean(), x[ok].std()
    out[ok] = (x[ok] - mu) / (sd if sd > 1e-9 else 1.0)
    return out


def clean_token(text: str) -> str:
    return "".join(c for c in text if c.isalnum() or c in "-'").lower()


def word_prosody(
    track: ProsodyTrack,
    words: list[Word],
    *,
    weights: tuple[float, float, float, float] = (0.4, 0.3, 0.2, 0.1),
    threshold: float = 1.0,
    max_fraction: float = 0.25,
) -> list[WordProsody]:
    """Per-word features and a fused emphasis score.

    ``weights`` combine z-scores of (pitch peak, loudness, per-syllable
    lengthening, preceding pause). A word is *emphasised* when its fused score
    is above ``threshold`` (in standard deviations of the fused score) and in
    the top ``max_fraction`` of words, and it is not a function word.
    """
    st = track.semitones()
    rows: list[WordProsody] = []
    per_syl = []
    for i, w in enumerate(words):
        sl = track.frames(w.start, w.end)
        seg = st[sl]
        voiced = seg[np.isfinite(seg)]
        en = track.energy_db[sl]
        rows.append(
            WordProsody(
                word=w,
                index=i,
                f0_mean_st=float(voiced.mean()) if voiced.size else np.nan,
                f0_max_st=float(np.percentile(voiced, 90)) if voiced.size else np.nan,
                energy_db=float(en.mean()) if en.size else np.nan,
                pause_before=max(0.0, w.start - words[i - 1].end) if i else 0.0,
            )
        )
        per_syl.append(w.duration / max(1, english_syllables(w.text) or 1))
    if not rows:
        return rows
    z_pitch = _z(np.array([r.f0_max_st for r in rows]))
    z_energy = _z(np.array([r.energy_db for r in rows]))
    z_dur = _z(np.log(np.maximum(per_syl, 1e-3)))
    pause = np.minimum(np.array([r.pause_before for r in rows]), 0.6) / 0.6
    wp, we, wd, wpa = weights
    fused = _z(wp * z_pitch + we * z_energy + wd * z_dur + wpa * pause * 2.0)
    cutoff = np.quantile(fused, 1 - max_fraction) if len(fused) > 1 else -np.inf
    for r, zd, s in zip(rows, z_dur, fused):
        r.duration_z = float(zd)
        r.emphasis = float(s)
        r.emphasised = bool(s >= threshold and s >= cutoff and clean_token(r.text) not in STOPWORDS)
    return rows


# --------------------------------------------------------------------------- sentences


@dataclass
class SentenceProsody:
    start: float
    end: float
    text: str
    words: list[WordProsody] = field(default_factory=list)
    pitch_mean_st: float = 0.0
    pitch_range_st: float = 0.0
    energy_db: float = 0.0
    rate_syl_s: float = 0.0
    final_slope_st_s: float = 0.0
    pause_after: float = 0.0

    @property
    def emphasised(self) -> list[WordProsody]:
        return [w for w in self.words if w.emphasised]

    @property
    def rising(self) -> bool:
        """Final rise of > 4 st/s over the last voiced 300 ms: a question or an engagement cue."""
        return self.final_slope_st_s > 4.0


def group_sentences(words: list[Word]) -> list[list[int]]:
    """Split word indices into sentences on terminal punctuation in the word text."""
    groups, cur = [], []
    for i, w in enumerate(words):
        cur.append(i)
        if w.text.rstrip().endswith((".", "?", "!", "।")):
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    return groups


def sentence_prosody(track: ProsodyTrack, wpros: list[WordProsody],
                     groups: list[list[int]] | None = None) -> list[SentenceProsody]:
    words = [w.word for w in wpros]
    groups = groups or group_sentences(words)
    st = track.semitones()
    out: list[SentenceProsody] = []
    for gi, g in enumerate(groups):
        ws = [wpros[i] for i in g]
        start, end = ws[0].word.start, ws[-1].word.end
        sl = track.frames(start, end)
        seg = st[sl]
        voiced_idx = np.flatnonzero(np.isfinite(seg))
        voiced = seg[voiced_idx]
        syl = sum(max(1, english_syllables(w.text)) for w in ws)
        speech_time = sum(w.word.duration for w in ws) or (end - start)
        slope = 0.0
        if voiced_idx.size >= 5:
            tail = voiced_idx[voiced_idx >= voiced_idx[-1] - int(0.3 / track.hop_s)]
            if tail.size >= 5:
                slope = float(np.polyfit(tail * track.hop_s, seg[tail], 1)[0])
        nxt = groups[gi + 1][0] if gi + 1 < len(groups) else None
        out.append(
            SentenceProsody(
                start=start,
                end=end,
                text=" ".join(w.text for w in ws),
                words=ws,
                pitch_mean_st=float(voiced.mean()) if voiced.size else 0.0,
                pitch_range_st=float(np.percentile(voiced, 90) - np.percentile(voiced, 10)) if voiced.size else 0.0,
                energy_db=float(np.mean(track.energy_db[sl])) if sl.stop > sl.start else 0.0,
                rate_syl_s=syl / max(speech_time, 1e-3),
                final_slope_st_s=slope,
                pause_after=max(0.0, wpros[nxt].word.start - end) if nxt is not None else 0.0,
            )
        )
    return out


@dataclass
class SpeakerBaseline:
    """Speaker-level averages that sentence values are expressed relative to."""

    rate_syl_s: float
    energy_db: float
    pitch_range_st: float
    median_f0: float

    @classmethod
    def from_sentences(cls, sents: list[SentenceProsody], track: ProsodyTrack) -> "SpeakerBaseline":
        w = np.array([max(s.end - s.start, 1e-3) for s in sents])
        return cls(
            rate_syl_s=float(np.average([s.rate_syl_s for s in sents], weights=w)) if sents else 4.5,
            energy_db=float(np.average([s.energy_db for s in sents], weights=w)) if sents else -20.0,
            pitch_range_st=float(np.average([s.pitch_range_st for s in sents], weights=w)) if sents else 4.0,
            median_f0=track.median_f0,
        )


def analyse(y: np.ndarray, sr: int, words: list[Word], *, method: str = "pyin",
            **word_kw) -> tuple[ProsodyTrack, list[SentenceProsody], SpeakerBaseline]:
    """One call: frame track, sentence prosody (with words) and speaker baseline."""
    track = extract_prosody(y, sr, method=method)
    wp = word_prosody(track, words, **word_kw)
    sents = sentence_prosody(track, wp)
    return track, sents, SpeakerBaseline.from_sentences(sents, track)
