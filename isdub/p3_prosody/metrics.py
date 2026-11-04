"""Prosody-transfer metrics: how much of the lecturer's delivery survives the dub.

Source and dub differ in language and length, so contours are compared after
(a) linear time normalisation per sentence and (b) DTW alignment. Pitch is
always in semitones re each speaker's own median, so a different TTS voice
register is not penalised, only a different *shape*.

* ``f0_corr``        - Pearson r of time-normalised F0 contours (sentence mean)
* ``f0_corr_dtw``    - Pearson r along the DTW path (shape similarity allowing local timing shifts)
* ``f0_dtw_dist``    - mean per-step DTW distance of z-normalised contours (lower = closer)
* ``f0_corr_dtw_excess`` - ``f0_corr_dtw`` minus the same score against mismatched
                      sentences (null baseline); > 0 means the dub follows *this*
                      sentence's contour, not just generic declination
* ``range_ratio``    - dub / source semitone std: expressiveness retained (1.0 = same, <<1 = flat)
* ``dub_flatness_st``- dub semitone std; monotone TTS sits around 0.5-1 st
* ``energy_corr``    - Pearson r of time-normalised energy contours
* ``dub_emph_recall`` - fraction of target words that should carry stress and are prominent in the dub
"""
from __future__ import annotations

import numpy as np

from .analysis import ProsodyTrack, WordProsody

Span = tuple[float, float]


def _fill_voiced(x: np.ndarray) -> np.ndarray | None:
    ok = np.isfinite(x)
    if ok.sum() < 5:
        return None
    idx = np.arange(len(x))
    return np.interp(idx, idx[ok], x[ok])


def _resample(x: np.ndarray, n: int) -> np.ndarray:
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)


# A contour that moves less than this (semitones or dB) is treated as flat: its
# "shape" is measurement noise and correlating it would be meaningless.
MIN_STD = 0.1


def _pearson(a: np.ndarray, b: np.ndarray, min_std: float = 1e-9) -> float:
    if a.std() < min_std or b.std() < min_std:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _span(track: ProsodyTrack, span: Span | None) -> slice:
    return track.frames(*span) if span else slice(0, len(track.times))


def contour_pair(src: ProsodyTrack, dub: ProsodyTrack, src_span: Span | None = None, dub_span: Span | None = None,
                 n: int = 100, feature: str = "f0") -> tuple[np.ndarray, np.ndarray] | None:
    if feature == "f0":
        a = _fill_voiced(src.semitones()[_span(src, src_span)])
        b = _fill_voiced(dub.semitones()[_span(dub, dub_span)])
    else:
        a = src.energy_db[_span(src, src_span)]
        b = dub.energy_db[_span(dub, dub_span)]
        a, b = (a if len(a) >= 5 else None), (b if len(b) >= 5 else None)
    if a is None or b is None:
        return None
    return _resample(a, n), _resample(b, n)


def contour_correlation(src, dub, src_span=None, dub_span=None, n: int = 100, feature: str = "f0") -> float:
    pair = contour_pair(src, dub, src_span, dub_span, n, feature)
    return _pearson(*pair, min_std=MIN_STD) if pair else 0.0


def dtw(a: np.ndarray, b: np.ndarray, band: float = 0.2, constrained: bool = True) -> tuple[float, np.ndarray]:
    """Sakoe-Chiba banded DTW on 1-D sequences: (total cost, path as (i, j) rows).

    ``constrained`` uses the symmetric P=1 step pattern (Sakoe & Chiba 1978):
    local slope limited to [1/2, 2]. Unconstrained DTW can map one sample onto
    long runs of the other, piling peaks onto peaks, so that *unrelated* pitch
    contours reach r ~ 0.9 along the path (found by the P3 stress suite); the
    slope limit removes most of that inflation and still follows real tempo
    changes up to 2x. When the lengths differ by more than 2x the constrained
    path cannot exist and the unconstrained one is returned.

    Plain NumPy/Python on purpose: librosa's numba DTW costs seconds of JIT
    warm-up per process, more than the ~150x150 alignments done here.
    """
    if constrained:
        res = _dtw_p1(a, b, band)
        if res is not None:
            return res
    n, m = len(a), len(b)
    r = max(int(band * max(n, m)), abs(n - m) + 1)
    cost = np.abs(a[:, None] - b[None, :])
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        jc = round(i * m / n)
        lo, hi = max(1, jc - r), min(m, jc + r)
        row, prev = D[i], D[i - 1]
        for j in range(lo, hi + 1):
            row[j] = cost[i - 1, j - 1] + min(prev[j - 1], prev[j], row[j - 1])
    i, j, path = n, m, [(n - 1, m - 1)]
    while i > 1 or j > 1:
        steps = ((D[i - 1, j - 1], i - 1, j - 1), (D[i - 1, j], i - 1, j), (D[i, j - 1], i, j - 1))
        _, i, j = min(steps, key=lambda s: s[0])
        path.append((i - 1, j - 1))
    return float(D[n, m]), np.array(path[::-1])


def _dtw_p1(a: np.ndarray, b: np.ndarray, band: float) -> tuple[float, np.ndarray] | None:
    n, m = len(a), len(b)
    if not (n <= 2 * m - 1 and m <= 2 * n - 1):
        return None
    c = np.abs(a[:, None] - b[None, :])
    D = np.full((n + 1, m + 1), np.inf)
    step = np.zeros((n + 1, m + 1), np.int8)
    D[1, 1] = 2 * c[0, 0]
    r = max(int(band * max(n, m)), abs(n - m) + 1)
    for i in range(1, n + 1):
        jc = round(i * m / n)
        for j in range(max(1, jc - r), min(m, jc + r) + 1):
            if i == 1 and j == 1:
                continue
            here = c[i - 1, j - 1]
            best, k = D[i - 1, j - 1] + 2 * here, 0
            # Paths start at (1, 1), so every predecessor must lie at index >= 1.
            if i >= 2 and j >= 3:
                v = D[i - 1, j - 2] + 2 * c[i - 1, j - 2] + here  # via (i, j-1)
                if v < best:
                    best, k = v, 1
            if i >= 3 and j >= 2:
                v = D[i - 2, j - 1] + 2 * c[i - 2, j - 1] + here  # via (i-1, j)
                if v < best:
                    best, k = v, 2
            D[i, j], step[i, j] = best, k
    if not np.isfinite(D[n, m]):
        return None
    i, j, path = n, m, []
    while (i, j) != (1, 1):
        path.append((i - 1, j - 1))
        k = step[i, j]
        if k == 0:
            i, j = i - 1, j - 1
        elif k == 1:
            path.append((i - 1, j - 2))
            i, j = i - 1, j - 2
        else:
            path.append((i - 2, j - 1))
            i, j = i - 2, j - 1
    path.append((0, 0))
    return float(D[n, m]), np.array(path[::-1])


def dtw_contour(src, dub, src_span=None, dub_span=None, n: int = 150) -> tuple[float, float]:
    """(Pearson r along the DTW path, mean per-step distance) on z-normalised contours."""
    pair = contour_pair(src, dub, src_span, dub_span, n)
    if pair is None:
        return 0.0, float("nan")
    a, b = pair
    za = (a - a.mean()) / (a.std() + 1e-9)
    if b.std() < MIN_STD:
        return 0.0, float(np.mean(np.abs(za)))
    zb = (b - b.mean()) / b.std()
    total, wp = dtw(za, zb)
    return _pearson(za[wp[:, 0]], zb[wp[:, 1]]), total / len(wp)


def semitone_std(track: ProsodyTrack, span: Span | None = None) -> float:
    st = track.semitones()[_span(track, span)]
    v = st[np.isfinite(st)]
    return float(v.std()) if v.size > 5 else 0.0


def emphasis_recall(dub_words: list[WordProsody], expected: list[int], threshold: float = 0.5) -> float:
    """Share of expected stressed target words whose dub emphasis z-score exceeds ``threshold``."""
    if not expected:
        return float("nan")
    by_idx = {w.index: w for w in dub_words}
    hits = sum(1 for i in expected if i in by_idx and by_idx[i].emphasis >= threshold)
    return hits / len(expected)


def evaluate_dub(
    src: ProsodyTrack,
    dub: ProsodyTrack,
    pairs: list[tuple[Span, Span]] | None = None,
    *,
    dub_words: list[WordProsody] | None = None,
    expected_emphasis: list[int] | None = None,
) -> dict[str, float]:
    """All prosody-transfer metrics, averaged over sentence ``pairs`` (or whole files)."""
    pairs = pairs or [(None, None)]
    f0c, dtwc, dtwd, enc, ratios = [], [], [], [], []
    for s_span, d_span in pairs:
        f0c.append(contour_correlation(src, dub, s_span, d_span))
        r, d = dtw_contour(src, dub, s_span, d_span)
        dtwc.append(r)
        dtwd.append(d)
        enc.append(contour_correlation(src, dub, s_span, d_span, feature="energy"))
        s_std = semitone_std(src, s_span)
        if s_std > 0:
            ratios.append(semitone_std(dub, d_span) / s_std)
    out = {
        "f0_corr": float(np.mean(f0c)),
        "f0_corr_dtw": float(np.mean(dtwc)),
        "f0_dtw_dist": float(np.nanmean(dtwd)) if np.isfinite(dtwd).any() else float("nan"),
        "energy_corr": float(np.mean(enc)),
        "range_ratio": float(np.mean(ratios)) if ratios else float("nan"),
        "dub_flatness_st": semitone_std(dub),
    }
    if len(pairs) >= 3 and pairs[0][0] is not None:
        # Any two declining sentence contours correlate after warping, so a raw DTW r of
        # 0.7 says little. Compare each dub sentence with *other* source sentences: the
        # excess over that null is what this dub tracks of this particular sentence.
        null = []
        for k in range(1, min(3, len(pairs) - 1) + 1):
            for i in range(len(pairs)):
                null.append(dtw_contour(src, dub, pairs[i][0], pairs[(i + k) % len(pairs)][1])[0])
        out["f0_corr_dtw_null"] = float(np.mean(null))
        out["f0_corr_dtw_excess"] = out["f0_corr_dtw"] - out["f0_corr_dtw_null"]
    if dub_words is not None and expected_emphasis is not None:
        out["dub_emph_recall"] = emphasis_recall(dub_words, expected_emphasis)
    return out


def selection_scores(predicted: set[int], gold: set[int]) -> dict[str, float]:
    """Precision / recall / F1 of emphasised-word selection against gold indices."""
    tp = len(predicted & gold)
    p = tp / len(predicted) if predicted else 0.0
    r = tp / len(gold) if gold else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}
