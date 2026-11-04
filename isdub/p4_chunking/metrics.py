"""Chunking metrics.

* clean_cut_rate - share of internal cuts within ``tol`` words of a true
  sentence end (boundary precision; recall is meaningless when only every
  ~10th sentence end should become a cut).
* mid_clause_split_rate - share of internal cuts that cut a dependency arc in
  the parse of the *gold-punctuated* transcript: the IS document's failure
  ("splits a single grammatical clause in half").
* duration stats - mean / std / |mean - target| / share within [20, 40] s.
* detection P/R/F1 - for score-based detectors (Path B), sentence-end
  detection against every gold end.
* cut P/R/F1 vs the oracle - cuts compared with the best chunking that is
  achievable using only true sentence ends under the same duration limits.
* constraint violations - chunks longer than ``max_dur`` / shorter than
  ``min_dur`` (final chunk exempt) and structurally invalid boundary lists.
"""
from __future__ import annotations

import numpy as np

from isdub.core.types import Word

from .common import chunk_duration


def _near(i: int, gold: np.ndarray, tol: int) -> bool:
    return bool(len(gold)) and int(np.min(np.abs(gold - i))) <= tol


def clean_cut_rate(bounds: list[int], gold_ends: list[int], tol: int = 1) -> float:
    cuts = bounds[:-1]
    g = np.asarray(gold_ends)
    return float(np.mean([_near(b, g, tol) for b in cuts])) if cuts else 1.0


def mid_clause_split_rate(bounds: list[int], gold_crossing: np.ndarray) -> float:
    cuts = bounds[:-1]
    return float(np.mean([gold_crossing[b] > 0 for b in cuts])) if cuts else 0.0


def chunk_durations(words: list[Word], bounds: list[int]) -> np.ndarray:
    durs, s = [], 0
    for b in bounds:
        durs.append(chunk_duration(words, s, b))
        s = b + 1
    return np.asarray(durs, dtype=float)


def constraint_violations(words: list[Word], bounds: list[int], min_dur: float, max_dur: float,
                          eps: float = 0.01) -> dict[str, int]:
    """Hard-constraint audit. The final chunk may be short (the lecture just ends)."""
    n = len(words)
    valid = (not n and not bounds) or (bool(bounds) and bounds[0] >= 0 and bounds[-1] == n - 1
                                       and all(a < b for a, b in zip(bounds, bounds[1:])))
    if not valid or not n:
        return {"invalid_bounds": int(not valid), "too_long": 0, "too_short": 0}
    d = chunk_durations(words, bounds)
    starts = [0] + [b + 1 for b in bounds[:-1]]
    # A single word longer than max_dur cannot be cut; do not count it against the chunker.
    single = np.array([b == s for s, b in zip(starts, bounds)])
    # A short chunk is forced when even one more word would break max_dur (a long gap follows).
    forced = np.array([b + 1 < n and chunk_duration(words, s, b + 1) > max_dur for s, b in zip(starts, bounds)])
    return {"invalid_bounds": 0,
            "too_long": int(np.sum((d > max_dur + eps) & ~single)),
            "too_short": int(np.sum((d[:-1] < min_dur - eps) & ~forced[:-1]))}


def oracle_bounds(words: list[Word], gold_ends: list[int], *, target: float, min_dur: float,
                  max_dur: float) -> list[int]:
    """Best achievable chunking: the DP restricted to true sentence ends at zero cost."""
    from .dp import segment_dp

    return segment_dp(words, [e for e in gold_ends if e < len(words) - 1], np.zeros(len(words)),
                      target=target, min_dur=min_dur, max_dur=max_dur)


def cut_f1(bounds: list[int], ref: list[int], tol: int = 1) -> dict[str, float]:
    """Internal cuts vs a reference cut set (e.g. :func:`oracle_bounds`), +-tol words."""
    p, g = np.asarray(bounds[:-1]), np.asarray(ref[:-1])
    if not len(p) and not len(g):
        return {"cut_precision": 1.0, "cut_recall": 1.0, "cut_f1": 1.0}
    prec = float(np.mean([_near(i, g, tol) for i in p])) if len(p) else 0.0
    rec = float(np.mean([_near(i, p, tol) for i in g])) if len(g) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"cut_precision": round(prec, 3), "cut_recall": round(rec, 3), "cut_f1": round(f1, 3)}


def duration_stats(words: list[Word], bounds: list[int], target: float = 30.0,
                   band: tuple[float, float] = (20.0, 40.0)) -> dict[str, float]:
    d = chunk_durations(words, bounds)
    if not len(d):
        return {"n_chunks": 0, "dur_mean": 0.0, "dur_std": 0.0, "dur_abs_err": 0.0, "pct_in_band": 0.0,
                "dur_max": 0.0}
    return {
        "n_chunks": int(len(d)),
        "dur_mean": round(float(d.mean()), 2),
        "dur_std": round(float(d.std()), 2),
        "dur_abs_err": round(abs(float(d.mean()) - target), 2),
        "pct_in_band": round(float(np.mean((d >= band[0]) & (d <= band[1]))), 3),
        "dur_max": round(float(d.max()), 2),
    }


def detection_prf(pred_ends: list[int], gold_ends: list[int], tol: int = 1) -> dict[str, float]:
    p, g = np.asarray(pred_ends), np.asarray(gold_ends)
    tp_p = sum(_near(i, g, tol) for i in p)
    tp_g = sum(_near(i, p, tol) for i in g)
    prec = tp_p / len(p) if len(p) else 0.0
    rec = tp_g / len(g) if len(g) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"det_precision": round(prec, 3), "det_recall": round(rec, 3), "det_f1": round(f1, 3)}


def evaluate(words: list[Word], bounds: list[int], gold_ends: list[int], gold_crossing: np.ndarray | None,
             target: float = 30.0, tol: int = 1) -> dict[str, float]:
    m = {"clean_cut_rate": round(clean_cut_rate(bounds, gold_ends, tol), 3)}
    if gold_crossing is not None:
        m["mid_clause_split_rate"] = round(mid_clause_split_rate(bounds, gold_crossing), 3)
    m.update(duration_stats(words, bounds, target))
    return m
