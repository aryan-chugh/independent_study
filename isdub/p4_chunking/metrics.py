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


def duration_stats(words: list[Word], bounds: list[int], target: float = 30.0,
                   band: tuple[float, float] = (20.0, 40.0)) -> dict[str, float]:
    durs, s = [], 0
    for b in bounds:
        durs.append(chunk_duration(words, s, b))
        s = b + 1
    d = np.asarray(durs)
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
