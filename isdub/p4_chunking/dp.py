"""Globally optimal segmentation by dynamic programming.

Greedy chunkers commit to a boundary before seeing what comes after it, so
one awkward early cut forces bad cuts downstream. Here the whole lecture is
segmented at once, minimising

    sum over chunks  w_dur * ((dur - target) / target)^2 + chunk_cost(s, e)
  + sum over cuts    boundary_cost[i]

subject to ``min_dur <= dur <= max_dur`` (the final chunk may be shorter).
Complexity is O(C * W) for C candidate cuts and W candidates per max-length
window: milliseconds for a 50-minute lecture.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from isdub.core.types import Word

from .common import repair_timestamps


def segment_dp(
    words: list[Word],
    candidates: list[int] | np.ndarray,
    boundary_cost: np.ndarray,
    *,
    target: float = 30.0,
    min_dur: float = 8.0,
    max_dur: float = 45.0,
    w_dur: float = 1.0,
    chunk_cost: Callable[[np.ndarray, int], np.ndarray] | None = None,
) -> list[int]:
    """Return boundaries (word indices, last = n-1). Relaxes constraints if infeasible.

    ``chunk_cost(starts, e)`` is vectorised: it gets an array of chunk start
    word indices and the end word index, and returns one cost per start.
    """
    n = len(words)
    if n == 0:
        return []
    words = repair_timestamps(words)  # the binary searches below need sorted times
    for cands, mx in ((candidates, max_dur), (range(n - 1), max_dur), (range(n - 1), float("inf"))):
        res = _solve(words, cands, boundary_cost, target, min_dur, mx, w_dur, chunk_cost)
        if res is not None:
            return res
    raise RuntimeError("unreachable: unconstrained DP is always feasible")


def _solve(words, candidates, boundary_cost, target, min_dur, max_dur, w_dur, chunk_cost) -> list[int] | None:
    n = len(words)
    pos = np.array(sorted({int(c) for c in candidates if 0 <= c < n - 1}) + [n - 1])
    # Predecessor m (0..j): m = 0 means "chunk starts at word 0", else "chunk starts after pos[m-1]".
    s_word = np.concatenate([[0], pos[:-1] + 1])
    s_time = np.array([words[i].start for i in s_word])
    ends = np.array([words[p].end for p in pos])
    best = np.full(len(pos), np.inf)
    back = np.full(len(pos), -1, dtype=int)
    for j, pj in enumerate(pos):
        last = j == len(pos) - 1
        m_lo = int(np.searchsorted(s_time, ends[j] - max_dur, side="left")) if np.isfinite(max_dur) else 0
        m = np.arange(m_lo, j + 1)
        if not len(m):
            continue
        dur = ends[j] - s_time[m]
        prev = np.where(m == 0, 0.0, best[np.maximum(m - 1, 0)])
        c = prev + w_dur * ((dur - target) / target) ** 2
        short = dur < min_dur
        if last:
            c = c + w_dur * short  # a stub tail is allowed, but not free
        else:
            c = np.where(short, np.inf, c) + float(boundary_cost[pj])
        if chunk_cost is not None:
            c = c + chunk_cost(s_word[m], int(pj))
        k = int(np.argmin(c))
        if np.isfinite(c[k]):
            best[j], back[j] = c[k], m[k]
    if not np.isfinite(best[-1]):
        return None
    out, j = [], len(pos) - 1
    while True:
        out.append(int(pos[j]))
        m = back[j]
        if m == 0:
            break
        j = m - 1
    return sorted(out)
