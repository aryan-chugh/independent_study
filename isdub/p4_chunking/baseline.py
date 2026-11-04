"""Baselines: the current production heuristic and two naive references.

* :func:`sentence_greedy` (production): from the current start, take the run
  of whole sentences whose duration is closest to ``target`` (30 s); a full
  stop is the proxy for a complete thought. A chunk that still exceeds
  ``max_dur`` (missing punctuation) is split at its longest inter-word pause,
  as the production pipeline does for long sentences.
* :func:`fixed_interval` - cut at the word nearest every ``target`` seconds.
* :func:`silence_greedy` - cut at the longest pause inside a [min, max] window
  around ``target``: "arbitrary acoustic silences" from the IS document.
"""
from __future__ import annotations

import numpy as np

from isdub.core.types import Word

from .common import chunk_duration, normalise_bounds, pauses_after, repair_timestamps, sentence_ends


def sentence_greedy(words: list[Word], target: float = 30.0, max_dur: float = 45.0) -> list[int]:
    n = len(words)
    if n == 0:
        return []
    words = repair_timestamps(words)
    ends = [e for e in sentence_ends(words) if e < n - 1] + [n - 1]
    bounds: list[int] = []
    pauses = pauses_after(words)
    s = 0
    while s < n:
        options = [e for e in ends if e >= s]
        e = min(options, key=lambda e: abs(chunk_duration(words, s, e) - target))
        bounds.extend(_split_long(words, s, e, max_dur, pauses))
        s = e + 1
    return normalise_bounds(bounds, n)


def _split_long(words: list[Word], s: int, e: int, max_dur: float, pauses: np.ndarray | None = None) -> list[int]:
    """Split [s, e] at its longest pause until every piece fits (iterative: a 50-minute
    unpunctuated transcript would otherwise exceed Python's recursion limit)."""
    p_all = pauses_after(words) if pauses is None else pauses
    out, stack = [], [(s, e)]
    while stack:
        a, b = stack.pop()
        if chunk_duration(words, a, b) <= max_dur or b - a < 1:
            out.append(b)
            continue
        cut = a + int(np.argmax(p_all[a:b]))
        stack.append((cut + 1, b))
        stack.append((a, cut))
    return sorted(out)


def fixed_interval(words: list[Word], target: float = 30.0) -> list[int]:
    if not words:
        return []
    words = repair_timestamps(words)
    t0 = words[0].start
    ends = np.array([w.end for w in words]) - t0
    bounds, k = [], 1
    while k * target < ends[-1]:
        bounds.append(int(np.argmin(np.abs(ends - k * target))))
        k += 1
    return normalise_bounds(bounds, len(words))


def silence_greedy(words: list[Word], target: float = 30.0, min_dur: float = 20.0, max_dur: float = 40.0) -> list[int]:
    n = len(words)
    if n == 0:
        return []
    words = repair_timestamps(words)
    p = pauses_after(words)
    bounds, s = [], 0
    while s < n - 1:
        if chunk_duration(words, s, n - 1) <= max_dur:
            break  # the rest fits in one chunk
        window, last_fit = [], s
        for i in range(s, n - 1):
            d = chunk_duration(words, s, i)
            if d > max_dur:
                break
            last_fit = i
            if d >= min_dur:
                window.append(i)
        # Nothing lands in [min, max] (a long gap follows): cut before the gap rather
        # than emit one oversized chunk for the rest of the lecture.
        cut = max(window, key=lambda i: p[i]) if window else last_fit
        bounds.append(cut)
        s = cut + 1
    return normalise_bounds(bounds, n)
