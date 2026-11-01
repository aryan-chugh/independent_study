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

from .common import chunk_duration, normalise_bounds, pauses_after, sentence_ends


def sentence_greedy(words: list[Word], target: float = 30.0, max_dur: float = 45.0) -> list[int]:
    n = len(words)
    ends = [e for e in sentence_ends(words) if e < n - 1] + [n - 1]
    bounds: list[int] = []
    s = 0
    while s < n:
        options = [e for e in ends if e >= s]
        e = min(options, key=lambda e: abs(chunk_duration(words, s, e) - target))
        bounds.extend(_split_long(words, s, e, max_dur))
        s = e + 1
    return normalise_bounds(bounds, n)


def _split_long(words: list[Word], s: int, e: int, max_dur: float) -> list[int]:
    """Recursively split [s, e] at its longest pause until every piece fits."""
    if chunk_duration(words, s, e) <= max_dur or e - s < 1:
        return [e]
    p = pauses_after(words)[s:e]
    cut = s + int(np.argmax(p))
    return _split_long(words, s, cut, max_dur) + _split_long(words, cut + 1, e, max_dur)


def fixed_interval(words: list[Word], target: float = 30.0) -> list[int]:
    t0 = words[0].start
    ends = np.array([w.end for w in words]) - t0
    bounds, k = [], 1
    while k * target < ends[-1]:
        bounds.append(int(np.argmin(np.abs(ends - k * target))))
        k += 1
    return normalise_bounds(bounds, len(words))


def silence_greedy(words: list[Word], target: float = 30.0, min_dur: float = 20.0, max_dur: float = 40.0) -> list[int]:
    n = len(words)
    p = pauses_after(words)
    bounds, s = [], 0
    while s < n - 1:
        window = [i for i in range(s, n - 1) if min_dur <= chunk_duration(words, s, i) <= max_dur]
        if not window:
            break
        cut = max(window, key=lambda i: p[i])
        bounds.append(cut)
        s = cut + 1
    return normalise_bounds(bounds, n)
