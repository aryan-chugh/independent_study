"""Slide segmentation: scene changes + perceptual-hash de-duplication.

Lecture slides are static for tens of seconds, so all three P5 paths work on
*slide intervals* and only analyse one keyframe per interval. Changes are found
on small 128-px grey thumbnails (a 50-minute lecture at 5 samples/s fits in
~140 MB) as the *fraction of pixels that change by more than 20 grey levels*,
with an adaptive threshold ``max(min_thr, median + k * MAD)``. A slide change
rewrites a few percent of the pixels; a moving pointer or small lecturer motion
rewrites far fewer, and sensor/compression noise rewrites none.

Revisited slides are merged in two steps: a 256-bit dHash as a cheap
prefilter, confirmed by the same changed-pixel test on the thumbnails. A plain
64-bit dHash alone is not enough for slides: two text-only slides with the same
template and left-aligned lines hash almost identically.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.video import iter_frames, probe


@dataclass
class SlideInterval:
    start: int          # first frame (inclusive)
    end: int            # last frame (exclusive)
    keyframe: int       # most stable frame inside the interval
    slide_id: int = -1  # same id for revisits of an identical slide


@dataclass
class SlideTrack:
    intervals: list[SlideInterval]
    fps: float
    n_frames: int
    hashes: dict[int, int] = field(default_factory=dict)  # slide_id -> dHash

    @property
    def n_unique(self) -> int:
        return len({iv.slide_id for iv in self.intervals})

    @property
    def change_frames(self) -> list[int]:
        return [iv.start for iv in self.intervals[1:]]


def dhash(img: np.ndarray, size: int = 8) -> int:
    """Difference hash (Krawetz): 64-bit gradient signature, robust to noise/compression."""
    import cv2

    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    s = cv2.resize(g, (size + 1, size), interpolation=cv2.INTER_AREA).astype(np.int16)
    bits = (s[:, 1:] > s[:, :-1]).flatten()
    return int(sum(1 << i for i, b in enumerate(bits) if b))


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def detect_slides(video: str, *, sample_fps: float = 5.0, k_mad: float = 8.0, min_thr: float = 0.01,
                  min_len_s: float = 1.0, hash_thr: int = 40, thumb: int = 128) -> SlideTrack:
    info = probe(video)
    step = max(1, int(round(info.fps / sample_fps)))
    idx, thumbs = [], []
    for i, f in iter_frames(video, step=step, max_side=thumb, gray=True):
        idx.append(i)
        thumbs.append(f.astype(np.int16))
    if not thumbs:
        return SlideTrack([], info.fps, info.n_frames)
    d = np.array([0.0] + [float(np.mean(np.abs(b - a) > 20)) for a, b in zip(thumbs, thumbs[1:])])
    med = float(np.median(d[1:])) if len(d) > 1 else 0.0
    mad = float(np.median(np.abs(d[1:] - med))) if len(d) > 1 else 0.0
    thr = max(min_thr, med + k_mad * mad)
    min_len = int(min_len_s * info.fps)
    cuts = [0]
    for j in range(1, len(d)):
        if d[j] > thr and idx[j] - cuts[-1] >= min_len:
            cuts.append(idx[j])
    n_frames = idx[-1] + 1 if info.n_frames <= 0 else info.n_frames
    bounds = cuts + [n_frames]

    intervals: list[SlideInterval] = []
    hashes: dict[int, int] = {}
    reps: dict[int, np.ndarray] = {}
    for a, b in zip(bounds, bounds[1:]):
        inside = [j for j, i in enumerate(idx) if a <= i < b]
        # keyframe = sample whose neighbours differ least (no transition blur, no pointer)
        key_j = min(inside, key=lambda j: d[j] + (d[j + 1] if j + 1 < len(d) else 0)) if inside else None
        key = idx[key_j] if key_j is not None else a
        th = thumbs[key_j] if key_j is not None else thumbs[0]
        h = dhash(th.astype(np.uint8), 16)
        sid = next((s for s, hh in hashes.items()
                    if hamming(h, hh) <= hash_thr and float(np.mean(np.abs(reps[s] - th) > 20)) < thr), None)
        if sid is None:
            sid = len(hashes)
            hashes[sid], reps[sid] = h, th
        intervals.append(SlideInterval(a, b, key, sid))
    return SlideTrack(intervals, info.fps, n_frames, hashes)


def change_recall(pred: list[int], truth: list[int], tol: int) -> tuple[float, float]:
    """(recall, precision) of detected slide changes within ``tol`` frames."""
    hit_t = sum(any(abs(p - t) <= tol for p in pred) for t in truth)
    hit_p = sum(any(abs(p - t) <= tol for t in truth) for p in pred)
    return (hit_t / len(truth) if truth else 1.0, hit_p / len(pred) if pred else 1.0)
