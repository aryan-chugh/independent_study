"""Path A - algorithmic psychoacoustics: motion-gated micro-holds.

A frame is repeated ("held") for a few hundred milliseconds where (a) the dubbed
voice pauses anyway and (b) nothing is moving on screen, so the freeze is
masked twice over. Cost is the only real decision: holding a frame costs its
local motion energy times the hold length, so the residual of each segment is
placed on the cheapest candidates first.

Without the spacing constraint this greedy fill is exactly optimal (it is a
fractional knapsack with linear cost and per-item caps); spacing makes it a
close heuristic that keeps holds from clumping into one visible stall.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from ..core.video import iter_frames, motion_energy, probe
from .timing import TimingPlan
from .video_out import EvenFFmpegWriter


@dataclass
class Hold:
    frame: int          # source frame to repeat
    n_frames: int       # extra copies inserted after it
    segment: int
    cost: float         # normalised motion cost per second at this frame
    at_pause: bool      # coincides with a pause in the dubbed audio


@dataclass
class HoldSchedule:
    holds: list[Hold]
    fps: float
    motion: np.ndarray                      # raw per-frame motion energy (0-255)
    unabsorbed: dict[int, float] = field(default_factory=dict)  # segment -> seconds left over

    @property
    def total_hold_s(self) -> float:
        return sum(h.n_frames for h in self.holds) / self.fps

    def extra_frames(self) -> dict[int, int]:
        """Source frame -> copies to insert. Adjacent segments can hold the same
        boundary frame, so counts are summed, never overwritten."""
        extra: dict[int, int] = {}
        for h in self.holds:
            extra[h.frame] = extra.get(h.frame, 0) + h.n_frames
        return extra

    def frame_map(self, n_src: int) -> list[int]:
        """Output frame index -> source frame index."""
        extra = self.extra_frames()
        out: list[int] = []
        for i in range(n_src):
            out.append(i)
            out.extend([i] * extra.get(i, 0))
        return out


def smooth(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 1 or len(x) == 0:
        return x.astype(np.float32)
    pad = k // 2
    xp = np.pad(x, (pad, k - 1 - pad), mode="edge")
    return np.convolve(xp, np.ones(k) / k, mode="valid").astype(np.float32)


def plan_holds(
    plan: TimingPlan,
    motion: np.ndarray,
    fps: float,
    *,
    max_hold_s: float = 0.3,
    min_spacing_s: float = 0.4,
    non_pause_penalty: float = 3.0,
    search_radius_s: float = 0.12,
    smooth_frames: int = 5,
    max_motion: float | None = None,
) -> HoldSchedule:
    """Place each segment's residual on low-motion frames at dubbed pauses.

    Every frame of the segment is a candidate, but frames that are not near a
    pause in the dubbed line pay ``non_pause_penalty`` x their motion cost, so
    they are only used once pause candidates are exhausted.

    ``max_motion`` is an absolute ceiling on the smoothed motion energy (mean
    absolute grey-level change per frame on the 160-px thumbnails of
    :func:`motion_energy`): busier frames are never held and their time is
    reported as unabsorbed, for slow motion or the audio side to take. It has
    to be absolute: costs are ranked per clip, so on a clip that pans the whole
    time the least-bad frame still ranks as "cheap". As a guide, sensor noise
    on a still slide is ~0.1, a moving pointer ~0.5, a camera pan ~2.
    """
    m = smooth(motion, smooth_frames)
    scale = max(float(np.percentile(m, 95)) if len(m) else 1.0, 1e-3)
    cost = m / scale + 0.05  # small floor: even a static frame is not free to hold
    cap = max(1, int(round(max_hold_s * fps)))
    spacing = int(round(min_spacing_s * fps))
    radius = max(1, int(round(search_radius_s * fps)))
    holds: list[Hold] = []
    unabsorbed: dict[int, float] = {}
    chosen: list[int] = []  # across segments: back-to-back lines must not clump holds either
    carry = 0.0             # sub-frame rounding carried forward so the total stays frame-exact

    for st in plan.segments:
        exact = st.residual * fps + carry
        need = max(0, int(round(exact)))
        carry = exact - need
        if need <= 0:
            continue
        lo, hi = int(st.start * fps), min(int(st.end * fps), len(cost) - 1)
        if hi < lo:
            unabsorbed[st.index] = need / fps
            continue
        pause_frames: set[int] = set()
        cands: list[tuple[float, int, bool]] = []
        for p in st.pauses:
            c = int(round((st.start + p * st.duration) * fps))
            a, b = max(lo, c - radius), min(hi, c + radius)
            if a > b:
                continue
            k = a + int(np.argmin(cost[a : b + 1]))
            pause_frames.add(k)
            cands.append((float(cost[k]), k, True))
        for k in range(lo, hi + 1):
            if k not in pause_frames:
                cands.append((float(cost[k]) * non_pause_penalty, k, False))
        cands.sort()
        for c, k, at_pause in cands:
            if need <= 0:
                break
            if max_motion is not None and float(m[k]) > max_motion:
                continue
            if any(abs(k - j) < spacing for j in chosen):
                continue
            n = min(cap, need)
            holds.append(Hold(k, n, st.index, c, at_pause))
            chosen.append(k)
            need -= n
        if need > 0:
            unabsorbed[st.index] = need / fps
    holds.sort(key=lambda h: h.frame)
    return HoldSchedule(holds, fps, motion, unabsorbed)


def render_holds(video: str, schedule: HoldSchedule, out_path: str, audio: str | None = None) -> dict:
    """Write the retimed video by repeating held frames. Returns throughput stats."""
    info = probe(video)
    extra = schedule.extra_frames()
    t0 = time.perf_counter()
    n_in = 0
    with EvenFFmpegWriter(out_path, info.fps, info.width, info.height, audio=audio) as wr:
        for i, frame in iter_frames(video):
            wr.write(frame)
            for _ in range(extra.get(i, 0)):
                wr.write(frame)
            n_in += 1
        n_out = wr.frames
    dt = time.perf_counter() - t0
    return {"frames_in": n_in, "frames_out": n_out, "render_fps": n_out / dt if dt else 0.0}


def micro_hold(video: str, plan: TimingPlan, out_path: str | None = None, **kw) -> HoldSchedule:
    """End-to-end Path A: motion analysis -> hold placement -> optional render."""
    motion, fps = motion_energy(video)
    sched = plan_holds(plan, motion, fps, **kw)
    if out_path:
        render_holds(video, sched, out_path)
    return sched
