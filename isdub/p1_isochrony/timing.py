"""Timing plan: how much of each dubbed line's overflow is left for the video.

The BTP pipeline already absorbs small differences on the audio side (WSOLA
with at most 8 % slow-down / 15 % speed-up, plus the pause before the next
sentence). Only what remains after that budget is the *isochrony residual*
that P1's video-side paths (micro-holds, slow-motion) have to absorb, so every
path starts from the same :class:`TimingPlan`.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from ..core.text import count_syllables, estimate_duration
from ..core.types import Segment, Word


@dataclass
class SegmentTiming:
    index: int
    start: float
    end: float
    dubbed: float           # natural duration of the dubbed line (s)
    window: float           # time until the next source segment starts (s)
    speed: float = 1.0      # audio playback speed applied (>1 = faster)
    gap_used: float = 0.0   # silence before the next segment consumed (s)
    residual: float = 0.0   # what the video must absorb (s)
    pauses: list[float] = field(default_factory=list)  # pause positions as fractions of the dubbed line

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def overflow(self) -> float:
        """Raw overflow before any absorption (negative = dub is shorter)."""
        return self.dubbed - self.duration

    @property
    def required_stretch(self) -> float:
        """Speed-up a pure audio time-stretch would need to fit the source span."""
        return self.dubbed / self.duration if self.duration > 0 else 1.0


@dataclass
class TimingPlan:
    segments: list[SegmentTiming]
    max_speedup: float
    max_slowdown: float

    @property
    def total_residual(self) -> float:
        return sum(s.residual for s in self.segments)

    def to_dict(self) -> dict:
        return {"max_speedup": self.max_speedup, "max_slowdown": self.max_slowdown,
                "segments": [asdict(s) for s in self.segments]}


def plan_timing(
    segments: list[Segment],
    dubbed_durations: list[float] | None = None,
    *,
    total_duration: float | None = None,
    max_speedup: float = 1.15,
    max_slowdown: float = 0.92,
    gap_first: bool = False,
    lang: str = "hi",
) -> TimingPlan:
    """Budget each segment's overflow: audio speed, then trailing gap, then video.

    ``dubbed_durations`` defaults to ``seg.meta['dubbed_duration']`` and finally
    to the syllable-based estimate of ``seg.translation``. ``gap_first`` swaps
    the order (spend free silence before touching the voice), which is the
    better choice when the voice quality budget is tight.
    """
    segs = sorted(segments, key=lambda s: s.start)
    out: list[SegmentTiming] = []
    for i, seg in enumerate(segs):
        if dubbed_durations is not None:
            dub = float(dubbed_durations[i])
        elif "dubbed_duration" in seg.meta:
            dub = float(seg.meta["dubbed_duration"])
        else:
            dub = estimate_duration(seg.translation, lang)
        nxt = segs[i + 1].start if i + 1 < len(segs) else (total_duration if total_duration else seg.end)
        window = max(seg.duration, nxt - seg.start)
        st = SegmentTiming(i, seg.start, seg.end, dub, window,
                           pauses=list(seg.meta.get("pauses") or pause_fractions(seg.translation)))
        span = st.duration
        need = dub

        def take_gap(n: float) -> float:
            return min(max(0.0, n - span), window - span)

        if gap_first:
            st.gap_used = take_gap(need)
            need -= st.gap_used
        if span > 0:
            # Faster when too long (capped); slightly slower when too short, so
            # short dubs fill their span instead of leaving dead air.
            st.speed = min(need / span, max_speedup) if need > span else max(need / span, max_slowdown)
            st.speed = st.speed if need > 0 else 1.0
            need /= st.speed
        if not gap_first:
            st.gap_used = take_gap(need)
            need -= st.gap_used
        st.residual = max(0.0, need - span)
        out.append(st)
    return TimingPlan(out, max_speedup, max_slowdown)


_PUNCT = re.compile(r"[,;:।॥.!?—–-]")


def pause_fractions(text: str, lang: str = "hi") -> list[float]:
    """Where a TTS voice will pause, as fractions of the line's duration.

    Uses punctuation inside the line and the cumulative syllable count up to it,
    which is a good proxy for elapsed speaking time. The final punctuation is
    dropped because the line already ends there.
    """
    if not text:
        return []
    total = count_syllables(text, lang)
    if total == 0:
        return []
    out = []
    for m in _PUNCT.finditer(text):
        frac = count_syllables(text[: m.start()], lang) / total
        if 0.05 < frac < 0.97:
            out.append(round(frac, 4))
    return out


def pause_fractions_from_words(words: list[Word], min_gap: float = 0.08) -> list[float]:
    """Pause positions from word timestamps of the synthesised dub (exact)."""
    if len(words) < 2:
        return []
    t0, t1 = words[0].start, words[-1].end
    span = max(t1 - t0, 1e-6)
    return [round(((a.end + b.start) / 2 - t0) / span, 4) for a, b in zip(words, words[1:]) if b.start - a.end >= min_gap]


def uniform_stretch_report(plan: TimingPlan, comfort_cap: float = 1.15) -> dict:
    """Baseline: force every dub into its source span by audio time-stretch only."""
    factors = [s.required_stretch for s in plan.segments]
    over = [f for f in factors if f > comfort_cap]
    return {
        "mean_stretch": sum(factors) / len(factors) if factors else 1.0,
        "max_stretch": max(factors, default=1.0),
        "pct_over_cap": 100.0 * len(over) / len(factors) if factors else 0.0,
        "n_segments": len(factors),
    }
