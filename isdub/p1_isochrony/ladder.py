"""Elasticity ladder: absorb each line's overflow with the least visible mechanism first.

Professional dubbing puts naturalness ahead of strict timing (Brannon et al. 2023) and
relaxes segment boundaries slightly rather than distorting speech (Federico et al. 2020,
"relaxed synchrony"). The ladder applies, per line and in this order:

1. ``gap``     - the silence after the source line, up to the next line's start.
2. ``lead``    - start the dub up to ``max_lead`` seconds before the source line,
                 if the previous dub has already finished (relaxed synchrony).
3. ``pauses``  - shorten pauses inside the dubbed line to ``min_pause`` seconds.
4. ``rate``    - speak faster, at most ``max_rate`` (1.10 = 10 % faster; the survey's
                 comfortable range for TTS rate control).
5. ``video``   - whatever is left is the residual for micro-holds / slow motion.

The output reports how many seconds each layer absorbs and what share of the total
overflow that is, so a run shows how much video manipulation is still needed.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .anchors import MAX_RATE

LAYERS = ("gap", "lead", "pauses", "rate", "video")


@dataclass
class LadderLine:
    index: int
    span: float
    dub: float
    absorbed: dict[str, float] = field(default_factory=dict)
    speed: float = 1.0

    @property
    def overflow(self) -> float:
        return max(0.0, self.dub - self.span)


@dataclass
class LadderResult:
    lines: list[LadderLine]
    total_s: float

    def summary(self) -> dict:
        over = sum(ln.overflow for ln in self.lines)
        out = {"overflow_total_s": round(over, 2),
               "pct_lines_overflow": round(100 * sum(ln.overflow > 0.01 for ln in self.lines) / max(1, len(self.lines)), 1)}
        for k in LAYERS:
            s = sum(ln.absorbed.get(k, 0.0) for ln in self.lines)
            out[f"{k}_s"] = round(s, 2)
            out[f"{k}_share"] = round(s / over, 3) if over > 0 else 0.0
        vid = [ln for ln in self.lines if ln.absorbed.get("video", 0.0) > 0.01]
        out["pct_lines_need_video"] = round(100 * len(vid) / max(1, len(self.lines)), 1)
        out["video_pct_runtime"] = round(100 * out["video_s"] / self.total_s, 2) if self.total_s > 0 else 0.0
        out["max_speed"] = round(max((ln.speed for ln in self.lines), default=1.0), 3)
        return out

    def to_dict(self) -> dict:
        return {"summary": self.summary(), "lines": [asdict(ln) for ln in self.lines]}


def run_ladder(
    starts: list[float],
    ends: list[float],
    dubs: list[float],
    inner_pauses: list[list[float]] | None = None,
    *,
    total_s: float | None = None,
    max_lead: float = 0.3,
    min_pause: float = 0.15,
    max_rate: float = MAX_RATE,
    order: tuple[str, ...] = ("gap", "lead", "pauses", "rate"),
) -> LadderResult:
    """Place every dubbed line in order and record what absorbed its overflow.

    ``inner_pauses[i]`` lists the pause lengths (s) inside dubbed line ``i``
    (from word timestamps of the synthesised clip).
    """
    n = len(starts)
    if not (len(ends) == len(dubs) == n):
        raise ValueError("starts, ends and dubs must have the same length")
    inner_pauses = inner_pauses or [[] for _ in range(n)]
    order_idx = sorted(range(n), key=lambda i: starts[i])
    total = total_s if total_s is not None else (max(ends) if ends else 0.0)
    prev_end = float("-inf")
    out: list[LadderLine] = []
    for pos, i in enumerate(order_idx):
        s, e, d = float(starts[i]), float(ends[i]), float(dubs[i])
        nxt = float(starts[order_idx[pos + 1]]) if pos + 1 < n else max(total, e)
        span = max(e - s, 1e-3)
        ln = LadderLine(i, span, d)
        avail = {"gap": max(0.0, nxt - e),
                 "lead": max(0.0, min(max_lead, s - max(prev_end, s - max_lead, 0.0))),  # never before t = 0
                 "pauses": sum(max(0.0, p - min_pause) for p in inner_pauses[i])}
        slot = span  # time the line occupies so far
        length = d   # current spoken length
        for layer in order:
            over = length - slot
            if over <= 1e-9:
                break
            if layer in ("gap", "lead"):
                take = min(avail[layer], over)
                slot += take
            elif layer == "pauses":
                take = min(avail["pauses"], over)
                length -= take
            elif layer == "rate":
                speed = min(length / slot, max_rate)
                take = length - length / speed
                length /= speed
                ln.speed = speed
            else:
                raise ValueError(f"unknown layer {layer!r}")
            ln.absorbed[layer] = round(take, 4)
        ln.absorbed["video"] = round(max(0.0, length - slot), 4)
        lead = ln.absorbed.get("lead", 0.0)
        # In source time the line ends where its slot ends once the video absorbs the rest.
        prev_end = s - lead + min(length, slot)
        out.append(ln)
    out.sort(key=lambda ln: ln.index)
    return LadderResult(out, total)


def pauses_from_clip_words(words: list[dict], min_gap: float = 0.08) -> list[float]:
    """Pause lengths inside one synthesised clip, from its word timestamps."""
    return [round(b["start"] - a["end"], 3) for a, b in zip(words, words[1:]) if b["start"] - a["end"] >= min_gap]
