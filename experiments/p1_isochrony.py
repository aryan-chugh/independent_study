"""P1 isochrony benchmark: uniform stretch vs micro-holds vs slow motion vs constrained MT.

Synthetic smoke run (no data, no keys):
    python experiments/p1_isochrony.py --synthetic

Real lecture:
    python experiments/p1_isochrony.py --video lecture.mp4 --segments dub_segments.json \
        --llm gemini:gemini-2.5-flash --backends dis,linear,ffmpeg-mci

``--segments`` is a JSON list of Segment dicts (start, end, text, translation,
meta.dubbed_duration, optional meta.pauses as fractions of the dubbed line).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from isdub.core import bench  # noqa: E402
from isdub.core.llm import get_llm  # noqa: E402
from isdub.core.types import Segment  # noqa: E402
from isdub.core.video import probe  # noqa: E402
from isdub.p1_isochrony import (  # noqa: E402
    STRATEGIES,
    DurationConstrainedTranslator,
    get_interpolator,
    micro_hold,
    plan_timing,
    render_slowmo,
    uniform_stretch_report,
)
from isdub.p1_isochrony import metrics as M  # noqa: E402
from isdub.p1_isochrony.synthetic import english_targets, scripted_translator, synthetic_inputs  # noqa: E402
from isdub.core.text import estimate_duration  # noqa: E402


def main(argv: list[str] | None = None) -> list[bench.TrialResult]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--video")
    ap.add_argument("--segments", help="JSON list of segments with translations / dubbed durations")
    ap.add_argument("--llm", help="LLM spec for Path C, e.g. gemini:gemini-2.5-flash")
    ap.add_argument("--tgt", default="hi")
    ap.add_argument("--backends", default="dis,linear", help="Path B backends: dis,linear,rife-torch,rife,ffmpeg-mci")
    ap.add_argument("--strategies", default=",".join(STRATEGIES))
    ap.add_argument("--gap-first", action="store_true", help="spend trailing silence before speeding up audio")
    ap.add_argument("--max-hold", type=float, default=0.3)
    ap.add_argument("--out", default="runs/p1")
    ap.add_argument("--log", default="runs/p1.jsonl")
    args = ap.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    if args.synthetic:
        video, segs = synthetic_inputs(args.out)
        llm = scripted_translator()
    else:
        if not (args.video and args.segments):
            ap.error("--video and --segments are required unless --synthetic")
        video = args.video
        with open(args.segments, encoding="utf-8") as f:
            segs = [Segment.from_dict(d) for d in json.load(f)]
        llm = get_llm(args.llm) if args.llm else None

    info = probe(video)
    plan = plan_timing(segs, total_duration=info.duration, gap_first=args.gap_first, lang=args.tgt)
    with open(os.path.join(args.out, "timing_plan.json"), "w", encoding="utf-8") as f:
        json.dump(plan.to_dict(), f, indent=2, ensure_ascii=False)
    results: list[bench.TrialResult] = []

    def trial(path, fn, ev, variant="default", params=None):
        _, r = bench.run_trial("p1", path, fn, ev, variant=variant, params=params or {}, log_path=args.log)
        results.append(r)
        return _

    common = {"residual_total_s": plan.total_residual}
    trial("baseline", lambda: uniform_stretch_report(plan), lambda r: {**r, **common}, "uniform-stretch")

    # Elasticity ladder (gap -> lead-in -> inner pauses -> rate <= 1.10 -> video) on the same dubs.
    from isdub.p1_isochrony.ladder import pauses_from_clip_words, run_ladder

    ssorted = sorted(segs, key=lambda s: s.start)
    clips_file = os.path.join(os.path.dirname(args.segments or ""), "dub_flat_clips.json")
    inner = None
    if args.segments and os.path.exists(clips_file):
        with open(clips_file, encoding="utf-8") as f:
            clips = json.load(f)
        if len(clips) == len(ssorted):
            inner = [pauses_from_clip_words(c["words"]) for c in clips]
    dubs = [st.dubbed for st in plan.segments]
    for variant, kw in [("ladder", {}), ("ladder-no-pauses", {"order": ("gap", "lead", "rate")})]:
        if variant == "ladder" and inner is None:
            continue
        trial("ladder", lambda kw=kw: run_ladder([s.start for s in ssorted], [s.end for s in ssorted], dubs, inner,
                                                 total_s=info.duration, **kw),
              lambda r: r.summary(), variant)

    out_a = os.path.join(args.out, "path_a_microhold.mp4")
    trial("A", lambda: micro_hold(video, plan, out_a, max_hold_s=args.max_hold),
          lambda s: {**M.hold_metrics(s), **M.temporal_smoothness(out_a)}, "motion-gated",
          {"max_hold_s": args.max_hold})

    for be in [b for b in args.backends.split(",") if b]:
        out_b = os.path.join(args.out, f"path_b_{be}.mp4")

        def evaluate_b(stats, be=be, out_b=out_b):
            m = {k: v for k, v in stats.items() if k != "schedule"}
            m.update(M.temporal_smoothness(out_b))
            if be != "ffmpeg-mci":
                m.update(M.leave_one_out(video, get_interpolator(be)))
            return m

        trial("B", lambda be=be, out_b=out_b: render_slowmo(video, plan, out_b, backend=be), evaluate_b, be)

    if llm is not None:
        targets = english_targets(segs) if args.synthetic else [
            s.meta.get("target_s") or estimate_duration(s.text, "en") for s in segs]
        mt = DurationConstrainedTranslator(llm, tgt=args.tgt)
        refs = trial("C", lambda: [mt.unconstrained(s.text) for s in segs],
                     lambda outs: M.duration_fit([_as_result(o, t, mt) for o, t in zip(outs, targets)]),
                     "unconstrained")
        for strat in [s for s in args.strategies.split(",") if s]:
            trial("C", lambda strat=strat: [mt.translate(s.text, t, strat, reference=r)
                                            for s, t, r in zip(segs, targets, refs or [None] * len(segs))],
                  M.duration_fit, strat)
    else:
        print("Path C skipped: pass --llm (or --synthetic) to run constrained MT.")

    print(bench.markdown_table(results))
    return results


def _as_result(text: str, target: float, mt: DurationConstrainedTranslator):
    from isdub.p1_isochrony import ConstrainedResult

    return ConstrainedResult("", text, target, mt.duration_fn(text), "unconstrained", 100.0)


if __name__ == "__main__":
    main()
