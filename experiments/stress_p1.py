"""P1 stress suite: run every isochrony path over adversarial cases with ground truth.

    python experiments/stress_p1.py            # full size (slow on CPU with rife-torch)
    python experiments/stress_p1.py --quick    # CI-size clips
    python experiments/stress_p1.py --backends dis,linear --skip-mt

Writes runs/stress_p1.jsonl and runs/stress_p1/summary.md (per-case table and a
failure analysis). Verdicts: FAIL = a bug or broken guarantee (frame-exactness,
blending across a cut, accepting garbage MT); WEAK = the path works as designed
but the case is beyond what it can do (e.g. no still frames to hold).
"""
from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from isdub.core import bench  # noqa: E402
from isdub.core.text import count_syllables  # noqa: E402
from isdub.core.video import iter_frames, motion_energy, probe  # noqa: E402
from isdub.p1_isochrony import metrics as M  # noqa: E402
from isdub.p1_isochrony.path_a_microhold import plan_holds, render_holds  # noqa: E402
from isdub.p1_isochrony.path_b_interpolate import get_interpolator, render_slowmo  # noqa: E402
from isdub.p1_isochrony.path_c_constrained_mt import STRATEGIES, DurationConstrainedTranslator  # noqa: E402
from isdub.p1_isochrony.synthetic import SENTENCES  # noqa: E402
from isdub.p1_isochrony.timing import plan_timing, uniform_stretch_report  # noqa: E402
from isdub.stress.p1_cases import SYLLABLE_CASES, interp_sequences, mt_cases, video_cases, write_clip  # noqa: E402

PROBLEM = "p1-stress"
ALL_BACKENDS = ["linear", "dis", "rife-torch", "ffmpeg-mci"]


def available_backends(requested: list[str]) -> tuple[list[str], dict[str, str]]:
    ok, skipped = [], {}
    for be in requested:
        if be == "ffmpeg-mci":
            ok.append(be)
            continue
        try:
            get_interpolator(be)
            ok.append(be)
        except Exception as e:  # noqa: BLE001
            skipped[be] = f"{type(e).__name__}: {e}"
    return ok, skipped


def mae(a, b) -> float:
    return float(np.mean(np.abs(a.astype(np.int16) - b.astype(np.int16))))


def blend_frames(out_video: str, src_video: str, schedule: list[float], cut: int) -> int:
    """Output frames placed between the last pre-cut and first post-cut source frame
    that match neither (i.e. were blended across the cut)."""
    src = {i: f for i, f in iter_frames(src_video, start=max(0, cut - 1), stop=cut + 1)}
    if cut - 1 not in src or cut not in src:
        return 0
    n = 0
    for j, f in iter_frames(out_video):
        if j >= len(schedule):
            break
        k = int(math.floor(schedule[j]))
        if k == cut - 1 and schedule[j] - k > 1e-3:
            f = f[: src[cut].shape[0], : src[cut].shape[1]]
            if min(mae(f, src[cut - 1]), mae(f, src[cut])) > 4.0:
                n += 1
    return n


def mci_leave_one_out(frames: list[np.ndarray], fps: float = 25.0) -> dict:
    """Drop every odd frame, let minterpolate double the rate, score the rebuilt odd frames."""
    h, w = frames[0].shape[:2]
    with tempfile.TemporaryDirectory() as d:
        half = write_clip(os.path.join(d, "half.mp4"), frames[0::2], fps / 2, (w, h))
        out = os.path.join(d, "mci.mp4")
        subprocess.run([shutil.which("ffmpeg"), "-y", "-v", "error", "-i", half, "-vf",
                        f"minterpolate=fps={fps}:mi_mode=mci:mc_mode=aobmc:vsbmc=1", "-c:v", "libx264", "-crf", "12",
                        "-pix_fmt", "yuv444p", out], check=True)
        got = [f for _, f in iter_frames(out)]
    ps, ss = [], []
    for j in range(1, len(frames) - 1, 2):
        if j < len(got):
            ps.append(min(M.psnr(got[j], frames[j]), 60.0))
            ss.append(M.ssim(got[j], frames[j]))
    return {"loo_n": len(ps), "loo_psnr": float(np.mean(ps)) if ps else float("nan"),
            "loo_ssim": float(np.mean(ss)) if ss else float("nan")}


def main(argv: list[str] | None = None) -> list[bench.TrialResult]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="small clips for CI")
    ap.add_argument("--backends", default=",".join(ALL_BACKENDS))
    ap.add_argument("--cases", help="comma list of case names (default: all)")
    ap.add_argument("--skip-video", action="store_true")
    ap.add_argument("--skip-mt", action="store_true")
    ap.add_argument("--out", default="runs/stress_p1")
    ap.add_argument("--log", default="runs/stress_p1.jsonl")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    if os.path.exists(args.log):
        os.remove(args.log)
    backends, skipped = available_backends([b for b in args.backends.split(",") if b])
    results: list[bench.TrialResult] = []
    verdicts: list[tuple[str, str, str, str, str]] = []  # case, path, variant, verdict, reason

    def trial(path, case, variant, fn, ev, params=None):
        out, r = bench.run_trial(PROBLEM, path, fn, ev, variant=f"{case}:{variant}", params=params or {},
                                 log_path=args.log, track_memory=False)
        results.append(r)
        if r.error:
            verdicts.append((case, path, variant, "FAIL", f"crashed: {r.error[:160]}"))
        return out, r

    def judge(case, path, variant, cond_fail, reason_fail, cond_weak=False, reason_weak=""):
        if cond_fail:
            verdicts.append((case, path, variant, "FAIL", reason_fail))
        elif cond_weak:
            verdicts.append((case, path, variant, "WEAK", reason_weak))

    # ------------------------------------------------------------------ video cases
    if not args.skip_video:
        cases = video_cases(os.path.join(args.out, "clips"), quick=args.quick)
        if args.cases:
            keep = set(args.cases.split(","))
            cases = [c for c in cases if c.name in keep]
        for c in cases:
            info = probe(c.video)
            plan = plan_timing(c.segments, total_duration=info.duration)
            extra_planned = int(round(plan.total_residual * info.fps))
            _, r = trial("baseline", c.name, "uniform-stretch", lambda plan=plan: uniform_stretch_report(plan),
                         lambda m, plan=plan: {**m, "residual_total_s": plan.total_residual})

            # ---- Path A: holds (plain, and capped so busy frames are refused)
            motion, fps = motion_energy(c.video)
            for variant, kw in [("motion-gated", {}), ("motion-capped", {"max_motion": 1.0})]:
                out_a = os.path.join(args.out, f"{c.name}_A_{variant}.mp4")

                def run_a(kw=kw, out_a=out_a):
                    s = plan_holds(plan, motion, fps, **kw)
                    stats = render_holds(c.video, s, out_a)
                    return s, stats

                def eval_a(o, c=c):
                    s, stats = o
                    m = M.hold_metrics(s)
                    unabs_frames = int(round(m["unabsorbed_s"] * fps))
                    m.update(frames_out=stats["frames_out"], frames_in=stats["frames_in"],
                             frame_error=stats["frames_out"] - (stats["frames_in"] + extra_planned - unabs_frames),
                             duration_error_s=(stats["frames_out"] - stats["frames_in"]) / fps - plan.total_residual)
                    return m

                out, r = trial("A", c.name, variant, run_a, eval_a, kw)
                if not r.error:
                    m = r.metrics
                    judge(c.name, "A", variant, m["frame_error"] != 0, f"frame count off by {m['frame_error']}",
                          m["unabsorbed_s"] > 1.5 / fps, f"could not absorb {m['unabsorbed_s']:.2f} s "
                          f"of {plan.total_residual:.2f} s (hold cap/spacing)")
                    if c.truth.get("static"):
                        judge(c.name, "A", variant, m["disruption"] > 0.5, f"holds on a static slide cost "
                              f"{m['disruption']:.2f} (should be ~0)")
                    if c.truth.get("no_static") and m["n_holds"]:
                        judge(c.name, "A", variant, False, "", m["motion_at_holds_rel"] > 0.5,
                              f"no still frames: holds land on motion {m['motion_at_holds_rel']:.2f}x the clip mean")

            # ---- Path B: every interpolator; on the cut case also without the cut guard
            for be in backends:
                guards = [True, False] if "cut_frame" in c.truth else [True]
                for guard in guards:
                    if be == "ffmpeg-mci" and not guard:
                        continue
                    variant = be if guard else f"{be}-noguard"
                    out_b = os.path.join(args.out, f"{c.name}_B_{variant}.mp4")

                    def run_b(be=be, guard=guard, out_b=out_b):
                        return render_slowmo(c.video, plan, out_b, backend=be, cut_guard=guard)

                    def eval_b(st, c=c, out_b=out_b, info=info):
                        oi = probe(out_b)
                        m = {k: v for k, v in st.items() if k != "schedule" and isinstance(v, (int, float))}
                        m["frame_error"] = oi.n_frames - (info.n_frames + extra_planned)
                        m["duration_error_s"] = oi.n_frames / oi.fps - (info.duration + plan.total_residual)
                        m["out_w"], m["out_h"] = oi.width, oi.height
                        m.update(M.temporal_smoothness(out_b))
                        if "cut_frame" in c.truth:
                            m["blend_frames"] = blend_frames(out_b, c.video, st["schedule"], c.truth["cut_frame"])
                        return m

                    out, r = trial("B", c.name, variant, run_b, eval_b, {"backend": be, "cut_guard": guard})
                    if not r.error:
                        m = r.metrics
                        judge(c.name, "B", variant, m["frame_error"] != 0,
                              f"{m['frame_error']:+d} frames vs plan ({m['duration_error_s']:+.3f} s)")
                        if "blend_frames" in m:
                            if guard:
                                judge(c.name, "B", variant, m["blend_frames"] > 0,
                                      f"{m['blend_frames']} frames blended across the cut")
                            else:
                                judge(c.name, "B", variant, False, "", m["blend_frames"] > 0,
                                      f"without the cut guard {m['blend_frames']} frames morph across the cut")

        # ---- interpolator head-to-head on synthetic sequences (leave-one-out)
        for seq in interp_sequences(quick=args.quick):
            for be in backends:
                if be == "ffmpeg-mci":
                    _, r = trial("B-loo", seq.name, be, lambda seq=seq: mci_leave_one_out(seq.frames), lambda m: m)
                else:
                    def loo(seq=seq, be=be):
                        interp = get_interpolator(be)
                        ps, ss, ts = [], [], []
                        import time

                        for k in range(1, len(seq.frames) - 1):
                            t0 = time.perf_counter()
                            mid = interp(seq.frames[k - 1], seq.frames[k + 1], 0.5)
                            ts.append(time.perf_counter() - t0)
                            ps.append(min(M.psnr(mid, seq.frames[k]), 60.0))
                            ss.append(M.ssim(mid, seq.frames[k]))
                        return {"loo_n": len(ps), "loo_psnr": float(np.mean(ps)), "loo_ssim": float(np.mean(ss)),
                                "loo_ms_per_frame": 1000 * float(np.mean(ts))}

                    _, r = trial("B-loo", seq.name, be, loo, lambda m: m)
                if not r.error:
                    judge(seq.name, "B-loo", be, False, "", r.metrics.get("loo_psnr", 0) < 30,
                          f"leave-one-out PSNR {r.metrics.get('loo_psnr', float('nan')):.1f} dB (< 30)")

    # ------------------------------------------------------------------ Path C
    if not args.skip_mt:
        srcs = list(SENTENCES)
        for mc in mt_cases():
            for strat in STRATEGIES:
                def run_c(mc=mc, strat=strat):
                    mt = DurationConstrainedTranslator(mc.llm, n_samples=2)
                    return [mt.translate(s, 4.0, strat) for s in srcs]

                _, r = trial("C", mc.name, strat, run_c, M.duration_fit)
                if not r.error:
                    pv = r.metrics["pct_valid"]
                    weak_reason = (f"duration error {r.metrics['dur_err_mean']:.2f} ({mc.note})" if mc.expect_valid
                                   else f"no usable output, correctly rejected ({mc.note})")
                    judge(mc.name, "C", strat, (pv < 100) if mc.expect_valid else (pv > 0),
                          f"pct_valid {pv:.0f}% but expected {'all valid' if mc.expect_valid else 'all rejected'} "
                          f"({mc.note})", r.metrics["dur_err_mean"] > 0.25, weak_reason)
        # The estimator lives in isdub.core.text; failures here are findings for core, not P1 bugs.
        for text, lang, truth, note in SYLLABLE_CASES:
            _, r = trial("estimator", text, lang, lambda text=text, lang=lang: count_syllables(text, lang),
                         lambda n, truth=truth: {"syllables": n, "truth": truth, "abs_err": abs(n - truth)})
            if not r.error:
                judge(text, "estimator", lang, r.metrics["abs_err"] >= 1,
                      f"core.text.count_syllables: {r.metrics['syllables']} vs {truth} ({note})")

    write_summary(args.out, results, verdicts, skipped)
    print(bench.markdown_table([r for r in results if r.path in ("A", "B")],
                               ["frame_error", "unabsorbed_s", "disruption", "blend_frames", "ms_per_synth_frame"]))
    print(f"\n{sum(v[3] == 'FAIL' for v in verdicts)} FAIL, {sum(v[3] == 'WEAK' for v in verdicts)} WEAK "
          f"-> {os.path.join(args.out, 'summary.md')}")
    return results


def write_summary(out_dir, results, verdicts, skipped) -> None:
    by_path: dict[str, list] = {}
    for r in results:
        by_path.setdefault(r.path, []).append(r)
    cols = {
        "baseline": ["mean_stretch", "max_stretch", "pct_over_cap", "residual_total_s"],
        "A": ["frame_error", "total_hold_s", "unabsorbed_s", "n_holds", "disruption", "motion_at_holds_rel",
              "pct_at_pause"],
        "B": ["frame_error", "duration_error_s", "frames_synth", "cut_holds", "blend_frames", "ms_per_synth_frame",
              "spike_ratio", "frozen_frac"],
        "B-loo": ["loo_psnr", "loo_ssim", "loo_ms_per_frame"],
        "C": ["pct_valid", "dur_err_mean", "pct_within_tol", "chrf_vs_ref", "rounds_mean"],
        "estimator": ["syllables", "truth", "abs_err"],
    }
    lines = ["# P1 stress results\n",
             "Verdicts: **FAIL** = bug / broken guarantee; **WEAK** = the path behaves as designed but the case "
             "is beyond it.\n"]
    if skipped:
        lines.append("Skipped backends: " + "; ".join(f"`{k}` ({v})" for k, v in skipped.items()) + "\n")
    lines.append("## Failure analysis\n")
    if not verdicts:
        lines.append("No failures.\n")
    else:
        lines.append("| case | path | variant | verdict | reason |\n|---|---|---|---|---|")
        for v in sorted(verdicts, key=lambda v: (v[3] != "FAIL", v[1], v[0])):
            lines.append("| " + " | ".join(v) + " |")
    for path, rows in by_path.items():
        lines.append(f"\n## {path}\n")
        lines.append(bench.markdown_table(rows, cols.get(path)))
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
