"""P1 research question: how much video manipulation does *referential* synchrony need, compared with isochrony?

    python experiments/p1_anchors.py --lecture structural=DATA/structural --segments structural=R/structural/segments.json \
        --styles experiments/ada/lectures_styles.txt --mc 30 --out runs/p1_anchors

Two kinds of lecture are used:

* **Real dubs** (``--lecture name=dir``, with an optional ``--segments name=segments.json`` holding the Parler dub
  durations of job 75009): the measured dubbed duration of every line.
* **Style generalisation** (``--styles`` file, ``name|source|minutes``): extra NPTEL lectures of other visual
  styles (slides, tablet writing, blackboard, talking head). Each is downloaded and transcribed on CPU.
  Dub durations are drawn ``--mc`` times from the real dubs' dub/source ratios, binned by line length,
  so the conclusion does not rest on two lectures and one presentation style.

Conditions (one LP each, same costs; only the windows differ):

* ``iso``: every line inside its own source slot (+ silence before the next line), like the ladder but solved globally;
* ``state``: every line inside the visual state(s) it overlaps (slide or writing state), +-tau;
* ``state+deictic``: plus deictic words ("this", "here") spoken during on-screen motion;
* ``state+deictic, drift<=D``: plus a bound on how far a line may start from its source time;
* ``*, speed-first``: the same windows, but speech speed-up (up to ``--max-rate``) is spent before any hold.

Per lecture this reports video hold time (% of runtime), speed-up, drift, and cross-violations: the
anchors that the ``iso`` solution breaks, and the slots that the anchor solution leaves.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "ada"))

from isdub.core import bench  # noqa: E402
from isdub.p1_isochrony import anchors as A  # noqa: E402

RESULTS: list = []


def trial(args, path, fn, ev=None, variant="default", params=None):
    out, r = bench.run_trial("p1", path, fn, ev, variant=variant, params=params or {}, log_path=args.log)
    RESULTS.append(r)
    return out


def load_words(path: str) -> list[dict]:
    from isdub.core.types import load_words_json

    return [{"text": w.text, "start": w.start, "end": w.end} for w in load_words_json(path)]


def visual_states(video: str) -> tuple[list[tuple[float, float]], dict]:
    from isdub.p5_onscreen.keyframes import detect_slides

    tr = detect_slides(video)
    st = [(iv.start / tr.fps, iv.end / tr.fps) for iv in tr.intervals]
    d = np.array([b - a for a, b in st]) if st else np.zeros(1)
    total = max((b for _, b in st), default=1.0)
    return st, {"n_states": len(st), "median_state_s": round(float(np.median(d)), 1),
                "share_in_states_over_20s": round(float(d[d > 20].sum() / max(total, 1e-6)), 3)}


def prepare_extra(name: str, source: str, minutes: float, root: str, asr: str) -> str | None:
    """Download + transcribe (CPU) one style lecture; returns its directory or None."""
    from prepare_lecture import fetch_video, transcribe

    from isdub.core.audio import load_audio, save_audio

    import shutil

    d = os.path.join(root, name)
    stamp = os.path.join(d, "source.txt")
    # A cached lecture is reused only if it came from the same source (a changed list entry re-downloads).
    if os.path.isdir(d) and (not os.path.exists(stamp) or open(stamp, encoding="utf-8").read().strip() != source):
        shutil.rmtree(d)
    os.makedirs(d, exist_ok=True)
    try:
        if not os.path.exists(os.path.join(d, "video.mp4")):
            fetch_video(source, minutes, os.path.join(d, "video.mp4"))
            with open(stamp, "w", encoding="utf-8") as f:
                f.write(source)
        if not os.path.exists(os.path.join(d, "words.json")):
            y, sr = load_audio(os.path.join(d, "video.mp4"), sr=16000)
            save_audio(os.path.join(d, "audio.wav"), y, sr)
            words = transcribe(os.path.join(d, "audio.wav"), asr, "en")
            with open(os.path.join(d, "words.json"), "w", encoding="utf-8") as f:
                json.dump([w.__dict__ for w in words], f)
        ok, why = lecture_ok(d, minutes)
    except Exception as e:  # noqa: BLE001 - one unavailable lecture must not stop the others
        print(f"[p1a] {name}: preparation failed: {e}", flush=True)
        return None
    if not ok:  # e.g. ytsearch picked a 58 s promo, or a lecture with no English speech (P5 job 77001)
        print(f"[p1a] {name}: rejected ({why}); excluded from the style set", flush=True)
        return None
    return d


def prepare_extra_isolated(name: str, source: str, minutes: float, root: str, asr: str) -> str | None:
    """:func:`prepare_extra` in a child process: a native crash in ASR or decoding (job 77611 died with SIGSEGV
    after 5.5 h on one lecture) loses that lecture only, not the study."""
    import subprocess

    code = ("import sys, json; sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2]); import p1_anchors as P; "
            "d = P.prepare_extra(sys.argv[3], sys.argv[4], float(sys.argv[5]), sys.argv[6], sys.argv[7]); "
            "print('PREPARED=' + json.dumps(d))")
    here = os.path.dirname(os.path.abspath(__file__))
    r = subprocess.run([sys.executable, "-c", code, here, os.path.dirname(here), name, source, str(minutes), root, asr],
                       capture_output=True, text=True)
    sys.stdout.write(r.stdout[-2000:])
    if r.returncode != 0:
        print(f"[prepare] {name}: child exited with {r.returncode}; lecture skipped. {r.stderr[-400:]}", flush=True)
        return None
    for ln in r.stdout.splitlines()[::-1]:
        if ln.startswith("PREPARED="):
            return json.loads(ln[len("PREPARED="):])
    return None


def lecture_ok(d: str, minutes: float, min_wpm: float = 60.0, min_share: float = 0.8) -> tuple[bool, str]:
    """A style lecture must be about as long as requested and carry real speech (words per minute)."""
    from isdub.core.audio import load_audio

    with open(os.path.join(d, "words.json"), encoding="utf-8") as f:
        n = len(json.load(f))
    y, sr = load_audio(os.path.join(d, "audio.wav"), sr=16000)
    dur = len(y) / sr
    if dur < min_share * 60 * minutes:
        return False, f"{dur:.0f} s of audio, wanted {60 * minutes:.0f}"
    wpm = n / max(dur / 60, 1e-6)
    if wpm < min_wpm:
        return False, f"{wpm:.0f} transcribed words per minute"
    return True, f"{dur:.0f} s, {wpm:.0f} wpm"


def lines_from_words(words: list[dict]) -> tuple[list[float], list[float]]:
    from isdub.core.types import Word
    from isdub.p3_prosody.analysis import group_sentences

    ws = [Word(w["text"], w["start"], w["end"]) for w in words]
    groups = group_sentences(ws)
    return [ws[g[0]].start for g in groups], [ws[g[-1]].end for g in groups]


class RatioSampler:
    """Dub/source duration ratios from real dubs, binned by source line length."""

    BINS = (0.0, 2.0, 5.0, 10.0, 1e9)

    def __init__(self, spans, dubs):
        self.by_bin = {k: [] for k in range(len(self.BINS) - 1)}
        for s, d in zip(spans, dubs):
            if s >= 0.5 and d > 0:
                self.by_bin[self._bin(s)].append(d / s)
        allr = [r for v in self.by_bin.values() for r in v]
        for k in self.by_bin:
            if len(self.by_bin[k]) < 5:
                self.by_bin[k] = allr

    def _bin(self, s):
        return int(np.searchsorted(self.BINS, s, side="right") - 1)

    def draw(self, spans, rng) -> list[float]:
        return [float(max(s, 0.3) * rng.choice(self.by_bin[self._bin(max(s, 0.5))])) for s in spans]


def run_conditions(args, name, starts, ends, dubs, words, states, motion, fps, total, *, log=True, extra=None):
    grid, cost = A.hold_grid_from_motion(motion, fps, total)
    win_iso = A.isochrony_windows(starts, ends)
    win_state = A.state_windows(starts, ends, states)
    win_deic = A.deictic_windows(starts, ends, words, motion, fps)
    base = dict(starts=starts, ends=ends, dubs=dubs, total_s=total, hold_grid=grid, hold_cost=cost, max_rate=args.max_rate)
    rc = A.Problem.rate_cost  # default: a second of speed-up costs more than holding a static slide (0.2)
    conds = {"iso": (win_iso, 0.0, None, rc), "state": (win_state, args.tau, None, rc),
             "state+deictic": (win_state + win_deic, args.tau, None, rc)}
    for D in args.drift:
        conds[f"state+deictic,drift<={D:g}"] = (win_state + win_deic, args.tau, D, rc)
    # Sensitivity: speech speed-up (up to max_rate) is used before any hold, so holds are only what speed-up
    # cannot absorb. With the default costs the LP never speeds up (holds on static slides are cheaper).
    conds["iso,speed-first"] = (win_iso, 0.0, None, A.SPEED_FIRST_RATE_COST)
    conds["state+deictic,speed-first"] = (win_state + win_deic, args.tau, None, A.SPEED_FIRST_RATE_COST)
    out = {}
    sols = {}
    for cname, (wins, tau, drift, rate_cost) in conds.items():
        prob = A.Problem(windows=wins, tau=tau, max_drift=drift, rate_cost=rate_cost, **base)
        sol = A.solve(prob)
        s = sol.summary(prob)
        s["n_windows"] = {k: sum(w.kind == k for w in wins) for k in ("slot", "state", "deictic")}
        sols[cname] = (sol, prob)
        out[cname] = s
    anchors_only = win_state + win_deic
    if out["iso"].get("status") == "optimal":
        sol, prob = sols["iso"]
        p2 = A.Problem(windows=anchors_only, tau=args.tau, **base)
        out["iso"]["breaks_anchors"] = A.violations(sol, p2, anchors_only)
    for cname in conds:
        if cname != "iso" and out[cname].get("status") == "optimal":
            sol, prob = sols[cname]
            out[cname]["leaves_slots"] = A.violations(sol, A.Problem(windows=win_iso, **base), win_iso)
    if log:
        for cname, s in out.items():
            trial(args, "anchors", lambda s=s: s, lambda s: {k: s.get(k) for k in ("video_pct_runtime", "max_speed", "mean_abs_drift_s",
                                                                                  "max_abs_drift_s")},
                  f"{name}:{cname}", {"tau": args.tau, "max_rate": args.max_rate, **(extra or {})})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lecture", action="append", default=[], help="name=dir with video.mp4 and words.json")
    ap.add_argument("--segments", action="append", default=[], help="name=segments.json with meta.dubbed_duration")
    ap.add_argument("--styles", help="file of name|source|minutes lectures for style generalisation")
    ap.add_argument("--styles-root", default="runs/p1_anchors/lectures")
    ap.add_argument("--asr", default="medium.en")
    ap.add_argument("--mc", type=int, default=30, help="dub-duration draws per style lecture")
    ap.add_argument("--tau", type=float, default=A.TAU)
    ap.add_argument("--drift", type=float, nargs="*", default=[3.0, 1.5])
    ap.add_argument("--max-rate", type=float, default=A.MAX_RATE)
    ap.add_argument("--out", default="runs/p1_anchors")
    ap.add_argument("--log", default="runs/p1_anchors.jsonl")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.perf_counter()
    from isdub.core.video import motion_energy
    from isdub.p1_isochrony.ladder import run_ladder

    lect = dict(x.split("=", 1) for x in args.lecture)
    segs = dict(x.split("=", 1) for x in args.segments)
    report, spans_all, dubs_all = {"real": {}, "styles": {}}, [], []
    for name, d in lect.items():
        with open(segs.get(name, os.path.join(d, "segments.json")), encoding="utf-8") as f:
            sg = json.load(f)
        # Whisper's zero-length lines and runaway translations (job 75009 lines 45, 46, 63, 91) are not real
        # timing demands; the repaired translations drop or fix them, so they are excluded here too.
        ok = [s for s in sg if s["end"] - s["start"] >= 0.05
              and not (s["meta"]["dubbed_duration"] > 3 * (s["end"] - s["start"]) and s["meta"]["dubbed_duration"] > 8)]
        print(f"[p1a] {name}: {len(sg) - len(ok)} broken lines excluded of {len(sg)}", flush=True)
        sg = ok
        starts = [float(s["start"]) for s in sg]
        ends = [float(s["end"]) for s in sg]
        dubs = [float(s["meta"]["dubbed_duration"]) for s in sg]
        spans_all += [e - s for s, e in zip(starts, ends)]
        dubs_all += dubs
        words = load_words(os.path.join(d, "words.json"))
        states, sstats = visual_states(os.path.join(d, "video.mp4"))
        motion, fps = motion_energy(os.path.join(d, "video.mp4"))
        total = max(ends[-1] + 1.0, len(motion) / fps)
        res = run_conditions(args, name, starts, ends, dubs, words, states, motion, fps, total)
        res["ladder"] = run_ladder(starts, ends, dubs, total_s=total).summary()
        res["visual"] = sstats
        report["real"][name] = res
        print(f"[p1a] {name}: " + json.dumps({k: v.get("video_pct_runtime") for k, v in res.items() if isinstance(v, dict)}), flush=True)

    if args.styles and spans_all:
        sampler = RatioSampler(spans_all, dubs_all)
        with open(args.styles, encoding="utf-8") as f:
            specs = [ln.strip().split("|") for ln in f if ln.strip() and not ln.startswith("#")]
        for name, source, minutes in specs:
            d = prepare_extra(name, source, float(minutes), args.styles_root, args.asr)
            if d is None:
                continue
            words = load_words(os.path.join(d, "words.json"))
            if len(words) < 50:
                print(f"[p1a] {name}: too few words ({len(words)}); skipped", flush=True)
                continue
            starts, ends = lines_from_words(words)
            states, sstats = visual_states(os.path.join(d, "video.mp4"))
            motion, fps = motion_energy(os.path.join(d, "video.mp4"))
            total = max(ends[-1] + 1.0, len(motion) / fps)
            rng = np.random.default_rng(0)
            draws = []
            for k in range(args.mc):
                dubs = sampler.draw([e - s for s, e in zip(starts, ends)], rng)
                draws.append(run_conditions(args, name, starts, ends, dubs, words, states, motion, fps, total, log=False))
            agg = {}
            for cname in draws[0]:
                vals = {m: [dr[cname].get(m) for dr in draws if dr[cname].get("status") == "optimal"]
                        for m in ("video_pct_runtime", "max_speed", "mean_abs_drift_s", "max_abs_drift_s")}
                agg[cname] = {m: {"mean": round(float(np.mean(v)), 3), "sd": round(float(np.std(v)), 3)} for m, v in vals.items() if v}
                agg[cname]["n_ok"] = len(vals["video_pct_runtime"])
                trial(args, "anchors-style", lambda a=agg[cname]: a,
                      lambda a: {f"{m}_mean": a[m]["mean"] for m in ("video_pct_runtime", "mean_abs_drift_s") if m in a},
                      f"{name}:{cname}", {"mc": args.mc, "n_lines": len(starts)})
            agg["visual"] = sstats
            agg["n_lines"] = len(starts)
            agg["n_deictic"] = draws[0]["state+deictic"].get("n_windows", {}).get("deictic")
            report["styles"][name] = agg
            print(f"[p1a] {name}: {sstats} " + json.dumps({c: a.get("video_pct_runtime") for c, a in agg.items() if isinstance(a, dict)}),
                  flush=True)

    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, default=float)
    print(bench.markdown_table(RESULTS, ["video_pct_runtime", "max_speed", "mean_abs_drift_s", "max_abs_drift_s"]))
    print(f"[p1a] done in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
