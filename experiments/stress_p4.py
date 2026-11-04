"""P4 stress suite: every chunking path against adversarial transcripts.

    python experiments/stress_p4.py              # offline; Path B uses distilgpt2 if cached
    python experiments/stress_p4.py --quick      # CI-sized subset
    python experiments/stress_p4.py --lm none    # skip the causal LM
    python experiments/stress_p4.py --lm HuggingFaceTB/SmolLM2-360M   # e.g. on ADA

Writes ``runs/stress_p4.jsonl`` (one trial per case x path) and
``runs/stress_p4/summary.md`` (per-case tables plus a failure analysis).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from isdub.core import bench  # noqa: E402
from isdub.p4_chunking import (  # noqa: E402
    CausalBoundaryLM,
    HybridConfig,
    fixed_interval,
    fuse_with_pauses,
    heuristic_boundary_probs,
    hybrid_chunk,
    lm_dp_chunk,
    sentence_greedy,
    silence_greedy,
    syntax_features,
    threshold_chunk,
)
from isdub.p4_chunking import metrics as M  # noqa: E402
from isdub.p4_chunking.common import load_spacy, repair_timestamps  # noqa: E402
from isdub.stress.p4_cases import P4Case, all_cases  # noqa: E402

PROBLEM = "p4-stress"
THRESHOLDS = {
    "invalid_bounds": ("<=", 0), "too_long": ("<=", 0), "too_short": ("<=", 0),
    "clean_cut_rate": (">=", 0.7), "mid_clause_split_rate": ("<=", 0.2),
}
# cut_f1 (vs one oracle cut set) is reported, not thresholded: many cut sets are equally good.
# Reference baselines are scored but not expected to meet the bar.
REFERENCE = {"baseline/fixed", "baseline/silence"}


def paths(case: P4Case, lm) -> dict:
    t, lo, hi = case.target, case.min_dur, case.max_dur
    kw = dict(target=t, min_dur=lo, max_dur=hi)
    p = {
        "baseline/sentence-greedy": lambda w: sentence_greedy(w, t, hi),
        "baseline/fixed": lambda w: fixed_interval(w, t),
        "baseline/silence": lambda w: silence_greedy(w, t, min_dur=max(lo, t * 2 / 3), max_dur=min(hi, t * 4 / 3)),
        "A/parser+dp": lambda w: hybrid_chunk(w, HybridConfig(**kw))[0],
        "A/parser+dp-strict": lambda w: hybrid_chunk(w, HybridConfig(strict=True, **kw))[0],
        "A/parser+dp-nopunct": lambda w: hybrid_chunk(w, HybridConfig(strip_punct=True, **kw))[0],
        "B/heuristic-threshold": lambda w: threshold_chunk(w, heuristic_boundary_probs(w), theta=0.5,
                                                            min_dur=max(lo, t * 2 / 3), max_dur=hi),
        "B/heuristic+dp": lambda w: lm_dp_chunk(w, heuristic_boundary_probs(w), **kw),
    }
    if lm is not None:
        name = lm.model_name.split("/")[-1]
        cache: dict = {}

        def probs(w):
            key = id(w)
            if key not in cache:
                cache[key] = lm.boundary_probs([x.text for x in w])
            return cache[key]

        p[f"B/{name}-threshold"] = lambda w: threshold_chunk(w, probs(w), theta=0.3, min_dur=max(lo, t * 2 / 3),
                                                             max_dur=hi)
        p[f"B/{name}+dp"] = lambda w: lm_dp_chunk(w, probs(w), **kw)
        p[f"B/{name}xpause+dp"] = lambda w: lm_dp_chunk(w, fuse_with_pauses(probs(w), w), **kw)
    return p


def score(case: P4Case, bounds: list[int], gold_cross) -> dict:
    words = repair_timestamps(case.words)  # durations are judged on sane timings
    m = M.evaluate(words, bounds, case.gold_ends, None if case.extra.get("skip_mid_clause") else gold_cross,
                   target=case.target)
    m.update(M.constraint_violations(words, bounds, case.min_dur, case.max_dur))
    if words:
        oracle = M.oracle_bounds(words, case.gold_ends, target=case.target, min_dur=case.min_dur,
                                 max_dur=case.max_dur)
        m.update(M.cut_f1(bounds, oracle))
    return m


def failures(results: list[bench.TrialResult]) -> list[str]:
    out = []
    for r in results:
        if r.error:
            out.append(f"- **{r.variant} / {r.path}**: CRASH `{r.error}`")
            continue
        bad = []
        for k, (op, thr) in THRESHOLDS.items():
            v = r.metrics.get(k)
            if v is None:
                continue
            if (op == ">=" and v < thr) or (op == "<=" and v > thr):
                bad.append(f"{k}={v} (want {op} {thr})")
        if bad:
            ref = " _(reference baseline)_" if r.path in REFERENCE else ""
            out.append(f"- **{r.variant} / {r.path}**{ref}: " + "; ".join(bad))
    return out


def write_summary(results, cases, path, header):
    keys = ["clean_cut_rate", "mid_clause_split_rate", "cut_f1", "n_chunks", "dur_mean", "dur_max", "too_long",
            "too_short", "invalid_bounds"]
    lines = [f"# P4 stress results\n\n{header}\n"]
    for c in cases:
        rows = [r for r in results if r.variant == c.name]
        lines.append(f"\n## {c.name}  `{', '.join(c.tags)}`\n\n{c.notes}\n")
        lines.append(bench.markdown_table(rows, keys))
    fails = failures(results)
    lines.append("\n## Failure analysis\n")
    lines.append("\n".join(fails) if fails else "No case fell outside the thresholds.")
    lines.append("\n\nThresholds: " + ", ".join(f"{k} {op} {v}" for k, (op, v) in THRESHOLDS.items()))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> list[bench.TrialResult]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--lm", default="distilgpt2", help="causal LM for Path B ('none' to skip)")
    ap.add_argument("--cases", help="comma-separated case names")
    ap.add_argument("--out", default="runs/stress_p4")
    ap.add_argument("--log", default="runs/stress_p4.jsonl")
    args = ap.parse_args(argv)
    if os.path.exists(args.log):
        os.remove(args.log)

    load_spacy()("warm up")
    lm = None
    if args.lm != "none":
        try:
            t0 = time.perf_counter()
            lm = CausalBoundaryLM(args.lm)
            print(f"loaded {args.lm} in {time.perf_counter() - t0:.1f} s")
        except Exception as e:  # noqa: BLE001 - offline: run the no-LM paths only
            print(f"[stress_p4] could not load {args.lm} ({type(e).__name__}: {e}); LM paths skipped")
    cases = all_cases(args.quick)
    if args.cases:
        want = set(args.cases.split(","))
        cases = [c for c in cases if c.name in want]
    results = []
    for c in cases:
        gold_cross = syntax_features(c.gold_words).crossing if c.gold_words else None
        for name, fn in paths(c, lm).items():
            _, r = bench.run_trial(PROBLEM, name, lambda fn=fn, c=c: fn(c.words),
                                   lambda b, c=c: score(c, b, gold_cross), variant=c.name,
                                   params={"tags": c.tags, "target": c.target}, log_path=args.log)
            results.append(r)
    header = f"LM: `{args.lm if lm else 'none'}`, {len(cases)} cases, {len(results)} trials"
    write_summary(results, cases, os.path.join(args.out, "summary.md"), header)
    print(f"{len(results)} trials, {sum(1 for r in results if r.error)} crashes, "
          f"{len(failures(results))} below threshold -> {os.path.join(args.out, 'summary.md')}")
    return results


if __name__ == "__main__":
    main()
