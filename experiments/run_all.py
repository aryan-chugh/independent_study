"""Run every problem-space benchmark and collect one markdown report.

    python experiments/run_all.py                 # all six, synthetic inputs
    python experiments/run_all.py --only p1 p4    # a subset
    python experiments/run_all.py -- --llm gemini:gemini-2.5-flash   # extra args to every script

Each experiment appends to ``runs/<problem>.jsonl``; this script starts each
log fresh, runs the scripts in turn, then writes ``runs/REPORT.md``.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from isdub.core.bench import load_results, markdown_table  # noqa: E402

EXPERIMENTS = {
    "p1": ("p1_isochrony.py", "P1 Visual-acoustic desynchronisation (isochrony)"),
    "p2": ("p2_codemix.py", "P2 Code-mixing dilemma"),
    "p3": ("p3_prosody.py", "P3 Prosody and pedagogical emphasis"),
    "p4": ("p4_chunking.py", "P4 Syntactic chunking"),
    "p5": ("p5_onscreen.py", "P5 On-screen text localisation"),
    "p6": ("p6_ambience.py", "P6 Continuous audio flow and ambience"),
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", choices=list(EXPERIMENTS), help="subset of problems to run")
    ap.add_argument("--real", action="store_true", help="do not pass --synthetic (supply real inputs via extra args)")
    ap.add_argument("extra", nargs=argparse.REMAINDER, help="arguments after -- go to every experiment")
    args = ap.parse_args()
    extra = [a for a in args.extra if a != "--"]
    runs = os.path.join(ROOT, "runs")
    os.makedirs(runs, exist_ok=True)

    sections, failed = [], []
    for pid in args.only or list(EXPERIMENTS):
        script, title = EXPERIMENTS[pid]
        log = os.path.join(runs, f"{pid}.jsonl")
        if os.path.exists(log):
            os.remove(log)
        cmd = [sys.executable, os.path.join(ROOT, "experiments", script)]
        if not args.real:
            cmd.append("--synthetic")
        print(f"\n=== {title} ===\n$ {' '.join(cmd + extra)}", flush=True)
        t0 = time.perf_counter()
        rc = subprocess.call(cmd + extra, cwd=ROOT)
        took = time.perf_counter() - t0
        if rc != 0:
            failed.append(pid)
        table = markdown_table(load_results(log)) if os.path.exists(log) else "_no results logged_"
        status = "ok" if rc == 0 else f"exit code {rc}"
        sections.append(f"## {title}\n\n_{status}, {took:.1f} s wall_\n\n{table}\n")

    report = os.path.join(runs, "REPORT.md")
    with open(report, "w", encoding="utf-8") as f:
        f.write("# Educational dubbing research trials: results\n\n")
        f.write("Latency excludes evaluation. LLM calls exclude cache hits.\n\n")
        f.write("\n".join(sections))
    print(f"\nWrote {report}" + (f"; failed: {', '.join(failed)}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
