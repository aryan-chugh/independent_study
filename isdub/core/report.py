"""``isdub-report runs/p1.jsonl [--problem p1]`` - print a markdown comparison table."""
from __future__ import annotations

import argparse

from .bench import load_results, markdown_table


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("logs", nargs="+", help="JSONL files written by experiments/*.py")
    ap.add_argument("--problem", help="only rows for this problem id (p1..p6)")
    ap.add_argument("--metrics", help="comma-separated metric columns (default: all numeric)")
    args = ap.parse_args(argv)
    rows = [r for p in args.logs for r in load_results(p)]
    if args.problem:
        rows = [r for r in rows if r.problem == args.problem]
    keys = args.metrics.split(",") if args.metrics else None
    print(markdown_table(rows, keys))


if __name__ == "__main__":
    main()
