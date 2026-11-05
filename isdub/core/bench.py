"""Quality-cost-latency trial harness.

Every solution path is run through :func:`run_trial`, which records wall time,
peak Python memory, LLM calls/tokens (via :mod:`isdub.core.llm` usage counters)
and whatever quality metrics the path's evaluator returns. Results are appended
to a JSONL file so repeated runs build up a comparable table, and
:func:`markdown_table` turns them into the comparison the IS document asks for.
"""
from __future__ import annotations

import json
import os
import platform
import time
import tracemalloc
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

from . import llm as llm_mod


@dataclass
class TrialResult:
    problem: str
    path: str
    variant: str
    latency_s: float
    peak_mem_mb: float
    llm_calls: int
    llm_input_tokens: int
    llm_output_tokens: int
    metrics: dict[str, Any] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    timestamp: str = ""
    host: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, default=_json_default)


def _json_default(o: Any) -> Any:
    try:
        import numpy as np

        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:  # pragma: no cover
        pass
    return str(o)


def run_trial(
    problem: str,
    path: str,
    fn: Callable[[], Any],
    evaluate: Callable[[Any], dict[str, Any]] | None = None,
    *,
    variant: str = "default",
    params: dict[str, Any] | None = None,
    log_path: str | None = None,
    track_memory: bool = True,
) -> tuple[Any, TrialResult]:
    """Run ``fn`` once, measure it, then score its output with ``evaluate``.

    Evaluation time is *not* counted in latency. Exceptions are captured into the
    result instead of aborting a benchmark sweep.
    """
    before = llm_mod.USAGE.snapshot()
    if track_memory:
        tracemalloc.start()
    t0 = time.perf_counter()
    output, error = None, None
    try:
        output = fn()
    except Exception as e:  # noqa: BLE001 - a failed path is a data point
        error = f"{type(e).__name__}: {e}"
    latency = time.perf_counter() - t0
    peak = 0.0
    if track_memory:
        _, peak_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak = peak_b / 2**20
    used = llm_mod.USAGE.snapshot() - before

    metrics: dict[str, Any] = {}
    if error is None and evaluate is not None:
        try:
            metrics = evaluate(output)
        except Exception as e:  # noqa: BLE001
            error = f"evaluate failed: {type(e).__name__}: {e}"

    res = TrialResult(
        problem=problem,
        path=path,
        variant=variant,
        latency_s=round(latency, 4),
        peak_mem_mb=round(peak, 2),
        llm_calls=used.calls,
        llm_input_tokens=used.input_tokens,
        llm_output_tokens=used.output_tokens,
        metrics=metrics,
        params=params or {},
        error=error,
        timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        host=platform.node(),
    )
    if log_path:
        os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(res.to_json() + "\n")
    return output, res


def load_results(log_path: str) -> list[TrialResult]:
    out = []
    with open(log_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                if not {"problem", "path", "latency_s"} <= row.keys():
                    continue  # per-item outputs share the directory with trial logs
                # Other writers (stress suites, older runs) may add fields; keep what we know.
                out.append(TrialResult(**{k: v for k, v in row.items() if k in TrialResult.__dataclass_fields__}))
    return out


def markdown_table(results: list[TrialResult], metric_keys: list[str] | None = None) -> str:
    """Render results as a GitHub markdown table (one row per trial)."""
    if not results:
        return "_no results_"
    if metric_keys is None:
        seen: dict[str, None] = {}
        for r in results:
            for k, v in r.metrics.items():
                if isinstance(v, (int, float, bool)):
                    seen.setdefault(k, None)
        metric_keys = list(seen)
    head = ["path", "variant", "latency s", "LLM calls", "tokens in/out", *metric_keys]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in results:
        cells = [
            r.path,
            r.variant,
            f"{r.latency_s:.3f}",
            str(r.llm_calls),
            f"{r.llm_input_tokens}/{r.llm_output_tokens}",
        ]
        for k in metric_keys:
            v = r.metrics.get(k, "")
            cells.append(f"{v:.4g}" if isinstance(v, float) else str(v))
        if r.error:
            cells[1] += f" (error: {r.error[:60]})"
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
