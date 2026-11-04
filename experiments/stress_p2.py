"""P2 stress suite: every code-mixing path against adversarial cases.

    python experiments/stress_p2.py                  # offline: fake MT, scripted personas
    python experiments/stress_p2.py --quick          # CI-sized subset
    python experiments/stress_p2.py --translator hf:Qwen/Qwen3-8B@4bit --llm hf:Qwen/Qwen3-8B@4bit

Writes ``runs/stress_p2.jsonl`` (one trial per case x path) and
``runs/stress_p2/summary.md`` (per-case tables plus a failure analysis).
Adversarial-MT cases wrap whichever translator is used, so with a real model
they test the real model *plus* the specific placeholder corruption.
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from isdub.core import bench  # noqa: E402
from isdub.core.llm import ScriptedLLM, get_llm, get_translator  # noqa: E402
from isdub.p2_codemix import (  # noqa: E402
    FrequencySelector,
    TermMatcher,
    debate_translate,
    glossary_terms,
    hybrid_translate,
    keyness_terms,
    pos_keep_terms,
    pos_keep_terms_filtered,
    translate_constrained,
)
from isdub.p2_codemix.path_a_debate import debate_stats  # noqa: E402
from isdub.p2_codemix.synthetic import synthetic_llm  # noqa: E402
from isdub.stress.p2_cases import (  # noqa: E402
    AdversarialTranslator,
    P2Case,
    all_cases,
    debate_responder,
    output_scores,
    policy_scores,
)

PROBLEM = "p2-stress"
# A metric outside these bounds puts a (case, path) into the failure analysis.
THRESHOLDS = {
    "policy_recall": (">=", 0.8), "policy_false_keep": ("<=", 0.25), "non_latin_keeps": ("<=", 0),
    "out_term_recall": (">=", 0.8), "numbers_preserved": (">=", 1.0), "empty_outputs": ("<=", 0),
    "flag_recall": (">=", 1.0), "flag_precision": (">=", 0.8),
}
NO_POLICY_EXPECTATION = {"none"}  # the unconstrained baseline is scored but expected to fail recall


def keep_list_paths(llm):
    gl = TermMatcher(glossary_terms())
    sel = FrequencySelector(tau_fam=3.8)
    paths = {
        "none": lambda srcs: [[] for _ in srcs],
        "B1-pos": lambda srcs: [pos_keep_terms(s) for s in srcs],
        "B2-pos+zipf<4.5": lambda srcs: [pos_keep_terms_filtered(s, tau=4.5) for s in srcs],
        "C-freq3.8": lambda srcs: [sel.keep_terms(s) for s in srcs],
        "C-freq3.8+keyness": lambda srcs: _with_keyness(srcs, sel),
        "glossary": lambda srcs: [[m.term for m in gl.find(s)] for s in srcs],
    }
    return paths


def _with_keyness(srcs, sel):
    key = TermMatcher([t for t, _ in keyness_terms(" ".join(srcs), min_count=1)])
    return [sel.keep_terms(s) + [m.term for m in key.find(s)] for s in srcs]


def run_case(case: P2Case, args, base_translator, llm, log: str) -> list[bench.TrialResult]:
    results = []

    def trial(path, fn, ev, params=None):
        _, r = bench.run_trial(PROBLEM, path, fn, ev, variant=case.name,
                               params={"tags": case.tags, "adversary": case.adversary, **(params or {})},
                               log_path=log)
        results.append(r)

    if case.debate:
        persona = ScriptedLLM(debate_responder(case.debate))

        def fn():
            return debate_translate(case.sources, persona, persona, max_rounds=args.max_rounds)

        def ev(res):
            outs, traces = res
            m = output_scores(case, outs)
            m.update({k: round(v, 3) for k, v in debate_stats(traces).items()})
            m["max_rounds_hit"] = sum(t.stop_reason == "max_rounds" for t in traces)
            m["stop_reasons"] = ",".join(sorted({t.stop_reason for t in traces}))
            return m

        trial("A-debate", fn, ev, {"pathology": case.debate})
        return results

    methods = ["mask", "prompt"] if case.adversary != "none" else ["mask"]
    for name, select in keep_list_paths(llm).items():
        for method in methods:
            def fn(select=select, method=method):
                tr = AdversarialTranslator(case.adversary, base_translator)
                keeps = select(case.sources)
                outs = [translate_constrained(tr, s, k, method=method, tgt=args.tgt)
                        for s, k in zip(case.sources, keeps)]
                return keeps, outs, tr.calls

            def ev(res, name=name):
                keeps, outs, calls = res
                # Adversarial cases test enforcement; policy is scored once, in the policy cases.
                score_policy = name not in NO_POLICY_EXPECTATION and case.adversary == "none"
                m = policy_scores(case, keeps) if score_policy else {}
                m.update(output_scores(case, [o.out for o in outs], outs))
                m["mt_calls"] = calls
                return m

            trial(name if method == "mask" else f"{name}[prompt]", fn, ev, {"method": method})

    for tier2 in (["llm", "keyness"] if llm is not None else ["keyness"]):
        def fn_h(tier2=tier2):
            tr = AdversarialTranslator(case.adversary, base_translator)
            h = hybrid_translate(case.sources, tr, llm, tier2=tier2, method="mask", tgt=args.tgt)
            return h, tr.calls

        def ev_h(res):
            h, calls = res
            keeps = [o.keep_terms for o in h.outputs]
            m = policy_scores(case, keeps) if case.adversary == "none" else {}
            m.update(output_scores(case, [o.out for o in h.outputs], h.outputs))
            m.update({"mt_calls": calls, "flags": len(h.flags), "tier2_failed": int(h.tier2_failed)})
            return m

        trial(f"hybrid[{tier2}]", fn_h, ev_h, {"tier2": tier2})

    if case.adversary == "none" and llm is not None:
        def fn_a():
            return debate_translate(case.sources, llm, llm, max_rounds=args.max_rounds)

        def ev_a(res):
            outs, traces = res
            m = output_scores(case, outs)
            m.update({k: round(v, 3) for k, v in debate_stats(traces).items()})
            return m

        trial("A-debate", fn_a, ev_a)
    return results


def failures(results: list[bench.TrialResult]) -> list[str]:
    out = []
    for r in results:
        if r.error:
            out.append(f"- **{r.variant} / {r.path}**: CRASH `{r.error}`")
            continue
        bad = []
        for k, (op, thr) in THRESHOLDS.items():
            v = r.metrics.get(k)
            if v is None or (r.path.startswith("none") and k.startswith(("policy", "out_term"))):
                continue
            if (op == ">=" and v < thr) or (op == "<=" and v > thr):
                bad.append(f"{k}={v} (want {op} {thr})")
        if r.metrics.get("max_rounds_hit"):
            bad.append(f"debate hit max_rounds on {r.metrics['max_rounds_hit']} item(s)")
        if bad:
            out.append(f"- **{r.variant} / {r.path}**: " + "; ".join(bad))
    return out


def write_summary(results: list[bench.TrialResult], cases: list[P2Case], path: str, header: str) -> None:
    keys = ["policy_recall", "policy_false_keep", "out_term_recall", "numbers_preserved", "flag_precision",
            "flag_recall", "sentinel_recovery", "sentinels_repaired", "fallbacks", "retries", "mt_calls",
            "mean_rounds", "stop_reasons"]
    lines = [f"# P2 stress results\n\n{header}\n"]
    for c in cases:
        rows = [r for r in results if r.variant == c.name]
        lines.append(f"\n## {c.name}  `{', '.join(c.tags)}`\n\n{c.notes}\n")
        present = [k for k in keys if any(k in r.metrics for r in rows)]
        lines.append(bench.markdown_table(rows, present))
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
    ap.add_argument("--translator", help="real MT spec (default: offline fake MT)")
    ap.add_argument("--llm", help="LLM spec for tier-2 extraction and debate (default: scripted)")
    ap.add_argument("--tgt", default="hi")
    ap.add_argument("--max-rounds", type=int, default=4)
    ap.add_argument("--cases", help="comma-separated case names to run")
    ap.add_argument("--out", default="runs/stress_p2")
    ap.add_argument("--log", default="runs/stress_p2.jsonl")
    args = ap.parse_args(argv)
    if os.path.exists(args.log):
        os.remove(args.log)

    base = get_translator(args.translator) if args.translator else None
    llm = get_llm(args.llm) if args.llm else synthetic_llm()
    from isdub.p2_codemix.path_b_pos import load_spacy

    load_spacy()("warm up")
    cases = all_cases(args.quick)
    if args.cases:
        want = set(args.cases.split(","))
        cases = [c for c in cases if c.name in want]
    results = []
    for c in cases:
        results += run_case(c, args, base, llm, args.log)
    header = (f"translator: `{args.translator or 'offline fake MT'}`, llm: `{args.llm or 'scripted personas'}`, "
              f"{len(cases)} cases, {len(results)} trials")
    write_summary(results, cases, os.path.join(args.out, "summary.md"), header)
    crashes = sum(1 for r in results if r.error)
    print(f"{len(results)} trials, {crashes} crashes, {len(failures(results))} below threshold "
          f"-> {os.path.join(args.out, 'summary.md')}")
    return results


if __name__ == "__main__":
    main()
