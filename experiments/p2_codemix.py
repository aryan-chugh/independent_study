"""P2 code-mixing benchmark: MT baseline vs debate (A) vs POS rules (B) vs frequency (C) vs BTP hybrid.

Synthetic smoke run (fake MT + fake personas, no keys):
    python experiments/p2_codemix.py --synthetic

Gold set with real models:
    python experiments/p2_codemix.py --translator sarvam --llm gemini:gemini-2.5-flash
    python experiments/p2_codemix.py --translator openai:qwen2.5:7b-instruct --llm openai:qwen2.5:7b-instruct \
        --student-llm gemini:gemini-2.5-flash

Your own lecture (no gold, so only CMI / duration / cost are reported):
    python experiments/p2_codemix.py --sentences lecture_sentences.txt --translator sarvam --llm gemini:gemini-2.5-flash
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from isdub.core import bench  # noqa: E402
from isdub.core.llm import LLMTranslator, get_llm, get_translator  # noqa: E402
from isdub.p2_codemix import (  # noqa: E402
    FrequencySelector,
    debate_translate,
    hybrid_translate,
    keyness_terms,
    load_eval_set,
    pos_keep_terms,
    pos_keep_terms_filtered,
    translate_constrained,
)
from isdub.p2_codemix import metrics as M  # noqa: E402
from isdub.p2_codemix.path_a_debate import debate_stats  # noqa: E402
from isdub.p2_codemix.synthetic import synthetic_llm  # noqa: E402
from isdub.p2_codemix.terms import TermMatcher  # noqa: E402


def main(argv: list[str] | None = None) -> list[bench.TrialResult]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true", help="fake MT/LLM on the bundled gold set")
    ap.add_argument("--sentences", help="text file, one English sentence per line (no gold)")
    ap.add_argument("--eval-set", help="gold JSON (default: bundled data/eval_sentences.json)")
    ap.add_argument("--translator", default="sarvam", help="sarvam | gemini:<model> | openai:<model>")
    ap.add_argument("--llm", help="LLM for debate / tier-2 extraction, e.g. gemini:gemini-2.5-flash")
    ap.add_argument("--student-llm", help="separate model for the Student persona (fights persona collapse)")
    ap.add_argument("--tgt", default="hi")
    ap.add_argument("--method", default="mask", choices=["mask", "prompt"], help="constraint enforcement")
    ap.add_argument("--paths", default="baseline,A,B,C,hybrid")
    ap.add_argument("--max-rounds", type=int, default=4)
    ap.add_argument("--no-determinism", action="store_true", help="skip the second run used to test determinism")
    ap.add_argument("--out", default="runs/p2")
    ap.add_argument("--log", default="runs/p2.jsonl")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)

    if args.sentences:
        with open(args.sentences, encoding="utf-8") as f:
            sources = [ln.strip() for ln in f if ln.strip()]
        gold = refs = None
    else:
        items = load_eval_set(args.eval_set)
        sources = [it["src"] for it in items]
        gold = [it["keep"] for it in items]
        refs = [it["ref"] for it in items]

    if args.synthetic:
        llm = student = synthetic_llm()
        translator = LLMTranslator(llm)
    else:
        translator = get_translator(args.translator)
        llm = get_llm(args.llm) if args.llm else None
        student = get_llm(args.student_llm) if args.student_llm else llm
    wanted = set(args.paths.split(","))
    if wanted & {"B", "C"}:
        # Model loading is a one-off cost, not per-lecture latency: keep it out of the trials.
        from isdub.p2_codemix.path_b_pos import load_spacy
        from isdub.p2_codemix.path_c_frequency import WordfreqSource

        load_spacy()("warm up")
        WordfreqSource().zipf("warm", "hi")
    results: list[bench.TrialResult] = []

    def run(path: str, variant: str, fn, params: dict | None = None, extra=None) -> None:
        """``fn`` returns (outputs, details); details feed extra metrics and the artifact file."""

        def evaluate(res):
            outs, details = res
            m = M.evaluate(sources, outs, gold, refs, tgt=args.tgt)
            if extra:
                m.update(extra(details))
            if not args.no_determinism:
                m["deterministic"] = fn()[0] == outs
            return m

        out, r = bench.run_trial("p2", path, fn, evaluate, variant=variant, params=params or {}, log_path=args.log)
        results.append(r)
        if out is not None:
            fname = re.sub(r"[^\w.+-]", "_", f"{path}_{variant}") + ".jsonl"
            with open(os.path.join(args.out, fname), "w", encoding="utf-8") as f:
                for i, s in enumerate(sources):
                    row = {"src": s, "out": out[0][i]}
                    if isinstance(out[1], list) and i < len(out[1]) and isinstance(out[1][i], dict):
                        row.update(out[1][i])
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def keep_list_path(selector):
        def fn():
            res = [translate_constrained(translator, s, selector(s), method=args.method, tgt=args.tgt) for s in sources]
            return [r.out for r in res], [{"keep": r.keep_terms, "missing": r.missing_terms,
                                           "sentinel_failures": r.sentinel_failures} for r in res]
        return fn

    def constraint_stats(details):
        return {"flags": sum(len(d["missing"]) for d in details),
                "sentinel_failures": sum(d["sentinel_failures"] for d in details),
                "mean_keep_terms": round(sum(len(d["keep"]) for d in details) / len(details), 2)}

    if "baseline" in wanted:
        run("baseline", "mt-codemixed", keep_list_path(lambda s: []), extra=constraint_stats)

    if "A" in wanted and llm is not None:
        for bs in (1, 5):
            def fn_a(bs=bs):
                outs, traces = debate_translate(sources, llm, student, batch_size=bs, max_rounds=args.max_rounds)
                return outs, traces
            run("A", "debate-sentence" if bs == 1 else f"debate-batch{bs}", fn_a,
                {"batch_size": bs, "max_rounds": args.max_rounds, "student": args.student_llm or args.llm},
                extra=lambda traces: {k: round(v, 3) for k, v in debate_stats(traces).items()})

    if "B" in wanted:
        run("B", "B1-pos", keep_list_path(pos_keep_terms), extra=constraint_stats)
        for tau in (4.0, 4.5, 5.0):
            run("B", f"B2-pos+zipf<{tau}", keep_list_path(lambda s, tau=tau: pos_keep_terms_filtered(s, tau=tau)),
                {"tau": tau}, extra=constraint_stats)

    if "C" in wanted:
        mt_for_lookup = None if args.synthetic else translator
        for tau in (3.0, 3.8, 4.5):
            sel = FrequencySelector(tau_fam=tau, translator=mt_for_lookup)
            run("C", f"freq-tau{tau}", keep_list_path(sel.keep_terms), {"tau_fam": tau, "tau_tech": sel.tau_tech},
                extra=constraint_stats)
        key = TermMatcher([t for t, _ in keyness_terms(" ".join(sources), min_count=1)])
        sel = FrequencySelector(tau_fam=3.8, translator=mt_for_lookup)
        run("C", "freq-tau3.8+keyness",
            keep_list_path(lambda s: sel.keep_terms(s) + [m.term for m in key.find(s)]),
            {"tau_fam": 3.8, "keyness_terms": len(key)}, extra=constraint_stats)

    if "hybrid" in wanted:
        tiers = [("llm", args.method), ("llm", "prompt" if args.method == "mask" else "mask"), ("keyness", args.method)]
        for tier2, method in tiers:
            if tier2 == "llm" and llm is None:
                continue
            def fn_h(tier2=tier2, method=method):
                h = hybrid_translate(sources, translator, llm, tier2=tier2, method=method, tgt=args.tgt)
                return [o.out for o in h.outputs], h
            run("hybrid", f"btp-4tier[{tier2},{method}]", fn_h, {"tier2": tier2, "method": method},
                extra=lambda h: {"flags": len(h.flags), "tier2_terms": len(h.tier2_terms),
                                 "tier2_failed": h.tier2_failed,
                                 "sentinel_failures": sum(o.sentinel_failures for o in h.outputs)})

    print(bench.markdown_table(results, ["term_recall", "over_retention", "cmi", "chrf", "duration_ratio", "flags",
                                         "mean_rounds", "deterministic"]))
    return results


if __name__ == "__main__":
    main()
