"""P7 regional tonality: fingerprints, nativeness classifier, Path A/B/C head to head.

    python experiments/p7_regional.py --synthetic              # no downloads; ground truth known
    python experiments/p7_regional.py --synthetic --quick      # CI size
    python experiments/p7_regional.py --langs bn,or,te,hi --n-clips 200 [--cer] [--indictts]
                                      [--tts-audio flat_tts.wav ...] [--f0 harvest|dio]

Real-data mode downloads a few hundred FLEURS validation clips per language (CC-BY-4.0, kept in the
Hugging Face cache, never in the repo), builds fingerprints, writes them to
``isdub/p7_regional/data/fingerprints/`` and evaluates every path. Results go to ``runs/p7.jsonl``
and a markdown summary to ``runs/p7/summary.md``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from isdub.core import bench  # noqa: E402
from isdub.p7_regional import path_b_reference as pb  # noqa: E402
from isdub.p7_regional import path_c_rules as pc  # noqa: E402
from isdub.p7_regional.build import build_set, save_set  # noqa: E402
from isdub.p7_regional.evaluate import (evaluate_variants, flatten_prosody, format_results,  # noqa: E402
                                        standard_variants)
from isdub.p7_regional.features import analyse_clip  # noqa: E402
from isdub.p7_regional.fingerprint import ClipRecord  # noqa: E402
from isdub.p7_regional.metrics import NativenessClassifier, asr_available, asr_cer, separability  # noqa: E402
from isdub.p7_regional.profile import Profile  # noqa: E402
from isdub.p7_regional.synthetic import SYNTH_LANGS, flat_tts_clip, synth_corpus  # noqa: E402

PROBLEM = "p7"


def trial(args, path, fn, ev=None, variant="default", params=None):
    out, r = bench.run_trial(PROBLEM, path, fn, ev, variant=variant, params=params or {}, log_path=args.log)
    RESULTS.append(r)
    return out


RESULTS: list = []
CER_VARIANTS = {"baseline", "resynth(alpha=0)", "A:default"}  # ASR is slow on CPU; check the key ones


def synthetic_records(n_clips: int, n_speakers: int, seed: int = 3):
    recs, truth = [], {}
    for name, prof in SYNTH_LANGS.items():
        for i, c in enumerate(synth_corpus(prof, n_clips=n_clips, n_speakers=n_speakers, seed=seed)):
            cp = analyse_clip(c.y, c.sr)
            r = ClipRecord.from_prosody(cp, f"{name}-{i}", name, c.speaker)
            r.features["_median_f0"] = cp.median_f0
            recs.append(r)
            truth.setdefault(name, []).append(c.truth)
    return recs, truth


def recovery_error(fps, truth) -> dict:
    out = {}
    for lang, tr in truth.items():
        t_rate = float(np.mean([t["art_rate"] for t in tr]))
        t_npvi = float(np.nanmean([t["npvi_v"] for t in tr]))
        out[f"{lang}_rate_err_pct"] = 100 * (fps[lang].feat("art_rate") - t_rate) / t_rate
        out[f"{lang}_npvi_err"] = fps[lang].feat("npvi_v") - t_npvi
    rates_true = [np.mean([t["art_rate"] for t in tr]) for tr in truth.values()]
    rates_meas = [fps[l].feat("art_rate") for l in truth]
    out["rate_rank_corr"] = float(np.corrcoef(rates_true, rates_meas)[0, 1])
    return out


def run_synthetic(args):
    n_clips, n_spk = (16, 6) if args.quick else (30, 8)
    recs, truth = trial(args, "fingerprint", lambda: synthetic_records(n_clips, n_spk), lambda o: {"n_records": len(o[0])},
                        "synthetic corpora")
    meta = {l: {"name": "synthetic", "speaker_proxy": "synthetic speaker ids"} for l in SYNTH_LANGS}
    lib, fps = trial(args, "fingerprint", lambda: build_set(recs, list(SYNTH_LANGS), meta, k=6, n_boot=200),
                     lambda o: recovery_error(o[1], truth), "build+recovery")
    clf = NativenessClassifier(lib)
    rep = trial(args, "nativeness", lambda: clf.cross_validate(recs, n_splits=4, n_permutations=0 if args.quick else 50),
                lambda r: {"accuracy": r.accuracy, "chance": r.chance, "macro_f1": r.macro_f1, "n_groups": r.n_groups},
                "grouped CV")
    clf.fit(recs)
    print("\nconfusion (rows true):", rep.languages, "\n", rep.confusion, "\nseparability:", separability(rep))

    n_flat = 3 if args.quick else 6
    flat = [flat_tts_clip(seed=s, base_f0=130 if s % 2 else 210) for s in range(n_flat)]
    clips = [{"y": c.y, "sr": c.sr} for c in flat]
    variants = standard_variants(args.f0)
    if args.quick:
        variants = {k: v for k, v in variants.items() if k in ("baseline", "resynth(alpha=0)", "generic-ramp", "A:default")}
    sections = []
    for target in ("synB", "synC"):
        prof = Profile.from_fingerprint(fps[target], lib)
        res = trial(args, "A", lambda: evaluate_variants(clips, fps[target], lib, clf, variants, prof, target, n_boot=200),
                    lambda rs: {f"{r.name}|dist_total": r.metrics.get("dist_total", (np.nan,))[0] for r in rs},
                    f"flat-tts -> {target}", {"alpha": 0.8})
        sections.append(f"### Path A: flat TTS toward {target}\n\n" + format_results(res))
    # Path B: retrieval quality (no TTS needed)
    for lang in list(SYNTH_LANGS)[:2 if args.quick else 4]:
        trial(args, "B", lambda lang=lang: pb.selection_quality(recs, lib, lang, lambda r, l: _fp_from(r, l, lib, meta),
                                                           k=4, n_random=60, n_splits=3),
              lambda o: {"beat_fraction": o["mean_beat_fraction"], "gap": o["mean_gap"]}, f"retrieval {lang}")
    # Path C
    rules = trial(args, "C", lambda: pc.build_rules(fps, tts_art_rate=5.5),
                  lambda r: {"n_rulesets": len(r)}, "rule pack")
    sample = ["यह एक परीक्षण वाक्य है, जिसमें gradient descent शब्द है।"]
    ok = 0
    for lang, rs in rules.items():
        for dialect in ("google", "azure"):
            ok += int(pc.validate_ssml(pc.to_ssml(sample, rs, dialect, english_terms=["gradient descent"])))
    print("\nrule pack:", {l: (round(r.rate_pct, 1), r.pause_ms and round(r.pause_ms), r.descriptors) for l, r in rules.items()})
    print(f"SSML documents valid: {ok}/{2 * len(rules)}")
    return sections


def _fp_from(records, language, lib, meta):
    from isdub.p7_regional.fingerprint import build_fingerprint

    return build_fingerprint(records, lib, language, meta.get(language, {}), n_boot=50)


def run_real(args):
    from isdub.p7_regional.corpus import LANGS, load_records

    langs = [l.strip() for l in args.langs.split(",") if l.strip()]
    for l in langs:
        if l not in LANGS:
            raise SystemExit(f"unknown language {l!r}; known: {', '.join(LANGS)}")
    all_recs, metas = [], {}
    for l in langs:
        recs, meta = trial(args, "fingerprint", lambda l=l: load_records(l, "fleurs", n_clips=args.n_clips),
                           lambda o: {"n_clips": len(o[0]), "n_speakers": len({r.speaker for r in o[0]})}, f"load fleurs/{l}")
        all_recs += recs
        metas[l] = meta
    lib, fps = trial(args, "fingerprint", lambda: build_set(all_recs, langs, metas, k=8, n_boot=500),
                     lambda o: {f"{l}_art_rate": o[1][l].feat("art_rate") for l in langs}, "build")
    name = "fleurs_" + "-".join(langs)
    path = save_set(name, lib, fps)
    print("fingerprints saved to", path)

    clf = NativenessClassifier(lib)
    rep = trial(args, "nativeness", lambda: clf.cross_validate(all_recs, n_splits=5, n_permutations=args.permutations),
                lambda r: {"accuracy": r.accuracy, "chance": r.chance, "macro_f1": r.macro_f1, "n_groups": r.n_groups,
                           "perm_p": r.permutation_p if r.permutation_p is not None else float("nan")}, "grouped CV (FLEURS)")
    clf.fit(all_recs)
    sep = separability(rep)
    print("\nconfusion (rows true):", rep.languages, "\n", rep.confusion, "\nper-language recall:", rep.per_language_recall,
          "\npairwise AUC:", rep.pairwise_auc, "\nseparability:", sep)

    cross = {}
    if args.indictts:
        ind_recs = []
        for l in langs:
            r, m = trial(args, "fingerprint", lambda l=l: load_records(l, "indictts", n_clips=args.indic_clips),
                         lambda o: {"n_clips": len(o[0])}, f"load indictts/{l}")
            ind_recs += r
        pred = np.array([max(clf.posterior(r).items(), key=lambda kv: kv[1])[0] for r in ind_recs])
        truth_l = np.array([r.language for r in ind_recs])
        cross = {"cross_corpus_accuracy": float((pred == truth_l).mean()), "n": len(ind_recs),
                 "per_language": {l: float((pred[truth_l == l] == l).mean()) for l in langs if (truth_l == l).any()}}
        print("\ncross-corpus (train FLEURS -> test IndicTTS):", cross)

    # Path B retrieval
    for l in langs:
        try:
            q = trial(args, "B", lambda l=l: pb.selection_quality(all_recs, lib, l, lambda r, lang: _fp_from(r, lang, lib, metas), k=5, n_random=200, n_splits=4),
                      lambda o: {"beat_fraction": o["mean_beat_fraction"], "gap": o["mean_gap"], "gap_lo": o["gap_ci95"][0]}, f"retrieval {l}")
            print(f"retrieval {l}: beats {100 * q['mean_beat_fraction']:.0f}% of random picks; gap {q['mean_gap']:.3f} CI {q['gap_ci95']}")
        except ValueError as e:
            print(f"retrieval {l}: skipped ({e})")

    # Path C
    rules = trial(args, "C", lambda: pc.build_rules(fps, tts_art_rate=None), lambda r: {"n_rulesets": len(r)}, "rule pack")
    for l, rs in rules.items():
        print(f"rules {l}: rate {rs.rate_pct:+.1f}%  pause {rs.pause_ms and round(rs.pause_ms)} ms  drift {rs.drift_st and round(rs.drift_st, 2)} st  {rs.descriptors}")

    # Path A on real clips: flatten real held-out clips (ground truth known), then transplant back / across
    sections = []
    cer_fn = None
    if args.cer:
        if asr_available():
            cer_fn = lambda y, sr, text, lang: asr_cer(y, sr, text, lang or "hi")  # noqa: E731
        else:
            print("faster-whisper is not installed in this environment; CER skipped")
    from isdub.p7_regional.corpus import iter_fleurs

    used = {r.clip_id for r in all_recs}
    variants = standard_variants(args.f0)
    for l in langs:
        clips = []
        for rc in iter_fleurs(l, "validation", n_max=400, seed=1):
            if rc.clip_id in used or not (3.0 <= len(rc.y) / rc.sr <= 10.0) or not analyse_clip(rc.y, rc.sr).quality["usable"]:
                continue   # some FLEURS recordings contain no voiced speech at all; they cannot be evaluated
            clips.append({"y": flatten_prosody(rc.y, rc.sr, args.f0), "orig": rc.y, "sr": rc.sr, "text": rc.text, "language": l})
            if len(clips) >= args.n_eval:
                break
        prof = Profile.from_fingerprint(fps[l], lib)
        res = trial(args, "A", lambda: evaluate_variants(clips, fps[l], lib, clf, variants, prof, l, cer_fn=cer_fn, n_boot=300, cer_for=CER_VARIANTS),
                    lambda rs: {f"{r.name}|dist_total": r.metrics.get("dist_total", (np.nan,))[0] for r in rs},
                    f"flattened real {l} -> {l}", {"alpha": 0.8, "n_clips": len(clips)})
        # also the unflattened originals as a "native ceiling" reference
        native = evaluate_variants([{"y": c["orig"], "sr": c["sr"], "text": c["text"], "language": l} for c in clips], fps[l], lib, clf,
                                   {"native (unmodified real speech)": lambda y, sr, p: (y, {})}, prof, l, cer_fn=cer_fn, n_boot=300)
        sections.append(f"### Path A: flattened real {l} clips (n={len(clips)}) toward the {l} fingerprint\n\n" + format_results(res + native))
    return sections


def run_specificity(args):
    """Matched vs mismatched vs generic transplant on flattened real clips, from the saved fingerprint set."""
    from isdub.p7_regional.build import load_set
    from isdub.p7_regional.corpus import iter_fleurs, load_records
    from isdub.p7_regional.evaluate import format_specificity, specificity_test

    langs = [l.strip() for l in args.langs.split(",") if l.strip()]
    lib, fps = load_set("fleurs_" + "-".join(langs))
    clips_by_lang = {}
    for l in langs:
        used = {r.clip_id for r in load_records(l, "fleurs", n_clips=args.n_clips)[0]}
        clips = []
        for rc in iter_fleurs(l, "validation", n_max=400, seed=1):
            if rc.clip_id in used or not (3.0 <= len(rc.y) / rc.sr <= 10.0) or not analyse_clip(rc.y, rc.sr).quality["usable"]:
                continue
            clips.append({"y": flatten_prosody(rc.y, rc.sr, args.f0), "sr": rc.sr})
            if len(clips) >= args.n_eval:
                break
        clips_by_lang[l] = clips
    res = trial(args, "A-specificity", lambda: specificity_test(clips_by_lang, fps, lib, 0.8, args.f0),
                lambda r: {"gain_vs_mismatched": r["overall"]["gain_vs_mismatched"]["mean"],
                           "gain_vs_generic": r["overall"]["gain_vs_generic"]["mean"],
                           "gain_vs_baseline": r["overall"]["gain_vs_baseline"]["mean"]}, "matched vs mismatched vs generic")
    table = format_specificity(res)
    print("\n" + table)
    return ["### Path A specificity: does the language's own profile beat other languages' profiles?\n\n" + table]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--quick", action="store_true", help="CI-size run")
    ap.add_argument("--langs", default="bn,or,te,hi")
    ap.add_argument("--n-clips", type=int, default=200, help="FLEURS clips per language for the fingerprint")
    ap.add_argument("--n-eval", type=int, default=6, help="held-out clips per language for Path A")
    ap.add_argument("--indictts", action="store_true", help="also load IndicTTS and test cross-corpus transfer")
    ap.add_argument("--indic-clips", type=int, default=120)
    ap.add_argument("--permutations", type=int, default=100)
    ap.add_argument("--cer", action="store_true", help="measure ASR CER with faster-whisper (CPU)")
    ap.add_argument("--specificity-only", action="store_true", help="only the matched/mismatched/generic test, from the saved fingerprint set")
    ap.add_argument("--tts-audio", nargs="*", default=[], help="wav files of real TTS output to transplant")
    ap.add_argument("--f0", default="dio", choices=["harvest", "dio"], help="F0 tracker inside the transplant (dio matches the fingerprints)")
    ap.add_argument("--out", default="runs/p7")
    ap.add_argument("--log", default="runs/p7.jsonl")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.perf_counter()
    sections = run_synthetic(args) if args.synthetic else run_specificity(args) if args.specificity_only else run_real(args)
    print("\n" + bench.markdown_table(RESULTS, ["accuracy", "chance", "macro_f1", "beat_fraction", "n_clips"]))
    for s in sections:
        print("\n" + s)
    with open(os.path.join(args.out, "summary_specificity.md" if args.specificity_only else "summary.md"), "w", encoding="utf-8") as f:
        f.write("# P7 results (" + ("synthetic" if args.synthetic else args.langs) + ")\n\n" + "\n\n".join(sections) + "\n\n"
                + bench.markdown_table(RESULTS) + "\n")
    print(f"\nwrote {args.out}/summary.md in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
