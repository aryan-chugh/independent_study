"""P2 research question: is keeping an English term a property of the term, the language, or the course?

    python experiments/p2_term_propensity.py --langs hin,ben,mar,guj,tam,tel,kan,mal --max-pairs 400000
    python experiments/p2_term_propensity.py --pairs local.tsv --langs hin     # en<TAB>tgt<TAB>course

Mines every English->Indic language pair in Shiksha (NPTEL human translations) with the cross-script
rendering miner (:mod:`isdub.p2_codemix.term_propensity`). It then asks whether the keep/translate decision
generalises:

* **across languages**: Spearman correlation of term keep rates between every pair of target languages;
* **across courses**: split-half agreement over disjoint course sets, and the share of terms that some courses
  keep while others translate;
* **variance decomposition**: crossed random-effects logit, term / language / course / term x language /
  course x language (translator proxy);
* **predictability**: term features from the English side only -> keep rate, cross-validated by term
  (GroupKFold), and transfer from Hindi to the other languages;
* **script choice**: share of kept terms written in Latin vs the target script, per language and course.

The 26-sentence Hindi gold set checks the miner itself (old skeleton miner vs new), and every language
reports its labelling coverage, so a language where the method is unreliable is visible.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import sys
import time
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from isdub.core import bench  # noqa: E402
from isdub.p2_codemix import term_propensity as TP  # noqa: E402
from isdub.p2_codemix.lexicon_mining import candidate_terms  # noqa: E402
from isdub.p2_codemix.terms import DATA_DIR, glossary_terms  # noqa: E402

RESULTS: list = []


def trial(args, path, fn, ev=None, variant="default", params=None):
    out, r = bench.run_trial("p2", path, fn, ev, variant=variant, params=params or {}, log_path=args.log)
    RESULTS.append(r)
    return out


def load_corpora(args, langs: list[str]) -> dict[str, TP.Corpus]:
    corp = {l: TP.Corpus(l) for l in langs}
    seen = {l: set() for l in langs}
    if args.pairs:
        with open(args.pairs, encoding="utf-8", newline="") as f:
            for row in csv.reader(f, delimiter="\t"):
                if len(row) >= 2:
                    corp[langs[0]].add(row[0], row[1], row[2] if len(row) > 2 else "c0")
        return corp
    from p2_mine_lexicon import hub_files, iter_rows

    files = hub_files(args.dataset, os.path.join(args.out, "hub"))
    full = set()
    for p in files:
        for r in iter_rows(p):
            s, t = TP.lang_code(r.get("src_lang")), TP.lang_code(r.get("tgt_lang"))
            if s == "eng" and t in corp:
                l, en, x = t, r.get("src_text"), r.get("tgt_text")
            elif t == "eng" and s in corp:
                l, en, x = s, r.get("tgt_text"), r.get("src_text")
            else:
                continue
            if l in full or not isinstance(en, str) or not isinstance(x, str):
                continue
            h = hash((en, x))
            if h in seen[l]:
                continue
            seen[l].add(h)
            corp[l].add(en, x, r.get("course_id", "?"))
            if len(corp[l].en) >= args.max_pairs:
                full.add(l)
        print(f"[p2t] {os.path.basename(p)}: " + ", ".join(f"{l}={len(c.en)}" for l, c in corp.items()), flush=True)
        if len(full) == len(corp):
            break
    return corp


def gold_check(res: dict[str, TP.TermResult], args) -> dict:
    from p2_mine_lexicon import gold_agreement

    lex = {t: {"n": r.decided, "keep_rate": r.keep_rate if r.decided else 0.0} for t, r in res.items()}
    return gold_agreement(lex, args.threshold, args.min_n)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--langs", default="hin,ben,mar,guj,tam,tel,kan,mal")
    ap.add_argument("--dataset", default="SPRINGLab/shiksha")
    ap.add_argument("--pairs", help="local TSV (en, target, course) for one language instead of the Hub")
    ap.add_argument("--max-pairs", type=int, default=400_000, help="sentence pairs per language")
    ap.add_argument("--top", type=int, default=1500)
    ap.add_argument("--threshold", type=float, default=0.6)
    ap.add_argument("--min-n", type=int, default=5)
    ap.add_argument("--min-decided", type=int, default=20)
    ap.add_argument("--out", default="runs/p2_propensity")
    ap.add_argument("--log", default="runs/p2_propensity.jsonl")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    langs = [l.strip() for l in args.langs.split(",") if l.strip()]
    t0 = time.perf_counter()

    corp = trial(args, "propensity", lambda: load_corpora(args, langs), lambda c: {f"n_{l}": len(v.en) for l, v in c.items()},
                 "load Shiksha")
    corp = {l: c for l, c in corp.items() if len(c.en) >= 1000}
    langs = list(corp)
    with open(os.path.join(DATA_DIR, "eval_sentences.json"), encoding="utf-8") as f:
        items = json.load(f)["items"]
    from p2_mine_lexicon import gold_translated

    seed_terms = list(dict.fromkeys(glossary_terms() + sorted({t for it in items for t in it["keep"]} | gold_translated(items))))
    rng = np.random.default_rng(0)
    english = [e for c in corp.values() for e in rng.choice(c.en, min(len(c.en), 60_000), replace=False)]
    terms = [t.lower() for t in candidate_terms(english, top=args.top, extra=seed_terms)]
    terms = list(dict.fromkeys(terms))
    print(f"[p2t] {len(terms)} terms; languages {langs}", flush=True)

    results: dict[str, dict[str, TP.TermResult]] = {}
    coverage, script = {}, {}
    eng_sents: dict[str, list[str]] = {}
    courses_of: dict[str, set] = {}
    all_courses = set()
    course_tot: Counter = Counter()          # sentences per course, pooled over languages
    term_course: dict[str, Counter] = {}     # term -> course -> occurrences (all, not the capped mining sample)
    for l in langs:
        c = corp[l]
        t1 = time.perf_counter()
        c.build()
        res = {}
        course_tot.update(c.course)
        for t in terms:
            occ_ids = c.occurrences(t)
            if len(occ_ids):
                term_course.setdefault(t, Counter()).update(c.course[i] for i in occ_ids)
            r = TP.mine_term(c, t)
            if r is not None and sum(r.counts.values()):
                res[t] = r
                if t not in eng_sents:
                    eng_sents[t] = [c.en[i] for i in c.occurrences(t)[:200]]
                courses_of.setdefault(t, set()).update(r.by_course)
        all_courses |= set(c.course)
        results[l] = res
        tot = Counter()
        for r in res.values():
            tot.update(r.counts)
        n_all = sum(tot.values())
        coverage[l] = {"occurrences": n_all, "decided_share": (n_all - tot["undecided"]) / max(1, n_all),
                       **{k: tot[k] / max(1, n_all) for k in TP.LABELS}}
        kept = tot["latin"] + tot["translit"]
        script[l] = {"latin_share_of_kept": tot["latin"] / max(1, kept)}
        print(f"[p2t] {l}: {len(res)} terms mined in {time.perf_counter() - t1:.0f}s; coverage {coverage[l]['decided_share']:.2f}",
              flush=True)
        trial(args, "propensity", lambda l=l: coverage[l], lambda d: {"decided_share": d["decided_share"], "latin": d["latin"],
                                                                      "translit": d["translit"], "translated": d["translated"]},
              f"mine {l}", {"n_pairs": len(c.en), "n_terms": len(res)})
        corp[l] = None  # free the corpus before the next language
        gc.collect()

    report: dict = {"languages": langs, "n_terms": len(terms), "coverage": coverage, "script": script}
    if "hin" in results:
        report["gold_hin_new"] = trial(args, "propensity", lambda: gold_check(results["hin"], args),
                                       lambda d: {"keep_precision": d["keep_precision"], "keep_recall": d["keep_recall"],
                                                  "covered_keep": d["covered_keep"]}, "gold check (new miner, hin)")

    terms_m, langs_m, M = TP.keep_matrix(results, args.min_decided)
    report["cross_language"] = trial(args, "propensity", lambda: TP.cross_language_agreement(M, langs_m),
                                     lambda d: {"mean_rho": d["mean_rho"], "n_pairs": len(d["pairs"])}, "term keep rates across languages")
    report["split_half"] = {l: TP.split_half_courses(results[l]) for l in langs}
    report["flips"] = {l: TP.flip_rate(results[l]) for l in langs}
    for l in langs:
        trial(args, "propensity", lambda l=l: (report["split_half"][l], report["flips"][l]),
              lambda d: {"split_half_rho": d[0]["rho_mean"], "flip_share": d[1]["flip_share"], "terms_tested": d[1]["terms_tested"]},
              f"courses within {l}")
    # checkpoint: the model-free results and the term lexicon are on disk before the slow mixed model
    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1, default=float)
    with open(os.path.join(args.out, "terms_by_language.json"), "w", encoding="utf-8") as f:
        json.dump({l: {t: {k: v for k, v in r.to_dict().items() if k != "by_course"} for t, r in res.items() if r.decided >= args.min_n}
                   for l, res in results.items()}, f, ensure_ascii=False)
    print("[p2t] checkpoint written; fitting variance components", flush=True)
    t_vc = time.perf_counter()
    try:
        report["variance"] = trial(args, "propensity", lambda: TP.variance_components(results),
                                   lambda d: {f"share_{k}": v for k, v in d.get("share", {}).items()}, "variance components (VB GLMM)")
    except Exception as e:  # noqa: BLE001 - the model-free analyses above still stand
        report["variance"] = {"error": repr(e)}
    print(f"[p2t] variance components in {time.perf_counter() - t_vc:.0f}s", flush=True)

    # ---- robustness: general words vs technical terms (82219 caveat). Dispersion over courses = Gries' DP
    # (0 = spread like the corpus, 1 = concentrated in few courses). Declared before this run: terms split into DP
    # terciles; the "term property" claim survives if, in the most concentrated (technical) tercile, the term share
    # is still the largest variance component and the mean cross-language Spearman is >= 0.5.
    dp = TP.gries_dp(term_course, course_tot)
    report["dispersion"] = {"dp": {t: round(v, 4) for t, v in dp.items()}}
    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1, default=float)
    ranked = [t for t in terms_m if t in dp]
    ranked.sort(key=lambda t: dp[t])
    cuts = np.array_split(np.array(ranked, dtype=object), 3)
    by_dp = {}
    for name, ts in zip(("general", "middle", "technical"), cuts):
        ts = set(ts.tolist())
        sub = {l: {t: r for t, r in res.items() if t in ts} for l, res in results.items()}
        tm, lm, Ms = TP.keep_matrix(sub, args.min_decided)
        entry = {"n_terms": len(ts), "dp_range": [float(min(dp[t] for t in ts)), float(max(dp[t] for t in ts))],
                 "examples": sorted(ts, key=lambda t: -sum(results[l][t].decided for l in results if t in results[l]))[:25],
                 "mean_keep": float(np.nanmean(Ms)) if Ms.size else float("nan"),
                 "cross_language": TP.cross_language_agreement(Ms, lm),
                 "flip_share": {l: TP.flip_rate(sub[l])["flip_share"] for l in sub}}
        t_s = time.perf_counter()
        try:
            entry["variance"] = TP.variance_components(sub)
        except Exception as e:  # noqa: BLE001
            entry["variance"] = {"error": repr(e)}
        sh = entry["variance"].get("share", {})
        print(f"[p2t] DP tercile {name}: {len(ts)} terms, DP {entry['dp_range'][0]:.2f}-{entry['dp_range'][1]:.2f}, "
              f"mean keep {entry['mean_keep']:.2f}, cross-language rho {entry['cross_language'].get('mean_rho', float('nan')):.2f}, "
              f"shares {json.dumps({k: round(v, 3) for k, v in sh.items()})} ({time.perf_counter() - t_s:.0f}s); "
              f"e.g. {entry['examples'][:8]}", flush=True)
        by_dp[name] = entry
    tech = by_dp.get("technical", {})
    tsh = tech.get("variance", {}).get("share", {})
    by_dp["criterion"] = {"term_largest_in_technical": bool(tsh) and max(tsh, key=tsh.get) == "term",
                          "rho_technical_ge_0.5": tech.get("cross_language", {}).get("mean_rho", 0) >= 0.5}
    report["by_dispersion"] = by_dp
    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1, default=float)

    # predictability from English-side features, and transfer from Hindi
    feats = {t: TP.english_features(t, eng_sents.get(t, []), len(courses_of.get(t, ())), len(all_courses)) for t in terms_m}
    fnames = sorted(next(iter(feats.values())).keys()) if feats else []
    X = np.array([[feats[t][k] for k in fnames] for t in terms_m], float)
    pred = {}
    for j, l in enumerate(langs_m):
        m = np.isfinite(M[:, j])
        if m.sum() >= 50:
            pred[l] = TP.predict_propensity(X[m], M[m, j], groups=np.array(terms_m)[m])
    mean_rate = np.nanmean(M, 1)
    m = np.isfinite(mean_rate)
    if m.sum() >= 50:
        pred["pooled"] = TP.predict_propensity(X[m], mean_rate[m])
    if "hin" in langs_m:
        from scipy.stats import spearmanr
        from sklearn.ensemble import HistGradientBoostingRegressor

        h = langs_m.index("hin")
        mh = np.isfinite(M[:, h])
        lg = lambda v: np.log(np.clip(v, 0.02, 0.98) / (1 - np.clip(v, 0.02, 0.98)))  # noqa: E731
        model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, random_state=0).fit(X[mh], lg(M[mh, h]))
        transfer = {}
        for j, l in enumerate(langs_m):
            mj = np.isfinite(M[:, j]) & ~mh if l != "hin" else np.zeros(len(mh), bool)
            if mj.sum() >= 30:
                transfer[l] = {"spearman_unseen_terms": float(spearmanr(model.predict(X[mj]), M[mj, j]).correlation), "n": int(mj.sum())}
        pred["transfer_from_hin"] = transfer
    report["prediction"] = pred
    trial(args, "propensity", lambda: pred, lambda d: {f"rho_{k}": v["spearman"] for k, v in d.items() if isinstance(v, dict) and "spearman" in v},
          "predict keep rate from English features")
    # the most and least kept terms, pooled over languages, as a readable check of the miner
    fin = np.where(np.isfinite(mean_rate))[0]  # NaN rows sorted last made the old least_kept list empty (82078)
    order = fin[np.argsort(-mean_rate[fin])]
    report["examples"] = {"most_kept": [(terms_m[i], round(float(mean_rate[i]), 2)) for i in order[:25]],
                          "least_kept": [(terms_m[i], round(float(mean_rate[i]), 2)) for i in order[::-1][:40]]}

    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1, default=float)
    with open(os.path.join(args.out, "terms_by_language.json"), "w", encoding="utf-8") as f:
        json.dump({l: {t: {k: v for k, v in r.to_dict().items() if k != "by_course"} for t, r in res.items() if r.decided >= args.min_n}
                   for l, res in results.items()}, f, ensure_ascii=False)
    with open(os.path.join(args.out, "keep_matrix.tsv"), "w", encoding="utf-8") as f:
        f.write("term\t" + "\t".join(langs_m) + "\n")
        for i, t in enumerate(terms_m):
            f.write(t + "\t" + "\t".join("" if not np.isfinite(v) else f"{v:.3f}" for v in M[i]) + "\n")
    print(bench.markdown_table(RESULTS))
    print(json.dumps({k: report[k] for k in ("coverage", "cross_language", "split_half", "variance", "prediction") if k in report},
                     ensure_ascii=False, indent=1, default=float)[:6000])
    print(f"[p2t] done in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
