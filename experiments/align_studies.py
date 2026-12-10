"""P4 monotone synchronisation units and P3 focus devices, from one multilingual word alignment of NPTEL (Shiksha).

    python experiments/align_studies.py --langs hin,ben,mar,guj,tam,tel,kan,mal --n 3000 --n-focus 1500

P4 (H4a, H4b in docs/RESEARCH_DIRECTIONS.md):
* per language, the share of English word gaps that no alignment link crosses (monotone cuts), the minimal
  monotone unit length, and the monotone rate right before relative pronouns. Indo-Aryan targets can keep a
  post-nominal relative clause (जो ...); Dravidian targets put it before the noun. The prediction is a lower
  rate for Dravidian;
* a classifier from English-only gap features to "monotone cut", cross-validated by sentence and transferred
  from Hindi to the other languages, so it can be used on any English transcript.

P3: what each language aligns English "only / even / also / just ..." to. Separate particle words are counted
directly. Word endings over-represented on the aligned words are reported with their lift, which is how focus
clitics such as Tamil =ē / =um show up without being assumed.

Reliability: the aligner is checked against *anchor pairs* found independently. These are English technical words
whose transliteration is identified in the target sentence by the P2 cross-script matcher, which gives a recall
figure per language.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from isdub.core import bench  # noqa: E402
from isdub.p2_codemix import term_propensity as TP  # noqa: E402
from isdub.p4_chunking import alignment as AL  # noqa: E402

FOCUS = ("only", "just", "even", "also", "too", "itself", "exactly", "merely", "particularly", "especially")
FAMILY = {"hin": "indo-aryan", "ben": "indo-aryan", "mar": "indo-aryan", "guj": "indo-aryan",
          "tam": "dravidian", "tel": "dravidian", "kan": "dravidian", "mal": "dravidian"}
RESULTS: list = []


def trial(args, path, fn, ev=None, variant="default", params=None, problem="p4"):
    out, r = bench.run_trial(problem, path, fn, ev, variant=variant, params=params or {}, log_path=args.log)
    RESULTS.append(r)
    return out


def sample_pairs(corp, n, n_focus, seed=0):
    rng = np.random.default_rng(seed)
    ok = [i for i, e in enumerate(corp.en) if 6 <= len(e.split()) <= 40 and 3 <= len(corp.tgt[i].split()) <= 60]
    pick = [int(i) for i in rng.permutation(ok)[:n]]
    foc = [i for i in ok if set(w.lower().strip(",.;:?!") for w in corp.en[i].split()) & set(FOCUS)]
    fpick = [int(i) for i in rng.permutation(foc)[:n_focus]]
    return pick, fpick


def anchor_pairs(en_words, tgt_words):
    """(i, j) where English word i is a technical word whose transliteration is the only match in the target."""
    try:
        from wordfreq import zipf_frequency
    except ImportError:  # pragma: no cover
        def zipf_frequency(_w, _l):
            return 3.0
    out = []
    tsk = [TP.skeleton_indic(w) for w in tgt_words]
    for i, w in enumerate(en_words):
        wl = "".join(ch for ch in w.lower() if ch.isalpha())
        if len(wl) < 5 or zipf_frequency(wl, "en") > 4.2:
            continue
        t = TP.skeleton_en_v(wl)
        if len(t) < 3:
            continue
        js = [j for j, s in enumerate(tsk) if TP.skel_match(t, s)]
        if len(js) == 1:
            out.append((i, js[0]))
    return out


def endings(word: str) -> list[str]:
    w = word.strip(",.;:?!।\"'()")
    return [w[-1:], w[-2:]] if len(w) >= 3 else []


def focus_study(src, tgt, links):
    per_word = defaultdict(Counter)
    unaligned = Counter()
    total = Counter()
    end_focus, end_all = Counter(), Counter()
    for en, tg, L in zip(src, tgt, links):
        for w in tg:
            end_all.update(endings(w))
        by_i = defaultdict(list)
        for i, j in L:
            by_i[i].append(j)
        for i, w in enumerate(en):
            f = w.lower().strip(",.;:?!")
            if f not in FOCUS:
                continue
            total[f] += 1
            js = sorted(by_i.get(i, []))
            if not js:
                unaligned[f] += 1
                continue
            form = " ".join(tg[j].strip(",.;:?!।") for j in js)
            per_word[f][form] += 1
            for j in js:
                end_focus.update(endings(tg[j]))
    n_f, n_a = max(1, sum(end_focus.values())), max(1, sum(end_all.values()))
    lifts = sorted(((e, c, (c / n_f) / max(end_all[e] / n_a, 1e-9)) for e, c in end_focus.items() if c >= 10),
                   key=lambda x: -x[2])
    return {"per_focus_word": {f: {"n": total[f], "unaligned_share": round(unaligned[f] / max(1, total[f]), 3),
                                   "top_forms": [(k, v, round(v / max(1, total[f]), 3)) for k, v in per_word[f].most_common(8)]}
                               for f in FOCUS if total[f]},
            "clitic_candidates": [(e, c, round(l, 2)) for e, c, l in lifts[:12] if l >= 1.5]}


def classifier(train_sets, test_sets):
    """English gap features -> monotone cut; AUC within language (by-sentence CV) and Hindi -> others transfer."""
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    def rows(src, links):
        X, y, g = [], [], []
        for si, (words, L) in enumerate(zip(src, links)):
            if len(words) < 2 or not L:
                continue
            cs = set(AL.monotone_cuts(len(words), L))
            for k in range(1, len(words)):
                X.append(AL.gap_features(words, k))
                y.append(int(k in cs))
                g.append(si)
        return X, np.array(y), np.array(g)

    out = {}
    data = {l: rows(*v) for l, v in train_sets.items()}
    for l, (X, y, g) in data.items():
        if len(set(y)) < 2:
            continue
        vec = DictVectorizer()
        Xm = vec.fit_transform(X)
        pr = np.zeros(len(y))
        for tr, te in GroupKFold(5).split(Xm, y, g):
            m = LogisticRegression(C=0.5, max_iter=2000).fit(Xm[tr], y[tr])
            pr[te] = m.predict_proba(Xm[te])[:, 1]
        m = LogisticRegression(C=0.5, max_iter=2000).fit(Xm, y)
        coefs = sorted(zip(vec.feature_names_, m.coef_[0]), key=lambda kv: kv[1])
        out[l] = {"auc_cv": float(roc_auc_score(y, pr)), "base_rate": float(y.mean()), "n_gaps": int(len(y)),
                  "most_cut_safe": [(k, round(float(v), 2)) for k, v in coefs[-8:][::-1]],
                  "least_cut_safe": [(k, round(float(v), 2)) for k, v in coefs[:8]]}
        if l == "hin":
            out["_hin_model"] = (vec, m)
    if "_hin_model" in out:
        vec, m = out.pop("_hin_model")
        for l, (X, y, g) in data.items():
            if l != "hin" and len(set(y)) == 2:
                out[l]["auc_from_hin"] = float(roc_auc_score(y, m.predict_proba(vec.transform(X))[:, 1]))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--langs", default="hin,ben,mar,guj,tam,tel,kan,mal")
    ap.add_argument("--dataset", default="SPRINGLab/shiksha")
    ap.add_argument("--pairs", help="local TSV for one language (tests)")
    ap.add_argument("--max-pairs", type=int, default=60_000)
    ap.add_argument("--n", type=int, default=3000, help="random sentence pairs per language for P4")
    ap.add_argument("--n-focus", type=int, default=1500, help="pairs with an English focus word per language for P3")
    ap.add_argument("--model", default="bert-base-multilingual-cased")
    ap.add_argument("--layer", type=int, default=8)
    ap.add_argument("--out", default="runs/align")
    ap.add_argument("--log", default="runs/align.jsonl")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.perf_counter()
    if os.environ.get("ISDUB_TORCH_THREADS"):
        import torch

        torch.set_num_threads(int(os.environ["ISDUB_TORCH_THREADS"]))
    from p2_term_propensity import load_corpora

    class _A:  # the loader's argument namespace
        pass

    la = _A()
    la.pairs, la.dataset, la.max_pairs, la.out = args.pairs, args.dataset, args.max_pairs, args.out
    langs = [l.strip() for l in args.langs.split(",") if l.strip()]
    corp = load_corpora(la, langs)
    aligner = AL.EmbeddingAligner(args.model, args.layer)
    report = {"model": args.model, "layer": args.layer, "p4": {}, "p3": {}, "anchors": {}}
    train_sets = {}
    for l in langs:
        c = corp.get(l)
        if c is None or len(c.en) < 200:
            continue
        pick, fpick = sample_pairs(c, args.n, args.n_focus)
        src = [c.en[i].split() for i in pick]
        tgt = [c.tgt[i].split() for i in pick]
        t1 = time.perf_counter()
        links = aligner.align_batch(src, tgt)
        # aligner check on independent anchors
        hit = tot = 0
        for e, t, L in zip(src, tgt, links):
            for a in anchor_pairs(e, t):
                tot += 1
                hit += a in L
        report["anchors"][l] = {"n": tot, "recall": hit / tot if tot else float("nan"),
                                "links_per_word": float(np.mean([len(L) / max(1, len(e)) for e, L in zip(src, links)]))}
        st = AL.monotone_stats(src, links)
        report["p4"][l] = {**st.to_dict(), "family": FAMILY.get(l)}
        train_sets[l] = (src, links)
        trial(args, "monotone-units", lambda st=st: st, lambda s: {"gap_monotone_share": s.gap_monotone_share,
                                                                   "mean_unit": s.mean_unit, "mean_max_unit": s.mean_max_unit,
                                                                   "relativizer_monotone_share": s.relativizer_monotone_share},
              l, {"n": len(src), "anchor_recall": report["anchors"][l]["recall"], "family": FAMILY.get(l)})
        fs = [c.en[i].split() for i in fpick]
        ft = [c.tgt[i].split() for i in fpick]
        report["p3"][l] = focus_study(fs, ft, aligner.align_batch(fs, ft))
        trial(args, "focus-devices", lambda r=report["p3"][l]: r,
              lambda r: {"n_only": r["per_focus_word"].get("only", {}).get("n", 0),
                         "only_unaligned": r["per_focus_word"].get("only", {}).get("unaligned_share", float("nan"))},
              l, {"family": FAMILY.get(l)}, problem="p3")
        print(f"[align] {l}: {len(src)}+{len(fs)} pairs in {time.perf_counter() - t1:.0f}s; anchor recall "
              f"{report['anchors'][l]['recall']:.2f}; monotone gaps {st.gap_monotone_share:.2f}; "
              f"relativizer {st.relativizer_monotone_share:.2f}", flush=True)
        corp[l] = None
    report["p4_classifier"] = classifier(train_sets, None)
    fam = defaultdict(list)
    for l, s in report["p4"].items():
        fam[s["family"]].append(s["relativizer_monotone_share"])
    report["p4_family_relativizer"] = {k: float(np.nanmean(v)) for k, v in fam.items()}
    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1, default=float)
    md = ["# Alignment studies (P4 monotone units, P3 focus devices)", "",
          f"Aligner: {args.model} layer {args.layer}, IterMax", "",
          "| lang | family | anchor recall | monotone gaps | mean unit (words) | mean longest unit | fully monotone | before relativizer | after comma | classifier AUC | AUC from hin |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for l, s in report["p4"].items():
        cl = report["p4_classifier"].get(l, {})
        md.append(f"| {l} | {s['family']} | {report['anchors'][l]['recall']:.2f} (n={report['anchors'][l]['n']}) | "
                  f"{s['gap_monotone_share']:.3f} | {s['mean_unit']:.2f} | {s['mean_max_unit']:.1f} | {s['fully_monotone_share']:.3f} | "
                  f"{s['relativizer_monotone_share']:.3f} (n={s['n_relativizer']}) | {s['comma_monotone_share']:.3f} | "
                  f"{cl.get('auc_cv', float('nan')):.3f} | {cl.get('auc_from_hin', float('nan')):.3f} |")
    md += ["", f"Relativizer monotone rate by family: {report['p4_family_relativizer']}", "", "## P3 focus devices", ""]
    for l, r in report["p3"].items():
        o = r["per_focus_word"].get("only", {})
        md.append(f"- **{l}**: 'only' n={o.get('n', 0)}, unaligned {o.get('unaligned_share', float('nan'))}, top "
                  f"{o.get('top_forms', [])[:4]}; clitic candidates {r['clitic_candidates'][:5]}")
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"[align] done in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
