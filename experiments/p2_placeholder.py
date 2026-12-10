"""P2 follow-up: how can a kept term survive a translator that does not follow instructions?

    python experiments/p2_placeholder.py --langs hin,ben,mar,guj,tam,tel,kan,mal --n 200 --out runs/p2_placeholder

Why: the P2 enforcement layer protects kept terms with placeholders (``⟦T1⟧``) and restores them after MT. With an
LLM that works. In the demo (job 87271) NLLB-200, a plain NMT model with no instruction channel, dropped the
placeholder in the one long slide sentence, and the layer fell back to unconstrained MT ("loads" -> भारों). This
study measures how often that happens and tests an alternative that needs no placeholder at all.

Data: held-out Shiksha NPTEL sentences (English source, human translation) that contain at least one term the
translators keep (keep rate >= 0.5 in that language, with a validated native spelling; data/keep_lexicon.json).

Strategies (NLLB-200 distilled 600M, the same decoding for all):
* ``plain``:     unconstrained MT (baseline).
* ``sentinel``:  ``⟦T1⟧`` placeholders, restored and written in the native spelling (the current layer).
* ``bracket``:   ASCII ``[T1]`` placeholders, same restore.
* ``inline``:    the English term is replaced in the source by its native spelling before MT (no placeholder;
                 relies on the model copying an in-script word it cannot translate).

Measures per sentence: term survival (share of kept-term occurrences whose native spelling or Latin form is in the
output), placeholder loss (sentinel/bracket only), leftover placeholder debris, chrF++ against the human reference.

Declared before the run:
* H1 (descriptive): sentinel survival with NLLB is below 0.9 in most languages (the demo failure generalises).
* H2: inline survival >= 0.95 and above sentinel (paired one-sided Wilcoxon, Holm over languages).
* H3: inline chrF++ is non-inferior to plain (95% bootstrap CI of the difference above -1 point).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from isdub.p2_codemix import keep_lexicon as K  # noqa: E402
from isdub.p2_codemix.terms import TermMatcher  # noqa: E402

LANG2 = {"hin": "hi", "ben": "bn", "mar": "mr", "guj": "gu", "tam": "ta", "tel": "te", "kan": "kn", "mal": "ml"}
STRATS = ["plain", "sentinel", "bracket", "inline"]
FMT = {"sentinel": "⟦T{}⟧", "bracket": "[T{}]"}
DEBRIS = re.compile(r"⟦|⟧|\[\s*T\s*\d+\s*\]|\bT\d+\b")


def mask(text: str, matches, fmt: str) -> tuple[str, dict[int, str]]:
    out, last, mp = [], 0, {}
    for k, m in enumerate(matches, 1):
        out += [text[last:m.start], fmt.format(k)]
        mp[k] = m.term
        last = m.end
    return "".join(out) + text[last:], mp


def restore(out: str, mp: dict[int, str], sp: dict[str, str], kind: str) -> tuple[str, int]:
    """Put the native spelling back for every placeholder found (tolerant of spacing); count those lost."""
    lost = 0
    for k, term in mp.items():
        n = 0
        for pat in (rf"⟦\s*T\s*{k}\s*⟧", rf"\[\s*T\s*{k}\s*\]", rf"\bT\s?{k}\b"):  # either bracket style, then bare
            out, n = re.subn(pat, sp[term], out, count=1)
            if n:
                break
        lost += n == 0
    return out, lost


def survived(out: str, terms: list[str], sp: dict[str, str]) -> float:
    hits = [(sp[t] in out) or bool(TermMatcher([t]).find(out)) for t in terms]
    return float(np.mean(hits)) if hits else float("nan")


def paired(a, b, alternative="greater", n_boot=2000, seed=0) -> dict:
    from scipy.stats import wilcoxon

    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[np.isfinite(d)]
    rng = np.random.default_rng(seed)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)] if len(d) else [np.nan]
    p = float(wilcoxon(d, alternative=alternative).pvalue) if len(d) and np.any(d) else 1.0
    return {"mean": float(d.mean()) if len(d) else float("nan"),
            "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "p": p}


def holm(ps):
    order = np.argsort(ps)
    out, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        out[i] = run
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--langs", default="hin,ben,mar,guj,tam,tel,kan,mal")
    ap.add_argument("--dataset", default="SPRINGLab/shiksha")
    ap.add_argument("--pairs", help="local TSV for one language (tests)")
    ap.add_argument("--max-pairs", type=int, default=40_000)
    ap.add_argument("--n", type=int, default=200, help="sentences per language")
    ap.add_argument("--min-words", type=int, default=8)
    ap.add_argument("--max-words", type=int, default=40)
    ap.add_argument("--mt", default="facebook/nllb-200-distilled-600M")
    ap.add_argument("--out", default="runs/p2_placeholder")
    ap.add_argument("--log", default="runs/p2_placeholder.jsonl")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.perf_counter()
    if os.environ.get("ISDUB_TORCH_THREADS"):
        import torch

        torch.set_num_threads(int(os.environ["ISDUB_TORCH_THREADS"]))
    from sacrebleu.metrics import CHRF

    from p2_term_propensity import load_corpora
    from p4_chunk_mt import NLLB, Translator

    class _A:
        pass

    la = _A()
    la.pairs, la.dataset, la.max_pairs, la.out = args.pairs, args.dataset, args.max_pairs, args.out
    langs = [l for l in args.langs.split(",") if l in LANG2]
    corp = load_corpora(la, langs)
    mt = Translator(args.mt)
    chrf = CHRF(word_order=2)
    report = {"config": vars(args), "langs": {}}
    rows_all = []
    for lang in langs:
        sp = K.spellings(LANG2[lang])
        tm = TermMatcher(list(sp))
        c = corp[lang]
        rng = np.random.default_rng(0)
        cand = [i for i in rng.permutation(len(c.en))
                if args.min_words <= len(c.en[i].split()) <= args.max_words and tm.find(c.en[i])]
        idx = [int(i) for i in cand[: args.n]]
        if len(idx) < 30:
            print(f"[p2p] {lang}: only {len(idx)} sentences, skipped", flush=True)
            continue
        src = {s: [] for s in STRATS}
        meta = []
        for i in idx:
            e = c.en[i]
            ms = tm.find(e)
            meta.append({"i": i, "terms": [m.term for m in ms]})
            src["plain"].append(e)
            for kind in ("sentinel", "bracket"):
                src[kind].append(mask(e, ms, FMT[kind]))
            pieces, last = [], 0
            for m in ms:
                pieces += [e[last:m.start], sp[m.term]]
                last = m.end
            src["inline"].append("".join(pieces) + e[last:])
        outs = {}
        tl = time.perf_counter()
        outs["plain"] = mt(src["plain"], NLLB[lang])
        outs["inline"] = mt(src["inline"], NLLB[lang])
        lost = {}
        for kind in ("sentinel", "bracket"):
            raw = mt([s for s, _ in src[kind]], NLLB[lang])
            res = [restore(o, mp, sp, kind) for o, (_, mp) in zip(raw, src[kind])]
            outs[kind] = [r[0] for r in res]
            lost[kind] = [r[1] / max(1, len(mp)) for r, (_, mp) in zip(res, src[kind])]
        rows = []
        for j, mta in enumerate(meta):
            ref = c.tgt[mta["i"]]
            r = {"lang": lang, "i": mta["i"], "terms": mta["terms"], "en": c.en[mta["i"]], "ref": ref}
            for s in STRATS:
                o = outs[s][j]
                r[f"{s}_out"] = o
                r[f"{s}_survival"] = survived(o, mta["terms"], sp)
                r[f"{s}_chrf"] = float(chrf.sentence_score(o, [ref]).score)
                r[f"{s}_debris"] = bool(DEBRIS.search(o))
            for kind in ("sentinel", "bracket"):
                r[f"{kind}_lost"] = lost[kind][j]
            # does the human translator keep the term in this sentence? (spelling, or any Latin form)
            r["ref_keeps"] = survived(ref, mta["terms"], sp)
            rows.append(r)
        rows_all += rows
        L = {"n": len(rows), "n_term_occurrences": int(sum(len(r["terms"]) for r in rows)),
             "mt_seconds": round(time.perf_counter() - tl, 1),
             "ref_keeps": float(np.nanmean([r["ref_keeps"] for r in rows]))}
        for s in STRATS:
            L[s] = {"survival": float(np.nanmean([r[f"{s}_survival"] for r in rows])),
                    "chrf": float(np.mean([r[f"{s}_chrf"] for r in rows])),
                    "corpus_chrf": float(chrf.corpus_score([r[f"{s}_out"] for r in rows], [[r["ref"] for r in rows]]).score),
                    "debris": float(np.mean([r[f"{s}_debris"] for r in rows]))}
        for kind in ("sentinel", "bracket"):
            L[kind]["placeholder_lost"] = float(np.mean([r[f"{kind}_lost"] for r in rows]))
        L["tests"] = {
            "inline_vs_sentinel_survival": paired([r["inline_survival"] for r in rows], [r["sentinel_survival"] for r in rows]),
            "inline_vs_plain_survival": paired([r["inline_survival"] for r in rows], [r["plain_survival"] for r in rows]),
            "inline_vs_plain_chrf": paired([r["inline_chrf"] for r in rows], [r["plain_chrf"] for r in rows], "two-sided"),
            "sentinel_vs_plain_chrf": paired([r["sentinel_chrf"] for r in rows], [r["plain_chrf"] for r in rows], "two-sided"),
        }
        report["langs"][lang] = L
        print(f"[p2p] {lang}: n={L['n']} survival plain {L['plain']['survival']:.2f} sentinel {L['sentinel']['survival']:.2f} "
              f"(lost {L['sentinel']['placeholder_lost']:.2f}) bracket {L['bracket']['survival']:.2f} inline {L['inline']['survival']:.2f}; "
              f"chrF plain {L['plain']['chrf']:.1f} sentinel {L['sentinel']['chrf']:.1f} inline {L['inline']['chrf']:.1f}; "
              f"ref keeps {L['ref_keeps']:.2f} in {L['mt_seconds']}s", flush=True)
        with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as f:  # checkpoint per language
            json.dump(report, f, ensure_ascii=False, indent=1)
    done = [l for l in langs if l in report["langs"]]
    if done:
        for key in ("inline_vs_sentinel_survival", "inline_vs_plain_chrf"):
            ph = holm([report["langs"][l]["tests"][key]["p"] for l in done])
            for l, p in zip(done, ph):
                report["langs"][l]["tests"][key]["p_holm"] = p
        report["hypotheses"] = {
            "H1_sentinel_survival_below_0.9": {l: report["langs"][l]["sentinel"]["survival"] < 0.9 for l in done},
            "H2_inline_survival_ge_0.95_and_above_sentinel": {
                l: report["langs"][l]["inline"]["survival"] >= 0.95 and report["langs"][l]["tests"]["inline_vs_sentinel_survival"]["p_holm"] < 0.05
                for l in done},
            "H3_inline_chrf_noninferior_margin_1": {l: report["langs"][l]["tests"]["inline_vs_plain_chrf"]["ci"][0] > -1.0 for l in done},
        }
    report["seconds"] = round(time.perf_counter() - t0, 1)
    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    with open(os.path.join(args.out, "rows.jsonl"), "w", encoding="utf-8") as f:
        for r in rows_all:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    md = ["# P2 follow-up: keeping terms through NLLB", "", "| lang | n | survival plain / sentinel / bracket / inline | "
          "placeholder lost (sentinel, bracket) | chrF++ plain / sentinel / inline | inline - plain chrF [CI] | ref keeps |",
          "|---|---|---|---|---|---|---|"]
    for l in done:
        L = report["langs"][l]
        t = L["tests"]["inline_vs_plain_chrf"]
        md.append(f"| {l} | {L['n']} | {L['plain']['survival']:.2f} / {L['sentinel']['survival']:.2f} / {L['bracket']['survival']:.2f} / "
                  f"{L['inline']['survival']:.2f} | {L['sentinel']['placeholder_lost']:.2f}, {L['bracket']['placeholder_lost']:.2f} | "
                  f"{L['plain']['chrf']:.1f} / {L['sentinel']['chrf']:.1f} / {L['inline']['chrf']:.1f} | "
                  f"{t['mean']:+.2f} [{t['ci'][0]:+.2f}, {t['ci'][1]:+.2f}] | {L['ref_keeps']:.2f} |")
    md += ["", "Hypotheses: " + json.dumps(report.get("hypotheses", {}))]
    open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print(f"[p2p] done in {report['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
