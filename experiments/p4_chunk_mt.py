"""P4 research question: where can a lecture sentence be cut so that translating the pieces separately costs almost nothing?

    python experiments/p4_chunk_mt.py --langs hin,ben,mar,guj,tam,tel,kan,mal --n-eval 300 --out runs/p4_chunk_mt

Dubbing in chunks (each chunk timed to its own source span) needs cut points where the translation does not have
to reorder across the cut. Job 77000 showed that such *monotone* gaps can be predicted from the English side alone
(boundary classifier, Hindi -> other languages AUC 0.63-0.69). This study asks the question that matters downstream:
**does cutting at predicted gaps preserve translation quality, compared with cutting the same number of times
elsewhere?**

For every evaluation sentence (Shiksha NPTEL English, human reference translation) the same number of cuts ``m``
(about one per ``--words-per-chunk`` words) is placed by:

* ``predicted``: the Hindi-trained classifier's most cut-safe gaps (deployable: English only);
* ``even``: evenly spaced (what a length-based chunker does);
* ``random``: random gaps (seeded);
* ``oracle``: gaps that are truly monotone against the reference (alignment of the reference; upper bound).

Each chunk is translated on its own (NLLB-200 distilled 600M, CPU) and the chunks are joined; ``full`` translates
the whole sentence. Score: chrF++ against the human reference (sentence level, then corpus level). The chunking
cost of a method is ``full - method``. Paired one-sided Wilcoxon tests (predicted better than even / random) with
Holm correction over languages; bootstrap CIs over sentences.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from isdub.core import bench  # noqa: E402
from isdub.p4_chunking import alignment as AL  # noqa: E402

NLLB = {"hin": "hin_Deva", "ben": "ben_Beng", "mar": "mar_Deva", "guj": "guj_Gujr", "tam": "tam_Taml",
        "tel": "tel_Telu", "kan": "kan_Knda", "mal": "mal_Mlym", "ory": "ory_Orya",
        # zero-shot follow-up (FLORES-200 devtest, general domain): languages never used anywhere in this project
        "asm": "asm_Beng", "pan": "pan_Guru", "urd": "urd_Arab", "npi": "npi_Deva", "mai": "mai_Deva",
        "hinF": "hin_Deva"}  # hinF = Hindi on FLORES: separates the domain shift from the language shift
SHIKSHA8 = ("hin", "ben", "mar", "guj", "tam", "tel", "kan", "mal")
FAMILY = {"hin": "indo-aryan", "ben": "indo-aryan", "mar": "indo-aryan", "guj": "indo-aryan",
          "tam": "dravidian", "tel": "dravidian", "kan": "dravidian", "mal": "dravidian",
          "ory": "new", "asm": "new", "pan": "new", "urd": "new", "npi": "new", "mai": "new", "hinF": "flores-hindi"}
METHODS = ("predicted", "even", "random", "oracle")
RESULTS: list = []


def trial(args, path, fn, ev=None, variant="default", params=None):
    out, r = bench.run_trial("p4", path, fn, ev, variant=variant, params=params or {}, log_path=args.log)
    RESULTS.append(r)
    return out


# --------------------------------------------------------------------------- cut placement


def _valid(cuts, n, min_len):
    b = [0] + sorted(cuts) + [n]
    return all(y - x >= min_len for x, y in zip(b, b[1:]))


def greedy_cuts(scores: dict[int, float], n: int, m: int, min_len: int) -> list[int]:
    """Highest-scoring gaps first, skipping any that would leave a chunk shorter than ``min_len`` words."""
    cuts: list[int] = []
    for k, _ in sorted(scores.items(), key=lambda kv: -kv[1]):
        if len(cuts) >= m:
            break
        if _valid(cuts + [k], n, min_len):
            cuts.append(k)
    return sorted(cuts)


def even_cuts(n: int, m: int) -> list[int]:
    return sorted({int(round(n * (i + 1) / (m + 1))) for i in range(m)} - {0, n})


def random_cuts(n: int, m: int, min_len: int, rng) -> list[int]:
    for _ in range(200):
        c = sorted(int(x) for x in rng.choice(np.arange(1, n), size=m, replace=False))
        if _valid(c, n, min_len):
            return c
    return even_cuts(n, m)


def oracle_cuts(n: int, m: int, monotone: set[int], min_len: int) -> list[int]:
    """Truly monotone gaps nearest to the even positions (so chunk sizes stay comparable)."""
    target = even_cuts(n, m)
    scores = {k: -min(abs(k - t) for t in target) for k in monotone}
    return greedy_cuts(scores, n, m, min_len)


def chunks(words: list[str], cuts: list[int]) -> list[str]:
    b = [0] + sorted(cuts) + [len(words)]
    return [" ".join(words[x:y]) for x, y in zip(b, b[1:]) if y > x]


# --------------------------------------------------------------------------- MT


class Translator:
    def __init__(self, model: str, batch: int = 16, max_len: int = 256):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model, src_lang="eng_Latn")
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model).eval()
        self.batch, self.max_len, self.cache = batch, max_len, {}

    def __call__(self, texts: list[str], tgt: str) -> list[str]:
        import torch

        todo = sorted({t for t in texts if (t, tgt) not in self.cache}, key=len)
        bos = self.tok.convert_tokens_to_ids(tgt)
        for i in range(0, len(todo), self.batch):
            part = todo[i: i + self.batch]
            enc = self.tok(part, return_tensors="pt", padding=True, truncation=True, max_length=self.max_len)
            with torch.inference_mode():
                out = self.model.generate(**enc, forced_bos_token_id=bos, num_beams=2,
                                          max_new_tokens=int(enc["input_ids"].shape[1] * 2.5) + 10)
            for s, o in zip(part, self.tok.batch_decode(out, skip_special_tokens=True)):
                self.cache[(s, tgt)] = o
        return [self.cache[(t, tgt)] for t in texts]


# --------------------------------------------------------------------------- stats


def paired(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict:
    """a - b with a bootstrap CI and a one-sided Wilcoxon (a > b)."""
    from scipy.stats import wilcoxon

    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    p = float(wilcoxon(d, alternative="greater").pvalue) if np.any(d) else 1.0
    return {"mean": float(d.mean()), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "p": p}


def holm(ps: list[float]) -> list[float]:
    order = np.argsort(ps)
    out, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        out[i] = run
    return out


# --------------------------------------------------------------------------- main


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--langs", default="hin,ben,mar,guj,tam,tel,kan,mal")
    ap.add_argument("--dataset", default="SPRINGLab/shiksha")
    ap.add_argument("--pairs", help="local TSV for one language (tests)")
    ap.add_argument("--flores", default="", help="FLORES-200 dir (with devtest/): evaluate the languages not in Shiksha on it")
    ap.add_argument("--max-pairs", type=int, default=60_000)
    ap.add_argument("--n-train", type=int, default=1500, help="Hindi pairs that train the boundary classifier")
    ap.add_argument("--n-eval", type=int, default=300, help="held-out sentences per language")
    ap.add_argument("--words-per-chunk", type=float, default=8.0)
    ap.add_argument("--min-chunk", type=int, default=3)
    ap.add_argument("--min-words", type=int, default=14)
    ap.add_argument("--max-words", type=int, default=40)
    ap.add_argument("--mt", default="facebook/nllb-200-distilled-600M")
    ap.add_argument("--aligner", default="bert-base-multilingual-cased")
    ap.add_argument("--out", default="runs/p4_chunk_mt")
    ap.add_argument("--log", default="runs/p4_chunk_mt.jsonl")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.perf_counter()
    if os.environ.get("ISDUB_TORCH_THREADS"):
        import torch

        torch.set_num_threads(int(os.environ["ISDUB_TORCH_THREADS"]))
    from sacrebleu.metrics import CHRF
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression

    from p2_term_propensity import load_corpora

    class _A:
        pass

    la = _A()
    la.pairs, la.dataset, la.max_pairs, la.out = args.pairs, args.dataset, args.max_pairs, args.out
    langs = [l.strip() for l in args.langs.split(",") if l.strip() in NLLB]
    corp = load_corpora(la, sorted(set(l for l in langs if l in SHIKSHA8) | {"hin"}))
    if args.flores:  # zero-shot languages: English source and human reference from FLORES-200 devtest
        import p2_term_propensity as P2T
        en = open(os.path.join(args.flores, "devtest", "eng_Latn.devtest"), encoding="utf-8").read().splitlines()
        for l in langs:
            if l in SHIKSHA8:
                continue
            tg = open(os.path.join(args.flores, "devtest", f"{NLLB[l]}.devtest"), encoding="utf-8").read().splitlines()
            c = P2T.TP.Corpus(l)
            for e_, t_ in zip(en, tg):
                c.add(e_, t_, "flores")
            corp[l] = c
            print(f"[p4c] {l}: {len(c.en)} FLORES-200 devtest pairs", flush=True)
    aligner = AL.EmbeddingAligner(args.aligner, 8)
    rng = np.random.default_rng(0)

    def eligible(c):
        return [i for i, e in enumerate(c.en) if args.min_words <= len(e.split()) <= args.max_words and len(c.tgt[i].split()) >= 4]

    # 1. boundary classifier on Hindi (English-side features only), as in job 77000
    hin = corp["hin"]
    ok = eligible(hin)
    perm = [int(i) for i in rng.permutation(ok)]
    train_idx, hin_eval = perm[: args.n_train], set(perm[args.n_train:])
    src = [hin.en[i].split() for i in train_idx]
    links = aligner.align_batch(src, [hin.tgt[i].split() for i in train_idx])
    X, y = [], []
    for words, L in zip(src, links):
        if len(words) < 2 or not L:
            continue
        cs = set(AL.monotone_cuts(len(words), L))
        for k in range(1, len(words)):
            X.append(AL.gap_features(words, k))
            y.append(int(k in cs))
    vec = DictVectorizer()
    clf = LogisticRegression(C=0.5, max_iter=2000).fit(vec.fit_transform(X), y)
    print(f"[p4c] classifier on {len(train_idx)} Hindi pairs ({len(y)} gaps, {np.mean(y):.2f} monotone) in "
          f"{time.perf_counter() - t0:.0f}s", flush=True)

    mt = Translator(args.mt)
    chrf = CHRF(word_order=2)
    report = {"mt": args.mt, "words_per_chunk": args.words_per_chunk, "min_chunk": args.min_chunk, "langs": {}}
    tests = {}
    for l in langs:
        c = corp.get(l)
        if c is None:
            continue
        pool = [i for i in eligible(c) if (l != "hin" or i in hin_eval)]
        idx = [int(i) for i in np.random.default_rng(1).permutation(pool)[: args.n_eval]]
        if len(idx) < 30:
            print(f"[p4c] {l}: only {len(idx)} eligible sentences; skipped", flush=True)
            continue
        t1 = time.perf_counter()
        src = [c.en[i].split() for i in idx]
        refs = [c.tgt[i] for i in idx]
        ref_links = aligner.align_batch(src, [r.split() for r in refs])
        plans = []
        for si, (words, L) in enumerate(zip(src, ref_links)):
            n = len(words)
            m = max(1, int(round(n / args.words_per_chunk)) - 1)
            probs = clf.predict_proba(vec.transform([AL.gap_features(words, k) for k in range(1, n)]))[:, 1]
            cuts = {"predicted": greedy_cuts({k: float(p) for k, p in zip(range(1, n), probs)}, n, m, args.min_chunk),
                    "even": even_cuts(n, m),
                    "random": random_cuts(n, m, args.min_chunk, np.random.default_rng(1000 + si)),
                    "oracle": oracle_cuts(n, m, set(AL.monotone_cuts(n, L)) if L else set(), args.min_chunk)}
            plans.append(cuts)
        texts = [" ".join(w) for w in src]
        full = mt(texts, NLLB[l])
        hyp = {"full": full}
        for meth in METHODS:
            pieces = [chunks(w, p[meth]) for w, p in zip(src, plans)]
            flat = mt([s for ps in pieces for s in ps], NLLB[l])
            out, k = [], 0
            for ps in pieces:
                out.append(" ".join(flat[k: k + len(ps)]))
                k += len(ps)
            hyp[meth] = out
        sent = {meth: np.array([chrf.sentence_score(h, [r]).score for h, r in zip(hyp[meth], refs)]) for meth in hyp}
        corpus = {meth: chrf.corpus_score(hyp[meth], [refs]).score for meth in hyp}
        n_cuts = {meth: float(np.mean([len(p[meth]) for p in plans])) for meth in METHODS}
        res = {"family": FAMILY.get(l), "n": len(idx), "corpus_chrf": corpus, "mean_cuts": n_cuts,
               "oracle_short": float(np.mean([len(p["oracle"]) < len(p["even"]) for p in plans])),
               "cost_vs_full": {meth: paired(sent["full"], sent[meth]) for meth in METHODS},
               "predicted_vs_even": paired(sent["predicted"], sent["even"]),
               "predicted_vs_random": paired(sent["predicted"], sent["random"]),
               "oracle_vs_predicted": paired(sent["oracle"], sent["predicted"]),
               "examples": [{"en": texts[i], "ref": refs[i], **{m: hyp[m][i] for m in hyp},
                             "cuts": plans[i]} for i in range(min(5, len(idx)))]}
        report["langs"][l] = res
        tests[l] = res
        print(f"[p4c] {l}: chrF++ full {corpus['full']:.1f} | predicted {corpus['predicted']:.1f} even {corpus['even']:.1f} "
              f"random {corpus['random']:.1f} oracle {corpus['oracle']:.1f} | pred-even "
              f"{res['predicted_vs_even']['mean']:+.2f} (p={res['predicted_vs_even']['p']:.2g}) in {time.perf_counter() - t1:.0f}s",
              flush=True)
        trial(args, "chunk-mt", lambda r=res: r, lambda r: {"chrf_full": r["corpus_chrf"]["full"],
                                                            "chrf_predicted": r["corpus_chrf"]["predicted"],
                                                            "chrf_even": r["corpus_chrf"]["even"],
                                                            "chrf_random": r["corpus_chrf"]["random"],
                                                            "chrf_oracle": r["corpus_chrf"]["oracle"]}, l, {"n": res["n"]})
    for key in ("predicted_vs_even", "predicted_vs_random"):
        ls = list(tests)
        for l, ph in zip(ls, holm([tests[l][key]["p"] for l in ls])):
            tests[l][key]["p_holm"] = ph
    # pooled over languages, and by family
    for scope, ls in [("ALL", list(tests))] + [(f, [l for l in tests if FAMILY.get(l) == f]) for f in ("indo-aryan", "dravidian", "new")]:
        if ls:
            report.setdefault("pooled", {})[scope] = {
                meth: float(np.mean([tests[l]["corpus_chrf"]["full"] - tests[l]["corpus_chrf"][meth] for l in ls])) for meth in METHODS}
    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, ensure_ascii=False, default=float)
    md = ["# P4: translating in chunks", "", f"MT {args.mt}; about one cut per {args.words_per_chunk:g} words; chrF++ vs the human reference.",
          "", "| lang | family | n | full | predicted | even | random | oracle | predicted - even | predicted - random |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for l, r in tests.items():
        cc = r["corpus_chrf"]
        pe, pr = r["predicted_vs_even"], r["predicted_vs_random"]
        md.append(f"| {l} | {r['family']} | {r['n']} | {cc['full']:.1f} | {cc['predicted']:.1f} | {cc['even']:.1f} | {cc['random']:.1f} | "
                  f"{cc['oracle']:.1f} | {pe['mean']:+.2f} [{pe['ci'][0]:+.2f}, {pe['ci'][1]:+.2f}] Holm p={pe.get('p_holm', pe['p']):.2g} | "
                  f"{pr['mean']:+.2f} Holm p={pr.get('p_holm', pr['p']):.2g} |")
    md += ["", "Chunking cost (full - method, corpus chrF++ points), pooled:", "", "```", json.dumps(report.get("pooled", {}), indent=1), "```"]
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"[p4c] done in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
