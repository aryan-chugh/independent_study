"""P7, sounding native (lexical layer): what do native teachers *say* that translated lectures do not?

    python experiments/p7_native_text.py --langs hi,bn,mr,gu,ta,te,kn,ml --lectures 40 --out runs/p7_native_text

A Bengali teacher sounds Bengali partly through words: discourse markers ("তো", "আচ্ছা", "একটু"), how much English
is mixed in and how it is written. A dub translated from English inherits the register of written translation
instead. This study measures the gap, per language, from two corpora:

* **native lectures**: YouTube's original-language speech-recognition captions (the ``<lang>-orig`` track, never an
  auto-translated one) of lectures taught in the language, found by subject searches in that language's name;
* **translated lectures**: Shiksha, human translations of NPTEL English lectures into the same language.

Reported per language (bootstrap CIs resample *lectures*, so one talkative teacher cannot carry a result):

1. **Code-mixing**: share of Latin-script tokens, and of native-script tokens that are transliterated English
   (consonant-skeleton match to a frequent English word, :mod:`isdub.p2_codemix.term_propensity`).
2. **Native discourse markers**: tokens over-represented in native lectures by the log-odds ratio with an informative
   Dirichlet prior (Monroe, Colaresi & Quinn 2008), restricted to short tokens used in at least ``--min-disp`` of
   the native lectures (this removes topic words); stability = share of lecture-bootstrap replicates in which a
   marker stays in the top list. Translationese markers (the other direction) too.
3. A marker list per language (``markers_<lang>.tsv``) for register-adapted dubbing.

Caveat: native lectures are school/competitive-exam level, Shiksha is NPTEL engineering; the dispersion and length
filters target function words, but topic and audience differences remain and are stated, not hidden.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from isdub.core import bench  # noqa: E402

LANGS = {"hi": ("Hindi", "hin", (0x0900, 0x097F)), "bn": ("Bengali", "ben", (0x0980, 0x09FF)),
         "mr": ("Marathi", "mar", (0x0900, 0x097F)), "gu": ("Gujarati", "guj", (0x0A80, 0x0AFF)),
         "ta": ("Tamil", "tam", (0x0B80, 0x0BFF)), "te": ("Telugu", "tel", (0x0C00, 0x0C7F)),
         "kn": ("Kannada", "kan", (0x0C80, 0x0CFF)), "ml": ("Malayalam", "mal", (0x0D00, 0x0D7F))}
FAMILY = {"hi": "indo-aryan", "bn": "indo-aryan", "mr": "indo-aryan", "gu": "indo-aryan",
          "ta": "dravidian", "te": "dravidian", "kn": "dravidian", "ml": "dravidian"}
QUERIES = ["{name} medium lecture class physics", "{name} lecture mathematics class", "{name} engineering lecture",
           "{name} medium chemistry class lecture", "{name} lecture data structures programming",
           "{name} lecture electronics class", "{name} lecture biology class teacher", "NPTEL {name} lecture"]
TOKEN = re.compile(r"[A-Za-z]+(?:'[a-z]+)?|[ऀ-ॣ०-෿‌‍]+")  # dandas (0964/5) split words
RESULTS: list = []


def trial(args, path, fn, ev=None, variant="default", params=None):
    out, r = bench.run_trial("p7", path, fn, ev, variant=variant, params=params or {}, log_path=args.log)
    RESULTS.append(r)
    return out


def tokens(text: str) -> list[str]:
    out = []
    for t in TOKEN.findall(text):
        t = t.replace("‌", "").replace("‍", "")
        if t:
            out.append(t.lower() if t.isascii() else t)
    return out


# --------------------------------------------------------------------------- native lectures


def search(query: str, n: int) -> list[tuple[str, float, str]]:
    r = subprocess.run([sys.executable, "-m", "yt_dlp", "--flat-playlist", "--print", "%(id)s|%(duration)s|%(title)s",
                        f"ytsearch{n}:{query}"], capture_output=True, text=True, timeout=180)
    res = []
    for ln in r.stdout.splitlines():
        p = ln.split("|", 2)
        if len(p) == 3:
            try:
                res.append((p[0], float(p[1]), p[2]))
            except ValueError:
                pass
    return res


def fetch_captions(vid: str, lang: str, d: str) -> str | None:
    """Original-language ASR captions (``<lang>-orig``) as plain text, or None."""
    stem = os.path.join(d, vid)
    have = glob.glob(stem + f".{lang}-orig.json3")
    if not have:
        try:
            subprocess.run([sys.executable, "-m", "yt_dlp", "--skip-download", "--write-auto-subs", "--sub-langs", f"{lang}-orig",
                            "--sub-format", "json3", "--socket-timeout", "30", "-o", stem, f"https://www.youtube.com/watch?v={vid}"],
                           capture_output=True, text=True, timeout=240)
        except subprocess.TimeoutExpired:
            return None
        have = glob.glob(stem + f".{lang}-orig.json3")
    if not have:
        return None
    try:
        with open(have[0], encoding="utf-8") as f:
            ev = json.load(f).get("events", [])
    except (OSError, ValueError):
        return None
    return " ".join(s.get("utf8", "") for e in ev for s in e.get("segs", []) or []).replace("\n", " ")


def script_share(toks: list[str], block: tuple[int, int]) -> float:
    chars = [c for t in toks for c in t if not c.isascii()]
    return float(np.mean([block[0] <= ord(c) <= block[1] for c in chars])) if chars else 0.0


def collect_native(lang: str, k: int, root: str, per_query: int, max_tokens: int) -> list[dict]:
    name, _, block = LANGS[lang]
    d = os.path.join(root, lang)
    os.makedirs(d, exist_ok=True)
    seen, out = set(), []
    for q in QUERIES:
        if len(out) >= k:
            break
        try:
            cands = search(q.format(name=name), per_query)
        except Exception as e:  # noqa: BLE001
            print(f"[p7t] {lang}: search failed: {e}", flush=True)
            continue
        for vid, dur, title in cands:
            if len(out) >= k or vid in seen or not (480 <= dur <= 3 * 3600):
                continue
            seen.add(vid)
            txt = fetch_captions(vid, lang, d)
            if not txt:
                continue
            toks = tokens(txt)
            if len(toks) < 600 or script_share(toks, block) < 0.8:
                continue
            out.append({"id": vid, "title": title, "duration": dur, "tokens": toks[:max_tokens]})
            print(f"[p7t] {lang}: keep {vid} {title[:60]!r} ({len(toks)} tokens)", flush=True)
    return out


# --------------------------------------------------------------------------- analyses


class LoanDetector:
    """Native-script spellings of English words, *attested in aligned sentence pairs*.

    Open-vocabulary detection by phonetic keys is not precise enough: consonant skeletons match native words to
    English ones ("তোমরা" ~ "dinner"), and vowel-aware keys break on schwa deletion ("প্রবলেম" vs "problem").
    Here a target-language token counts as a loanword only if it sounds like an English word *of the same
    Shiksha sentence pair* (cross-script skeleton matcher of P2), seen in at least ``min_count`` pairs. That
    constraint makes false positives rare; the cost is coverage: loans that no translator used (e.g. "চ্যানেল",
    "লাইভ") are not counted, which makes the native-vs-translated comparison conservative."""

    def __init__(self, en_sents: list[str], tgt_sents: list[str], max_pairs: int = 30000, min_count: int = 2):
        from isdub.p2_codemix.term_propensity import skel_match, skeleton_en_v, skeleton_indic

        cnt: Counter = Counter()
        word_of: dict[str, Counter] = {}
        for en, tg in list(zip(en_sents, tgt_sents))[:max_pairs]:
            ens = {w: skeleton_en_v(w) for w in set(re.findall(r"[a-z]{4,}", en.lower()))}
            for t in set(tokens(tg)):
                if t.isascii():
                    continue
                s = skeleton_indic(t)
                if len(s) < 3:
                    continue
                for w, k in ens.items():
                    if skel_match(k, s):
                        cnt[t] += 1
                        word_of.setdefault(t, Counter())[w] += 1
                        break
        self.lex = {t: word_of[t].most_common(1)[0][0] for t, c in cnt.items() if c >= min_count}

    def __call__(self, tok: str) -> str | None:
        return self.lex.get(tok)


def mix_rates(docs: list[list[str]], loan: LoanDetector) -> np.ndarray:
    """(n_docs, 2): Latin-script share and transliterated-English share of tokens per document."""
    out = []
    for toks in docs:
        n = max(len(toks), 1)
        out.append([sum(t.isascii() for t in toks) / n, sum(loan(t) is not None for t in toks if not t.isascii()) / n])
    return np.array(out)


def boot_mean(x: np.ndarray, n: int = 2000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    bs = [x[rng.integers(0, len(x), len(x))].mean(0) for _ in range(n)]
    return [float(np.mean(x, 0)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def log_odds(c1: Counter, c2: Counter, alpha0: float = 500.0) -> dict[str, float]:
    """Monroe et al. (2008) log-odds ratio with an informative Dirichlet prior; z-scores, corpus 1 vs corpus 2."""
    n1, n2 = sum(c1.values()), sum(c2.values())
    tot = c1 + c2
    nt = n1 + n2
    z = {}
    for w, cw in tot.items():
        a = alpha0 * cw / nt
        y1, y2 = c1.get(w, 0), c2.get(w, 0)
        d = np.log((y1 + a) / (n1 + alpha0 - y1 - a)) - np.log((y2 + a) / (n2 + alpha0 - y2 - a))
        z[w] = float(d / np.sqrt(1 / (y1 + a) + 1 / (y2 + a)))
    return z


def markers(native: list[list[str]], trans: list[list[str]], *, min_disp: float, max_len: int, top: int,
            n_boot: int, seed: int = 0) -> dict:
    def pick(docs_a, docs_b, sign):
        ca = Counter(t for d in docs_a for t in d)
        cb = Counter(t for d in docs_b for t in d)
        z = log_odds(ca, cb) if sign > 0 else log_odds(cb, ca)
        disp = Counter(t for d in docs_a for t in set(d))
        ok = [w for w in z if len(w) <= max_len and disp[w] >= min_disp * len(docs_a) and ca[w] >= 10 and not w.isascii()]
        return sorted(ok, key=lambda w: -z[w])[:top], z, ca, disp

    best, z, ca, disp = pick(native, trans, +1)
    rng = np.random.default_rng(seed)
    stay = Counter()
    for _ in range(n_boot):
        nb = [native[i] for i in rng.integers(0, len(native), len(native))]
        tb = [trans[i] for i in rng.integers(0, len(trans), len(trans))]
        stay.update(pick(nb, tb, +1)[0])
    n_nat = sum(len(d) for d in native)
    nat = [{"token": w, "z": round(z[w], 1), "per_1k_native": round(1000 * ca[w] / n_nat, 2),
            "per_1k_translated": round(1000 * sum(d.count(w) for d in trans) / max(sum(len(d) for d in trans), 1), 2),
            "lecture_share": round(disp[w] / len(native), 2), "stability": round(stay[w] / n_boot, 2)} for w in best]
    tbest, tz, tca, tdisp = pick(trans, native, +1)
    tr = [{"token": w, "z": round(tz[w], 1), "per_1k_translated": round(1000 * tca[w] / max(sum(len(d) for d in trans), 1), 2),
           "doc_share": round(tdisp[w] / len(trans), 2)} for w in tbest]
    return {"native": nat, "translationese": tr}


# --------------------------------------------------------------------------- main


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--langs", default="hi,bn,mr,gu,ta,te,kn,ml")
    ap.add_argument("--lectures", type=int, default=40)
    ap.add_argument("--per-query", type=int, default=15)
    ap.add_argument("--max-tokens", type=int, default=6000, help="per native lecture (no single teacher dominates)")
    ap.add_argument("--doc-tokens", type=int, default=1500, help="translated text is grouped into documents this long")
    ap.add_argument("--min-disp", type=float, default=0.3)
    ap.add_argument("--max-len", type=int, default=7)
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--dataset", default="SPRINGLab/shiksha")
    ap.add_argument("--max-pairs", type=int, default=60_000)
    ap.add_argument("--root", default="runs/p7_native_text/captions")
    ap.add_argument("--out", default="runs/p7_native_text")
    ap.add_argument("--log", default="runs/p7_native_text.jsonl")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.perf_counter()
    from p2_term_propensity import load_corpora

    class _A:
        pass

    la = _A()
    la.pairs, la.dataset, la.max_pairs, la.out = None, args.dataset, args.max_pairs, args.out
    langs = [l for l in args.langs.split(",") if l in LANGS]
    corp = load_corpora(la, [LANGS[l][1] for l in langs])
    report = {"langs": {}}
    for l in langs:
        t1 = time.perf_counter()
        native = collect_native(l, args.lectures, args.root, args.per_query, args.max_tokens)
        c = corp.get(LANGS[l][1])
        if len(native) < 8 or c is None:
            print(f"[p7t] {l}: {len(native)} native lectures, translations {'missing' if c is None else 'ok'}; skipped", flush=True)
            continue
        target = sum(len(d["tokens"]) for d in native)
        perm = np.random.default_rng(0).permutation(len(c.tgt))
        half = len(perm) // 2   # the loan lexicon is built on one half, the translated sample is drawn from the other
        loan = LoanDetector([c.en[int(i)] for i in perm[:half]], [c.tgt[int(i)] for i in perm[:half]])
        flat = []
        for i in perm[half:]:
            flat += tokens(c.tgt[int(i)])
            if len(flat) >= target:
                break
        trans = [flat[i: i + args.doc_tokens] for i in range(0, len(flat), args.doc_tokens)]
        nat_docs = [d["tokens"] for d in native]
        mn, mt = mix_rates(nat_docs, loan), mix_rates(trans, loan)
        mk = markers(nat_docs, trans, min_disp=args.min_disp, max_len=args.max_len, top=args.top, n_boot=args.n_boot)
        loans_nat = Counter(loan(t) for d in nat_docs for t in d if not t.isascii() and loan(t))
        res = {"family": FAMILY[l], "n_native_lectures": len(native), "native_tokens": target, "translated_tokens": len(flat),
               "loan_lexicon_size": len(loan.lex),
               "latin_share": {"native": boot_mean(mn[:, 0]), "translated": boot_mean(mt[:, 0])},
               "translit_english_share": {"native": boot_mean(mn[:, 1]), "translated": boot_mean(mt[:, 1])},
               "top_translit_english_native": loans_nat.most_common(30), "markers": mk,
               "lectures": [{k: d[k] for k in ("id", "title", "duration")} | {"n_tokens": len(d["tokens"])} for d in native]}
        report["langs"][l] = res
        with open(os.path.join(args.out, f"markers_{l}.tsv"), "w", encoding="utf-8") as f:
            f.write("token\tz\tper_1k_native\tper_1k_translated\tlecture_share\tstability\n")
            for m in mk["native"]:
                f.write("\t".join(str(m[k]) for k in ("token", "z", "per_1k_native", "per_1k_translated", "lecture_share", "stability")) + "\n")
        print(f"[p7t] {l}: {len(native)} lectures; English mixing (latin+translit) native "
              f"{100 * (res['latin_share']['native'][0] + res['translit_english_share']['native'][0]):.1f}% vs translated "
              f"{100 * (res['latin_share']['translated'][0] + res['translit_english_share']['translated'][0]):.1f}%; top markers "
              f"{[m['token'] for m in mk['native'][:8]]} in {time.perf_counter() - t1:.0f}s", flush=True)
        trial(args, "native-text", lambda r=res: r, lambda r: {"latin_native": r["latin_share"]["native"][0],
                                                               "latin_translated": r["latin_share"]["translated"][0],
                                                               "translit_native": r["translit_english_share"]["native"][0],
                                                               "translit_translated": r["translit_english_share"]["translated"][0]},
              l, {"n_lectures": len(native)})
    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, ensure_ascii=False, default=float)
    md = ["# P7: what native teachers say (lexical register)", "",
          "| lang | family | native lectures | Latin share native / translated | translit-English native / translated | top native markers (stability) |",
          "|---|---|---|---|---|---|"]
    for l, r in report["langs"].items():
        ls, ts = r["latin_share"], r["translit_english_share"]
        mk = ", ".join(f"{m['token']} ({m['stability']:.2f})" for m in r["markers"]["native"][:10])
        md.append(f"| {l} | {r['family']} | {r['n_native_lectures']} | {100 * ls['native'][0]:.1f}% [{100 * ls['native'][1]:.1f}, "
                  f"{100 * ls['native'][2]:.1f}] / {100 * ls['translated'][0]:.1f}% | {100 * ts['native'][0]:.1f}% [{100 * ts['native'][1]:.1f}, "
                  f"{100 * ts['native'][2]:.1f}] / {100 * ts['translated'][0]:.1f}% | {mk} |")
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"[p7t] done in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
