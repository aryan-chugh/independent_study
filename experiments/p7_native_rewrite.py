"""P7, sounding native (applied): rewrite translated lecture text into a native teacher's register, and test it.

    python experiments/p7_native_rewrite.py --langs hi,bn,mr,gu,ta,te,kn,ml --root runs/p7_native_text/captions \
        --out runs/p7_native_rewrite

p7_native_text.py shows *that* native teachers talk differently from translated lectures. This study turns the gap
into a dubbing operation and measures whether the result is closer to native teaching, with no circular step:

Data splits (per language)
* native lectures (YouTube ``<lang>-orig`` ASR captions, word-timed) are split by lecture into **A** (mining) and
  **B** (judge training);
* Shiksha translations are split by *course* into **L** (loan lexicon + term pairs), **M** (mining contrast),
  **J** (judge training) and **T** (sentences to rewrite).

Rewrite operations, mined only on A vs M (+ L)
1. **Discourse markers**: tokens over-represented in native teaching (Monroe log-odds, lecture dispersion >= 0.3).
   Their *position* is read from the caption word timings: a pause > ``--pause`` s ends an utterance, so each
   marker has an utterance-initial and an utterance-final rate. Markers are inserted at the sentence start / end at
   the rate native teachers use them there (frequency-matched, never more than one per position).
2. **Loan register**: for English term *w*, translators often write a native coinage *n_w* (best Dice partner of *w*
   in L) where native teachers say the English word. *n_w* is replaced by the loan spelling attested in L when, in A,
   teachers use the loan at least half the time and more often than translators do in M.

Conditions on each T sentence: ``orig``, ``markers``, ``random`` (same insert positions and count, tokens drawn from
frequent native tokens that are *not* register markers, |z| < 1: controls for "any insertion"), ``loans``, ``both``.

Measures
* **Register judge**: logistic regression on word 1-2-grams + character 2-4-grams (punctuation stripped, so ASR's
  missing punctuation is not a cue), trained on B utterance groups (length-matched to J sentences) vs J. Validity:
  course/lecture-grouped CV AUC. Effect: per-sentence change in the judge's logit, and the **share of the
  native-translated gap closed** (mean change / (mean CV logit of native - of translated)).
* **Meaning preserved**: NLLB back-translation to English, chrF++ against the English source; pre-registered
  non-inferiority margin ``--bt-margin`` chrF points.
* **Listening/reading kit**: shuffled orig-vs-rewrite pairs with an answer key for native speakers.

Paired one-sided Wilcoxon tests, bootstrap CIs, Holm over languages per comparison.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import sys
import time
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from isdub.core import bench  # noqa: E402
from p7_native_text import FAMILY, LANGS, LoanDetector, collect_native, log_odds, markers, script_share, tokens  # noqa: E402

NLLB = {"hi": "hin_Deva", "bn": "ben_Beng", "mr": "mar_Deva", "gu": "guj_Gujr", "ta": "tam_Taml", "te": "tel_Telu",
        "kn": "kan_Knda", "ml": "mal_Mlym"}
INDIC = "ऀ-෿"
END = re.compile(r"\s*([।॥.?!]+)\s*$")
RESULTS: list = []


def trial(args, path, fn, ev=None, variant="default", params=None):
    out, r = bench.run_trial("p7", path, fn, ev, variant=variant, params=params or {}, log_path=args.log)
    RESULTS.append(r)
    return out


# --------------------------------------------------------------------------- native lectures with timing


def load_json3(path: str) -> list[tuple[int, str]]:
    """(onset ms, token) for every token of a YouTube json3 caption file."""
    try:
        with open(path, encoding="utf-8") as f:
            ev = json.load(f).get("events", [])
    except (OSError, ValueError):
        return []
    words = []
    for e in ev:
        t0 = int(e.get("tStartMs", 0))
        for s in e.get("segs") or []:
            for tok in tokens(s.get("utf8", "")):
                words.append((t0 + int(s.get("tOffsetMs", 0)), tok))
    words.sort(key=lambda w: w[0])
    return words


def utterances(words: list[tuple[int, str]], pause_s: float) -> list[list[str]]:
    out, cur, last = [], [], None
    for t, w in words:
        if cur and last is not None and t - last > pause_s * 1000:
            out.append(cur)
            cur = []
        cur.append(w)
        last = t
    if cur:
        out.append(cur)
    return out


def native_lectures(lang: str, root: str, k: int, pause_s: float, max_tokens: int) -> list[dict]:
    d = os.path.join(root, lang)
    if len(glob.glob(os.path.join(d, f"*.{lang}-orig.json3"))) < k:   # top up the cache (p7_native_text's fetcher)
        try:
            collect_native(lang, k, root, 15, max_tokens)
        except Exception as e:  # noqa: BLE001
            print(f"[p7r] {lang}: caption fetch failed: {e}", flush=True)
    block = LANGS[lang][2]
    out = []
    for p in sorted(glob.glob(os.path.join(d, f"*.{lang}-orig.json3"))):
        words = load_json3(p)
        toks = [w for _, w in words]
        if len(toks) < 600 or script_share(toks, block) < 0.8:
            continue
        words = words[:max_tokens]
        out.append({"id": os.path.basename(p).split(".")[0], "utts": utterances(words, pause_s),
                    "tokens": [w for _, w in words]})
    return out


# --------------------------------------------------------------------------- mining (A vs M, L)


def positional_markers(mk: list[dict], utts: list[list[str]], min_enrich: float, min_count: int = 20) -> dict:
    """Utterance-initial / -final insertion rates of the mined markers.

    A marker is positional when it sits at an utterance edge ``min_enrich`` times more often than an average token
    does (base rate = utterances / tokens). Absolute shares are useless here: conversational particles (Bengali
    তো, Hindi ना) are mostly utterance-internal, and job 77751 found no marker with a >= 30% edge share."""
    occ = Counter(t for u in utts for t in u)
    ini = Counter(u[0] for u in utts if u)
    fin = Counter(u[-1] for u in utts if u)
    n = max(len(utts), 1)
    base = n / max(sum(occ.values()), 1)
    res = {"initial": {}, "final": {}, "enrichment": {}}
    for m in mk:
        w = m["token"]
        if occ[w] == 0:
            continue
        ei, ef = ini[w] / occ[w] / base, fin[w] / occ[w] / base
        res["enrichment"][w] = [round(ei, 2), round(ef, 2), int(occ[w])]
        if ei >= min_enrich and ini[w] >= min_count:
            res["initial"][w] = ini[w] / n
        if ef >= min_enrich and fin[w] >= min_count:
            res["final"][w] = fin[w] / n
    return res


def neutral_pool(native: list[list[str]], trans: list[list[str]], exclude: set, max_len: int) -> dict[str, float]:
    """Frequent native tokens that are neither native nor translationese markers (|z| < 1): the insertion control."""
    ca = Counter(t for d in native for t in d)
    cb = Counter(t for d in trans for t in d)
    z = log_odds(ca, cb)
    pool = {w: float(ca[w]) for w in ca if ca[w] >= 10 and cb.get(w, 0) >= 10 and abs(z[w]) < 1.0
            and len(w) <= max_len and not w.isascii() and w not in exclude}
    tot = sum(pool.values()) or 1.0
    return {w: c / tot for w, c in pool.items()}


def loan_substitutions(loan: LoanDetector, en_l: list[str], tgt_l: list[str], native: list[list[str]],
                       trans: list[list[str]], min_pairs: int = 5, min_dice: float = 0.25) -> list[dict]:
    """English terms whose native coinage translators prefer but native teachers replace by the English loan."""
    forms: dict[str, list[str]] = {}
    for t, w in loan.lex.items():
        forms.setdefault(w, []).append(t)
    cw, ct, cwt = Counter(), Counter(), Counter()
    for en, tg in zip(en_l, tgt_l):
        ws = {w for w in re.findall(r"[a-z]{4,}", en.lower()) if w in forms}
        if not ws:
            continue
        ts = {t for t in tokens(tg) if not t.isascii() and t not in loan.lex and len(t) >= 2}
        cw.update(ws)
        ct.update(ts)
        for w in ws:
            for t in ts:
                cwt[(w, t)] += 1
    best: dict[str, tuple[float, str]] = {}
    for (w, t), c in cwt.items():
        if c < min_pairs:
            continue
        dice = 2 * c / (cw[w] + ct[t])
        if dice >= min_dice and dice > best.get(w, (0.0, ""))[0]:
            best[w] = (dice, t)
    ca = Counter(t for d in native for t in d)
    disp = Counter(t for d in native for t in set(d))
    cm = Counter(t for d in trans for t in d)
    subs = []
    for w, (dice, nw) in best.items():
        lf = max(forms[w], key=lambda f: (ca[f], cm[f]))
        la, na = sum(ca[f] for f in forms[w]), ca[nw]
        lm, nm = sum(cm[f] for f in forms[w]), cm[nw]
        if la < 3 or sum(disp[f] for f in forms[w]) < 2 or la + na == 0:
            continue
        s_nat = la / (la + na)
        s_tr = lm / (lm + nm) if lm + nm else 0.0
        if s_nat >= 0.5 and s_nat > s_tr:
            subs.append({"english": w, "translator_word": nw, "loan": lf, "dice": round(dice, 2),
                         "native_loan_share": round(s_nat, 2), "translator_loan_share": round(s_tr, 2),
                         "native_count": int(la + na)})
    return sorted(subs, key=lambda s: -s["native_count"])


# --------------------------------------------------------------------------- rewriting


def split_end(text: str) -> tuple[str, str]:
    m = END.search(text)
    return (text[: m.start()], m.group(1)) if m else (text.rstrip(), "")


def insert(text: str, ini: str | None, fin: str | None) -> str:
    body, end = split_end(text)
    if ini:
        body = f"{ini} {body}"
    if fin:
        body = f"{body} {fin}"
    return body + end


def substitute(text: str, subs: list[dict], en: str | None = None) -> tuple[str, int]:
    """Replace translator coinages by native loans; with ``en``, only for terms present in the English source."""
    n = 0
    en_words = set(re.findall(r"[a-z]+", en.lower())) if en is not None else None
    for s in subs:
        if en_words is not None and s["english"] not in en_words:
            continue
        pat = re.compile(rf"(?<![{INDIC}‌‍]){re.escape(s['translator_word'])}(?![{INDIC}‌‍])")
        text, k = pat.subn(s["loan"], text)
        n += k
    return text, n


def rewrite_all(sents: list[str], src: list[str], pos: dict, pool: dict, subs: list[dict], cap: float,
                seed: int) -> dict[str, list[str]]:
    rng = np.random.default_rng(seed)

    def plan(rates: dict) -> tuple[list[str], np.ndarray]:
        w = list(rates)
        p = np.array([rates[x] for x in w], float)
        return w, p

    iw, ip = plan(pos["initial"])
    fw, fp = plan(pos["final"])
    p_ini, p_fin = min(float(ip.sum()), cap), min(float(fp.sum()), cap)
    pw, pp = plan(pool)
    out = {k: [] for k in ("orig", "markers", "random", "loans", "both")}
    for s, en in zip(sents, src):
        do_i = bool(iw) and rng.random() < p_ini
        do_f = bool(fw) and rng.random() < p_fin
        mi = str(rng.choice(iw, p=ip / ip.sum())) if do_i else None
        mf = str(rng.choice(fw, p=fp / fp.sum())) if do_f else None
        ri = str(rng.choice(pw, p=pp)) if do_i and pw else None
        rf = str(rng.choice(pw, p=pp)) if do_f and pw else None
        lo, _ = substitute(s, subs, en)
        out["orig"].append(s)
        out["markers"].append(insert(s, mi, mf))
        out["random"].append(insert(s, ri, rf))
        out["loans"].append(lo)
        out["both"].append(insert(lo, mi, mf))
    return out


# --------------------------------------------------------------------------- judge


def norm(text: str) -> str:
    return " ".join(tokens(text))


def register_vocab(a_docs: list[list[str]], m_docs: list[list[str]], k: int) -> set[str]:
    """The k most frequent tokens of the mining corpora (A and M weighted equally): function words and discourse
    particles. Topic words are rarely this frequent in both, so a judge restricted to them measures register."""
    fa, fm = Counter(t for d in a_docs for t in d), Counter(t for d in m_docs for t in d)
    na, nm = max(sum(fa.values()), 1), max(sum(fm.values()), 1)
    score = {w: fa[w] / na + fm[w] / nm for w in set(fa) | set(fm)}
    return set(sorted(score, key=lambda w: -score[w])[:k])


class RegisterAnalyzer:
    """Unigrams and bigrams over a fixed frequent-token vocabulary (picklable, unlike a closure)."""

    def __init__(self, vocab):
        self.v = frozenset(vocab)

    def __call__(self, text):
        t = [w for w in text.split() if w in self.v]
        return t + [f"{a} {b}" for a, b in zip(t, t[1:])]


def make_judge(vocab: set[str] | None = None):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import FeatureUnion, make_pipeline

    if vocab is not None:  # register judge: topic-free features only
        return make_pipeline(TfidfVectorizer(analyzer=RegisterAnalyzer(vocab), sublinear_tf=True),
                             LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced"))
    feats = FeatureUnion([("w", TfidfVectorizer(analyzer="word", token_pattern=r"\S+", ngram_range=(1, 2), min_df=2,
                                                sublinear_tf=True, max_features=200_000)),
                          ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3, sublinear_tf=True,
                                                max_features=200_000))])
    return make_pipeline(feats, LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced"))


def length_matched(native: list[dict], lengths: np.ndarray, seed: int) -> tuple[list[str], list[str]]:
    """Native utterances merged into groups whose lengths follow the translated-sentence length distribution."""
    rng = np.random.default_rng(seed)
    texts, groups = [], []
    for d in native:
        cur, target = [], int(rng.choice(lengths))
        for u in d["utts"]:
            cur += u
            if len(cur) >= target:
                texts.append(" ".join(cur))
                groups.append(d["id"])
                cur, target = [], int(rng.choice(lengths))
    return texts, groups


def judge_validity(x: list[str], y: np.ndarray, groups: list[str], folds: int = 5, vocab=None) -> dict:
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    logit = np.zeros(len(x))
    for tr, te in GroupKFold(folds).split(x, y, groups):
        m = make_judge(vocab).fit([x[i] for i in tr], y[tr])
        logit[te] = m.decision_function([x[i] for i in te])
    return {"cv_auc": float(roc_auc_score(y, logit)), "native_logit": float(logit[y == 1].mean()),
            "translated_logit": float(logit[y == 0].mean()), "cv_acc": float(((logit > 0) == y).mean())}


# --------------------------------------------------------------------------- back-translation


class BackTranslator:
    def __init__(self, model: str, batch: int = 16):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model).eval()
        self.batch, self.cache = batch, {}

    def __call__(self, texts: list[str], src: str) -> list[str]:
        import torch

        self.tok.src_lang = src
        bos = self.tok.convert_tokens_to_ids("eng_Latn")
        todo = sorted({t for t in texts if (t, src) not in self.cache}, key=len)
        for i in range(0, len(todo), self.batch):
            part = todo[i: i + self.batch]
            enc = self.tok(part, return_tensors="pt", padding=True, truncation=True, max_length=256)
            with torch.inference_mode():
                out = self.model.generate(**enc, forced_bos_token_id=bos, num_beams=2,
                                          max_new_tokens=int(enc["input_ids"].shape[1] * 2) + 10)
            for s, o in zip(part, self.tok.batch_decode(out, skip_special_tokens=True)):
                self.cache[(s, src)] = o
        return [self.cache[(t, src)] for t in texts]


# --------------------------------------------------------------------------- stats


def paired(a, b, n_boot: int = 2000, seed: int = 0) -> dict:
    from scipy.stats import wilcoxon

    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    p = float(wilcoxon(d, alternative="greater").pvalue) if np.any(d) else 1.0
    return {"mean": float(d.mean()), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "p": p,
            "n": int(len(d)), "n_changed": int(np.sum(d != 0))}


def holm(ps: list[float]) -> list[float]:
    order = np.argsort(ps)
    out, run = [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        out[i] = run
    return out


# --------------------------------------------------------------------------- main


def course_split(courses: list[str], fracs: tuple[float, ...], seed: int) -> list[np.ndarray]:
    uniq = sorted(set(courses))
    perm = np.random.default_rng(seed).permutation(len(uniq))
    cuts = np.cumsum([0] + [int(round(f * len(uniq))) for f in fracs])
    cuts[-1] = len(uniq)
    part = {}
    for k in range(len(fracs)):
        for j in perm[cuts[k]: cuts[k + 1]]:
            part[uniq[j]] = k
    idx = np.array([part[c] for c in courses])
    return [np.flatnonzero(idx == k) for k in range(len(fracs))]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--langs", default="hi,bn,mr,gu,ta,te,kn,ml")
    ap.add_argument("--root", default="runs/p7_native_text/captions")
    ap.add_argument("--lectures", type=int, default=40)
    ap.add_argument("--max-tokens", type=int, default=6000)
    ap.add_argument("--pause", type=float, default=1.0, help="onset gap (s) that ends an utterance")
    ap.add_argument("--min-enrich", type=float, default=2.0, help="edge enrichment over the base rate for a positional marker")
    ap.add_argument("--register-k", type=int, default=300, help="vocabulary size of the register judge")
    ap.add_argument("--cap", type=float, default=0.6, help="max insertion probability per position")
    ap.add_argument("--n-test", type=int, default=400)
    ap.add_argument("--max-judge", type=int, default=4000, help="per class")
    ap.add_argument("--bt-model", default="facebook/nllb-200-distilled-600M", help="'none' skips back-translation")
    ap.add_argument("--bt-n", type=int, default=150, help="sentences back-translated per language")
    ap.add_argument("--bt-margin", type=float, default=2.0, help="non-inferiority margin, chrF++ points")
    ap.add_argument("--kit-n", type=int, default=30)
    ap.add_argument("--dataset", default="SPRINGLab/shiksha")
    ap.add_argument("--pairs", default=None, help="TSV en<TAB>tgt<TAB>course for one language (testing)")
    ap.add_argument("--max-pairs", type=int, default=60_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/p7_native_rewrite")
    ap.add_argument("--log", default="runs/p7_native_rewrite.jsonl")
    args = ap.parse_args(argv)
    os.makedirs(os.path.join(args.out, "kit"), exist_ok=True)
    t0 = time.perf_counter()
    from p2_term_propensity import load_corpora

    class _A:
        pass

    la = _A()
    la.pairs, la.dataset, la.max_pairs, la.out = args.pairs, args.dataset, args.max_pairs, args.out
    langs = [l for l in args.langs.split(",") if l in LANGS]
    corp = load_corpora(la, [LANGS[l][1] for l in langs])
    bt = None
    if args.bt_model != "none":
        try:
            bt = BackTranslator(args.bt_model)
        except Exception as e:  # noqa: BLE001
            print(f"[p7r] back-translation disabled: {e}", flush=True)
    from sacrebleu.metrics import CHRF

    chrf = CHRF(word_order=2)
    report = {"config": {k: v for k, v in vars(args).items()}, "langs": {}}
    for l in langs:
        t1 = time.perf_counter()
        c = corp.get(LANGS[l][1])
        nat = native_lectures(l, args.root, args.lectures, args.pause, args.max_tokens)
        if c is None or len(nat) < 8 or len(set(c.course)) < 8:
            print(f"[p7r] {l}: {len(nat)} native lectures, corpus {'missing' if c is None else len(set(c.course))} courses; skipped", flush=True)
            continue
        perm = np.random.default_rng(args.seed).permutation(len(nat))
        A = [nat[i] for i in perm[: len(nat) // 2]]
        B = [nat[i] for i in perm[len(nat) // 2:]]
        iL, iM, iJ, iT = course_split(c.course, (0.4, 0.2, 0.2, 0.2), args.seed)
        loan = LoanDetector([c.en[i] for i in iL], [c.tgt[i] for i in iL])
        a_docs = [d["tokens"] for d in A]
        flat = [t for i in iM for t in tokens(c.tgt[i])][: sum(map(len, a_docs))]
        m_docs = [flat[i: i + 1500] for i in range(0, len(flat), 1500)]
        mk = markers(a_docs, m_docs, min_disp=0.3, max_len=7, top=25, n_boot=50, seed=args.seed)
        pos = positional_markers(mk["native"], [u for d in A for u in d["utts"]], args.min_enrich)
        excl = {m["token"] for m in mk["native"]} | {m["token"] for m in mk["translationese"]}
        pool = neutral_pool(a_docs, m_docs, excl, 7)
        subs = loan_substitutions(loan, [c.en[i] for i in iL], [c.tgt[i] for i in iL], a_docs, m_docs)

        # judge: B (native) vs J (translated)
        rng = np.random.default_rng(args.seed + 1)
        j_idx = [i for i in iJ if 4 <= len(tokens(c.tgt[i])) <= 60]
        j_idx = list(rng.permutation(j_idx)[: args.max_judge])
        lengths = np.array([len(tokens(c.tgt[i])) for i in j_idx])
        nb_txt, nb_grp = length_matched(B, lengths, args.seed)
        if len(nb_txt) > args.max_judge:
            keep = rng.permutation(len(nb_txt))[: args.max_judge]
            nb_txt, nb_grp = [nb_txt[i] for i in keep], [nb_grp[i] for i in keep]
        x = [norm(t) for t in nb_txt] + [norm(c.tgt[i]) for i in j_idx]
        y = np.array([1] * len(nb_txt) + [0] * len(j_idx))
        grp = nb_grp + [f"course:{c.course[i]}" for i in j_idx]
        vocab = register_vocab(a_docs, m_docs, args.register_k)
        judges = {}
        for jn, vv in (("full", None), ("register", vocab)):
            judges[jn] = (judge_validity(x, y, grp, vocab=vv), make_judge(vv).fit(x, y))

        # rewrite T
        t_idx = [i for i in iT if 6 <= len(tokens(c.tgt[i])) <= 40]
        t_idx = [int(i) for i in np.random.default_rng(args.seed + 2).permutation(t_idx)[: args.n_test]]
        sents = [c.tgt[i] for i in t_idx]
        rw = rewrite_all(sents, [c.en[i] for i in t_idx], pos, pool, subs, args.cap, args.seed + 3)
        changed_l = np.array([a != b for a, b in zip(rw["loans"], rw["orig"])])
        changed_m = np.array([a != b for a, b in zip(rw["markers"], rw["orig"])])
        per_judge = {}
        for jn, (val, judge) in judges.items():
            lg = {k: judge.decision_function([norm(s) for s in v]) for k, v in rw.items()}
            gap = val["native_logit"] - val["translated_logit"]
            comp = {k: paired(lg[k], lg["orig"]) for k in ("markers", "random", "loans", "both")}
            comp["markers_vs_random"] = paired(lg["markers"], lg["random"])
            if changed_l.any():
                comp["loans_on_changed"] = paired(lg["loans"][changed_l], lg["orig"][changed_l])
            if changed_m.any():
                comp["markers_on_changed"] = paired(lg["markers"][changed_m], lg["orig"][changed_m])
            for k, v in comp.items():
                v["gap_closed"] = v["mean"] / gap if gap > 0 else float("nan")
            per_judge[jn] = {"judge": val, "gap_logit": gap, "tests": comp,
                             "p_native": {k: float(np.mean(1 / (1 + np.exp(-v)))) for k, v in lg.items()}, "_lg": lg}
        logit = per_judge["register"]["_lg"]
        res = {"family": FAMILY[l], "n_native_A": len(A), "n_native_B": len(B), "n_test": len(sents),
               "judges": {jn: {k: v for k, v in pj.items() if k != "_lg"} for jn, pj in per_judge.items()},
               "markers_initial": pos["initial"], "markers_final": pos["final"], "marker_enrichment": pos["enrichment"],
               "markers_mined": [m["token"] for m in mk["native"]], "n_substitutions": len(subs), "substitutions": subs[:60],
               "share_sentences_loan_changed": float(changed_l.mean()), "share_sentences_marker_changed": float(changed_m.mean()),
               "register_vocab_size": len(vocab)}

        # meaning preservation (back-translation chrF++ vs the English source)
        if bt is not None:
            sel = list(range(min(args.bt_n, len(sents))))
            src = [c.en[t_idx[i]] for i in sel]
            scores = {}
            for k in ("orig", "markers", "loans", "both"):
                hyp = bt([rw[k][i] for i in sel], NLLB[l])
                scores[k] = np.array([chrf.sentence_score(h, [r]).score for h, r in zip(hyp, src)])
            res["backtranslation_chrf"] = {k: float(v.mean()) for k, v in scores.items()}
            res["meaning"] = {}
            for k in ("markers", "loans", "both"):
                pr = paired(scores[k], scores["orig"])
                pr["non_inferior"] = bool(pr["ci"][0] > -args.bt_margin)
                res["meaning"][k] = pr
        report["langs"][l] = res

        with open(os.path.join(args.out, f"substitutions_{l}.tsv"), "w", encoding="utf-8") as f:
            f.write("english\ttranslator_word\tloan\tnative_loan_share\ttranslator_loan_share\tnative_count\n")
            for s in subs:
                f.write(f"{s['english']}\t{s['translator_word']}\t{s['loan']}\t{s['native_loan_share']}\t"
                        f"{s['translator_loan_share']}\t{s['native_count']}\n")
        with open(os.path.join(args.out, f"examples_{l}.tsv"), "w", encoding="utf-8") as f:
            f.write("english\torig\tboth\tlogit_orig\tlogit_both\n")
            for i in range(min(60, len(sents))):
                if rw["both"][i] != rw["orig"][i]:
                    f.write(f"{c.en[t_idx[i]]}\t{rw['orig'][i]}\t{rw['both'][i]}\t{logit['orig'][i]:.2f}\t{logit['both'][i]:.2f}\n")
        krng = np.random.default_rng(args.seed + 4)
        cand = [i for i in range(len(sents)) if rw["both"][i] != rw["orig"][i]][: args.kit_n]
        with open(os.path.join(args.out, "kit", f"pairs_{l}.csv"), "w", encoding="utf-8", newline="") as f, \
                open(os.path.join(args.out, "kit", f"answer_key_{l}.csv"), "w", encoding="utf-8", newline="") as g:
            wf, wg = csv.writer(f), csv.writer(g)
            wf.writerow(["item", "english", "A", "B", "which_sounds_like_a_native_teacher(A/B)", "same_meaning(1-5)"])
            wg.writerow(["item", "rewrite_is"])
            for n, i in enumerate(cand):
                flip = bool(krng.random() < 0.5)
                a, b = (rw["both"][i], rw["orig"][i]) if flip else (rw["orig"][i], rw["both"][i])
                wf.writerow([n, c.en[t_idx[i]], a, b, "", ""])
                wg.writerow([n, "A" if flip else "B"])
        for jn, pj in res["judges"].items():
            cm = pj["tests"]
            print(f"[p7r] {l} [{jn} judge] AUC {pj['judge']['cv_auc']:.3f}; gap closed: markers {cm['markers']['gap_closed']:.3f}, "
                  f"random {cm['random']['gap_closed']:.3f}, loans {cm['loans']['gap_closed']:.3f}, both {cm['both']['gap_closed']:.3f}", flush=True)
        print(f"[p7r] {l}: {len(subs)} substitutions ({100 * changed_l.mean():.0f}% of sentences), markers inserted in "
              f"{100 * changed_m.mean():.0f}%; init {list(pos['initial'])[:6]} final {list(pos['final'])[:6]} in "
              f"{time.perf_counter() - t1:.0f}s", flush=True)
        trial(args, "native-rewrite", lambda r=res: r, lambda r: {
            "register_auc": r["judges"]["register"]["judge"]["cv_auc"],
            "gap_closed_both_register": r["judges"]["register"]["tests"]["both"]["gap_closed"],
            "gap_closed_random_register": r["judges"]["register"]["tests"]["random"]["gap_closed"]}, l, {"n_test": len(sents)})

    # Holm across languages, per comparison
    ls = list(report["langs"])
    for jn in ("full", "register"):
        for k in ("markers", "random", "loans", "both", "markers_vs_random"):
            ps = [report["langs"][l]["judges"][jn]["tests"][k]["p"] for l in ls]
            for l, q in zip(ls, holm(ps) if ps else []):
                report["langs"][l]["judges"][jn]["tests"][k]["p_holm"] = q
    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, ensure_ascii=False, default=float)
    md = ["# P7: rewriting translated lectures into a native teacher's register", "",
          "Gap closed = mean judge-logit change / (native - translated mean CV logit). p = one-sided Wilcoxon, Holm over languages.", "",
          "Register judge: word 1-2-grams over the 300 most frequent tokens of the mining corpora (topic-free). Full judge: all word + char n-grams.", "",
          "| lang | judge | AUC | markers | random insert | markers > random | loans (changed sents) | both | back-translation chrF orig / both | substitutions |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for l, jn in [(l, jn) for l in ls for jn in ("register", "full")]:
        r = report["langs"][l]
        t = r["judges"][jn]["tests"]

        def cell(k):
            v = t.get(k)
            return f"{v['gap_closed']:+.2f} (p={v.get('p_holm', v['p']):.2g})" if v else "-"

        bc = r.get("backtranslation_chrf")
        bcs = f"{bc['orig']:.1f} / {bc['both']:.1f}" if bc else "-"
        mvr = t["markers_vs_random"]
        md.append(f"| {l} | {jn} | {r['judges'][jn]['judge']['cv_auc']:.3f} | {cell('markers')} | {cell('random')} | "
                  f"{mvr['mean']:+.2f} logit (p={mvr.get('p_holm', mvr['p']):.2g}) | "
                  f"{cell('loans_on_changed')} | {cell('both')} | {bcs} | {r['n_substitutions']} |")
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"[p7r] done in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
