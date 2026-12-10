"""P2 research question: is keeping an English technical term a property of the term, the language, or the course?

Job 75192 mined English->Hindi NPTEL pairs (Shiksha) with a consonant-skeleton matcher. It found that human
translators keep most technical terms, written in Devanagari, but it had two blind spots:

* short terms ("array", "queue", "trie") have too few consonants for the skeleton test, so they looked
  "translated" (keep rate 0.0-0.11) when the translators had in fact transliterated them;
* it said nothing about *why* a term is kept, or whether the answer generalises beyond Hindi.

This module generalises the miner in three ways:

1. **Every Indic script.** The Unicode blocks of Bengali, Gurmukhi, Gujarati, Oriya, Tamil, Telugu, Kannada and
   Malayalam follow the ISCII layout of Devanagari (ka is at offset 0x15 in every block), so folding a character
   to ``U+0900 + (cp & 0x7F)`` lets the one consonant-class table read all of them. Malayalam chillus and Tamil
   letters outside Devanagari are mapped explicitly. P and V share a class, because Bengali and Odia write
   both /b/ and /v/ with one letter.
2. **Renderings discovered by association, not assumed.** For each term, the target-language words that are
   over-represented in the sentences whose English contains the term are its renderings (lift against a
   background of all sentences). A rendering whose skeleton matches the English term is a transliteration;
   any other strongly associated word is a translation. This fixes the short terms and yields the native
   competitor ("equation" -> समीकरण) as a by-product. Agglutinated suffixes are allowed by matching a
   skeleton prefix.
3. **Per-occurrence labels with course and language.** Every occurrence is labelled latin / translit /
   translated / undecided, with its course id. Then the variance can be decomposed (term, language, course,
   course x language ~ translator), and propensity can be predicted for unseen terms.
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

from .lexicon_mining import _DEV, _edit, skeleton_en

# --------------------------------------------------------------------------- script folding

_INDIC_BLOCKS = (0x0900, 0x0980, 0x0A00, 0x0A80, 0x0B00, 0x0B80, 0x0C00, 0x0C80, 0x0D00)
_EXTRA = {"ऱ": "R", "ळ": "L", "ऴ": "L", "ऩ": "N",  # Tamil ற ழ ன and Malayalam ള after folding
          "ൺ": "N", "ൻ": "N", "ർ": "R", "ൽ": "L", "ൾ": "L", "ൿ": "K"}  # Malayalam chillus
_CLASS = {unicodedata.normalize("NFD", k)[0]: v for k, v in _DEV.items() if k != "़"}
_CLASS.update(_EXTRA)
_CLASS["व"] = "P"  # Bengali/Odia write /b/ and /v/ with one letter; merge everywhere so all scripts agree
_INDIC_WORD = re.compile(r"[ऀ-ൿ‌‍]+")


def fold_char(ch: str) -> str:
    cp = ord(ch)
    if 0x0D7A <= cp <= 0x0D7F:
        return ch  # chillus have no Devanagari counterpart; classified directly
    if 0x0980 <= cp <= 0x0D7F:
        return chr(0x0900 + (cp & 0x7F))
    return ch


def skeleton_indic(word: str) -> str:
    """Consonant-class skeleton of a word in any of the nine ISCII-layout Indic scripts."""
    out = []
    for ch in unicodedata.normalize("NFD", word):  # precomposed nukta letters (U+0958-095F) -> base + nukta
        c = _CLASS.get(ch) or _CLASS.get(fold_char(ch))
        if c:
            out.append(c)
    return re.sub(r"(.)\1+", r"\1", "".join(out))


def skeleton_en_v(term: str) -> str:
    """English skeleton with V folded into P, to match :func:`skeleton_indic`."""
    return re.sub(r"(.)\1+", r"\1", skeleton_en(term).replace("V", "P"))


def indic_words(text: str) -> list[str]:
    return [w.replace("‌", "").replace("‍", "") for w in _INDIC_WORD.findall(text)]


def phonetic_match(term: str, word_or_span: str, *, prefix: bool = True) -> bool:
    """Does ``word_or_span`` (Indic script) sound like a transliteration of ``term``?

    Skeletons of three or more classes allow one edit, and a longer word may match on its prefix
    (agglutinated case suffixes in Dravidian languages). Shorter skeletons must match exactly, on the
    whole word (no prefix), and are only trusted together with corpus association (see
    :func:`discover_renderings`).
    """
    return skel_match(skeleton_en_v(term), skeleton_indic(word_or_span), prefix=prefix)


def skel_match(t: str, s: str, *, prefix: bool = True) -> bool:
    """:func:`phonetic_match` on precomputed skeletons (English ``t``, Indic ``s``)."""
    if not t or not s:
        return False
    if len(t) >= 3:
        if abs(len(s) - len(t)) <= 1 and _edit(s, t) <= 1:
            return True
        return prefix and len(s) > len(t) and min(_edit(s[: len(t)], t), _edit(s[: len(t) + 1], t)) <= 1
    return s == t or (len(s) <= len(t) + 1 and s[0] == t[0] and _edit(s, t) <= 1)


# --------------------------------------------------------------------------- corpus index


SHIKSHA_CODES = {0: "eng", 1: "ben", 2: "guj", 3: "hin", 4: "kan", 5: "mal", 6: "mar", 7: "tam", 8: "tel"}


def lang_code(v) -> str:
    """Normalise a Shiksha language label (class int, '3', 'hin_Deva', 'hi', ...) to a 3-letter code."""
    if isinstance(v, (int, np.integer)) or (isinstance(v, str) and v.isdigit()):
        return SHIKSHA_CODES.get(int(v), str(v))
    s = str(v).lower()
    two = {"en": "eng", "bn": "ben", "gu": "guj", "hi": "hin", "kn": "kan", "ml": "mal", "mr": "mar", "ta": "tam", "te": "tel"}
    return two.get(s, s[:3])


@dataclass
class Corpus:
    """English/target sentence pairs of one target language, with course ids and an English token index."""

    lang: str
    en: list[str] = field(default_factory=list)
    tgt: list[str] = field(default_factory=list)
    course: list[str] = field(default_factory=list)

    def add(self, en: str, tgt: str, course) -> None:
        self.en.append(en)
        self.tgt.append(tgt)
        self.course.append(str(course))

    def build(self) -> None:
        self.tokens = [set(_tokens(e)) for e in self.en]
        self.index: dict[str, list[int]] = defaultdict(list)
        for i, ts in enumerate(self.tokens):
            for t in ts:
                self.index[t].append(i)
        seq = [indic_words(t) for t in self.tgt]
        self.tgt_words = [set(ws) for ws in seq]
        cache: dict[str, str] = {}
        self.tgt_skels = [[cache.setdefault(w, skeleton_indic(w)) for w in ws] for ws in seq]
        self.bg_df = Counter(w for ws in self.tgt_words for w in ws)

    def occurrences(self, term: str) -> list[int]:
        parts = term.lower().split()
        ids = None
        for p in parts:
            cand = set(self.index.get(p, [])) | set(self.index.get(p + "s", [])) | set(self.index.get(p + "es", []))
            ids = cand if ids is None else ids & cand
            if not ids:
                return []
        if len(parts) == 1:
            return sorted(ids)
        pat = _term_regex(term)
        return sorted(i for i in ids if pat.search(self.en[i]))


def _tokens(s: str) -> list[str]:
    return re.findall(r"[a-z][a-z\-]*", s.lower())


def _term_regex(term: str):
    return re.compile(r"(?<![A-Za-z])" + r"\s+".join(map(re.escape, term.split())) + r"(?:s|es)?(?![A-Za-z])", re.I)


# --------------------------------------------------------------------------- renderings


@dataclass
class Rendering:
    word: str
    share: float        # of the term's sentences that contain the word
    lift: float         # share / background share
    translit: bool


_PART_STOP = {"of", "and", "the", "in", "to", "a", "an", "for", "on", "with", "by", "at", "or"}


def term_parts(term: str) -> list[str]:
    """Content words of a multiword term (empty for a single word). Each is matched on its own: Hindi renders
    "logistic regression" as two words, and neither sounds like the whole term. Before this, every multiword
    term's transliteration was taken for a native translation and scored keep rate 0 (job 82078)."""
    ws = term.lower().split()
    if len(ws) < 2:
        return []
    return [w for w in ws if w not in _PART_STOP and len(skeleton_en_v(w)) >= 2]


def part_match(t: str, s: str) -> bool:
    """Stricter skeleton match for one word of a multiword term (English skeleton ``t``, Indic ``s``): the
    whole word within one edit, or an exact prefix (case suffixes). The one-edit prefix rule of skel_match
    lets the native श्रृंखला (SRNKL) pass for "series" (SRS), so it is not used for parts."""
    if not t or not s:
        return False
    if abs(len(s) - len(t)) <= 1 and _edit(s, t) <= (1 if len(t) >= 3 else 0):
        return True
    return len(s) > len(t) >= 3 and s.startswith(t)


def discover_renderings(corp: Corpus, term: str, ids: list[int], *, min_share: float = 0.05, min_lift: float = 4.0,
                        top: int = 12) -> list[Rendering]:
    """Target-language words over-represented in the sentences of ``term``; translit ones flagged."""
    if not ids:
        return []
    c = Counter(w for i in ids for w in corp.tgt_words[i])
    n, N = len(ids), max(1, len(corp.tgt))
    out = []
    for w, k in c.items():
        share = k / n
        if share < min_share:
            continue
        bg = (corp.bg_df[w] - k) / max(1, N - n)  # background excludes the term's own sentences
        lift = share / max(bg, 0.5 / N)
        if lift < min_lift:
            continue
        out.append(Rendering(w, share, lift, phonetic_match(term, w) or
                             any(part_match(skeleton_en_v(p), skeleton_indic(w)) for p in term_parts(term))))
    out.sort(key=lambda r: -r.share * math.log(r.lift))
    return out[:top]


LABELS = ("latin", "translit", "translated", "undecided")


def label_occurrence(corp: Corpus, i: int, term: str, pat, translit_words: set[str], native_words: set[str]) -> str:
    tgt = corp.tgt[i]
    if pat.search(tgt):
        return "latin"
    words = corp.tgt_words[i]
    parts = term_parts(term)
    if parts:
        # multiword: kept only if every content word is transliterated somewhere in the sentence;
        # a partial rendering ("टेलर श्रृंखला", Taylor + native "series") is a translation of the term
        sk = corp.tgt_skels[i]
        hit = [any(part_match(skeleton_en_v(p), s) for s in sk) for p in parts]
        if all(hit):
            return "translit"
        if any(hit) or (words & native_words):
            return "translated"
        return "undecided"
    if words & translit_words:
        return "translit"
    if words & native_words:
        return "translated"
    t = skeleton_en_v(term)
    if len(t) >= 3:
        sk = corp.tgt_skels[i]
        span = len(term.split()) + 1
        for k in range(len(sk)):
            for s in range(1, span + 1):
                if k + s <= len(sk) and skel_match(t, re.sub(r"(.)\1+", r"\1", "".join(sk[k: k + s]))):
                    return "translit"
    return "undecided"


@dataclass
class TermResult:
    term: str
    lang: str
    counts: dict
    by_course: dict                 # course -> {label: count}
    renderings: list[Rendering]

    @property
    def decided(self) -> int:
        return self.counts["latin"] + self.counts["translit"] + self.counts["translated"]

    @property
    def keep_rate(self) -> float:
        d = self.decided
        return (self.counts["latin"] + self.counts["translit"]) / d if d else float("nan")

    def to_dict(self) -> dict:
        return {"term": self.term, "lang": self.lang, "counts": self.counts, "decided": self.decided,
                "keep_rate": round(self.keep_rate, 3) if self.decided else None,
                "latin_share_of_kept": round(self.counts["latin"] / max(1, self.counts["latin"] + self.counts["translit"]), 3),
                "renderings": [[r.word, round(r.share, 3), round(r.lift, 1), r.translit] for r in self.renderings[:6]],
                "by_course": self.by_course}


def mine_term(corp: Corpus, term: str, *, max_occ: int = 800, max_per_course: int = 60, seed: int = 0) -> TermResult | None:
    ids = corp.occurrences(term)
    if not ids:
        return None
    rng = np.random.default_rng(seed)
    by_c: dict[str, list[int]] = defaultdict(list)
    for i in rng.permutation(ids):
        if len(by_c[corp.course[i]]) < max_per_course:
            by_c[corp.course[i]].append(int(i))
    sel = [i for v in by_c.values() for i in v][:max_occ]
    rend = discover_renderings(corp, term, sel)
    tr = {r.word for r in rend if r.translit}
    nat = {r.word for r in rend if not r.translit and r.share >= 0.08}
    pat = _term_regex(term)
    counts = Counter({k: 0 for k in LABELS})
    course_counts: dict[str, Counter] = defaultdict(Counter)
    for i in sel:
        lab = label_occurrence(corp, i, term, pat, tr, nat)
        counts[lab] += 1
        course_counts[corp.course[i]][lab] += 1
    return TermResult(term, corp.lang, dict(counts), {c: dict(v) for c, v in course_counts.items()}, rend)


# --------------------------------------------------------------------------- generalisation analyses


def keep_matrix(results: dict[str, dict[str, TermResult]], min_decided: int = 20) -> tuple[list[str], list[str], np.ndarray]:
    """terms x languages matrix of keep rates (NaN where a language has fewer than ``min_decided`` labels)."""
    langs = sorted(results)
    terms = sorted({t for r in results.values() for t in r})
    M = np.full((len(terms), len(langs)), np.nan)
    for j, l in enumerate(langs):
        for i, t in enumerate(terms):
            r = results[l].get(t)
            if r is not None and r.decided >= min_decided:
                M[i, j] = r.keep_rate
    return terms, langs, M


def cross_language_agreement(M: np.ndarray, langs: list[str], min_common: int = 30) -> dict:
    """Spearman correlation of term keep rates between every pair of languages."""
    from scipy.stats import spearmanr

    pairs = {}
    for a in range(len(langs)):
        for b in range(a + 1, len(langs)):
            m = np.isfinite(M[:, a]) & np.isfinite(M[:, b])
            if m.sum() >= min_common:
                rho = spearmanr(M[m, a], M[m, b]).correlation
                pairs[f"{langs[a]}-{langs[b]}"] = {"rho": float(rho), "n": int(m.sum())}
    rhos = [v["rho"] for v in pairs.values() if np.isfinite(v["rho"])]
    return {"pairs": pairs, "mean_rho": float(np.mean(rhos)) if rhos else float("nan")}


def split_half_courses(res: dict[str, TermResult], seed: int = 0, n_rep: int = 20, min_each: int = 10) -> dict:
    """Within one language: keep rates from two disjoint halves of the courses, correlated over terms.

    High agreement means the decision travels across courses (a term property). Low agreement means
    it depends on the course or translator.
    """
    from scipy.stats import spearmanr

    courses = sorted({c for r in res.values() for c in r.by_course})
    rng = np.random.default_rng(seed)
    rhos, ns = [], []
    for _ in range(n_rep):
        half = set(rng.permutation(courses)[: len(courses) // 2])
        a, b = [], []
        for r in res.values():
            ka = Counter()
            kb = Counter()
            for c, cnt in r.by_course.items():
                (ka if c in half else kb).update(cnt)
            da = ka["latin"] + ka["translit"] + ka["translated"]
            db = kb["latin"] + kb["translit"] + kb["translated"]
            if da >= min_each and db >= min_each:
                a.append((ka["latin"] + ka["translit"]) / da)
                b.append((kb["latin"] + kb["translit"]) / db)
        if len(a) >= 20:
            rhos.append(spearmanr(a, b).correlation)
            ns.append(len(a))
    return {"rho_mean": float(np.nanmean(rhos)) if rhos else float("nan"),
            "rho_sd": float(np.nanstd(rhos)) if rhos else float("nan"), "n_terms_mean": float(np.mean(ns)) if ns else 0.0}


def flip_rate(res: dict[str, TermResult], min_courses: int = 3, min_each: int = 8, lo: float = 0.3, hi: float = 0.7) -> dict:
    """Share of terms that some courses keep (>= hi) while others translate (<= lo)."""
    flips, n, examples = 0, 0, []
    for t, r in res.items():
        rates = []
        for c, cnt in r.by_course.items():
            d = cnt.get("latin", 0) + cnt.get("translit", 0) + cnt.get("translated", 0)
            if d >= min_each:
                rates.append((cnt.get("latin", 0) + cnt.get("translit", 0)) / d)
        if len(rates) >= min_courses:
            n += 1
            if min(rates) <= lo and max(rates) >= hi:
                flips += 1
                examples.append((t, round(min(rates), 2), round(max(rates), 2), len(rates)))
    return {"terms_tested": n, "flip_share": flips / n if n else float("nan"),
            "examples": sorted(examples, key=lambda e: e[1] - e[2])[:15]}


def gries_dp(term_course: dict[str, Counter], course_size: Counter) -> dict[str, float]:
    """Gries' (2008) deviation of proportions per term: 0.5 * sum_i |o_i - s_i| over all courses, where o_i is the
    term's share of occurrences in course i and s_i the course's share of the corpus. 0 = spread exactly like the
    corpus (general vocabulary), towards 1 = concentrated in a few courses (technical vocabulary)."""
    tot = sum(course_size.values())
    if not tot:
        return {}
    s = {c: v / tot for c, v in course_size.items()}
    out = {}
    for t, cnt in term_course.items():
        n = sum(cnt.values())
        if not n:
            continue
        inside = sum(abs(v / n - s.get(c, 0.0)) for c, v in cnt.items())
        outside = 1.0 - sum(s.get(c, 0.0) for c in cnt)  # courses where the term never occurs contribute s_i
        out[t] = 0.5 * (inside + max(0.0, outside))
    return out


def variance_components(results: dict[str, dict[str, TermResult]], max_per_cell: int = 6, max_terms: int = 600,
                        seed: int = 0) -> dict:
    """Crossed random-effects logistic model of keep (1) vs translate (0), fitted by variational Bayes.

    keep ~ 1 + (1|term) + (1|language) + (1|course) + (1|term:language) + (1|course:language)

    ``course:language`` is the closest available proxy for a translator team. Variance shares are on the latent
    logit scale, with the logistic residual pi^2/3 in the denominator. Occurrences are capped per
    (term, course, language) cell, so frequent terms do not dominate.
    """
    from scipy import sparse
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

    rng = np.random.default_rng(seed)
    term_n = Counter()
    for l, res in results.items():
        for t, r in res.items():
            term_n[t] += r.decided
    keep_terms = {t for t, _ in term_n.most_common(max_terms)}
    rows = []  # (y, term, lang, course)
    for l, res in results.items():
        for t, r in res.items():
            if t not in keep_terms:
                continue
            for c, cnt in r.by_course.items():
                ys = [1] * (cnt.get("latin", 0) + cnt.get("translit", 0)) + [0] * cnt.get("translated", 0)
                if not ys:
                    continue
                ys = list(rng.permutation(ys))[:max_per_cell]
                rows += [(y, t, l, c) for y in ys]
    if len(rows) < 200:
        return {"error": "too few labelled occurrences", "n": len(rows)}
    y = np.array([r[0] for r in rows], float)
    facs = {"term": [r[1] for r in rows], "language": [r[2] for r in rows], "course": [r[3] for r in rows],
            "term:language": [f"{r[1]}|{r[2]}" for r in rows], "course:language": [f"{r[3]}|{r[2]}" for r in rows]}
    cols, ident, blocks = 0, [], []
    for k, (name, vals) in enumerate(facs.items()):
        lv = {v: i for i, v in enumerate(sorted(set(vals)))}
        blocks.append(sparse.csr_matrix((np.ones(len(vals)), (np.arange(len(vals)), [lv[v] for v in vals])),
                                        shape=(len(vals), len(lv))))
        ident += [k] * len(lv)
        cols += len(lv)
    Z = sparse.hstack(blocks).tocsr()
    X = np.ones((len(y), 1))
    model = BinomialBayesMixedGLM(y, X, Z, np.array(ident), vcp_p=2.0, fe_p=2.0)
    # L-BFGS-B, not the default BFGS: with ~10k random effects BFGS keeps a dense (2p x 2p) inverse Hessian,
    # which ran single-threaded for over 21 h in job 79524 without finishing.
    fit = model.fit_vb(fit_method="L-BFGS-B", minim_opts={"maxiter": 3000})
    sd = np.exp(np.asarray(fit.vcp_mean))
    var = sd ** 2
    total = var.sum() + math.pi ** 2 / 3
    return {"n_obs": int(len(y)), "levels": {n: len(set(v)) for n, v in facs.items()},
            "sd": {n: float(s) for n, s in zip(facs, sd)},
            "share": {n: float(v / total) for n, v in zip(facs, var)}, "intercept": float(np.asarray(fit.fe_mean)[0]),
            "residual_share": float((math.pi ** 2 / 3) / total)}


# --------------------------------------------------------------------------- term features and prediction


def english_features(term: str, english_sents: list[str], n_courses_with: int, n_courses: int) -> dict:
    """Features computed from the English side only, so a model can transfer to any target language."""
    try:
        from wordfreq import zipf_frequency
    except ImportError:  # pragma: no cover
        def zipf_frequency(_w, _l):
            return float("nan")
    words = term.split()
    raw = " ".join(english_sents[:200])
    caps = len(re.findall(r"\b" + re.escape(term.upper()) + r"\b", raw)) if len(term) <= 6 else 0
    low = len(re.findall(r"(?i)\b" + re.escape(term) + r"\b", raw))
    return {
        "zipf": float(np.mean([zipf_frequency(w, "en") for w in words])),
        "zipf_min": float(min(zipf_frequency(w, "en") for w in words)),
        "n_words": len(words),
        "n_chars": len(term.replace(" ", "")),
        "n_syll": sum(max(1, len(re.findall(r"[aeiouy]+", w))) for w in words),
        "acronym": float(caps / max(1, low)),
        "course_breadth": n_courses_with / max(1, n_courses),
        "suffix_tion": float(bool(re.search(r"(tion|sion)$", term))),
        "suffix_ity_ness": float(bool(re.search(r"(ity|ness|ment|ance|ence)$", term))),
        "suffix_ing_ed": float(bool(re.search(r"(ing|ed)$", term))),
        "suffix_ic_al": float(bool(re.search(r"(ic|al|ous|ive)$", term))),
    }


def predict_propensity(X: np.ndarray, y: np.ndarray, groups: np.ndarray | None = None, seed: int = 0) -> dict:
    """Cross-validated prediction of term keep rates from features; Spearman of out-of-fold predictions."""
    from scipy.stats import spearmanr
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import GroupKFold, KFold

    yl = np.log((np.clip(y, 0.02, 0.98)) / (1 - np.clip(y, 0.02, 0.98)))
    pred = np.zeros_like(yl)
    splitter = GroupKFold(5).split(X, yl, groups) if groups is not None else KFold(5, shuffle=True, random_state=seed).split(X)
    for tr, te in splitter:
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, random_state=seed)
        m.fit(X[tr], yl[tr])
        pred[te] = m.predict(X[te])
    return {"spearman": float(spearmanr(pred, yl).correlation), "n": int(len(y))}
