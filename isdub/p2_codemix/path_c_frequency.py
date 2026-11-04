"""Path C - corpus-frequency thresholding (statistical familiarity).

The IS pitch: keep the English term when its Hindi rendering is unfamiliar.
The BTP report rejected this as needing a multi-year corpus. We avoid that
by using *existing* large frequency tables: ``wordfreq`` aggregates Wikipedia,
subtitles, news, web text and social media for both English and Hindi, which
is a reasonable proxy for "how often has a student met this word". A custom
:class:`CorpusFrequency` built from NPTEL transcripts or Hindi textbooks can be
dropped in for domain calibration.

Decision for a candidate term t with formal Hindi rendering h(t):

* h(t) known  -> keep English iff Zipf_hi(h(t)) < tau_fam   (Hindi word is rare)
* h(t) unknown -> keep English iff Zipf_en(t)    < tau_tech  (term is technical)

The "static boundary" criticism (a term rare in general text may be central to
*this* lecture) is answered by :func:`keyness_terms`: a Dunning log-likelihood
(G2) keyness test of the lecture against general English frequency, a
deterministic, zero-cost replacement for the BTP's Tier-2 LLM extraction.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Protocol

from .terms import load_lexicon, normalize_token, word_spans


class FrequencySource(Protocol):
    def zipf(self, term: str, lang: str) -> float: ...


class WordfreqSource:
    """Zipf scale: log10 of occurrences per billion words (0 = unseen, 7 = 'the')."""

    def __init__(self):
        from wordfreq import zipf_frequency

        self._z = zipf_frequency

    def zipf(self, term: str, lang: str) -> float:
        return float(self._z(term, lang))


_TOKEN = re.compile(r"[A-Za-z]+(?:'[a-z]+)?|[ऀ-ॿ]+")
_LATIN_WORD = re.compile(r"[A-Za-zÀ-ÖØ-öø-ɏ][A-Za-z0-9À-ÖØ-öø-ɏ'’.\-]*")


class CorpusFrequency:
    """N-gram (n<=3) Zipf frequencies from your own text files, per language."""

    def __init__(self, max_n: int = 3):
        self.max_n = max_n
        self.counts: dict[str, Counter] = {}
        self.totals: dict[str, int] = {}

    def add_text(self, text: str, lang: str) -> None:
        toks = [t.lower() for t in _TOKEN.findall(text)]
        c = self.counts.setdefault(lang, Counter())
        for n in range(1, self.max_n + 1):
            for i in range(len(toks) - n + 1):
                c[" ".join(toks[i : i + n])] += 1
        self.totals[lang] = self.totals.get(lang, 0) + len(toks)

    def add_files(self, paths: Iterable[str], lang: str) -> "CorpusFrequency":
        for p in paths:
            with open(p, encoding="utf-8") as f:
                self.add_text(f.read(), lang)
        return self

    def zipf(self, term: str, lang: str) -> float:
        total = self.totals.get(lang, 0)
        key = " ".join(t.lower() for t in _TOKEN.findall(term))
        n = self.counts.get(lang, Counter()).get(key, 0)
        if not total or not n:
            return 0.0
        return math.log10(n / total * 1e9)


# --------------------------------------------------------------------------- candidates

def _stopwords() -> set[str]:
    try:
        from spacy.lang.en.stop_words import STOP_WORDS

        return set(STOP_WORDS)
    except ImportError:  # pragma: no cover
        return {"the", "a", "an", "of", "to", "in", "is", "are", "and", "or", "for", "on", "with", "this", "that",
                "it", "we", "us", "be", "as", "at", "by", "from", "its", "will", "can", "how", "each", "every"}


def candidate_terms(text: str, nlp=None) -> list[list[str]]:
    """Candidate groups: each noun chunk (minus determiners) followed by its content words.

    The first element of each group is the full phrase; the rest are its single
    content words, tried in order only if the phrase itself is not kept.
    """
    try:
        from .path_b_pos import load_spacy

        doc = (nlp or load_spacy())(text)
    except (ImportError, OSError):
        stop = _stopwords()
        return [[w] for w, _, _ in word_spans(text) if w.lower() not in stop and len(w) > 2]
    groups = []
    for chunk in doc.noun_chunks:
        toks = [t for t in chunk if t.pos_ not in ("DET", "PRON", "NUM") and not (t.is_stop and t.pos_ != "NOUN")]
        # Only Latin-script words can be "kept in English"; Devanagari in a Hinglish
        # sentence and symbols like "^" are not candidates. Split the chunk where they occur.
        runs, cur = [], []
        for t in toks:
            if _LATIN_WORD.fullmatch(t.text):
                if cur and t.i != cur[-1].i + 1:
                    runs.append(cur)
                    cur = []
                cur.append(t)
            elif cur:
                runs.append(cur)
                cur = []
        if cur:
            runs.append(cur)
        for run in runs:
            phrase = doc[run[0].i : run[-1].i + 1].text
            words = [t.text for t in run if t.is_alpha]
            groups.append([phrase] + ([w for w in words if w != phrase] if len(words) > 1 else []))
    return groups


# --------------------------------------------------------------------------- decision


def hindi_rendering(term: str, translator=None, cache: dict | None = None) -> str | None:
    """Formal Hindi rendering of ``term`` from the lexicon, else (optionally) one MT call."""
    lex = load_lexicon()
    parts = []
    for w, _, _ in word_spans(term):
        n = normalize_token(w)
        hi = lex["technical"].get(n) or lex["general"].get(n) or lex["general"].get(w.lower())
        if not hi:
            parts = None
            break
        parts.append(hi)
    if parts:
        return " ".join(parts)
    if translator is None:
        return None
    cache = cache if cache is not None else {}
    if term not in cache:
        cache[term] = translator.translate(term, src="en", tgt="hi", mode="formal").strip(" ।.")
    out = cache[term]
    return out if out and not re.search(r"[A-Za-z]", out) else None


@dataclass
class FreqDecision:
    term: str
    keep: bool
    reason: str
    zipf_en: float
    zipf_hi: float | None = None
    hindi: str | None = None


@dataclass
class FrequencySelector:
    tau_fam: float = 3.8
    tau_tech: float = 4.3
    source: FrequencySource | None = None
    hindi_source: FrequencySource | None = None
    translator: object | None = None
    decisions: list[FreqDecision] = field(default_factory=list)
    _mt_cache: dict = field(default_factory=dict)

    def __post_init__(self):
        self.source = self.source or WordfreqSource()
        self.hindi_source = self.hindi_source or self.source

    def decide(self, term: str) -> FreqDecision:
        zen = self.source.zipf(term, "en")
        hi = hindi_rendering(term, self.translator, self._mt_cache)
        if hi:
            zhi = self.hindi_source.zipf(hi, "hi")
            d = FreqDecision(term, zhi < self.tau_fam, f"hindi familiarity {zhi:.2f} vs tau_fam {self.tau_fam}", zen, zhi, hi)
        else:
            d = FreqDecision(term, zen < self.tau_tech, f"no hindi rendering; english zipf {zen:.2f} vs tau_tech {self.tau_tech}", zen)
        self.decisions.append(d)
        return d

    def keep_terms(self, text: str, nlp=None) -> list[str]:
        out: list[str] = []
        for group in candidate_terms(text, nlp):
            if self.decide(group[0]).keep:
                out.append(group[0])
                continue
            out.extend(w for w in group[1:] if self.decide(w).keep)
        seen: set[str] = set()
        return [t for t in out if not (t.lower() in seen or seen.add(t.lower()))]


# --------------------------------------------------------------------------- keyness


def keyness_terms(
    text: str,
    *,
    min_count: int = 2,
    threshold: float = 10.83,
    max_n: int = 2,
    source: FrequencySource | None = None,
    ref_size: float = 1e9,
) -> list[tuple[str, float]]:
    """Lecture-specific terms by Dunning G2 keyness vs general English.

    ``threshold`` 10.83 corresponds to p < 0.001 for one degree of freedom.
    Returns ``[(term, G2)]`` sorted by score, over-represented terms only.
    """
    source = source or WordfreqSource()
    stop = _stopwords()
    counts: Counter = Counter()
    surface: dict[str, str] = {}
    n1 = 0
    # n-grams never cross punctuation, so sentence joins do not create fake phrases.
    for piece in re.split(r"[.!?;:,()\n]+", text):
        toks = [w for w, _, _ in word_spans(piece)]
        n1 += len(toks)
        for n in range(1, max_n + 1):
            for i in range(len(toks) - n + 1):
                gram = toks[i : i + n]
                if any(g.lower() in stop or len(g) < 3 or not g.isalpha() for g in gram):
                    continue
                key = " ".join(normalize_token(g) for g in gram)
                counts[key] += 1
                surface.setdefault(key, " ".join(gram))
    n1 = max(1, n1)
    out = []
    for key, a in counts.items():
        # A phrase seen once is as likely an accident of syntax as a term.
        if a < (min_count if " " not in key else max(2, min_count)):
            continue
        p_ref = max(10 ** (source.zipf(key, "en") - 9), 1e-10)
        b = p_ref * ref_size
        if a / n1 <= b / ref_size:
            continue
        e1 = n1 * (a + b) / (n1 + ref_size)
        e2 = ref_size * (a + b) / (n1 + ref_size)
        g2 = 2 * (a * math.log(a / e1) + (b * math.log(b / e2) if b > 0 else 0.0))
        if g2 >= threshold:
            out.append((surface[key], g2))
    return sorted(out, key=lambda x: -x[1])
