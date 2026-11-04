"""Shared representation and helpers for chunking.

A chunking of ``n`` words is a sorted list of *boundaries*: indices ``i`` such
that a chunk ends after word ``i``. The last boundary is always ``n - 1``.
Working on word indices (not times) keeps every path, the gold standard and
the metrics directly comparable.
"""
from __future__ import annotations

import bisect
import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from isdub.core.types import Segment, Word

_PUNCT = re.compile(r"[^\w'’-]+")
SENT_END = (".", "?", "!")
FILLERS = {"um", "uh", "er", "ah", "hmm", "erm"}
# Parts of speech after which an English clause cannot end; robust even when the
# ASR inserts a spurious full stop at a hesitation ("the.", "of.").
_CLOSED_CLASS = {"DET", "ADP", "CCONJ", "SCONJ", "POSS"}  # not AUX: "...as it is." is a fine ending


def clean_word(text: str) -> str:
    """Lowercase, punctuation stripped: what an unpunctuated ASR stream looks like."""
    return _PUNCT.sub("", text).lower()


# Tokens that end in "." without ending a sentence. Lecture transcripts are full of them.
ABBREVIATIONS = {
    "dr.", "mr.", "mrs.", "ms.", "prof.", "st.", "sr.", "jr.", "vs.", "etc.", "i.e.", "e.g.", "cf.", "viz.",
    "fig.", "figs.", "eq.", "eqs.", "eqn.", "no.", "nos.", "sec.", "ch.", "vol.", "pp.", "p.", "approx.",
    "min.", "max.", "resp.", "ref.", "refs.", "al.", "inc.", "ltd.", "dept.", "univ.", "lec.", "mod.",
}


def ends_sentence(text: str) -> bool:
    t = text.rstrip("\"')]”’")
    if not t.endswith(SENT_END):
        return False
    low = t.lower().lstrip("\"'(“‘")
    if low in ABBREVIATIONS:
        return False
    # Initials ("A.", "B.") and dotted acronyms ("U.S.") are not sentence ends either.
    return not re.fullmatch(r"(?:[a-z]\.)+", low)


def repair_timestamps(words: list[Word]) -> list[Word]:
    """Monotonic, non-negative word timings, whatever the ASR produced.

    Real ASR output has overlapping words, zero or negative durations and the odd
    out-of-order timestamp; the DP's binary searches assume sorted times. Starts
    are made non-decreasing, ends at least ``start + 10 ms`` and never earlier than
    the previous end. Text and order are untouched, so word indices stay valid.
    """
    out: list[Word] = []
    t_start = t_end = float("-inf")
    for w in words:
        s = max(float(w.start), t_start)
        e = max(float(w.end), s + 0.01, t_end)
        out.append(Word(w.text, round(s, 3), round(e, 3), w.prob))
        t_start, t_end = s, e
    return out


def sentence_ends(words: list[Word]) -> list[int]:
    return [i for i, w in enumerate(words) if ends_sentence(w.text)]


def pauses_after(words: list[Word]) -> np.ndarray:
    """Silence after each word (last word gets +inf: the transcript ends there)."""
    p = np.array([words[i + 1].start - words[i].end for i in range(len(words) - 1)] + [np.inf], dtype=float)
    return np.maximum(p, 0.0)


def chunk_duration(words: list[Word], s: int, e: int) -> float:
    return words[e].end - words[s].start


def to_segments(words: list[Word], bounds: list[int]) -> list[Segment]:
    out, s = [], 0
    for b in bounds:
        ws = words[s : b + 1]
        out.append(Segment(ws[0].start, ws[-1].end, " ".join(w.text for w in ws), words=list(ws)))
        s = b + 1
    return out


def normalise_bounds(bounds: list[int], n: int) -> list[int]:
    if n <= 0:
        return []
    b = sorted({int(x) for x in bounds if 0 <= x < n - 1})
    return b + [n - 1]


# --------------------------------------------------------------------------- syntax


@lru_cache(maxsize=2)
def load_spacy(name: str = "en_core_web_sm"):
    try:
        import spacy
    except ImportError as e:  # pragma: no cover
        raise ImportError("syntactic chunking needs spaCy: pip install 'isdub[nlp]'") from e
    return spacy.load(name, disable=["ner", "lemmatizer"])


@dataclass
class SyntaxFeatures:
    crossing: np.ndarray     # arcs crossing the boundary after word i
    has_clause: np.ndarray   # word i hosts a verb with a subject (or a verbal root)
    sent_start: np.ndarray   # parser starts a sentence at word i
    dangling: np.ndarray     # a clause cannot end after word i (determiner, preposition, conjunction, filler)

    def clauses_in(self, s: int, e: int) -> int:
        return int(self.has_clause[s : e + 1].sum())


def syntax_features(words: list[Word], *, strip_punct: bool = False, nlp=None) -> SyntaxFeatures:
    """One dependency parse of the whole transcript, projected onto word gaps.

    An arc between words a < b crosses every boundary a..b-1, so a difference
    array gives all crossing counts in O(n). Zero crossings means everything
    to the left is grammatically closed: the clause-completeness test of Path A.
    """
    texts = [clean_word(w.text) if strip_punct else w.text for w in words]
    starts, pos = [], 0
    for t in texts:
        starts.append(pos)
        pos += len(t) + 1
    doc = (nlp or load_spacy())(" ".join(texts))
    n = len(words)
    word_of = [max(0, bisect.bisect_right(starts, tok.idx) - 1) for tok in doc]
    diff = np.zeros(n + 1, dtype=int)
    has_clause = np.zeros(n, dtype=bool)
    sent_start = np.zeros(n, dtype=bool)
    last_pos = [""] * n
    for tok in doc:
        a, b = word_of[tok.i], word_of[tok.head.i]
        if a != b:
            lo, hi = min(a, b), max(a, b)
            diff[lo] += 1
            diff[hi] -= 1
        if tok.pos_ in ("VERB", "AUX") and (any(c.dep_ in ("nsubj", "nsubjpass", "expl") for c in tok.children)
                                            or tok.dep_ == "ROOT"):
            has_clause[a] = True
        if tok.is_sent_start:
            sent_start[a] = True
        if tok.is_alpha:
            last_pos[a] = "POSS" if tok.dep_ == "poss" else tok.pos_
    dangling = np.zeros(n, dtype=bool)
    for i in range(n):
        j = i
        while j > 0 and clean_word(words[j].text) in FILLERS:  # "the um |" still dangles on "the"
            j -= 1
        dangling[i] = last_pos[j] in _CLOSED_CLASS
    crossing = np.cumsum(diff)[:n]
    return SyntaxFeatures(crossing.astype(int), has_clause, sent_start, dangling)
