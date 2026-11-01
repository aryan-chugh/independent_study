"""Term lists, morphology-tolerant term matching, and placeholder masking.

Every code-mixing path ends in the same question: *which English spans must
survive translation verbatim?* Paths differ only in how they pick that keep-list,
so matching and enforcement live here and are shared.

Matching is longest-match over normalised token sequences: case-insensitive,
possessive-insensitive ("Dijkstra's" == "Dijkstra"), hyphen-insensitive
("Bellman-Ford" == "Bellman Ford") and plural-insensitive ("matrices" ==
"matrix"). That is deliberately lighter than lemmatisation: it needs no model,
is deterministic, and is what a reviewer would accept as "the same term".
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from functools import lru_cache

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

_WORD = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z]+)?")
_IRREGULAR = {
    "matrices": "matrix", "vertices": "vertex", "indices": "index", "analyses": "analysis",
    "hypotheses": "hypothesis", "criteria": "criterion", "phenomena": "phenomenon", "axes": "axis",
    "theses": "thesis", "bases": "basis", "radii": "radius", "lemmata": "lemma", "automata": "automaton",
    "data": "data", "series": "series", "species": "species",
}


def normalize_token(tok: str) -> str:
    """Lowercase, drop possessive, singularise. Applied to terms and text alike."""
    t = tok.lower().replace("’", "'")
    if t.endswith("'s"):
        t = t[:-2]
    elif t.endswith("'"):
        t = t[:-1]
    if t in _IRREGULAR:
        return _IRREGULAR[t]
    if len(t) > 4 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 4 and t.endswith(("sses", "xes", "ches", "shes")):
        return t[:-2]
    if len(t) > 3 and t.endswith("s") and not t.endswith(("ss", "us", "is", "ics")):
        return t[:-1]
    return t


def word_spans(text: str) -> list[tuple[str, int, int]]:
    """Latin-script word tokens with character offsets."""
    return [(m.group(), m.start(), m.end()) for m in _WORD.finditer(text)]


def term_key(term: str) -> tuple[str, ...]:
    return tuple(normalize_token(t) for t, _, _ in word_spans(term))


@dataclass(frozen=True)
class TermMatch:
    term: str        # canonical form from the term list
    surface: str     # exactly as it appears in the text
    start: int
    end: int


class TermMatcher:
    """Greedy longest-match multiword matcher over a fixed term list."""

    def __init__(self, terms: list[str] | set[str]):
        self._by_key: dict[tuple[str, ...], str] = {}
        for t in terms:
            k = term_key(t)
            if k:
                self._by_key.setdefault(k, t)
        self.max_len = max((len(k) for k in self._by_key), default=0)

    def __len__(self) -> int:
        return len(self._by_key)

    @property
    def terms(self) -> list[str]:
        return list(self._by_key.values())

    def find(self, text: str) -> list[TermMatch]:
        toks = word_spans(text)
        norm = [normalize_token(t) for t, _, _ in toks]
        out: list[TermMatch] = []
        i = 0
        while i < len(toks):
            hit = None
            for n in range(min(self.max_len, len(toks) - i), 0, -1):
                k = tuple(norm[i : i + n])
                if k in self._by_key:
                    hit = (n, self._by_key[k])
                    break
            if hit:
                n, term = hit
                s, e = toks[i][1], toks[i + n - 1][2]
                out.append(TermMatch(term, text[s:e], s, e))
                i += n
            else:
                i += 1
        return out

    def contains(self, text: str, term: str) -> bool:
        k = term_key(term)
        return any(term_key(m.term) == k for m in self.find(text))


def latin_contains(text: str, term: str) -> bool:
    """Is ``term`` present (in Latin script, morphology-tolerant) in ``text``?"""
    return TermMatcher([term]).contains(text, term)


# --------------------------------------------------------------------------- data


@lru_cache(maxsize=None)
def load_glossary(path: str | None = None) -> dict[str, list[str]]:
    with open(path or os.path.join(DATA_DIR, "glossary.json"), encoding="utf-8") as f:
        data = json.load(f)
    return {k: v for k, v in data.items() if not k.startswith("_")}


def glossary_terms(path: str | None = None) -> list[str]:
    return [t for terms in load_glossary(path).values() for t in terms]


@lru_cache(maxsize=None)
def load_lexicon(path: str | None = None) -> dict[str, dict[str, str]]:
    with open(path or os.path.join(DATA_DIR, "en_hi_lexicon.json"), encoding="utf-8") as f:
        data = json.load(f)
    return {"technical": data["technical"], "general": data["general"]}


def load_eval_set(path: str | None = None) -> list[dict]:
    with open(path or os.path.join(DATA_DIR, "eval_sentences.json"), encoding="utf-8") as f:
        return json.load(f)["items"]


# --------------------------------------------------------------------------- masking

SENTINEL_FMT = "⟦T{}⟧"
# Tolerate what MT systems do to placeholders: spaces inside, ASCII brackets, lowercase t.
_SENTINEL_RE = re.compile(r"[⟦\[]\s*[Tt]\s*(\d+)\s*[⟧\]]")
PLACEHOLDER_INSTRUCTION = (
    "Tokens such as ⟦T1⟧ are placeholders for English technical terms. Copy every placeholder "
    "unchanged into the translation, at the grammatically correct position, and add Hindi "
    "postpositions (का, को, में ...) after them as needed."
)


def mask_terms(text: str, keep_terms: list[str]) -> tuple[str, dict[str, str]]:
    """Replace protected spans with sentinels. Returns (masked_text, sentinel->surface)."""
    if not keep_terms:
        return text, {}
    matches = TermMatcher(keep_terms).find(text)
    out, mapping, last = [], {}, 0
    for i, m in enumerate(matches, 1):
        tok = SENTINEL_FMT.format(i)
        out.append(text[last : m.start])
        out.append(tok)
        mapping[tok] = m.surface
        last = m.end
    out.append(text[last:])
    return "".join(out), mapping


def unmask_terms(text: str, mapping: dict[str, str]) -> tuple[str, list[str]]:
    """Restore sentinels. Returns (text, surfaces whose sentinel did not come back)."""
    seen: set[str] = set()

    def sub(m: re.Match) -> str:
        tok = SENTINEL_FMT.format(m.group(1))
        if tok in mapping:
            seen.add(tok)
            return mapping[tok]
        return m.group(0)

    restored = _SENTINEL_RE.sub(sub, text)
    missing = [mapping[t] for t in mapping if t not in seen]
    return restored, missing
