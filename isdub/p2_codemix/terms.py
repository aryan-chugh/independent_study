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

# Latin letters include accented ones: Schrödinger, Fréchet and Poincaré are one word each.
_WORD = re.compile(r"[A-Za-z0-9À-ÖØ-öø-ɏ]+(?:['’][A-Za-zÀ-ÖØ-öø-ɏ]+)?")
_IRREGULAR = {
    "matrices": "matrix", "vertices": "vertex", "indices": "index", "analyses": "analysis",
    "hypotheses": "hypothesis", "criteria": "criterion", "phenomena": "phenomenon", "axes": "axis",
    "theses": "thesis", "bases": "basis", "radii": "radius", "lemmata": "lemma", "automata": "automaton",
    "data": "data", "series": "series", "species": "species",
    # -s-final singulars the suffix rules would mangle ("bias" -> "bia"), and their plurals.
    "bias": "bias", "biases": "bias", "gas": "gas", "gases": "gas", "lens": "lens", "lenses": "lens",
    "alias": "alias", "aliases": "alias", "atlas": "atlas", "atlases": "atlas", "canvas": "canvas",
    "canvases": "canvas", "chaos": "chaos", "cosmos": "cosmos", "ethos": "ethos", "kudos": "kudos",
    "bus": "bus", "buses": "bus", "virus": "virus", "viruses": "virus", "status": "status",
    "statuses": "status", "campus": "campus", "campuses": "campus", "bonus": "bonus", "bonuses": "bonus",
    "plus": "plus", "minus": "minus", "focus": "focus", "foci": "focus", "nucleus": "nucleus",
    "nuclei": "nucleus", "locus": "locus", "loci": "locus", "stimulus": "stimulus", "stimuli": "stimulus",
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


def _hyphen_joined(text: str, toks: list[tuple[str, int, int]]) -> bool:
    """True when every gap between consecutive tokens is exactly one hyphen ("eigen-value")."""
    return all(text[a[2] : b[1]] in ("-", "‐", "‑") for a, b in zip(toks, toks[1:]))


class TermMatcher:
    """Greedy longest-match multiword matcher over a fixed term list.

    Hyphenated and closed compounds are the same term ("eigen-values" ==
    "eigenvalues"): a hyphenated term is also indexed under its joined form, and a
    hyphen-joined run in the text is also looked up joined.
    """

    def __init__(self, terms: list[str] | set[str]):
        self._by_key: dict[tuple[str, ...], str] = {}
        for t in terms:
            k = term_key(t)
            if not k:
                continue
            self._by_key.setdefault(k, t)
            toks = word_spans(t)
            if len(toks) > 1 and _hyphen_joined(t, toks):
                self._by_key.setdefault((normalize_token("".join(w for w, _, _ in toks)),), t)
        self.max_len = max((len(k) for k in self._by_key), default=0)
        self.max_len = max(self.max_len, 4)  # hyphen-joined text runs up to 4 tokens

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
                if n > 1 and _hyphen_joined(text, toks[i : i + n]):
                    joined = (normalize_token("".join(t for t, _, _ in toks[i : i + n])),)
                    if joined in self._by_key:
                        hit = (n, self._by_key[joined])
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
# What MT systems do to placeholders, all seen in practice: spaces inside, other
# bracket shapes, lowercase t, full-width digits, the T transliterated (टी), or
# the brackets dropped entirely ("T1").
_OPEN, _CLOSE = r"⟦\[\(<{【〔«‹", r"⟧\]\)>}】〕»›"
_T = r"(?:[Tt]|टी|ट)"
_DIGITS = r"([0-9０-９०-९]+)"
_SENTINEL_RE = re.compile(rf"[{_OPEN}]\s*{_T}\s*{_DIGITS}\s*[{_CLOSE}]")
_BARE_RE = re.compile(rf"(?<![\w{_OPEN}]){_T}\s?{_DIGITS}(?![\w{_CLOSE}])")
PLACEHOLDER_INSTRUCTION = (
    "Tokens such as ⟦T1⟧ are placeholders for English technical terms. Copy every placeholder "
    "unchanged into the translation, at the grammatically correct position, and add Hindi "
    "postpositions (का, को, में ...) after them as needed."
)

# Inline code, identifiers and maths must survive any MT verbatim, whatever the
# code-mixing policy: x_i, numpy.array, O(n log n), f(x), 10^-3, kN/m.
_CODE_RE = re.compile(
    r"`[^`]+`"                                          # explicit inline code
    r"|\b[A-Za-z]\w*(?:\.[A-Za-z_]\w*)+(?:\([^()]*\))?"  # dotted names, optional call
    r"|\b[A-Za-z]+_\w+"                                  # snake_case / subscripts x_i
    r"|\b[A-Z]\([^()]{1,24}\)"                           # O(n log n), T(n)
    r"|\b\d+(?:\.\d+)?\s*\^\s*[-+]?\d+"                  # 10^-3
    r"|\b[A-Za-z]{1,3}/[A-Za-z]{1,3}\b"                  # units kN/m, m/s
    r"|\b\d+\.\d+\b"                                     # decimals: 3.14 must not become 3।14
)


def code_spans(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in _CODE_RE.finditer(text)]


def _digit_value(s: str) -> int:
    import unicodedata

    return int("".join(str(unicodedata.digit(c)) for c in s))


def mask_terms(text: str, keep_terms: list[str], *, exact_spans: list[tuple[int, int]] | None = None
               ) -> tuple[str, dict[str, str]]:
    """Replace protected spans with sentinels. Returns (masked_text, sentinel->surface).

    ``exact_spans`` (e.g. :func:`code_spans`) are protected character-exactly and
    win over term matches that overlap them.
    """
    spans = sorted(exact_spans or [])
    if keep_terms:
        for m in TermMatcher(keep_terms).find(text):
            if not any(a < m.end and m.start < b for a, b in spans):
                spans.append((m.start, m.end))
    if not spans:
        return text, {}
    spans.sort()
    out, mapping, last = [], {}, 0
    for i, (s, e) in enumerate(spans, 1):
        if s < last:  # overlapping exact spans: keep the first
            continue
        tok = SENTINEL_FMT.format(len(mapping) + 1)
        out.append(text[last:s])
        out.append(tok)
        mapping[tok] = text[s:e]
        last = e
    out.append(text[last:])
    return "".join(out), mapping


@dataclass
class UnmaskReport:
    text: str
    missing: list[str]       # surfaces whose sentinel never came back
    duplicated: list[str]    # surfaces whose sentinel the MT emitted more than once
    repaired: int            # sentinels recovered from a mangled form (not byte-exact)


def unmask_report(text: str, mapping: dict[str, str]) -> UnmaskReport:
    """Restore sentinels, tolerating mangled forms, and say exactly what went wrong."""
    count: dict[str, int] = {}
    repaired = 0

    def sub(m: re.Match) -> str:
        nonlocal repaired
        tok = SENTINEL_FMT.format(_digit_value(m.group(1)))
        if tok not in mapping:
            return m.group(0)
        count[tok] = count.get(tok, 0) + 1
        if count[tok] > 1:
            # Each sentinel stands for exactly one source span, so a repeat is an MT error:
            # keep the first occurrence, drop the copy (reported in ``duplicated``).
            return ""
        repaired += m.group(0) != tok
        return mapping[tok]

    restored = _SENTINEL_RE.sub(sub, text)
    restored = re.sub(r"[ \t]{2,}", " ", restored)
    if len(count) < len(mapping):  # bracket-less "T1" only for sentinels still unaccounted for
        def bare(m: re.Match) -> str:
            nonlocal repaired
            tok = SENTINEL_FMT.format(_digit_value(m.group(1)))
            if tok not in mapping or tok in count:
                return m.group(0)
            count[tok] = 1
            repaired += 1
            return mapping[tok]

        restored = _BARE_RE.sub(bare, restored)
    missing = [mapping[t] for t in mapping if t not in count]
    duplicated = [mapping[t] for t, c in count.items() if c > 1]
    return UnmaskReport(restored, missing, duplicated, repaired)


def unmask_terms(text: str, mapping: dict[str, str]) -> tuple[str, list[str]]:
    """Restore sentinels. Returns (text, surfaces whose sentinel did not come back)."""
    r = unmask_report(text, mapping)
    return r.text, r.missing
