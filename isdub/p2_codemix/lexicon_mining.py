"""Evidence-based keep/translate glossary from human NPTEL translations (Shiksha).

Survey P2 recommendation 1: NPTEL's human translators already decided, millions of
times, which English terms to keep. If a term stays in English in their Hindi
transcripts, either in Latin script ("matrix") or transliterated ("मैट्रिक्स"), a dub
should keep it too. This module measures that per term on a parallel corpus.

Transliteration is detected with a **consonant-skeleton heuristic**, not a trained
transliterator: both the English term and a window of Devanagari words are reduced to
their consonant classes (voiced/voiceless pairs merged, vowels and h/y dropped) and
compared with an edit-distance tolerance of one class for skeletons of four or more.
"matrix" and "मैट्रिक्स" both become ``NTRKS``. It is precise for
multi-consonant technical words and unreliable for very short ones, so terms with
fewer than three skeleton consonants are only counted when kept in Latin script.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

# Devanagari consonant -> class. Voiced/voiceless and aspirated pairs share a class.
_DEV = {}
for chars, cls in [("कखगघक़ख़ग़", "K"), ("चछजझज़", "C"), ("टठडढतथदधड़ढ़", "T"), ("पफबभफ़", "P"),
                   ("ङञणनमंँ", "N"), ("र", "R"), ("ल", "L"), ("व", "V"), ("शषस", "S")]:
    for ch in chars:
        _DEV[ch] = cls
_DEV.pop("़", None)  # nukta: the decomposed forms above (क़ = क + ़) must not add a class of their own

_EN_DIGRAPHS = [("tion", "SN"), ("sion", "SN"), ("ch", "C"), ("sh", "S"), ("th", "T"), ("ph", "P"), ("ck", "K"),
                ("qu", "KV"), ("gh", "K"), ("x", "KS")]
_EN = {"b": "P", "p": "P", "f": "P", "d": "T", "t": "T", "g": "K", "k": "K", "q": "K", "j": "C", "z": "C",
       "m": "N", "n": "N", "r": "R", "l": "L", "v": "V", "w": "V", "s": "S"}


def _collapse(s: str) -> str:
    return re.sub(r"(.)\1+", r"\1", s)


def skeleton_en(word: str) -> str:
    w = re.sub(r"[^a-z]", "", word.lower())
    out, i = [], 0
    while i < len(w):
        for dg, cls in _EN_DIGRAPHS:
            if w.startswith(dg, i):
                out.append(cls)
                i += len(dg)
                break
        else:
            c = w[i]
            if c == "c":
                out.append("S" if i + 1 < len(w) and w[i + 1] in "eiy" else "K")
            elif c in _EN:
                out.append(_EN[c])
            i += 1
    return _collapse("".join(out))


def skeleton_dev(text: str) -> str:
    return _collapse("".join(_DEV.get(ch, "") for ch in text))


def _edit(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


_DEV_WORD = re.compile(r"[ऀ-ॿ]+")


def transliterated_in(term: str, hindi: str) -> bool:
    """Whether ``term`` appears transliterated into Devanagari somewhere in ``hindi``."""
    target = skeleton_en(term)
    if len(target) < 3:
        return False
    words = _DEV_WORD.findall(hindi)
    n_parts = len(term.split())
    tol = 1 if len(target) >= 4 else 0
    for k in range(len(words)):
        for span in range(1, n_parts + 2):
            if k + span > len(words):
                break
            sk = skeleton_dev("".join(words[k : k + span]))
            if abs(len(sk) - len(target)) <= tol and _edit(sk, target) <= tol:
                return True
    return False


@dataclass
class TermEvidence:
    term: str
    n: int = 0
    latin: int = 0
    translit: int = 0

    @property
    def keep_rate(self) -> float:
        return (self.latin + self.translit) / self.n if self.n else 0.0

    def to_dict(self) -> dict:
        return {"term": self.term, "n": self.n, "latin": self.latin, "translit": self.translit,
                "keep_rate": round(self.keep_rate, 3)}


def mine(pairs, terms: list[str], *, max_per_term: int = 200) -> dict[str, TermEvidence]:
    """Count, per term, how the human translation rendered it in pairs whose English contains it."""
    pats = {t: re.compile(r"(?<![A-Za-z])" + re.escape(t) + r"(?:s|es)?(?![A-Za-z])", re.I) for t in terms}
    ev = {t: TermEvidence(t) for t in terms}
    for en, hi in pairs:
        for t, p in pats.items():
            e = ev[t]
            if e.n >= max_per_term or not p.search(en):
                continue
            e.n += 1
            if p.search(hi):
                e.latin += 1
            elif transliterated_in(t, hi):
                e.translit += 1
    return ev


def candidate_terms(english: list[str], *, top: int = 1500, min_count: int = 20, max_zipf: float = 4.5,
                    extra: list[str] | None = None) -> list[str]:
    """Frequent, rare-in-general-English words and bigrams of the corpus's English side."""
    try:
        from wordfreq import zipf_frequency
    except ImportError:  # pragma: no cover
        def zipf_frequency(_w, _l):
            return 0.0
    stop = {"the", "of", "and", "to", "in", "is", "that", "this", "we", "it", "for", "be", "are", "on", "as", "so",
            "with", "by", "an", "or", "at", "from", "which", "can", "will", "have", "has", "if", "you", "not"}
    uni, bi = Counter(), Counter()
    for s in english:
        w = [x for x in re.findall(r"[a-z][a-z\-]+", s.lower())]
        uni.update(x for x in w if x not in stop and len(x) > 3)
        bi.update(f"{a} {b}" for a, b in zip(w, w[1:]) if a not in stop and b not in stop and len(a) > 2 and len(b) > 2)
    cands = [w for w, c in uni.most_common() if c >= min_count and zipf_frequency(w, "en") <= max_zipf]
    cands += [b for b, c in bi.most_common() if c >= min_count]
    out = list(dict.fromkeys((extra or []) + cands))
    return out[: top + len(extra or [])]
