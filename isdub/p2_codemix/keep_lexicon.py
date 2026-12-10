"""The P2 keep lexicon: which English terms human NPTEL translators keep, and how they spell them.

This is the measured answer to P2 (job 82219, 382k term occurrences, 8 languages): whether a term survives
translation is mostly a property of the term (variance share 0.49), shared across languages (mean Spearman
0.70), and kept terms are written in the *target script*, not Latin (Latin share of kept occurrences 1-8%).

So one table drives every consumer, the pipeline (:func:`isdub.p2_codemix.translate_constrained` with
``spellings=``) and the showcase demo alike:

* ``keep_rate``: share of decided occurrences (Latin + transliterated) / (+ translated) in that language;
* ``spelling``: the majority native spelling of the kept term (from the loanword study, job 82219 p2l);
* ``decided``: how many occurrences the rate rests on.

The table is compiled from the study outputs by :func:`build` into ``data/keep_lexicon.json``.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
DEFAULT_PATH = os.path.join(DATA_DIR, "keep_lexicon.json")
KEEP_MIN_RATE = 0.5      # keep a term when translators keep it at least half the time
MIN_DECIDED = 20         # ignore rates that rest on fewer occurrences
_LANG = {"hi": "hin", "bn": "ben", "mr": "mar", "gu": "guj", "ta": "tam", "te": "tel", "kn": "kan", "ml": "mal"}


@dataclass(frozen=True)
class KeepEntry:
    term: str
    keep_rate: float
    spelling: str | None
    decided: int


def lang3(lang: str) -> str:
    return _LANG.get(lang, lang)


def _spelling(term: str, pron: dict, renderings: list) -> str | None:
    """Majority native spelling of a kept term, accepted only if it sounds like the English term.

    The per-language spelling lexicon occasionally carries a native word (Tamil "graph" -> வரைபடத்தில், "in the
    graph"), so every candidate must pass the study's own cross-script skeleton match. Multiword terms are
    composed word by word from the mined transliterated renderings (the spelling lexicon is per word).
    """
    from .term_propensity import part_match, phonetic_match, skeleton_en_v, skeleton_indic

    parts = term.split()
    if len(parts) == 1:
        sp = (pron.get(term) or {}).get("spelling")
        if sp and phonetic_match(term, sp, prefix=False):
            return sp
        # fall back to the most frequent mined rendering that is a transliteration of the term
        for rend in renderings:
            if len(rend) > 3 and rend[3] and phonetic_match(term, rend[0], prefix=False):
                return rend[0]
        return None
    out = []
    for w in parts:
        cand = (pron.get(w) or {}).get("spelling")
        if not (cand and part_match(skeleton_en_v(w), skeleton_indic(cand))):
            cand = next((rd[0] for rd in renderings if len(rd) > 3 and rd[3]
                         and part_match(skeleton_en_v(w), skeleton_indic(rd[0]))), None)
        if cand is None:
            return None
        out.append(cand)
    return " ".join(out)


def build(terms_by_language: str, pron_dir: str, out: str = DEFAULT_PATH, *, source: str = "",
          min_decided: int = MIN_DECIDED) -> dict:
    """Compile the propensity output and the per-language spelling lexicons into one JSON table."""
    with open(terms_by_language, encoding="utf-8") as f:
        tbl = json.load(f)
    table: dict = {"_source": source or os.path.abspath(terms_by_language),
                   "_doc": "keep_rate = (latin + translit) / decided occurrences in Shiksha NPTEL translations; "
                           "spelling = majority native spelling of the kept term"}
    for lang, terms in tbl.items():
        pron = {}
        p = os.path.join(pron_dir, f"pron_lexicon_{lang}.json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                pron = json.load(f)
        rows = {}
        for term, r in terms.items():
            if r.get("keep_rate") is None or int(r.get("decided", 0)) < min_decided:
                continue
            sp = _spelling(term, pron, r.get("renderings", []))
            rows[term] = [round(float(r["keep_rate"]), 3), sp, int(r["decided"])]
        table[lang] = rows
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(table, f, ensure_ascii=False, separators=(",", ":"))
    return table


@lru_cache(maxsize=None)
def load(lang: str, path: str = DEFAULT_PATH) -> dict[str, KeepEntry]:
    with open(path, encoding="utf-8") as f:
        rows = json.load(f).get(lang3(lang), {})
    return {t: KeepEntry(t, r[0], r[1], r[2]) for t, r in rows.items()}


def keep_terms(lang: str, *, min_rate: float = KEEP_MIN_RATE, path: str = DEFAULT_PATH) -> list[str]:
    """Terms translators keep at least ``min_rate`` of the time in ``lang``."""
    return sorted(t for t, e in load(lang, path).items() if e.keep_rate >= min_rate)


def spellings(lang: str, *, min_rate: float = KEEP_MIN_RATE, path: str = DEFAULT_PATH) -> dict[str, str]:
    """Kept term -> its majority native spelling (only terms with a known spelling)."""
    return {t: e.spelling for t, e in load(lang, path).items() if e.keep_rate >= min_rate and e.spelling}


def keep_list_for(texts: list[str], lang: str, *, min_rate: float = KEEP_MIN_RATE,
                  path: str = DEFAULT_PATH) -> dict[str, KeepEntry]:
    """The lexicon entries that occur in ``texts`` (morphology-tolerant match), kept or not, for reporting."""
    from .terms import TermMatcher

    lex = load(lang, path)
    tm = TermMatcher(list(lex))
    found = {m.term for t in texts for m in tm.find(t)}
    return {t: lex[t] for t in sorted(found)}
