"""Code-mixing metrics.

* CMI - Code-Mixing Index (Das & Gambäck, 2014): 100 * (1 - max_lang / (n - u))
  where u counts language-independent tokens (digits, punctuation, sentinels).
  0 = monolingual, 50 = perfectly balanced two-language mix.
* term recall - share of gold keep-terms present in Latin script in the output.
* over-retention - everyday English words (Zipf >= tau) left in English that
  the gold does not keep, per output token. The BTP Path B failure mode.
* duration ratio - predicted Hindi speech time / English speech time, the
  P2 -> P1 coupling (verbose renderings worsen isochrony).
* chrF++ against a reference translation, when one exists.
"""
from __future__ import annotations

from statistics import mean
from typing import Callable

from isdub.core.text import chrf, estimate_duration, script_of, tokens

from .terms import TermMatcher, latin_contains, normalize_token


def cmi(text: str) -> float:
    langs = [script_of(t) for t in tokens(text)]
    en = sum(1 for s in langs if s == "latn")
    ind = sum(1 for s in langs if s not in ("latn", "other"))
    n = en + ind
    return 0.0 if n == 0 else 100.0 * (1 - max(en, ind) / n)


def term_recall(outputs: list[str], gold: list[list[str]], sources: list[str] | None = None) -> float:
    """Micro-averaged recall of gold terms (only terms that occur in the source)."""
    hit = tot = 0
    for i, (out, terms) in enumerate(zip(outputs, gold)):
        for t in terms:
            if sources is not None and not latin_contains(sources[i], t):
                continue
            tot += 1
            hit += latin_contains(out, t)
    return hit / tot if tot else 1.0


def _common_fn(tau: float) -> Callable[[str], bool]:
    try:
        from wordfreq import zipf_frequency

        return lambda w: zipf_frequency(w, "en") >= tau
    except ImportError:  # pragma: no cover
        common = {"student", "professor", "example", "break", "minute", "time", "people", "class", "book", "day"}
        return lambda w: normalize_token(w) in common


def over_retention(outputs: list[str], gold: list[list[str]], tau: float = 5.0) -> float:
    """Everyday English words kept in Latin script but not in gold, per output token."""
    is_common = _common_fn(tau)
    bad = total = 0
    for out, terms in zip(outputs, gold):
        protected = {(m.start, m.end) for m in TermMatcher(terms).find(out)} if terms else set()
        covered = [False] * len(out)
        for s, e in protected:
            covered[s:e] = [True] * (e - s)
        toks = tokens(out)
        total += len(toks)
        pos = 0
        for t in toks:
            i = out.find(t, pos)
            pos = i + len(t)
            if script_of(t) == "latn" and not covered[i] and is_common(t):
                bad += 1
    return bad / total if total else 0.0


def duration_ratio(src: str, out: str, tgt: str = "hi") -> float:
    d_en = estimate_duration(src, "en")
    return estimate_duration(out, tgt) / d_en if d_en else 0.0


def evaluate(
    sources: list[str],
    outputs: list[str],
    gold_terms: list[list[str]] | None = None,
    references: list[str] | None = None,
    tgt: str = "hi",
    tau_common: float = 5.0,
) -> dict[str, float]:
    m: dict[str, float] = {
        "cmi": round(mean(cmi(o) for o in outputs), 2),
        "latin_token_share": round(
            mean((sum(script_of(t) == "latn" for t in tokens(o)) / max(1, len(tokens(o)))) for o in outputs), 3),
        "duration_ratio": round(mean(duration_ratio(s, o, tgt) for s, o in zip(sources, outputs)), 3),
        "empty_outputs": sum(1 for o in outputs if not o.strip()),
    }
    if gold_terms is not None:
        m["term_recall"] = round(term_recall(outputs, gold_terms, sources), 3)
        m["over_retention"] = round(over_retention(outputs, gold_terms, tau_common), 4)
    if references is not None:
        m["chrf"] = round(mean(chrf(o, r) for o, r in zip(outputs, references)), 2)
    return m
