"""Constrained translation: make any MT backend respect a keep-list.

Three enforcement methods are compared in the experiments:

* ``mask``   – replace protected spans with sentinels (⟦T1⟧) before MT and
  restore them after. Model-agnostic and near-deterministic; the classic
  terminology-constraint trick from NMT (cf. Dinu et al. 2019, "Training NMT to
  apply terminology constraints"). Mangled sentinels are repaired; if one is
  still lost, the sentence is retried once with an explicit warning, then falls
  back to ``prompt`` so nothing is silently dropped.
* ``prompt`` – list the terms in the instruction (what the BTP pipeline does).
  Compliance is probabilistic, hence Tier-4 verification.
* ``none``   – plain code-mixed MT, the "no constraint" baseline.

Whatever the method, inline code and maths (``x_i``, ``O(n log n)``,
``numpy.array``) are protected by default, and every output is checked for
the failures that would otherwise be dubbed silently: untranslated English,
duplicated placeholders and MT commentary ("Here is the translation: ...").
"""
from __future__ import annotations

import inspect
import re
import unicodedata
from dataclasses import dataclass, field

from isdub.core.text import script_of, tokens

from .terms import PLACEHOLDER_INSTRUCTION, TermMatcher, code_spans, latin_contains, mask_terms, unmask_report

RETRY_INSTRUCTION = (
    "Your previous answer dropped or changed some placeholders. Every token of the form ⟦T<number>⟧ "
    "in the source must appear exactly once in your translation, byte for byte."
)


@dataclass
class ConstrainedOutput:
    src: str
    out: str
    keep_terms: list[str]
    method: str
    missing_terms: list[str] = field(default_factory=list)   # keep terms absent in output (Tier-4 flags)
    sentinel_failures: int = 0                                # sentinels lost on the first masked attempt
    fell_back: bool = False
    sentinel_total: int = 0
    sentinel_repaired: int = 0                                # recovered from a mangled form
    duplicated_terms: list[str] = field(default_factory=list)  # MT repeats that were removed (repair log)
    retries: int = 0
    untranslated: bool = False                                # output is (still) English: would dub English
    commentary_stripped: bool = False

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def _call(translator, text: str, *, tgt: str, mode: str, keep_terms=None, extra=None) -> str:
    """Call ``translator.translate`` passing only the kwargs it understands."""
    params = inspect.signature(translator.translate).parameters
    kw = {"src": "en", "tgt": tgt, "mode": mode}
    if "keep_terms" in params:
        kw["keep_terms"] = keep_terms
    if "extra" in params:
        kw["extra"] = extra
    return translator.translate(text, **kw) or ""


def verify_terms(src: str, out: str, keep_terms: list[str]) -> list[str]:
    """Keep terms that occur in ``src`` but not (in Latin script) in ``out``."""
    return [t for t in keep_terms if latin_contains(src, t) and not latin_contains(out, t)]


_COMMENTARY = re.compile(
    r"^\s*(here(?:'s| is)\b.*|sure\b.*|translation\s*:?|hindi( translation)?\s*:?|note\s*:.*|\(note.*\)|"
    r"\*\*?translation\*?\*?\s*:?|output\s*:?)\s*$", re.I)
_LEAD = re.compile(r"^\s*(?:translation|hindi|output)\s*:\s*", re.I)


def clean_mt_output(raw: str, src: str) -> tuple[str, bool]:
    """Drop chat-style commentary lines an LLM translator wraps around the answer.

    Only lines that *look* like commentary are removed, and only when the source is a
    single line, so numbered multi-line batches are left alone.
    """
    if "\n" in src.strip():
        return raw.strip(), False
    lines = [ln for ln in raw.strip().splitlines() if ln.strip()]
    kept = [ln for ln in lines if not _COMMENTARY.match(ln)]
    if kept and len(kept) < len(lines):
        out = " ".join(_LEAD.sub("", ln).strip() for ln in kept)
        return out, True
    out = _LEAD.sub("", raw.strip())
    return out, out != raw.strip()


def _has_indic_letters(text: str) -> bool:
    """Indic *letters*: a danda (।) or Indic digits alone do not make a translation."""
    for t in tokens(text):
        if script_of(t) in ("latn", "other"):
            continue
        if any(ch.isalpha() or unicodedata.category(ch).startswith("M") for ch in t):
            return True
    return False


def is_untranslated(src: str, out: str, keep_terms: list[str], tgt: str = "hi") -> bool:
    """Output carries no target-script text although the source had words to translate."""
    if tgt == "en" or not out.strip():
        return bool(src.strip()) and not out.strip()
    if _has_indic_letters(out):
        return False
    protected = [(m.start, m.end) for m in TermMatcher(keep_terms).find(src)] if keep_terms else []
    protected += code_spans(src)
    # Words that should have become Hindi: Latin words outside every protected span.
    free = [m for m in re.finditer(r"[A-Za-zÀ-ÖØ-öø-ɏ]{2,}", src)
            if not any(a <= m.start() < b for a, b in protected)]
    return len(free) >= 2


def translate_constrained(
    translator,
    text: str,
    keep_terms: list[str],
    *,
    method: str = "mask",
    tgt: str = "hi",
    mode: str = "code-mixed",
    fallback: bool = True,
    retry: bool = True,
    protect_code: bool = True,
) -> ConstrainedOutput:
    if method not in ("mask", "prompt", "none"):
        raise ValueError(f"unknown method {method!r}")
    if not text.strip():  # nothing to translate: no model call, no cost
        return ConstrainedOutput(text, text.strip(), [], method)
    keep_terms = sorted({t for t in keep_terms if t and latin_contains(text, t)}, key=str.lower)
    exact = code_spans(text) if protect_code and method != "none" else []
    if method == "prompt" or (method == "mask" and not keep_terms and not exact):
        extra_keep = keep_terms + [text[a:b] for a, b in exact]
        raw = _call(translator, text, tgt=tgt, mode=mode, keep_terms=extra_keep or None)
        return _finish(ConstrainedOutput(text, "", keep_terms, method), raw, tgt)
    if method == "none":
        raw = _call(translator, text, tgt=tgt, mode=mode)
        return _finish(ConstrainedOutput(text, "", keep_terms, method), raw, tgt)

    masked, mapping = mask_terms(text, keep_terms, exact_spans=exact)
    res = ConstrainedOutput(text, "", keep_terms, method, sentinel_total=len(mapping))
    raw = _call(translator, masked, tgt=tgt, mode=mode, extra=PLACEHOLDER_INSTRUCTION)
    rep = unmask_report(raw, mapping)
    res.sentinel_failures = len(rep.missing)
    if rep.missing and retry:
        res.retries = 1
        raw2 = _call(translator, masked, tgt=tgt, mode=mode, extra=PLACEHOLDER_INSTRUCTION + " " + RETRY_INSTRUCTION)
        rep2 = unmask_report(raw2, mapping)
        if len(rep2.missing) < len(rep.missing):
            raw, rep = raw2, rep2
    if rep.missing and fallback:
        res.fell_back = True
        raw = _call(translator, text, tgt=tgt, mode=mode, keep_terms=keep_terms + [text[a:b] for a, b in exact])
        return _finish(res, raw, tgt)
    res.sentinel_repaired, res.duplicated_terms = rep.repaired, rep.duplicated
    res = _finish(res, rep.text, tgt)
    if res.untranslated and retry and fallback:
        # Placeholder-heavy input sometimes makes an LLM echo the English back; one plain
        # attempt with the terms in the prompt is cheaper than dubbing English.
        alt = _finish(ConstrainedOutput(text, "", keep_terms, method), _call(
            translator, text, tgt=tgt, mode=mode, keep_terms=keep_terms + [text[a:b] for a, b in exact]), tgt)
        res.retries += 1
        if not alt.untranslated:
            alt.sentinel_total, alt.sentinel_failures, alt.fell_back, alt.retries = (
                res.sentinel_total, res.sentinel_failures, True, res.retries)
            return alt
    return res


def _finish(res: ConstrainedOutput, raw: str, tgt: str) -> ConstrainedOutput:
    res.out, res.commentary_stripped = clean_mt_output(raw, res.src)
    res.missing_terms = verify_terms(res.src, res.out, res.keep_terms)
    res.untranslated = is_untranslated(res.src, res.out, res.keep_terms, tgt)
    return res
