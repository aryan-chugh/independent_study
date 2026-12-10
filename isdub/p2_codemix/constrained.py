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
* ``soft``   – terms as prompt hints (no placeholders around ordinary nouns, so Hindi
  postpositions and oblique case stay grammatical); only code and maths are masked.
  Dropped terms then get one LLM post-edit pass. This is the "term-aware MT + LLM
  refinement" recipe that WMT 2023-25 terminology systems converged on (Bogoychev &
  Chen 2023; Jaswal 2025: flexible LLM term handling beats strict enforcement).
* ``none``   – plain code-mixed MT, the "no constraint" baseline.
* ``inline`` – write each kept term's native spelling straight into the English source and translate with no
  placeholder (needs ``spellings``; kept terms without a spelling fall back to masking). For plain NMT
  (NLLB-200, job 87310) it keeps fewer terms than ``mask`` (59-88% vs 94-99%) but costs no quality.
* ``auto``   – choose per target language, as measured in job 87310 for a plain NMT model: placeholders cost
  chrF++ in Malayalam (-7.3), Kannada (-4.0) and Tamil (-2.5), whose words take long case suffixes, and are
  neutral or better elsewhere. So ``inline`` for ml/kn/ta and ``mask`` for the others (:data:`AUTO_METHOD`).

Script of kept terms: by default a kept term comes back in Latin script. P2's corpus study (job 82219) found
that human NPTEL translators write kept terms in the target script (Latin share of kept occurrences 1-8% in
all 8 languages). Pass ``spellings`` (term -> native spelling, :func:`isdub.p2_codemix.keep_lexicon.spellings`)
and every kept term is written that way instead; verification accepts either script.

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

from .terms import (_SENTINEL_RE, PLACEHOLDER_INSTRUCTION, TermMatcher, code_spans, latin_contains, mask_terms,
                    term_key, unmask_report)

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


def _spelling_of(term: str, spellings: dict[str, str] | None) -> str | None:
    if not spellings:
        return None
    if term in spellings:
        return spellings[term]
    k = term_key(term)
    return next((v for t, v in spellings.items() if term_key(t) == k), None)  # plural / case variants


def verify_terms(src: str, out: str, keep_terms: list[str], spellings: dict[str, str] | None = None) -> list[str]:
    """Keep terms that occur in ``src`` but in ``out`` neither in Latin script nor in their native spelling."""
    miss = []
    for t in keep_terms:
        if not latin_contains(src, t) or latin_contains(out, t):
            continue
        sp = _spelling_of(t, spellings)
        if sp and sp in out:
            continue
        miss.append(t)
    return miss


def apply_spellings(out: str, keep_terms: list[str], spellings: dict[str, str] | None) -> str:
    """Rewrite Latin occurrences of kept terms in their native spelling (P2: translators keep terms in the
    target script). Terms without a known spelling stay in Latin."""
    if not spellings or not keep_terms:
        return out
    mapped = {t: _spelling_of(t, spellings) for t in keep_terms}
    mapped = {t: v for t, v in mapped.items() if v}
    if not mapped:
        return out
    pieces, last = [], 0
    for m in TermMatcher(list(mapped)).find(out):
        pieces += [out[last:m.start], mapped[m.term]]
        last = m.end
    return "".join(pieces) + out[last:]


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


AUTO_METHOD = {"ml": "inline", "kn": "inline", "ta": "inline"}  # job 87310; every other language: "mask"
_LANG2 = {"hin": "hi", "ben": "bn", "mar": "mr", "guj": "gu", "tam": "ta", "tel": "te", "kan": "kn", "mal": "ml"}


def auto_method(tgt: str) -> str:
    """Enforcement method for a plain NMT backend in language ``tgt`` (2- or 3-letter code), from job 87310."""
    return AUTO_METHOD.get(_LANG2.get(tgt, tgt), "mask")


def _inline(translator, text: str, keep_terms: list[str], spellings: dict[str, str], *, tgt: str, mode: str,
            protect_code: bool, retry: bool, fallback: bool) -> ConstrainedOutput:
    """Kept terms with a native spelling are written into the source; the rest (and code) are masked."""
    sp = {t: _spelling_of(t, spellings) for t in keep_terms}
    inl = [t for t in keep_terms if sp[t]]
    pieces, last = [], 0
    for m in TermMatcher(inl).find(text):
        pieces += [text[last:m.start], sp[m.term]]
        last = m.end
    src = "".join(pieces) + text[last:]
    rest = [t for t in keep_terms if not sp[t]]
    masked, mapping = mask_terms(src, rest, exact_spans=code_spans(src) if protect_code else [])
    res = ConstrainedOutput(text, "", keep_terms, "inline", sentinel_total=len(mapping))
    if not re.search(r"[A-Za-z]", _SENTINEL_RE.sub("", masked)):
        # nothing left to translate (a label such as "LOADS"): no model call
        return _finish(res, unmask_report(masked, mapping).text, tgt, spellings)
    raw = _call(translator, masked, tgt=tgt, mode=mode, extra=PLACEHOLDER_INSTRUCTION if mapping else None)
    if mapping:
        rep = unmask_report(raw, mapping)
        res.sentinel_failures = len(rep.missing)
        if rep.missing and fallback:
            res.fell_back = True
            raw = _call(translator, src, tgt=tgt, mode=mode, keep_terms=rest or None)
        else:
            raw = rep.text
            res.sentinel_repaired, res.duplicated_terms = rep.repaired, rep.duplicated
    return _finish(res, raw, tgt, spellings)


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
    spellings: dict[str, str] | None = None,
) -> ConstrainedOutput:
    """Translate ``text`` so that every term of ``keep_terms`` survives (see the module docstring).

    ``spellings`` (term -> native spelling) writes kept terms in the target script, as human translators do.
    ``method="auto"`` picks ``inline`` or ``mask`` per target language (:func:`auto_method`).
    """
    if method == "auto":
        method = auto_method(tgt)
    if method not in ("mask", "prompt", "soft", "none", "inline"):
        raise ValueError(f"unknown method {method!r}")
    if method == "inline" and not spellings:
        method = "mask"  # nothing to write inline without native spellings
    if not text.strip():  # nothing to translate: no model call, no cost
        return ConstrainedOutput(text, text.strip(), [], method)
    keep_terms = sorted({t for t in keep_terms if t and latin_contains(text, t)}, key=str.lower)
    if method == "inline":
        return _inline(translator, text, keep_terms, spellings, tgt=tgt, mode=mode, protect_code=protect_code,
                       retry=retry, fallback=fallback)
    exact = code_spans(text) if protect_code and method != "none" else []
    if method == "soft":
        return _soft(translator, text, keep_terms, exact, tgt=tgt, mode=mode, retry=retry, spellings=spellings)
    if method == "prompt" or (method == "mask" and not keep_terms and not exact):
        extra_keep = keep_terms + [text[a:b] for a, b in exact]
        raw = _call(translator, text, tgt=tgt, mode=mode, keep_terms=extra_keep or None)
        return _finish(ConstrainedOutput(text, "", keep_terms, method), raw, tgt, spellings)
    if method == "none":
        raw = _call(translator, text, tgt=tgt, mode=mode)
        return _finish(ConstrainedOutput(text, "", keep_terms, method), raw, tgt, spellings)

    masked, mapping = mask_terms(text, keep_terms, exact_spans=exact)
    res = ConstrainedOutput(text, "", keep_terms, method, sentinel_total=len(mapping))
    if mapping and not re.search(r"[^\W\d_]", _SENTINEL_RE.sub("", masked)):
        # Nothing but protected spans (a slide label such as "LOADS" or "(input)"): no MT call, so a model
        # cannot translate or mangle a lone placeholder.
        return _finish(res, unmask_report(masked, mapping).text, tgt, spellings)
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
        return _finish(res, raw, tgt, spellings)
    res.sentinel_repaired, res.duplicated_terms = rep.repaired, rep.duplicated
    res = _finish(res, rep.text, tgt, spellings)
    if res.untranslated and retry and fallback:
        # Placeholder-heavy input sometimes makes an LLM echo the English back; one plain
        # attempt with the terms in the prompt is cheaper than dubbing English.
        alt = _finish(ConstrainedOutput(text, "", keep_terms, method), _call(
            translator, text, tgt=tgt, mode=mode, keep_terms=keep_terms + [text[a:b] for a, b in exact]), tgt,
            spellings)
        res.retries += 1
        if not alt.untranslated:
            alt.sentinel_total, alt.sentinel_failures, alt.fell_back, alt.retries = (
                res.sentinel_total, res.sentinel_failures, True, res.retries)
            return alt
    return res


POSTEDIT_INSTRUCTION = (
    "A previous translation of this text was:\n{prev}\n"
    "It dropped or translated these technical terms, which must stay exactly as written in Latin script: {terms}. "
    "Give a corrected translation that keeps those terms and otherwise changes as little as possible, "
    "with correct Hindi grammar around them."
)


def _soft(translator, text: str, keep_terms: list[str], exact: list[tuple[int, int]], *, tgt: str, mode: str,
          retry: bool, spellings: dict[str, str] | None = None) -> ConstrainedOutput:
    res = ConstrainedOutput(text, "", keep_terms, "soft")
    if exact:  # code and maths: placeholders are the only safe option
        masked, mapping = mask_terms(text, [], exact_spans=exact)
        res.sentinel_total = len(mapping)
        raw = _call(translator, masked, tgt=tgt, mode=mode, keep_terms=keep_terms or None,
                    extra=PLACEHOLDER_INSTRUCTION)
        rep = unmask_report(raw, mapping)
        res.sentinel_failures = len(rep.missing)
        if rep.missing:  # lost a formula: translate the plain text with it listed as a term instead
            res.fell_back = True
            raw = _call(translator, text, tgt=tgt, mode=mode, keep_terms=keep_terms + [text[a:b] for a, b in exact])
        else:
            res.sentinel_repaired, res.duplicated_terms, raw = rep.repaired, rep.duplicated, rep.text
    else:
        raw = _call(translator, text, tgt=tgt, mode=mode, keep_terms=keep_terms or None)
    res = _finish(res, raw, tgt, spellings)
    if retry and res.missing_terms:
        res.retries = 1
        extra = POSTEDIT_INSTRUCTION.format(prev=res.out, terms=", ".join(res.missing_terms))
        alt = _finish(ConstrainedOutput(text, "", keep_terms, "soft"),
                      _call(translator, text, tgt=tgt, mode=mode, keep_terms=keep_terms, extra=extra), tgt,
                      spellings)
        if len(alt.missing_terms) < len(res.missing_terms) and not alt.untranslated:
            alt.sentinel_total, alt.sentinel_failures, alt.fell_back, alt.retries = (
                res.sentinel_total, res.sentinel_failures, res.fell_back, 1)
            return alt
    return res


def _finish(res: ConstrainedOutput, raw: str, tgt: str, spellings: dict[str, str] | None = None) -> ConstrainedOutput:
    res.out, res.commentary_stripped = clean_mt_output(raw, res.src)
    res.out = apply_spellings(res.out, res.keep_terms, spellings)
    res.missing_terms = verify_terms(res.src, res.out, res.keep_terms, spellings)
    res.untranslated = is_untranslated(res.src, res.out, res.keep_terms, tgt)
    return res
