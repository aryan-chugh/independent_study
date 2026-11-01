"""Constrained translation: make any MT backend respect a keep-list.

Three enforcement methods are compared in the experiments:

* ``mask``   – replace protected spans with sentinels (⟦T1⟧) before MT and
  restore them after. Model-agnostic and near-deterministic; the classic
  terminology-constraint trick from NMT (cf. Dinu et al. 2019, "Training NMT to
  apply terminology constraints"). If a sentinel is lost, we fall back to
  ``prompt`` for that sentence so nothing is silently dropped.
* ``prompt`` – list the terms in the instruction (what the BTP pipeline does).
  Compliance is probabilistic, hence Tier-4 verification.
* ``none``   – plain code-mixed MT, the "no constraint" baseline.
"""
from __future__ import annotations

import inspect
from dataclasses import dataclass, field

from .terms import PLACEHOLDER_INSTRUCTION, latin_contains, mask_terms, unmask_terms


@dataclass
class ConstrainedOutput:
    src: str
    out: str
    keep_terms: list[str]
    method: str
    missing_terms: list[str] = field(default_factory=list)   # keep terms absent in output (Tier-4 flags)
    sentinel_failures: int = 0                                # sentinels the MT mangled or dropped
    fell_back: bool = False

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
    return translator.translate(text, **kw)


def verify_terms(src: str, out: str, keep_terms: list[str]) -> list[str]:
    """Keep terms that occur in ``src`` but not (in Latin script) in ``out``."""
    return [t for t in keep_terms if latin_contains(src, t) and not latin_contains(out, t)]


def translate_constrained(
    translator,
    text: str,
    keep_terms: list[str],
    *,
    method: str = "mask",
    tgt: str = "hi",
    mode: str = "code-mixed",
    fallback: bool = True,
) -> ConstrainedOutput:
    keep_terms = sorted({t for t in keep_terms if t and latin_contains(text, t)}, key=str.lower)
    if method == "none" or not keep_terms:
        out = _call(translator, text, tgt=tgt, mode=mode)
        return ConstrainedOutput(text, out, keep_terms, method, verify_terms(text, out, keep_terms))
    if method == "prompt":
        out = _call(translator, text, tgt=tgt, mode=mode, keep_terms=keep_terms)
        return ConstrainedOutput(text, out, keep_terms, method, verify_terms(text, out, keep_terms))
    if method != "mask":
        raise ValueError(f"unknown method {method!r}")

    masked, mapping = mask_terms(text, keep_terms)
    raw = _call(translator, masked, tgt=tgt, mode=mode, extra=PLACEHOLDER_INSTRUCTION)
    out, lost = unmask_terms(raw, mapping)
    res = ConstrainedOutput(text, out, keep_terms, method, sentinel_failures=len(lost))
    if lost and fallback:
        out = _call(translator, text, tgt=tgt, mode=mode, keep_terms=keep_terms)
        res.out, res.fell_back = out, True
    res.missing_terms = verify_terms(text, res.out, keep_terms)
    return res
