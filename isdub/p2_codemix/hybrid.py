"""BTP four-tier hybrid: the production reference every path is compared with.

Tier 1  static expert glossary (hard constraints)
Tier 2  one zero-shot LLM call over the whole transcript for lecture-specific terms
        (or the deterministic keyness extractor, ``tier2="keyness"``)
Tier 3  code-mixed MT with the combined term set enforced (masking by default)
Tier 4  verification: flag any term from the source missing in the output and any
        line the MT left in English (duplicated placeholders are repaired, and logged
        on the output rather than flagged)
"""
from __future__ import annotations

from dataclasses import dataclass, field

from isdub.core.llm import LLM, parse_json

from .constrained import ConstrainedOutput, translate_constrained
from .terms import TermMatcher, glossary_terms

TIER2_PROMPT = (
    "Identify all domain-specific technical terms in this transcript that an Indian engineering student "
    "would recognise in their English form but not in a Hindi translation. Return a JSON array of terms.\n\n"
    "Transcript:\n{transcript}"
)


@dataclass
class HybridResult:
    outputs: list[ConstrainedOutput]
    tier1_terms: list[str]
    tier2_terms: list[str]
    tier2_failed: bool = False
    flags: list[dict] = field(default_factory=list)


def extract_lecture_terms(transcript: str, llm: LLM) -> list[str]:
    raw = llm.complete(TIER2_PROMPT.format(transcript=transcript), temperature=0.0, json_mode=True,
                       max_tokens=2048)[0]
    terms = parse_json(raw, default=None)
    if not isinstance(terms, list):
        raise ValueError("tier-2 reply is not a JSON array")
    return [str(t).strip() for t in terms if str(t).strip()]


def hybrid_translate(
    sentences: list[str],
    translator,
    llm: LLM | None = None,
    *,
    tier2: str = "llm",
    method: str = "mask",
    glossary: list[str] | None = None,
    tgt: str = "hi",
) -> HybridResult:
    transcript = " ".join(sentences)
    tier1 = glossary if glossary is not None else glossary_terms()
    tier2_terms: list[str] = []
    failed = False
    if tier2 == "llm" and llm is not None:
        try:
            tier2_terms = extract_lecture_terms(transcript, llm)
        except Exception:  # noqa: BLE001 - graceful fallback to tier 1, as in production
            failed = True
    elif tier2 == "keyness":
        from .path_c_frequency import keyness_terms

        tier2_terms = [t for t, _ in keyness_terms(transcript, min_count=1)]
    combined = TermMatcher(tier1 + tier2_terms)
    outputs, flags = [], []
    for i, s in enumerate(sentences):
        keep = [m.term for m in combined.find(s)]
        res = translate_constrained(translator, s, keep, method=method, tgt=tgt)
        outputs.append(res)
        for t in res.missing_terms:
            flags.append({"segment": i, "kind": "missing_term", "term": t, "src": s, "out": res.out})
        if res.untranslated:  # the BTP failure "silently dubbing the English text"
            flags.append({"segment": i, "kind": "untranslated", "term": None, "src": s, "out": res.out})
    return HybridResult(outputs, tier1, tier2_terms, failed, flags)
