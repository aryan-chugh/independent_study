"""Path C - a rule pack *derived from measurements*, emitted as SSML and Parler descriptions.

No rule here is typed in per language. Every number comes from the fingerprints:

* ``rate``: the language's measured articulation rate against a baseline TTS rate (pass the
  rate of the engine you are dubbing with; otherwise against the median of the fingerprints
  supplied), clamped to +/-15% (the survey's "small and duration-aware" window).
* ``pause``: the measured mean internal pause, clamped to 150-600 ms.
* ``drift``: measured declination x an assumed phrase length, clamped to +/-3 semitones.
* Descriptors for Indic Parler-TTS ("slightly faster", "more expressive") are *relative
  statements* made only when the language's bootstrap CI excludes the median of the comparison
  group; otherwise the descriptor stays "moderate", i.e. no claim.

The comparison group matters: with fingerprints for four languages, "fast" means "faster than
the median of these four", not an absolute property of the language.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET  # noqa: F401  (re-validated through validate_ssml)
from dataclasses import dataclass, field
from xml.sax.saxutils import quoteattr

import numpy as np

from ..p3_prosody.path_a_ssml import validate_ssml, xml_text
from .fingerprint import Fingerprint

# Named Indic Parler-TTS voices per language, from the model card (survey section 5).
PARLER_SPEAKERS = {"bn": ("Arjun", "Aditi"), "or": ("Manas", "Debjani"), "te": ("Prakash", "Lalitha"), "hi": ("Rohit", "Divya")}
LANG_TAGS = {"hi": "hi-IN", "bn": "bn-IN", "te": "te-IN", "or": "or-IN", "ta": "ta-IN", "kn": "kn-IN", "ml": "ml-IN",
             "mr": "mr-IN", "gu": "gu-IN", "pa": "pa-IN", "as": "as-IN"}
PHRASE_LEN_ASSUMED_S = 3.0


@dataclass
class RuleSet:
    language: str
    rate_pct: float                 # SSML rate change (percent) vs the baseline TTS
    pause_ms: float | None
    drift_st: float | None          # pitch drift over a typical phrase
    descriptors: dict = field(default_factory=dict)   # speed / expressivity -> label (relative to the group)
    evidence: dict = field(default_factory=dict)      # numbers behind every choice, for audit


def _supported_side(fp: Fingerprint, name: str, group_median: float) -> int:
    """-1/0/+1: is the language's CI wholly below/inside/above the group median?"""
    f = fp.features.get(name, {})
    lo, hi = (f.get("ci95") or [np.nan, np.nan])
    mean = f.get("mean", np.nan)
    if not np.isfinite(mean):
        return 0
    if np.isfinite(lo) and np.isfinite(hi):
        return 1 if lo > group_median else -1 if hi < group_median else 0
    return 0   # no CI -> no claim


def build_rules(fps: dict[str, Fingerprint], tts_art_rate: float | None = None) -> dict[str, RuleSet]:
    """One :class:`RuleSet` per language, from measured fingerprints only."""
    if not fps:
        raise ValueError("no fingerprints supplied")
    rates = [fp.feat("art_rate") for fp in fps.values() if np.isfinite(fp.feat("art_rate"))]
    spans = [fp.feat("phrase_span_st") for fp in fps.values() if np.isfinite(fp.feat("phrase_span_st"))]
    dyn = [fp.feat("f0_dynamism_st") for fp in fps.values() if np.isfinite(fp.feat("f0_dynamism_st"))]
    med_rate = float(np.median(rates)) if rates else float("nan")
    med_span = float(np.median(spans)) if spans else float("nan")
    med_dyn = float(np.median(dyn)) if dyn else float("nan")
    ref_rate = tts_art_rate if tts_art_rate and np.isfinite(tts_art_rate) else med_rate
    out = {}
    for lang, fp in fps.items():
        r = fp.feat("art_rate")
        rate_pct = float(np.clip(100 * (r / ref_rate - 1), -15, 15)) if np.isfinite(r) and np.isfinite(ref_rate) and ref_rate > 0 else 0.0
        pause = fp.feat("pause_mean_s")
        pause_ms = float(np.clip(1000 * pause, 150, 600)) if np.isfinite(pause) else None
        decl = fp.feat("declination_st_s")
        drift = float(np.clip(decl * PHRASE_LEN_ASSUMED_S, -3, 3)) if np.isfinite(decl) else None
        speed = {-1: "slightly slow", 0: "moderate", 1: "slightly fast"}[_supported_side(fp, "art_rate", med_rate)]
        span_side = _supported_side(fp, "phrase_span_st", med_span)
        dyn_side = _supported_side(fp, "f0_dynamism_st", med_dyn)
        expr = {-1: "slightly monotone", 0: "moderately expressive", 1: "expressive"}[int(np.sign(span_side + dyn_side))]
        out[lang] = RuleSet(lang, rate_pct, pause_ms, drift, {"speed": speed, "expressivity": expr},
                            {"art_rate": r, "reference_rate": ref_rate, "group_median_rate": med_rate,
                             "phrase_span_st": fp.feat("phrase_span_st"), "group_median_span": med_span,
                             "declination_st_s": decl, "pause_mean_s": pause, "n_languages_in_group": len(fps)})
    return out


def parler_description(rules: RuleSet, gender: str = "male", speaker: str | None = None) -> str:
    """Description string for Indic Parler-TTS. Only speed and expressivity are regionalised; pitch level is not."""
    names = PARLER_SPEAKERS.get(rules.language)
    who = speaker or (names[0 if gender == "male" else 1] if names else f"A {gender} speaker")
    return (f"{who} speaks at a {rules.descriptors['speed']} pace with a {rules.descriptors['expressivity']} delivery "
            f"and a moderate pitch, in very clear audio with no background noise.")


def split_phrases(text: str) -> list[str]:
    import re

    parts = [p.strip() for p in re.split(r"(?<=[,;:।.!?])\s+", text.strip()) if p.strip()]
    return parts or ([text.strip()] if text.strip() else [])


def to_ssml(sentences: list[str], rules: RuleSet, dialect: str = "google", voice: str | None = None,
            english_terms: list[str] | None = None) -> str:
    """SSML for ``sentences`` under ``rules``. English terms keep their own language tag and sit outside the prosody wrapper."""
    if dialect not in ("google", "azure"):
        raise ValueError("dialect must be 'google' or 'azure'")
    lang = LANG_TAGS.get(rules.language, rules.language)
    terms = sorted({t for t in (english_terms or []) if t and t.strip()}, key=len, reverse=True)
    body = []
    for sent in sentences:
        for ph in split_phrases(sent):
            inner = _with_terms(ph, terms)
            attrs = {"rate": f"{rules.rate_pct:+.0f}%"}
            if dialect == "azure" and rules.drift_st is not None and abs(rules.drift_st) >= 0.25:
                attrs["contour"] = f"(0%,+0st) (100%,{rules.drift_st:+.1f}st)"
            a = " ".join(f"{k}={quoteattr(v)}" for k, v in attrs.items())
            body.append(f"<prosody {a}>{inner}</prosody>")
            if rules.pause_ms is not None:
                body.append(f'<break time="{int(rules.pause_ms)}ms"/>')
    if body and body[-1].startswith("<break"):
        body.pop()
    inner = "".join(body)
    if dialect == "azure":
        inner = f"<voice name={quoteattr(voice or lang + '-Neural')}>{inner}</voice>"
        return (f'<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" '
                f"xml:lang={quoteattr(lang)}>{inner}</speak>")
    return f"<speak xml:lang={quoteattr(lang)}>{inner}</speak>"


def _with_terms(text: str, terms: list[str]) -> str:
    """XML-escape ``text``; wrap each English term in <lang xml:lang="en-IN"> (the terms stay untouched)."""
    if not terms:
        return xml_text(text)
    out, i = [], 0
    low = text.lower()
    while i < len(text):
        hit = next((t for t in terms if low.startswith(t.lower(), i)), None)
        if hit:
            out.append(f'<lang xml:lang="en-IN">{xml_text(text[i:i + len(hit)])}</lang>')
            i += len(hit)
        else:
            j = i + 1
            while j < len(text) and not any(low.startswith(t.lower(), j) for t in terms):
                j += 1
            out.append(xml_text(text[i:j]))
            i = j
    return "".join(out)


__all__ = ["RuleSet", "build_rules", "parler_description", "to_ssml", "validate_ssml", "PARLER_SPEAKERS"]
