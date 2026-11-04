"""P3 Path B - semantic prosody injection.

A lightweight LLM reads the transcript and labels each sentence with a
pedagogical speaking style, an intensity and the words that deserve stress.
Those labels are then rendered for whichever kind of expressive TTS is used:

* **bracket tags**   - ``[enthusiastic]`` prefixes for audio-tag TTS (ElevenLabs v3 style);
* **descriptions**   - a natural-language voice description for description-
                        conditioned TTS such as ai4bharat *Indic Parler-TTS*;
* **SSML**           - style presets rendered through the Path A machinery.

Sentences are labelled in batches (one call per ``batch_size`` sentences) so a
50-minute lecture costs a few dozen calls rather than hundreds. A rule-based
tagger gives a zero-cost baseline and fills any sentence the LLM drops.

:func:`fuse` is the deterministic hybrid: semantic labels say *what kind* of
sentence it is, acoustic evidence from Path A says *how strongly* the lecturer
actually delivered it.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import numpy as np

from ..core.llm import LLM, parse_json
from .analysis import STOPWORDS, SentenceProsody, SpeakerBaseline, clean_token
from .path_a_ssml import SSMLConfig, align_emphasis, render_sentence, wrap_speak

STYLES = ("neutral", "explanatory", "emphatic", "enthusiastic", "questioning", "cautionary", "summarising")

# Style -> SSML prosody preset (rate %, pitch st, volume dB). Small on purpose:
# large global shifts sound theatrical in lecture speech.
STYLE_PRESETS: dict[str, tuple[float, float, float]] = {
    "neutral": (0, 0.0, 0.0),
    "explanatory": (-5, 0.0, 0.0),
    "emphatic": (-8, 1.0, 2.0),
    "enthusiastic": (5, 2.0, 2.0),
    "questioning": (0, 1.0, 0.0),
    "cautionary": (-10, -0.5, 1.0),
    "summarising": (-5, -0.5, 0.0),
}

STYLE_ADJECTIVES = {
    "neutral": "calm, steady",
    "explanatory": "clear, explanatory",
    "emphatic": "emphatic, deliberate",
    "enthusiastic": "enthusiastic, lively",
    "questioning": "curious, questioning",
    "cautionary": "serious, cautionary",
    "summarising": "measured, summarising",
}


@dataclass
class SentenceStyle:
    style: str = "neutral"
    intensity: float = 0.5
    emphasis_words: list[str] = field(default_factory=list)
    source: str = "rules"


# --------------------------------------------------------------------------- taggers

_CUES = [
    ("cautionary", re.compile(r"\b(careful|caution|common mistake|don't|do not|never|beware|note that|warning)\b", re.I)),
    ("summarising", re.compile(r"\b(in summary|to summari[sz]e|so overall|to conclude|in short|therefore|hence|recap)\b", re.I)),
    ("emphatic", re.compile(r"\b(important|crucial|key|remember|must|extremely|really|very|always|essential)\b", re.I)),
    ("enthusiastic", re.compile(r"\b(amazing|beautiful|interesting|elegant|wonderful|exciting|cool|powerful)\b|!", re.I)),
    ("explanatory", re.compile(r"\b(because|means|is defined|we (will|can) see|let us|let's|consider|suppose)\b", re.I)),
]


def rule_style(sentence: str) -> SentenceStyle:
    """Zero-cost lexical baseline (and fallback for sentences the LLM drops)."""
    s = sentence.strip()
    if s.endswith("?"):
        return SentenceStyle("questioning", 0.5, [], "rules")
    for style, pat in _CUES:
        m = pat.search(s)
        if m:
            cue = clean_token(m.group(0))
            words = [cue] if cue and cue not in STOPWORDS and " " not in m.group(0) else []
            return SentenceStyle(style, 0.6, words, "rules")
    return SentenceStyle("neutral", 0.3, [], "rules")


SYSTEM = (
    "You are a speech director preparing an Indian university lecture for an expressive text-to-speech voice. "
    "Label how the professor delivers each sentence."
)


class SemanticProsodyTagger:
    """Batched LLM sentence-style classifier with validation and rule fallback."""

    def __init__(self, llm: LLM, batch_size: int = 8, context: str | None = None):
        self.llm = llm
        self.batch_size = batch_size
        self.context = context
        self.failures = 0

    def _prompt(self, batch: list[str], offset: int) -> str:
        items = "\n".join(f"{offset + i}. {s}" for i, s in enumerate(batch))
        ctx = f"Lecture topic: {self.context}\n" if self.context else ""
        return (
            f"{ctx}For every numbered sentence return its delivery style, one of {list(STYLES)}, an intensity "
            "between 0 and 1, and up to 3 words from that sentence that the professor would stress "
            "(prefer technical terms and contrast words, never function words).\n"
            'Answer as JSON: {"items": [{"i": <number>, "style": "...", "intensity": 0.0, '
            '"emphasis_words": ["..."]}]}\n\n' + items
        )

    def classify(self, sentences: list[str]) -> list[SentenceStyle]:
        """Never raises because of the LLM: a failed call or unusable reply falls back to rules
        for that batch (``self.failures`` counts them), so one OOM does not lose a lecture."""
        out: list[SentenceStyle | None] = [None] * len(sentences)
        self.failures = 0
        for b in range(0, len(sentences), self.batch_size):
            batch = sentences[b : b + self.batch_size]
            try:
                raw = self.llm.complete(self._prompt(batch, b), system=SYSTEM, json_mode=True,
                                        max_tokens=120 * len(batch))[0]
            except Exception:  # noqa: BLE001 - OOM, timeouts, quota: degrade, do not crash
                self.failures += 1
                continue
            for i, it in _items(parse_json(raw, default={})):
                if not b <= i < b + len(batch):
                    continue
                style = _style(it.get("style"), sentences[i])
                present = {clean_token(t) for t in sentences[i].split()}
                ew = it.get("emphasis_words") or []
                ew = [ew] if isinstance(ew, str) else ew if isinstance(ew, list) else []
                # Drop hallucinated words: every stressed word must occur in the sentence.
                words = [w for w in ew if isinstance(w, str) and w.strip()
                         and all(clean_token(p) in present for p in w.split())]
                out[i] = SentenceStyle(style, _intensity(it.get("intensity")), words[:3], "llm")
        return [o if o is not None else rule_style(s) for o, s in zip(out, sentences)]


# Labels models produce instead of the requested ones; anything else unknown falls back to rules.
STYLE_SYNONYMS = {
    "excited": "enthusiastic", "energetic": "enthusiastic", "passionate": "enthusiastic",
    "explaining": "explanatory", "explanation": "explanatory", "instructive": "explanatory",
    "emphasis": "emphatic", "emphasised": "emphatic", "emphasized": "emphatic", "stressed": "emphatic",
    "question": "questioning", "inquisitive": "questioning", "curious": "questioning",
    "warning": "cautionary", "serious": "cautionary", "caution": "cautionary",
    "summary": "summarising", "summarizing": "summarising", "concluding": "summarising",
    "calm": "neutral", "flat": "neutral",
}


def _items(data) -> list[tuple[int, dict]]:
    """Accept {"items": [...]}, a bare list, or {"0": {...}, "1": {...}}; skip anything malformed."""
    if isinstance(data, dict) and "items" not in data and data and all(isinstance(v, dict) for v in data.values()):
        data = [{**v, "i": v.get("i", k)} for k, v in data.items()]
    elif isinstance(data, dict):
        data = data.get("items", [])
    out = []
    for it in data if isinstance(data, list) else []:
        if not isinstance(it, dict):
            continue
        try:
            f = float(str(it.get("i")).strip())
        except (TypeError, ValueError):
            continue
        if f.is_integer():
            out.append((int(f), it))
    return out


def _style(raw, sentence: str) -> str:
    s = str(raw or "").strip().lower()
    if s in STYLES:
        return s
    if s in STYLE_SYNONYMS:
        return STYLE_SYNONYMS[s]
    return rule_style(sentence).style


def _intensity(raw) -> float:
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return 0.5
    return float(np.clip(v, 0.0, 1.0)) if np.isfinite(v) else 0.5


# --------------------------------------------------------------------------- fusion


def _sigmoid(x: float) -> float:
    return float(1 / (1 + np.exp(-x)))


def fuse(acoustic: SentenceProsody, semantic: SentenceStyle, base: SpeakerBaseline,
         semantic_weight: float = 0.5) -> SentenceStyle:
    """Combine an LLM label with the lecturer's measured delivery.

    Intensity becomes a blend of the semantic intensity and an acoustic arousal
    score (wider pitch range and louder than this speaker usually is). A rising
    final contour turns a neutral label into ``questioning``; high arousal
    upgrades neutral/explanatory to ``emphatic``. Stressed words that both
    sources agree on come first.
    """
    arousal = _sigmoid(
        1.2 * (acoustic.pitch_range_st / max(base.pitch_range_st, 1e-3) - 1)
        + 0.25 * (acoustic.energy_db - base.energy_db)
    )
    intensity = semantic_weight * semantic.intensity + (1 - semantic_weight) * arousal
    style = semantic.style
    if acoustic.rising and style in ("neutral", "explanatory"):
        style = "questioning"
    elif arousal > 0.7 and style in ("neutral", "explanatory"):
        style = "emphatic"
    acoustic_words = [clean_token(w.text) for w in sorted(acoustic.emphasised, key=lambda w: -w.emphasis)]
    sem = [w.lower() for w in semantic.emphasis_words]
    sem_tokens = {clean_token(t) for w in sem for t in w.split()}
    agreed = [w for w in acoustic_words if w in sem_tokens]
    words = agreed + [w for w in sem if w not in agreed] + [w for w in acoustic_words if w not in agreed]
    seen: list[str] = []
    for w in words:
        if w not in seen:
            seen.append(w)
    return SentenceStyle(style, float(np.clip(intensity, 0, 1)), seen[:3], "fusion")


# --------------------------------------------------------------------------- renderers


def render_tags(translation: str, st: SentenceStyle) -> str:
    """``[enthusiastic] text`` for audio-tag TTS; neutral sentences stay untagged."""
    if st.style == "neutral":
        return translation
    tag = st.style if st.intensity < 0.75 else f"very {st.style}"
    return f"[{tag}] {translation}"


@dataclass
class SpeakerProfile:
    gender: str = "male"
    name: str | None = None  # Indic Parler-TTS has named speakers, e.g. "Rohit" (hi, male)
    pitch: str = "moderate"  # low / moderate / high
    recording: str = "very clear audio with no background noise"


def render_description(st: SentenceStyle, speaker: SpeakerProfile | None = None) -> str:
    """Voice description for description-conditioned TTS (Indic Parler-TTS / Parler-TTS)."""
    sp = speaker or SpeakerProfile()
    who = sp.name or f"A {sp.gender} speaker"
    pace = {"emphatic": "slightly slow", "cautionary": "slow", "enthusiastic": "slightly fast",
            "summarising": "measured"}.get(st.style, "moderate")
    pitch = sp.pitch
    if st.style in ("enthusiastic", "questioning") and pitch == "moderate":
        pitch = "moderately high"
    expressive = "very expressive" if st.intensity >= 0.7 else "expressive" if st.intensity >= 0.4 else "slightly expressive"
    return (f"{who} with {_a(pitch)} {pitch} pitch delivers {_a(STYLE_ADJECTIVES[st.style])} "
            f"{STYLE_ADJECTIVES[st.style]} lecture in {_a(expressive)} {expressive} tone at {_a(pace)} {pace} pace, "
            f"with {sp.recording}.")


def _a(word: str) -> str:
    return "an" if word[:1].lower() in "aeiou" else "a"


def render_ssml(sentences_src: list[str], translations: list[str], styles: list[SentenceStyle],
                cfg: SSMLConfig | None = None) -> str:
    """SSML from semantic labels alone (no acoustic analysis needed)."""
    cfg = cfg or SSMLConfig()
    parts = []
    for src, tgt, st in zip(sentences_src, translations, styles):
        rate, pitch, vol = STYLE_PRESETS[st.style]
        k = 0.5 + st.intensity  # scale presets by intensity in [0.5, 1.5]
        attrs = {}
        if rate:
            attrs["rate"] = f"{rate * k:+.0f}%"
        if pitch:
            attrs["pitch"] = f"{pitch * k:+.1f}st"
        if vol:
            attrs["volume"] = f"{vol * k:+.1f}dB"
        src_tokens = src.split()
        clean_src = [clean_token(t) for t in src_tokens]
        emph = []
        for w in st.emphasis_words:
            first = clean_token(w.split()[0])
            if first in clean_src:
                j = clean_src.index(first)
                emph.append((j, "strong" if st.intensity >= 0.7 else "moderate"))
        marks = align_emphasis(src_tokens, emph, tgt)
        contour = "(0%,+0st) (75%,+0st) (100%,+3.0st)" if st.style == "questioning" else None
        parts.append(render_sentence(tgt, marks, attrs, cfg, contour))
    return wrap_speak("".join(parts), cfg)


def styles_to_json(styles: list[SentenceStyle]) -> str:
    return json.dumps([s.__dict__ for s in styles], ensure_ascii=False, indent=1)
