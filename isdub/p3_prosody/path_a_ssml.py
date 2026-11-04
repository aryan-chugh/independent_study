"""P3 Path A - acoustic-driven SSML mapping.

The lecturer's measured prosody is mapped onto SSML that any standard TTS
(Google, Azure, Polly) understands:

* sentence level: ``<prosody rate pitch volume>`` from the sentence's rate,
  pitch level and loudness *relative to the speaker's own baseline*, scaled by
  a transfer gain and clamped to ranges where neural TTS stays natural;
* word level: ``<emphasis>`` (or a local ``<prosody>`` bump) on target words
  aligned to the source words the lecturer stressed;
* between sentences: ``<break>`` lengths from the lecturer's real pauses.

The hard part is the cross-lingual word alignment. Three cheap strategies are
tried in order of reliability:

1. **retained term** - code-mixed output keeps technical terms in English, so
   an emphasised "gradient" is found verbatim in the Hindi line (exact);
2. **lexicon / LLM aligner** - an optional bilingual lexicon or one LLM call
   per sentence for the remaining words;
3. **relative position** - map the word's relative position in the source to
   the nearest content word in the target (weak, but never fails).
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Callable
from xml.sax.saxutils import escape, quoteattr

from ..core.llm import LLM, parse_json
from ..core.text import script_of
from .analysis import STOPWORDS, SentenceProsody, SpeakerBaseline, clean_token

HINDI_FUNCTION_WORDS = frozenset(
    "है हैं था थे थी का की के को में से पर और या यह वह ये वो एक तो भी ही हम आप कि क्या जो इस उस "
    "ने तक लिए साथ होता होती होते हो".split()
)
_PUNCT = ".,!?;:।॥\"'()[]{}“”‘’"


def strip_punct(tok: str) -> str:
    return tok.strip(_PUNCT)


@dataclass
class EmphasisMark:
    src_word: str
    tgt_index: int
    method: str
    level: str = "moderate"


@dataclass
class SSMLConfig:
    lang: str = "hi-IN"
    dialect: str = "google"  # "google" | "azure"
    voice: str | None = None  # required by Azure, e.g. "hi-IN-MadhurNeural"
    rate_gain: float = 1.0
    pitch_gain: float = 0.7
    volume_gain: float = 0.5
    max_rate_pct: float = 15.0
    max_pitch_st: float = 3.0
    max_volume_db: float = 4.0
    strong_z: float = 1.8
    emphasis_mode: str = "tag"  # "tag" -> <emphasis>, "prosody" -> local pitch/volume bump
    min_break_ms: int = 150
    max_break_ms: int = 1200


@dataclass
class SentencePlan:
    attrs: dict[str, str]
    marks: list[EmphasisMark]
    break_ms: int
    contour: str | None = None


@dataclass
class SSMLResult:
    ssml: str
    plans: list[SentencePlan] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        return validate_ssml(self.ssml)


# --------------------------------------------------------------------------- alignment


class LLMAligner:
    """One LLM call per sentence: map source words to target token indices."""

    def __init__(self, llm: LLM):
        self.llm = llm

    def __call__(self, src_sentence: str, tgt_sentence: str, words: list[str]) -> dict[str, int]:
        toks = tgt_sentence.split()
        numbered = " ".join(f"[{i}]{t}" for i, t in enumerate(toks))
        prompt = (
            "Word alignment task. For each English word, give the index of the target-language token that "
            "carries the same meaning, or -1 if none.\n"
            f"English: {src_sentence}\nTarget tokens: {numbered}\nWords: {', '.join(words)}\n"
            'Answer as JSON object {"word": index}.'
        )
        data = parse_json(self.llm.complete(prompt, json_mode=True, max_tokens=200)[0], default={}) or {}
        out = {}
        for w, j in data.items() if isinstance(data, dict) else []:
            k = _as_index(j)
            if k is not None and 0 <= k < len(toks):
                out[str(w)] = k
        return out


def _as_index(v) -> int | None:
    """LLMs answer 3, "3", 3.0 or "3.0" for the same index; booleans and junk are rejected."""
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    try:
        f = float(str(v).strip())
    except ValueError:
        return None
    return int(f) if f.is_integer() else None


def _nearest_content(toks: list[str], j: int, used: set[int]) -> int | None:
    for d in range(len(toks)):
        for k in (j - d, j + d):
            if 0 <= k < len(toks) and k not in used:
                t = strip_punct(toks[k])
                if t and t not in HINDI_FUNCTION_WORDS and t.lower() not in STOPWORDS:
                    return k
    return None


def align_emphasis(
    src_tokens: list[str],
    emph: list[tuple[int, str]],
    target: str,
    *,
    lexicon: dict[str, list[str]] | None = None,
    aligner: Callable[[str, str, list[str]], dict[str, int]] | None = None,
) -> list[EmphasisMark]:
    """Map emphasised source tokens ``[(index, level)]`` onto target token indices."""
    target = clean_target(target)
    toks = target.split()
    if not toks:
        return []
    used: set[int] = set()
    marks: list[EmphasisMark] = []
    pending: list[tuple[int, str]] = []
    for i, level in emph:
        w = clean_token(src_tokens[i])
        hit = next((k for k, t in enumerate(toks)
                    if k not in used and script_of(t) == "latn" and clean_token(t) == w), None)
        method = "retained-term"
        if hit is None and lexicon and w in lexicon:
            variants = [v for v in lexicon[w] if v]  # an empty variant would match every token
            hit = next((k for k, t in enumerate(toks)
                        if k not in used and any(strip_punct(t).startswith(v) for v in variants)), None)
            method = "lexicon"
        if hit is None:
            pending.append((i, level))
            continue
        used.add(hit)
        marks.append(EmphasisMark(src_tokens[i], hit, method, level))
    if pending and aligner is not None:
        mapping = aligner(" ".join(src_tokens), target, [src_tokens[i] for i, _ in pending])
        by_clean = {clean_token(str(k)): v for k, v in mapping.items()}
        still = []
        for i, level in pending:
            k = mapping.get(src_tokens[i], by_clean.get(clean_token(src_tokens[i])))
            if k is not None and k not in used:
                used.add(k)
                marks.append(EmphasisMark(src_tokens[i], k, "llm", level))
            else:
                still.append((i, level))
        pending = still
    n = max(len(src_tokens) - 1, 1)
    for i, level in pending:
        k = _nearest_content(toks, round(i / n * (len(toks) - 1)), used)
        if k is not None:
            used.add(k)
            marks.append(EmphasisMark(src_tokens[i], k, "position", level))
    return sorted(marks, key=lambda m: m.tgt_index)


def align_sentences(src: list[str], tgt: list[str], *, var_per_char: float = 6.8) -> list[list[int]]:
    """Monotone sentence alignment when a translator merged or split sentences.

    Gale & Church (1993) length-based DP over 1-1, 2-1 and 1-2 beads (character
    lengths, the src->tgt length ratio estimated from the two texts themselves).
    Returns, for every translation line, the source sentence indices it renders,
    e.g. ``[[0], [1, 2], [3]]`` when lines 1 and 2 were merged.
    """
    from math import erf, log, sqrt

    if not src or not tgt:
        return [[] for _ in tgt]
    ls = [len("".join(s.split())) for s in src]
    lt = [len("".join(t.split())) for t in tgt]
    c = sum(lt) / max(sum(ls), 1)
    prior = {(1, 1): 0.89, (2, 1): 0.0445, (1, 2): 0.0445}

    def cost(l1: int, l2: int, bead: tuple[int, int]) -> float:
        delta = (l2 - l1 * c) / sqrt(max(l1, 1) * var_per_char * c)
        p = max(2 * (1 - 0.5 * (1 + erf(abs(delta) / sqrt(2)))), 1e-12)
        return -log(prior[bead]) - log(p)

    n, m = len(src), len(tgt)
    INF = float("inf")
    D = [[INF] * (m + 1) for _ in range(n + 1)]
    back: dict[tuple[int, int], tuple[int, int]] = {}
    D[0][0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            if D[i][j] == INF:
                continue
            for di, dj in prior:
                a, b = i + di, j + dj
                if a <= n and b <= m:
                    v = D[i][j] + cost(sum(ls[i:a]), sum(lt[j:b]), (di, dj))
                    if v < D[a][b]:
                        D[a][b], back[(a, b)] = v, (i, j)
    if D[n][m] == INF:  # counts too far apart for 2-1/1-2 beads: fall back to proportional mapping
        return [[min(n - 1, int(j * n / m))] for j in range(m)]
    out: list[list[int]] = [[] for _ in range(m)]
    a, b = n, m
    while (a, b) != (0, 0):
        i, j = back[(a, b)]
        for k in range(j, b):
            out[k] = list(range(i, a))
        a, b = i, j
    return out


# --------------------------------------------------------------------------- rendering


def _clamp(v: float, lim: float) -> float:
    return max(-lim, min(lim, v))


def _fmt(v: float, unit: str) -> str:
    return f"{v:+.0f}{unit}" if unit in ("%",) else f"{v:+.1f}{unit}"


def prosody_attrs(s: SentenceProsody, base: SpeakerBaseline, cfg: SSMLConfig) -> dict[str, str]:
    """Sentence ``<prosody>`` attributes relative to the speaker's baseline."""
    attrs: dict[str, str] = {}
    rate = _clamp(cfg.rate_gain * (s.rate_syl_s / max(base.rate_syl_s, 1e-3) - 1) * 100, cfg.max_rate_pct)
    pitch = _clamp(cfg.pitch_gain * s.pitch_mean_st, cfg.max_pitch_st)
    vol = _clamp(cfg.volume_gain * (s.energy_db - base.energy_db), cfg.max_volume_db)
    if abs(rate) >= 3:
        attrs["rate"] = _fmt(rate, "%")
    if abs(pitch) >= 0.3:
        attrs["pitch"] = _fmt(pitch, "st")
    if abs(vol) >= 0.5:
        attrs["volume"] = _fmt(vol, "dB")
    if cfg.dialect == "azure" and base.pitch_range_st > 0:
        rng = _clamp((s.pitch_range_st / base.pitch_range_st - 1) * 100, 50)
        if abs(rng) >= 10:
            attrs["range"] = _fmt(rng, "%")
    return attrs


# Code points XML 1.0 forbids (\x00, \x0c, \x1b ... leak in from PDF/OCR text); one of them
# makes the whole SSML document unparseable. They become spaces, everywhere a target line is
# tokenised, so token indices from alignment and rendering always agree.
_XML_INVALID = dict.fromkeys([*(c for c in range(0x20) if c not in (0x09, 0x0A, 0x0D)), 0xFFFE, 0xFFFF], " ")


def clean_target(text: str) -> str:
    return text.translate(_XML_INVALID)


def xml_text(text: str) -> str:
    """Escape for XML character data after removing forbidden code points."""
    return escape(clean_target(text))


def render_sentence(target: str, marks: list[EmphasisMark], attrs: dict[str, str], cfg: SSMLConfig,
                    contour: str | None = None) -> str:
    toks = clean_target(target).split()
    by_idx = {m.tgt_index: m for m in marks}
    out = []
    for k, t in enumerate(toks):
        et = xml_text(t)
        m = by_idx.get(k)
        if m is None:
            out.append(et)
        elif cfg.emphasis_mode == "tag":
            out.append(f'<emphasis level="{m.level}">{et}</emphasis>')
        else:
            bump = "+2.0st" if m.level == "strong" else "+1.0st"
            out.append(f'<prosody pitch="{bump}" volume="+2.0dB">{et}</prosody>')
    body = " ".join(out)
    if contour and cfg.dialect == "azure":
        attrs = {**attrs, "contour": contour}
    if attrs:
        a = " ".join(f"{k}={quoteattr(v)}" for k, v in attrs.items())
        body = f"<prosody {a}>{body}</prosody>"
    return f"<s>{body}</s>"


def wrap_speak(inner: str, cfg: SSMLConfig) -> str:
    # quoteattr, not escape: a voice name or language tag containing a quote would
    # otherwise end the attribute early and break the document.
    if cfg.dialect == "azure":
        voice = cfg.voice or "hi-IN-MadhurNeural"
        inner = f"<voice name={quoteattr(voice)}>{inner}</voice>"
        return (f'<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" '
                f"xml:lang={quoteattr(cfg.lang)}>{inner}</speak>")
    return f"<speak xml:lang={quoteattr(cfg.lang)}>{inner}</speak>"


def validate_ssml(ssml: str) -> bool:
    try:
        ET.fromstring(ssml)
        return True
    except ET.ParseError:
        return False


def emphasis_levels(s: SentenceProsody, cfg: SSMLConfig) -> list[tuple[int, str]]:
    """``[(token index within sentence, level)]`` for the sentence's emphasised words."""
    return [(j, "strong" if w.emphasis >= cfg.strong_z else "moderate")
            for j, w in enumerate(s.words) if w.emphasised]


def build_ssml(
    sentences: list[SentenceProsody],
    translations: list[str],
    baseline: SpeakerBaseline,
    cfg: SSMLConfig | None = None,
    *,
    lexicon: dict[str, list[str]] | None = None,
    aligner: Callable[[str, str, list[str]], dict[str, int]] | None = None,
) -> SSMLResult:
    """Full SSML document for a list of source sentences and their translations (1:1)."""
    cfg = cfg or SSMLConfig()
    if len(sentences) != len(translations):
        raise ValueError(f"{len(sentences)} sentences but {len(translations)} translations")
    parts, plans = [], []
    for s, tgt in zip(sentences, translations):
        src_tokens = [w.text for w in s.words]
        marks = align_emphasis(src_tokens, emphasis_levels(s, cfg), tgt, lexicon=lexicon, aligner=aligner)
        attrs = prosody_attrs(s, baseline, cfg)
        contour = None
        if s.rising:
            rise = min(s.final_slope_st_s * 0.3, 4.0)
            contour = f"(0%,+0st) (75%,+0st) (100%,+{rise:.1f}st)"
        brk = int(min(max(s.pause_after * 1000, cfg.min_break_ms), cfg.max_break_ms)) if s.pause_after > 0 else 0
        parts.append(render_sentence(tgt, marks, attrs, cfg, contour))
        if brk:
            parts.append(f'<break time="{brk}ms"/>')
        plans.append(SentencePlan(attrs, marks, brk, contour))
    return SSMLResult(wrap_speak("".join(parts), cfg), plans)
