"""Synthetic lecture speech with *known* prosody, for tests and ``--synthetic`` runs.

Speech is a harmonic source (F0 contour -> phase) shaped by a fixed
three-formant envelope and per-word amplitude envelopes. Every emphasised word
gets a +5 st pitch bump, +6 dB and 35% lengthening; questions end with a rise;
every sentence has a gentle declination. Three renditions are produced:

* ``source``     - the "English lecturer";
* ``flat``       - a monotone TTS dub of the translations (the failure P3 describes);
* ``expressive`` - a dub that reproduces declination, rises and stress on the
                   aligned target words (what a good P3 path should achieve).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.text import count_syllables, english_syllables
from ..core.types import Word


@dataclass
class SynthSentence:
    text: str
    emph: list[int]
    translation: str
    tgt_emph: list[int]
    style: str
    question: bool = False

    @property
    def words(self) -> list[str]:
        return self.text.split()


SENTENCES = [
    SynthSentence("Today we will study gradient descent.", [4], "आज हम gradient descent पढ़ेंगे।", [2], "explanatory"),
    SynthSentence("The learning rate is extremely important.", [4], "learning rate बेहद ज़रूरी है।", [2], "emphatic"),
    SynthSentence("Can you see why the loss decreases?", [5], "क्या आप देख सकते हैं कि loss क्यों कम होता है?", [6],
                  "questioning", question=True),
    SynthSentence("This simple update converges to a minimum.", [6], "यह simple update एक minimum तक converge करता है।", [4],
                  "summarising"),
]

# What a well-behaved LLM would answer for SENTENCES (used with ScriptedLLM).
CANNED_STYLES = {
    "items": [
        {"i": 0, "style": "explanatory", "intensity": 0.5, "emphasis_words": ["gradient descent"]},
        {"i": 1, "style": "emphatic", "intensity": 0.85, "emphasis_words": ["extremely", "important"]},
        {"i": 2, "style": "questioning", "intensity": 0.6, "emphasis_words": ["loss"]},
        {"i": 3, "style": "summarising", "intensity": 0.4, "emphasis_words": ["minimum", "hallucinated"]},
    ]
}
LEXICON = {"extremely": ["बेहद"], "important": ["ज़रूरी", "महत्वपूर्ण"], "decreases": ["कम"]}


@dataclass
class Rendition:
    y: np.ndarray
    words: list[Word]
    spans: list[tuple[float, float]]
    emph_global: list[int] = field(default_factory=list)
    # Per-sample ground truth: the F0 actually synthesised (Hz) and where the voice is on.
    f0_true: np.ndarray | None = None
    voiced_true: np.ndarray | None = None

    def truth_on_grid(self, sr: int, hop_s: float, n: int) -> tuple[np.ndarray, np.ndarray]:
        """(F0 Hz, voiced bool) sampled at frame centres ``k * hop_s`` for ``n`` frames."""
        idx = np.minimum((np.arange(n) * hop_s * sr).astype(int), len(self.f0_true) - 1)
        return self.f0_true[idx], self.voiced_true[idx]


@dataclass
class SyntheticP3:
    sr: int
    sentences: list[SynthSentence]
    source: Rendition
    flat: Rendition
    expressive: Rendition

    @property
    def translations(self) -> list[str]:
        return [s.translation for s in self.sentences]

    @property
    def pairs(self) -> list[tuple[tuple[float, float], tuple[float, float]]]:
        return list(zip(self.source.spans, self.expressive.spans))


def _formant_gain(f: np.ndarray) -> np.ndarray:
    g = 0.15 * np.ones_like(f)
    for F, bw, a in ((500, 180, 1.0), (1500, 250, 0.6), (2500, 300, 0.35)):
        g += a * np.exp(-(((f - F) / bw) ** 2))
    return g


def _render(
    sents: list[list[str]],
    emph: list[list[int]],
    questions: list[bool],
    sr: int,
    rng: np.random.Generator,
    *,
    lang: str,
    flat: bool = False,
    base_f0: float = 120.0,
    sentence_gap: float = 0.45,
    emph_st: float = 5.0,
    emph_gain: float = 2.0,
    emph_stretch: float = 1.35,
    rate: float = 1.0,
    drop_fundamental: bool = False,
    level_jitter_db: float = 0.0,
    invert: bool = False,
) -> Rendition:
    """``rate`` > 1 speaks faster (uniform time compression of every word and pause);
    ``drop_fundamental`` removes harmonic 1 (a classic octave-error trap for F0 trackers);
    ``level_jitter_db`` gives every word a random loudness offset (natural, non-emphatic variation);
    ``invert`` mirrors the pitch contour (rising declination, stress as dips): the shape opposite."""
    word_gap = 0.05 / rate
    sentence_gap = sentence_gap / rate
    plan = []  # (sentence index, word index, text, start, end, emphasised)
    t = 0.2
    spans = []
    for si, words in enumerate(sents):
        s0 = t
        for wi, w in enumerate(words):
            syl = english_syllables(w) if lang == "en" else count_syllables(w, lang)
            dur = (0.17 * max(syl, 1) + 0.06) / rate
            is_e = wi in emph[si]
            if is_e and not flat:
                dur *= emph_stretch
            plan.append((si, wi, w, t, t + dur, is_e))
            t += dur + word_gap
        spans.append((s0, t - word_gap))
        t += sentence_gap
    n = int((t + 0.2) * sr)
    st = np.zeros(n)
    amp = np.zeros(n)
    for si, (a, b) in enumerate(spans):
        i0, i1 = int(a * sr), int(b * sr)
        if not flat:
            st[i0:i1] += np.linspace(1.0, -1.5, i1 - i0)  # declination
    for si, wi, w, a, b, is_e in plan:
        i0, i1 = int(a * sr), int(b * sr)
        L = i1 - i0
        env = np.hanning(L) ** 0.3
        level = 0.18 * 10 ** (rng.normal(0, level_jitter_db) / 20) if level_jitter_db else 0.18
        if not flat:
            st[i0:i1] += rng.normal(0, 0.4)  # word-level micro-intonation
            if is_e:
                st[i0:i1] += emph_st * np.hanning(L)
                level *= emph_gain
            if questions[si] and wi == len(sents[si]) - 1:
                st[i0:i1] += np.linspace(0, 6.0, L)
        amp[i0:i1] = level * env
    if invert:
        st = -st
    f0 = base_f0 * 2 ** (st / 12)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    y = np.zeros(n)
    for k in range(2 if drop_fundamental else 1, 40):
        fk = k * f0
        g = _formant_gain(fk) / k * (fk < sr / 2 - 200)
        y += g * np.sin(k * phase)
    y = y / (np.abs(y).max() + 1e-9) * amp / 0.36
    y += rng.normal(0, 1e-3, n)
    words = [Word(w, a, b) for _, _, w, a, b, _ in plan]
    emph_global = [k for k, p in enumerate(plan) if p[5]]
    # Voiced truth: where the word envelope is non-negligible (the Hann^0.3 edges are near silent).
    voiced = amp > 0.05 * amp.max() if amp.max() > 0 else amp > 0
    return Rendition(y.astype(np.float32), words, spans, emph_global, f0_true=f0, voiced_true=voiced)


def make_synthetic(sr: int = 16000, seed: int = 0, sentences: list[SynthSentence] | None = None) -> SyntheticP3:
    sentences = sentences or SENTENCES
    rng = np.random.default_rng(seed)
    src = _render([s.words for s in sentences], [s.emph for s in sentences], [s.question for s in sentences],
                  sr, rng, lang="en")
    tgt_words = [s.translation.split() for s in sentences]
    tgt_emph = [s.tgt_emph for s in sentences]
    qs = [s.question for s in sentences]
    flat = _render(tgt_words, tgt_emph, qs, sr, np.random.default_rng(seed + 1), lang="hi", flat=True, base_f0=110)
    expr = _render(tgt_words, tgt_emph, qs, sr, np.random.default_rng(seed + 2), lang="hi", base_f0=110)
    return SyntheticP3(sr, sentences, src, flat, expr)
