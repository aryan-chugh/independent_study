"""Synthetic lecture with realistic timing *and* realistic ASR punctuation errors.

Built to trap each naive strategy:

* hesitation pauses (0.7-1.6 s, often with "um"/"uh") inside sentences, longer
  than many sentence-final pauses -> silence-only chunking cuts clauses;
* fast sentence transitions (0.1-0.25 s) -> pause-only methods miss real ends;
* ASR punctuation noise: ~15 % of full stops dropped and a full stop inserted
  at ~40 % of hesitations, as Whisper does -> the punctuation-trusting
  production baseline inherits ASR mistakes.

Gold sentence ends come from the clean text, so every path is scored against
the truth rather than against the ASR.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from isdub.core.text import english_syllables
from isdub.core.types import Word

from .common import clean_word

DATA = os.path.join(os.path.dirname(__file__), "data", "lecture_transcript.txt")
_HESITATE_AFTER = {"the", "of", "a", "to", "and", "is", "that", "at", "we", "this", "in", "on", "by"}


@dataclass
class SyntheticLecture:
    gold_words: list[Word]   # true punctuation
    asr_words: list[Word]    # same timing, noisy ASR punctuation
    gold_ends: list[int]

    @property
    def gold_text(self) -> str:
        return " ".join(w.text for w in self.gold_words)


def load_sentences(path: str = DATA) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


def synthesize(
    sentences: list[str] | None = None,
    *,
    seed: int = 0,
    syl_rate: float = 4.6,
    hesitation_prob: float = 0.35,
    filler_prob: float = 0.5,
    fast_transition_prob: float = 0.15,
    drop_period_prob: float = 0.15,
    spurious_period_prob: float = 0.4,
) -> SyntheticLecture:
    rng = np.random.default_rng(seed)
    sentences = sentences or load_sentences()
    gold: list[Word] = []
    asr_text: list[str] = []
    gold_ends: list[int] = []
    t = 0.5
    for sent in sentences:
        toks = sent.split()
        hes_at = -1
        if len(toks) >= 8 and rng.random() < hesitation_prob:
            options = [k for k in range(2, len(toks) - 3) if clean_word(toks[k]) in _HESITATE_AFTER]
            if options:
                hes_at = int(rng.choice(options))
        for k, tok in enumerate(toks):
            dur = english_syllables(clean_word(tok) or "a") / syl_rate * rng.uniform(0.85, 1.2) + 0.04
            gold.append(Word(tok, round(t, 3), round(t + dur, 3)))
            asr_text.append(tok)
            t += dur
            last = k == len(toks) - 1
            if last:
                gold_ends.append(len(gold) - 1)
                fast = rng.random() < fast_transition_prob
                t += rng.uniform(0.1, 0.25) if fast else rng.uniform(0.35, 1.0)
                if rng.random() < drop_period_prob:
                    asr_text[-1] = tok.rstrip(".?!")
            elif k == hes_at:
                t += rng.uniform(0.7, 1.6)
                if rng.random() < spurious_period_prob:
                    asr_text[-1] = tok.rstrip(",") + "."
                if rng.random() < filler_prob:
                    f = str(rng.choice(["um", "uh", "so"]))
                    d = rng.uniform(0.25, 0.45)
                    gold.append(Word(f, round(t, 3), round(t + d, 3)))
                    asr_text.append(f)
                    t += d + rng.uniform(0.15, 0.4)
            elif tok.endswith((",", ";")):
                t += rng.uniform(0.18, 0.4)
            else:
                t += rng.uniform(0.02, 0.1)
    asr = [Word(txt, w.start, w.end) for txt, w in zip(asr_text, gold)]
    return SyntheticLecture(gold, asr, gold_ends)
