"""Path C - Segment-any-Text (SaT) boundary probabilities in the DP.

SaT (Frohmann et al., EMNLP 2024; ``wtpsplit``) is a sentence segmenter trained to
work without punctuation or casing, on 85 languages. Its ``-sm`` checkpoints were
trained on a mixture of clean and corrupted text, which is what an ASR stream looks
like. It predicts, for every character, the probability that a sentence ends there.

This path maps those character probabilities onto words (the maximum over a word's
last character and the space after it), optionally fuses them with pause evidence
(:func:`path_b_causal.fuse_with_pauses`), and decodes with the same DP objective as
Paths A and B, so the only thing that changes between paths is the boundary score.

The survey's recommendation 1 for P4. The model needs ``pip install wtpsplit``;
``sat-3l-sm`` runs on a CPU, ``sat-12l-sm`` is the stronger model.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from isdub.core.types import Word

from .common import clean_word


def word_char_spans(tokens: list[str]) -> tuple[str, list[tuple[int, int]]]:
    """Join tokens with single spaces; return the text and each token's [start, end) span."""
    spans, pos = [], 0
    for t in tokens:
        spans.append((pos, pos + len(t)))
        pos += len(t) + 1
    return " ".join(tokens), spans


def char_to_word_probs(char_probs: np.ndarray, spans: list[tuple[int, int]]) -> np.ndarray:
    """P(sentence ends after word i): max over the word's last character and the following space.

    SaT may put the boundary mass on either; empty tokens get 0.
    """
    n = len(char_probs)
    out = np.zeros(len(spans))
    for i, (s, e) in enumerate(spans):
        if e <= s:
            continue
        hi = min(e + 1, n)
        out[i] = float(np.max(char_probs[e - 1 : hi])) if e - 1 < n else 0.0
    return out


class SaTBoundary:
    """Word-level sentence-end probabilities from a SaT model."""

    def __init__(self, model: str = "sat-3l-sm", device: str | None = None, strip_punct: bool = True):
        self.model_name, self.strip_punct = model, strip_punct
        self.sat = _load(model, device or "cpu")

    def boundary_probs(self, words: list[str]) -> np.ndarray:
        toks = [(clean_word(w) or w.lower()) if self.strip_punct else w for w in words]
        text, spans = word_char_spans(toks)
        probs = np.asarray(self.sat.predict_proba(text), dtype=float).reshape(-1)
        return char_to_word_probs(probs, spans)


@lru_cache(maxsize=2)
def _load(model: str, device: str):
    try:
        from wtpsplit import SaT
    except ImportError as e:  # pragma: no cover
        raise ImportError("Path C needs wtpsplit: pip install wtpsplit") from e
    sat = SaT(model)
    if device != "cpu":
        try:
            sat.half().to(device)
        except Exception:  # noqa: BLE001 - ONNX builds have no .to(); stay on CPU
            pass
    return sat


def sat_words(words: list[Word], model: SaTBoundary) -> np.ndarray:
    return model.boundary_probs([w.text for w in words])
