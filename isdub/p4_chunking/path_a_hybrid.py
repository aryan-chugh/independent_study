"""Path A - NLP-acoustic hybrid: pauses propose, the dependency parser disposes.

1. Candidate cuts are inter-word pauses >= ``min_pause`` (from word
   timestamps, optionally confirmed by a VAD over the audio, which catches
   ASR timestamp drift).
2. Each candidate gets a syntactic cost from one spaCy dependency parse of
   the whole transcript: the number of dependency arcs crossing it. Zero
   means the left side is grammatically closed. With ``strict=True``,
   crossing candidates are refused outright unless no feasible segmentation
   exists (then the DP relaxes, exactly the "unless forced by max duration"
   rule).
3. Cuts after a closed-class word (determiner, preposition, conjunction,
   possessive; fillers are skipped over) are penalised. This is
   what stops spurious ASR full stops at hesitations ("we compute the. um
   bending moment") from looking like clause ends to the parser.
   Chunks without any subject-verb clause are penalised too (fragment check).
4. :func:`dp.segment_dp` picks the globally optimal cut set.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from isdub.core.types import Segment, Word

from .common import SyntaxFeatures, pauses_after, repair_timestamps, syntax_features
from .dp import segment_dp


@dataclass
class HybridConfig:
    target: float = 30.0
    min_dur: float = 8.0
    max_dur: float = 45.0
    min_pause: float = 0.25
    w_dur: float = 1.0
    w_syn: float = 2.0
    w_pause: float = 0.05
    w_fragment: float = 2.0
    w_dangling: float = 4.0
    strict: bool = False
    strip_punct: bool = False   # parse the words without ASR punctuation


def confirm_pauses_with_vad(words: list[Word], speech: list[Segment], tol: float = 0.05) -> np.ndarray:
    """Pause after each word measured on the VAD's silence map instead of ASR timestamps.

    The silence after word i is the overlap of [end_i - tol, start_{i+1} + tol]
    with VAD non-speech; ASR word ends often bleed into pauses by 100-200 ms.
    """
    p = np.zeros(len(words))
    for i in range(len(words) - 1):
        a, b = words[i].end - tol, words[i + 1].start + tol
        speech_in = sum(max(0.0, min(b, s.end) - max(a, s.start)) for s in speech if s.end > a and s.start < b)
        p[i] = max(0.0, (b - a) - speech_in)
    p[-1] = np.inf
    return p


def hybrid_chunk(
    words: list[Word],
    cfg: HybridConfig | None = None,
    *,
    syntax: SyntaxFeatures | None = None,
    pauses: np.ndarray | None = None,
    nlp=None,
) -> tuple[list[int], dict]:
    cfg = cfg or HybridConfig()
    if not words:
        return [], {"n_candidates": 0, "crossing_at_cuts": 0}
    words = repair_timestamps(words)
    syn = syntax or syntax_features(words, strip_punct=cfg.strip_punct, nlp=nlp)
    pz = pauses_after(words) if pauses is None else pauses
    cands = np.flatnonzero(pz[:-1] >= cfg.min_pause)
    if cfg.strict:
        clean = cands[(syn.crossing[cands] == 0) & ~syn.dangling[cands]]
        cands = clean if len(clean) else cands
    cost = (cfg.w_syn * syn.crossing + cfg.w_dangling * syn.dangling
            + cfg.w_pause / (np.minimum(pz, 5.0) + 0.05))

    clause_cum = np.concatenate([[0], np.cumsum(syn.has_clause)])

    def chunk_cost(starts: np.ndarray, e: int) -> np.ndarray:
        return cfg.w_fragment * ((clause_cum[e + 1] - clause_cum[starts]) == 0)

    bounds = segment_dp(words, cands, cost, target=cfg.target, min_dur=cfg.min_dur, max_dur=cfg.max_dur,
                        w_dur=cfg.w_dur, chunk_cost=chunk_cost)
    info = {"n_candidates": int(len(cands)),
            "crossing_at_cuts": int(sum(syn.crossing[b] for b in bounds[:-1]))}
    return bounds, info
