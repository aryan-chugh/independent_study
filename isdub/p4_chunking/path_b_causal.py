"""Path B - causal predictive chunking with a tiny language model.

A causal LM reads the *unpunctuated*, lowercased ASR stream. After each word
we ask: how likely is the next token a sentence terminator (".", "?", "!",
newline)? That probability is a semantic-completion score that needs no
punctuation from the ASR and no parser.

Because the model is causal, one forward pass over a window yields the score
at every position, each computed from the past only. Running it in sliding
windows is therefore exactly equivalent to streaming, at a fraction of the
cost of re-running the model word by word. distilgpt2 (82M) scores a
1 000-word transcript in ~8 s on a 4-core laptop CPU (each token is seen
twice with 50 % window overlap); SmolLM2-135M is a stronger drop-in.

Two decoders turn scores into chunks:

* :func:`threshold_chunk` - streaming: once a chunk is ``min_dur`` long, cut at
  the first word whose score exceeds ``theta``; at ``max_dur``, cut at the
  best-scoring word seen.
* "B+DP" - feed ``-log p`` as the boundary cost into :func:`dp.segment_dp`
  (same objective as Path A, with the LM replacing the parser).

:func:`heuristic_boundary_probs` is a model-free fallback (pause length plus
discourse-marker cues) so the pipeline still runs without HF models.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from isdub.core.types import Word

from ..core.device import default_device
from .common import chunk_duration, clean_word, normalise_bounds, pauses_after, repair_timestamps
from .dp import segment_dp

TERMINATORS = [".", "?", "!", "\n", "\n\n", " .", "...", ".\n"]


class CausalBoundaryLM:
    def __init__(self, model_name: str = "distilgpt2", window: int = 256, stride: int = 128, device: str | None = None):
        if stride > window:
            raise ValueError("stride must be <= window")
        device = device or default_device()
        self.model_name, self.window, self.stride, self.device = model_name, window, stride, device
        self.tok, self.model = _load(model_name, device)
        ids = set()
        for t in TERMINATORS:
            enc = self.tok.encode(t, add_special_tokens=False)
            if len(enc) == 1:
                ids.add(enc[0])
        if not ids:
            raise RuntimeError(f"{model_name}: no single-token sentence terminators in vocabulary")
        self.term_ids = sorted(ids)
        self.bos = self.tok.bos_token_id if self.tok.bos_token_id is not None else self.tok.eos_token_id

    def boundary_probs(self, words: list[str]) -> np.ndarray:
        """P(sentence ends after word i | words[:i+1]) for every word."""
        import torch

        ids: list[int] = [self.bos] if self.bos is not None else []
        last_pos: list[int] = []
        for k, w in enumerate(words):
            w = clean_word(w) or w.lower()
            ids.extend(self.tok.encode((" " if k or self.bos is not None else "") + w, add_special_tokens=False))
            last_pos.append(len(ids) - 1)
        L = len(ids)
        logp_end = np.full(L, -np.inf)
        term = torch.tensor(self.term_ids)
        s = 0
        with torch.inference_mode():
            while True:
                chunk = torch.tensor([ids[s : s + self.window]], device=self.device)
                logits = self.model(chunk).logits[0].float()
                lp = torch.log_softmax(logits, dim=-1)[:, term]
                lp = torch.logsumexp(lp, dim=-1).cpu().numpy()
                ctx = 0 if s == 0 else self.window - self.stride
                logp_end[s + ctx : s + len(lp)] = lp[ctx:]
                if s + self.window >= L:
                    break
                s += self.stride
        return np.exp(logp_end[last_pos])


@lru_cache(maxsize=2)
def _load(model_name: str, device: str):
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as e:  # pragma: no cover
        raise ImportError("Path B needs transformers + torch: pip install 'isdub[lm]'") from e
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name).to(device).eval()
    return tok, model


_STARTERS = {"so", "now", "then", "next", "let", "today", "in", "this", "these", "the", "we", "if", "for", "thank",
             "because", "before", "similarly", "therefore", "suppose", "consider", "why", "what", "notice", "you",
             "at", "on", "a", "it", "there", "when", "taking", "good"}
_FUNCTION = {"the", "a", "an", "of", "to", "and", "or", "in", "on", "at", "for", "with", "by", "from", "is", "are",
             "was", "be", "that", "which", "this", "these", "its", "their", "our", "we", "um", "uh", "so", "as",
             "into", "about", "than", "very", "will", "can", "must", "has", "have", "not", "no", "each", "any", "all"}


def heuristic_boundary_probs(words: list[Word]) -> np.ndarray:
    """Model-free completion score: long pause, content-word ending, sentence-starter next."""
    p = pauses_after(repair_timestamps(words))
    toks = [clean_word(w.text) for w in words]
    z = np.empty(len(words))
    for i, t in enumerate(toks):
        nxt = toks[i + 1] if i + 1 < len(toks) else ""
        z[i] = (-3.0 + 4.0 * min(p[i], 1.5) + 1.0 * (nxt in _STARTERS) - 2.5 * (t in _FUNCTION)
                - 2.0 * (nxt in {"um", "uh"}))
    return 1.0 / (1.0 + np.exp(-z))


def fuse_with_pauses(probs: np.ndarray, words: list[Word], w_pause: float = 3.0, cap: float = 1.5) -> np.ndarray:
    """Late fusion in logit space: LM completion score + acoustic pause evidence.

    The LM sees no timing and the pause sees no language; adding their logits
    is the cheapest way to let each veto the other's false positives.
    """
    p = np.clip(probs, 1e-6, 1 - 1e-6)
    z = np.log(p / (1 - p)) + w_pause * np.minimum(pauses_after(repair_timestamps(words)), cap)
    return 1.0 / (1.0 + np.exp(-z))


def threshold_chunk(words: list[Word], probs: np.ndarray, *, theta: float = 0.3, min_dur: float = 20.0,
                    max_dur: float = 45.0) -> list[int]:
    """Streaming decoder: cut at the first confident word once ``min_dur`` is reached.

    When ``max_dur`` would be exceeded first, cut at the best-scoring word seen in
    the window, or, if no word got past ``min_dur`` (a long gap follows), right
    before the overflow. Scanning restarts after every cut, so words between a
    forced cut and the overflow point are considered for the next chunk.
    """
    n = len(words)
    if n == 0:
        return []
    words = repair_timestamps(words)
    bounds, s = [], 0
    while s < n - 1:
        cut, best_i, best_p, last_fit, overflow = None, None, -1.0, s, False
        for i in range(s, n - 1):
            d = chunk_duration(words, s, i)
            if d > max_dur:
                overflow = True
                break
            last_fit = i
            if d >= min_dur:
                if probs[i] > theta:
                    cut = i
                    break
                if probs[i] > best_p:
                    best_i, best_p = i, probs[i]
        if cut is None:
            if not overflow and chunk_duration(words, s, n - 1) <= max_dur:
                break  # end of stream: the tail fits
            cut = best_i if best_i is not None else last_fit
        bounds.append(cut)
        s = cut + 1
    return normalise_bounds(bounds, n)


def lm_dp_chunk(words: list[Word], probs: np.ndarray, *, target: float = 30.0, min_dur: float = 8.0,
                max_dur: float = 45.0, w_syn: float = 1.0, w_pause: float = 0.05, w_dur: float = 1.0,
                min_prob: float = 1e-3) -> list[int]:
    """B+DP: -log P(end) as the boundary cost of the Path A objective."""
    words = repair_timestamps(words)
    pz = pauses_after(words)
    cands = np.flatnonzero(probs[:-1] >= min_prob)
    cost = w_syn * -np.log(np.clip(probs, 1e-9, 1.0)) + w_pause / (np.minimum(pz, 5.0) + 0.05)
    return segment_dp(words, cands, cost, target=target, min_dur=min_dur, max_dur=max_dur, w_dur=w_dur)


def detected_ends(probs: np.ndarray, theta: float = 0.3) -> list[int]:
    return [int(i) for i in np.flatnonzero(probs > theta)]
