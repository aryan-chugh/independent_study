"""Word alignment from multilingual encoder embeddings, and monotone (crossing-free) cut points.

Used by two research studies (docs/RESEARCH_DIRECTIONS.md):

* P4: a cut in an English sentence can be a dubbing resync point only if no alignment link crosses it.
  Otherwise the target words on either side of the cut come from both sides of it in English. Reported per
  target language: the share of word gaps that are monotone cuts, the minimal monotone unit length, and the
  monotone rate at English relative-clause boundaries. The relative-clause rate tests whether Dravidian
  languages, with prenominal participial relatives, are harder to dub in small units than Indo-Aryan ones.
* P3: which target words (or word endings, i.e. clitics) English focus words ("only", "even", "also") are
  aligned to.

The aligner follows SimAlign (Jalili Sabet et al., 2020): contextual embeddings from a middle layer of a
multilingual encoder, subwords averaged to words, cosine similarity, then ArgMax (mutual best match) or IterMax
(a few rounds that let still-unaligned words find partners). No parallel training data is needed, so the same
code runs for every language the encoder covers.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def argmax_links(S: np.ndarray) -> np.ndarray:
    """Mutual best matches of a similarity matrix (bool matrix)."""
    if S.size == 0:
        return np.zeros_like(S, bool)
    fwd = np.zeros_like(S, bool)
    fwd[np.arange(S.shape[0]), S.argmax(1)] = True
    bwd = np.zeros_like(S, bool)
    bwd[S.argmax(0), np.arange(S.shape[1])] = True
    return fwd & bwd


def itermax_links(S: np.ndarray, n_iter: int = 2, alpha: float = 0.9) -> np.ndarray:
    """SimAlign IterMax: repeat ArgMax on a matrix where fully aligned pairs are removed and half-aligned discounted."""
    A = argmax_links(S)
    for _ in range(n_iter - 1):
        r = A.any(1)[:, None]
        c = A.any(0)[None, :]
        S2 = np.where(r & c, 0.0, np.where(r | c, alpha * S, S))
        S2 = np.where(A, 0.0, S2)
        new = argmax_links(S2) & ~(r & c)
        if not new.any():
            break
        A |= new
    return A


class EmbeddingAligner:
    """Contextual-embedding word aligner (SimAlign-style). ``model`` is any HF encoder covering both languages."""

    def __init__(self, model: str = "bert-base-multilingual-cased", layer: int = 8, device: str = "cpu",
                 method: str = "itermax", max_words: int = 80):
        self.model_name, self.layer, self.device, self.method, self.max_words = model, layer, device, method, max_words
        self._tok = self._enc = None

    def _load(self):
        if self._enc is None:
            from transformers import AutoModel, AutoTokenizer

            self._tok = AutoTokenizer.from_pretrained(self.model_name)
            self._enc = AutoModel.from_pretrained(self.model_name, output_hidden_states=True).to(self.device).eval()

    def embed(self, sents: list[list[str]], batch: int = 32) -> list[np.ndarray]:
        """Per-sentence (n_words, dim) arrays: layer ``self.layer``, subwords averaged per word."""
        import torch

        self._load()
        out: list[np.ndarray] = []
        for s in range(0, len(sents), batch):
            chunk = [w[: self.max_words] for w in sents[s: s + batch]]
            enc = self._tok(chunk, is_split_into_words=True, return_tensors="pt", padding=True, truncation=True,
                            max_length=256)
            with torch.no_grad():
                hs = self._enc(**{k: v.to(self.device) for k, v in enc.items()}).hidden_states[self.layer].cpu().numpy()
            for b in range(len(chunk)):
                wid = enc.word_ids(b)
                n = len(chunk[b])
                acc = np.zeros((n, hs.shape[-1]), np.float32)
                cnt = np.zeros(n, np.float32)
                for t, w in enumerate(wid):
                    if w is not None and w < n:
                        acc[w] += hs[b, t]
                        cnt[w] += 1
                keep = cnt > 0
                acc[keep] /= cnt[keep, None]
                out.append(acc)
        return out

    def align_batch(self, src: list[list[str]], tgt: list[list[str]], batch: int = 32) -> list[set[tuple[int, int]]]:
        es, et = self.embed(src, batch), self.embed(tgt, batch)
        res = []
        for a, b in zip(es, et):
            if not len(a) or not len(b):
                res.append(set())
                continue
            an = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)
            bn = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-9)
            S = an @ bn.T
            A = itermax_links(S) if self.method == "itermax" else argmax_links(S)
            res.append({(int(i), int(j)) for i, j in zip(*np.nonzero(A))})
        return res


# --------------------------------------------------------------------------- monotone cuts


def monotone_cuts(n_src: int, links: set[tuple[int, int]]) -> list[int]:
    """Source positions k (cut between word k-1 and k, 1 <= k < n_src) that no alignment link crosses.

    A cut is monotone when every target word aligned to the left part precedes every target word aligned to
    the right part. Unaligned source words do not constrain it.
    """
    if n_src < 2:
        return []
    INF = 10 ** 9
    max_left = np.full(n_src, -1)
    min_right = np.full(n_src + 1, INF)
    by_src: dict[int, list[int]] = {}
    for i, j in links:
        if 0 <= i < n_src:
            by_src.setdefault(i, []).append(j)
    run = -1
    for i in range(n_src):
        run = max(run, max(by_src.get(i, [-1])))
        max_left[i] = run
    run = INF
    for i in range(n_src - 1, -1, -1):
        run = min(run, min(by_src.get(i, [INF])))
        min_right[i] = run
    return [k for k in range(1, n_src) if max_left[k - 1] < min_right[k]]


def unit_lengths(n_src: int, cuts: list[int]) -> list[int]:
    b = [0] + sorted(cuts) + [n_src]
    return [y - x for x, y in zip(b, b[1:]) if y > x]


RELATIVIZERS = {"that", "which", "who", "whom", "whose", "where"}


@dataclass
class MonotoneStats:
    n_sent: int
    gap_monotone_share: float      # word gaps that are monotone cuts
    mean_max_unit: float           # mean over sentences of the longest minimal unit (words)
    mean_unit: float               # mean minimal unit length (words)
    fully_monotone_share: float    # sentences where every gap is a cut
    relativizer_monotone_share: float  # gaps right before that/which/who... that are cuts
    comma_monotone_share: float    # gaps right after a comma
    n_relativizer: int
    n_comma: int

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def monotone_stats(src: list[list[str]], links: list[set[tuple[int, int]]]) -> MonotoneStats:
    gaps = cuts_n = full = 0
    rel = rel_ok = com = com_ok = 0
    max_units, units = [], []
    for words, L in zip(src, links):
        n = len(words)
        if n < 2 or not L:
            continue
        cs = set(monotone_cuts(n, L))
        gaps += n - 1
        cuts_n += len(cs)
        full += len(cs) == n - 1
        u = unit_lengths(n, list(cs))
        units += u
        max_units.append(max(u))
        for k in range(1, n):
            if words[k].lower().strip(",.;:") in RELATIVIZERS:
                rel += 1
                rel_ok += k in cs
            if words[k - 1].endswith(","):
                com += 1
                com_ok += k in cs
    ns = len(max_units)
    return MonotoneStats(ns, cuts_n / max(1, gaps), float(np.mean(max_units)) if ns else float("nan"),
                         float(np.mean(units)) if units else float("nan"), full / max(1, ns),
                         rel_ok / rel if rel else float("nan"), com_ok / com if com else float("nan"), rel, com)


def gap_features(words: list[str], k: int) -> dict:
    """English-side features of the gap before word ``k``, for a monotone-cut classifier."""
    prev, nxt = words[k - 1], words[k]
    pl, nl = prev.lower().strip(",.;:?!"), nxt.lower().strip(",.;:?!")
    return {f"prev={pl}": 1.0, f"next={nl}": 1.0, "prev_punct": float(prev[-1:] in ",.;:?!"),
            "rel_pos": k / len(words), "next_relativizer": float(nl in RELATIVIZERS),
            "next_conj": float(nl in {"and", "but", "or", "so", "because", "if", "when", "while", "although"}),
            "next_prep": float(nl in {"of", "in", "on", "at", "for", "with", "to", "from", "by", "into", "about"})}
