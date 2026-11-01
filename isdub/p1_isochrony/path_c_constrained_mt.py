"""Path C - duration-constrained machine translation (isometric MT).

Fix the problem upstream: ask the translator for a sentence that *speaks* in
the time the source sentence occupied. Spoken length is predicted from
syllables (:func:`isdub.core.text.estimate_duration`) or, better, from a
caller-supplied ``duration_fn`` that runs the real TTS voice.

Strategies
----------
* ``prompt``       – one call; the syllable budget is stated in the prompt.
* ``nbest-rerank`` – verbosity-controlled variants (short / normal / long, as in
                     isometric MT, Lakew et al. 2022) plus temperature samples,
                     reranked by ``|dur/target - 1| + λ (1 - fidelity/100)``.
* ``iterative``    – translate, measure, ask for an X % shorter/longer rewrite;
                     stop inside tolerance or after ``max_rounds``.

Fidelity is chrF++ against a reference (an unconstrained translation by
default), which keeps the reranker from rewarding short but wrong output.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from ..core.llm import LANG_NAMES, LLM
from ..core.text import DEFAULT_SYL_RATE, chrf, estimate_duration

STRATEGIES = ("prompt", "nbest-rerank", "iterative")

_SYSTEM = ("You are a subtitle and dubbing translator for Indian university lectures. "
           "You write natural spoken {lang}, keeping common English technical terms in Latin script. "
           "Reply with the translation only.")


@dataclass
class ConstrainedResult:
    source: str
    text: str
    target_s: float
    pred_s: float
    strategy: str
    fidelity: float | None = None
    rounds: int = 1
    candidates: list[tuple[str, float, float]] = field(default_factory=list)  # (text, pred_s, score)

    @property
    def ratio(self) -> float:
        return self.pred_s / self.target_s if self.target_s > 0 else float("inf")


class DurationConstrainedTranslator:
    def __init__(
        self,
        llm: LLM,
        *,
        tgt: str = "hi",
        keep_terms: list[str] | None = None,
        duration_fn: Callable[[str], float] | None = None,
        syl_rate: float | None = None,
        lam: float = 0.5,
        tolerance: float = 0.10,
        n_samples: int = 3,
        max_rounds: int = 3,
    ):
        self.llm = llm
        self.tgt = tgt
        self.keep_terms = keep_terms or []
        self.syl_rate = syl_rate or DEFAULT_SYL_RATE.get(tgt, 5.5)
        self.duration_fn = duration_fn or (lambda s: estimate_duration(s, tgt, self.syl_rate))
        self.lam = lam
        self.tolerance = tolerance
        self.n_samples = n_samples
        self.max_rounds = max_rounds
        self.system = _SYSTEM.format(lang=LANG_NAMES.get(tgt, tgt))

    # ------------------------------------------------------------------ prompts

    def _terms_clause(self) -> str:
        return (" Keep these terms exactly, in Latin script: " + ", ".join(self.keep_terms) + ".") if self.keep_terms else ""

    def _budget(self, target_s: float) -> int:
        return max(1, round(target_s * self.syl_rate))

    def unconstrained(self, src: str) -> str:
        p = f"Translate into {LANG_NAMES.get(self.tgt, self.tgt)}.{self._terms_clause()}\n\nText: {src}"
        return self._clean(self.llm.complete(p, system=self.system)[0])

    def _prompt_budgeted(self, src: str, target_s: float, verbosity: str | None = None,
                         temperature: float = 0.0, n: int = 1) -> list[str]:
        syl = self._budget(target_s)
        v = {"short": " Be concise: prefer the shortest natural phrasing.",
             "long": " Be explicit and complete: prefer fuller phrasing.",
             "normal": ""}.get(verbosity or "normal", "")
        p = (f"Translate into spoken {LANG_NAMES.get(self.tgt, self.tgt)} so it can be said in about "
             f"{target_s:.1f} seconds, i.e. about {syl} syllables (within 10%).{v}{self._terms_clause()}\n\n"
             f"Text: {src}")
        return [self._clean(o) for o in self.llm.complete(p, system=self.system, temperature=temperature, n=n)]

    def _rewrite(self, src: str, current: str, pred_s: float, target_s: float) -> str:
        pct = abs(round(100 * (1 - target_s / pred_s))) if pred_s > 0 else 0
        direction = "shorter" if pred_s > target_s else "longer"
        p = (f"English: {src}\nCurrent translation: {current}\n\n"
             f"Spoken aloud this takes about {pred_s:.1f} s but must fit {target_s:.1f} s. "
             f"Rewrite it about {pct}% {direction} (about {self._budget(target_s)} syllables), keeping the meaning."
             f"{self._terms_clause()}")
        return self._clean(self.llm.complete(p, system=self.system)[0])

    @staticmethod
    def _clean(s: str) -> str:
        s = s.strip().strip('"').strip()
        return s.splitlines()[0].strip() if s else s

    # ------------------------------------------------------------------ scoring

    def score(self, cand: str, target_s: float, reference: str | None) -> tuple[float, float, float | None]:
        d = self.duration_fn(cand)
        fid = chrf(cand, reference) if reference else None
        s = abs(d / target_s - 1) + (self.lam * (1 - fid / 100) if fid is not None else 0.0)
        return s, d, fid

    # ------------------------------------------------------------------ strategies

    def translate(self, src: str, target_s: float, strategy: str = "nbest-rerank",
                  reference: str | None = None) -> ConstrainedResult:
        if strategy == "prompt":
            out = self._prompt_budgeted(src, target_s)[0]
            d = self.duration_fn(out)
            return ConstrainedResult(src, out, target_s, d, strategy,
                                     chrf(out, reference) if reference else None)
        if strategy == "nbest-rerank":
            ref = reference or self.unconstrained(src)
            cands = [ref]
            for v in ("short", "normal", "long"):
                cands += self._prompt_budgeted(src, target_s, v)
            if self.n_samples > 0:
                cands += self._prompt_budgeted(src, target_s, "normal", temperature=0.8, n=self.n_samples)
            scored = []
            for c in dict.fromkeys(c for c in cands if c):
                s, d, _ = self.score(c, target_s, ref)
                scored.append((c, d, s))
            scored.sort(key=lambda x: x[2])
            best, d, _ = scored[0]
            return ConstrainedResult(src, best, target_s, d, strategy, chrf(best, ref), candidates=scored)
        if strategy == "iterative":
            cur = self._prompt_budgeted(src, target_s)[0]
            d = self.duration_fn(cur)
            hist = [(cur, d, abs(d / target_s - 1))]
            rounds = 1
            while abs(d / target_s - 1) > self.tolerance and rounds < self.max_rounds:
                cur = self._rewrite(src, cur, d, target_s)
                d = self.duration_fn(cur)
                hist.append((cur, d, abs(d / target_s - 1)))
                rounds += 1
            best = min(hist, key=lambda x: x[2])
            return ConstrainedResult(src, best[0], target_s, best[1], strategy,
                                     chrf(best[0], reference) if reference else None, rounds, hist)
        raise ValueError(f"unknown strategy {strategy!r}; choose from {STRATEGIES}")
