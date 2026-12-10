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

import re
from dataclasses import dataclass, field
from typing import Callable

from ..core.llm import LANG_NAMES, LLM
from ..core.text import DEFAULT_SYL_RATE, LANG_SCRIPT, chrf, estimate_duration, repetition_ratio, script_of_char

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
    valid: bool = True        # False: every candidate was empty / untranslated / an echo of the prompt
    problem: str = ""         # why the last rejected candidate was rejected

    @property
    def ratio(self) -> float:
        return self.pred_s / self.target_s if self.target_s > 0 else float("inf")


_PREAMBLE = re.compile(r"^(here (is|'s)|sure|certainly|okay|ok,|note\b|translation\b|translated\b|"
                       r"hindi( translation)?\s*:|output\s*:|answer\s*:|अनुवाद\s*:)", re.I)
_LABEL = re.compile(r"^(translation|hindi|output|answer|अनुवाद|text)\s*[:：\-–]\s*", re.I)
_PROMPT_ECHO = ("syllables", "Translate into", "Text:", "Current translation:", "Rewrite it", "English:")


def candidate_problem(text: str, src: str, tgt: str) -> str:
    """Why ``text`` is not a usable translation of ``src`` (``""`` if it is)."""
    if not text.strip():
        return "empty"
    if any(m in text for m in _PROMPT_ECHO):
        return "echoes the prompt"
    script = LANG_SCRIPT.get(tgt)
    # Count code points by script, not str.isalpha(): Indic vowel signs are marks (Mn/Mc),
    # so isalpha() undercounts a code-mixed line like "... parameters को update करता है".
    scripted = [script_of_char(c) for c in text if not c.isspace()]
    latin = scripted.count("latn")
    if script and (latin or scripted.count(script)):
        native = scripted.count(script)
        # Code-mixed lines may be mostly English terms; a few native words are enough.
        if native < 2 or native / (native + latin) < 0.08:
            return "not in target script (untranslated)"
    if text.strip().lower() == src.strip().lower():
        return "copy of the source"
    if len(text) > 4 * max(len(src), 20):
        return "runaway length"
    if repetition_ratio(text) > 0.3:
        return "repetition loop"
    return ""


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
        pct = min(80, abs(round(100 * (1 - target_s / pred_s)))) if pred_s > 0 else 0
        direction = "shorter" if pred_s > target_s else "longer"
        p = (f"English: {src}\nCurrent translation: {current}\n\n"
             f"Spoken aloud this takes about {pred_s:.1f} s but must fit {target_s:.1f} s. "
             f"Rewrite it about {pct}% {direction} (about {self._budget(target_s)} syllables), keeping the meaning."
             f"{self._terms_clause()}")
        return self._clean(self.llm.complete(p, system=self.system)[0])

    @staticmethod
    def _clean(s: str) -> str:
        """Strip quotes, labels and chatty preambles; keep the line that is the translation.

        Models add "Here is the translation:" lines, ``Hindi: ...`` labels or a
        trailing note; the first line is not reliably the answer.
        """
        lines = []
        for ln in (s or "").strip().splitlines():
            ln = ln.strip().strip('"“”‘’\'`*').strip()
            if not ln or _PREAMBLE.match(ln) and not _LABEL.match(ln):
                continue
            ln = _LABEL.sub("", ln).strip().strip('"“”').strip()
            if ln:
                lines.append(ln)
        if not lines:
            return ""
        # Prefer the first line that is mostly non-Latin (the translation, not an English note).
        for ln in lines:
            letters = [c for c in ln if c.isalpha()]
            if letters and sum(not c.isascii() for c in letters) / len(letters) > 0.3:
                return ln
        return lines[0]

    # ------------------------------------------------------------------ scoring

    def score(self, cand: str, target_s: float, reference: str | None) -> tuple[float, float, float | None]:
        d = self.duration_fn(cand)
        fid = chrf(cand, reference) if reference else None
        s = abs(d / max(target_s, 0.1) - 1) + (self.lam * (1 - fid / 100) if fid is not None else 0.0)
        return s, d, fid

    def _check(self, cand: str, src: str) -> str:
        return candidate_problem(cand, src, self.tgt)

    def candidate_pool(self, src: str, target_s: float, reference: str | None = None) -> tuple[list[str], str]:
        """Usable n-best candidates (reference first, deduplicated) and the last rejection reason.

        Verbosity-controlled variants plus temperature samples: Javorsky et al. 2025 find
        that several candidates beat any single length prompt.
        """
        cands = [reference] if reference else []
        for v in ("short", "normal", "long"):
            cands += self._prompt_budgeted(src, target_s, v)
        if self.n_samples > 0:
            cands += self._prompt_budgeted(src, target_s, "normal", temperature=0.8, n=self.n_samples)
        pool, last_prob = [], ""
        for c in dict.fromkeys(c for c in cands if c):
            prob = self._check(c, src)
            if prob:
                last_prob = prob
            else:
                pool.append(c)
        return pool, last_prob

    # ------------------------------------------------------------------ strategies

    def translate(self, src: str, target_s: float, strategy: str = "nbest-rerank",
                  reference: str | None = None) -> ConstrainedResult:
        """Duration-fitted translation. Unusable candidates (empty, untranslated,
        prompt echoes, runaway) never win; if nothing usable comes back the
        result is marked ``valid=False`` rather than passed on as a translation."""
        target_s = max(target_s, 0.1)
        if strategy == "prompt":
            out = self._prompt_budgeted(src, target_s)[0]
            prob = self._check(out, src)
            if prob:  # one retry: a different phrasing often unsticks a refusal or an echo
                retry = self._prompt_budgeted(src, target_s, "short", temperature=0.3)[0]
                if not self._check(retry, src):
                    out, prob = retry, ""
            d = self.duration_fn(out)
            return ConstrainedResult(src, out, target_s, d, strategy,
                                     chrf(out, reference) if reference and not prob else None,
                                     valid=not prob, problem=prob)
        if strategy == "nbest-rerank":
            ref = reference or self.unconstrained(src)
            ref_ok = not self._check(ref, src)
            pool, last_prob = self.candidate_pool(src, target_s, ref)
            scored = []
            for c in pool:
                s, d, _ = self.score(c, target_s, ref if ref_ok else None)
                scored.append((c, d, s))
            if not scored:
                return ConstrainedResult(src, "", target_s, 0.0, strategy, None, valid=False,
                                         problem=last_prob or "no candidates")
            scored.sort(key=lambda x: x[2])
            best, d, _ = scored[0]
            return ConstrainedResult(src, best, target_s, d, strategy, chrf(best, ref) if ref_ok else None,
                                     candidates=scored)
        if strategy == "iterative":
            cur = self._prompt_budgeted(src, target_s)[0]
            d = self.duration_fn(cur)
            prob = self._check(cur, src)
            hist = [(cur, d, abs(d / target_s - 1))] if not prob else []
            rounds = 1
            while (prob or abs(d / target_s - 1) > self.tolerance) and rounds < self.max_rounds:
                # An unusable reply is retried with different phrasing; rewriting garbage would keep it.
                cur = (self._rewrite(src, cur, d, target_s) if not prob
                       else self._prompt_budgeted(src, target_s, "short", temperature=0.3)[0])
                d = self.duration_fn(cur)
                prob = self._check(cur, src)
                if not prob:
                    hist.append((cur, d, abs(d / target_s - 1)))
                rounds += 1
            if not hist:
                return ConstrainedResult(src, "", target_s, 0.0, strategy, None, rounds, valid=False,
                                         problem=prob)
            best = min(hist, key=lambda x: x[2])
            return ConstrainedResult(src, best[0], target_s, best[1], strategy,
                                     chrf(best[0], reference) if reference else None, rounds, hist)
        raise ValueError(f"unknown strategy {strategy!r}; choose from {STRATEGIES}")
