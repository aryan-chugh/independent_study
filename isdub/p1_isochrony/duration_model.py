"""A duration model fitted to the voice that actually speaks the dub.

Syllables per second is a poor predictor across voices: Indic Parler-TTS speaks
slower than MMS-TTS, pauses at punctuation, and reads English terms at a different
rate from Hindi words. Fitting a small linear model on lines the voice has already
spoken removes that bias (the survey's point that budgets should be in predicted
TTS seconds, not syllables: Mhaskar 2024, Chronopoulou 2023, Won 2025).

    seconds ~ a * hindi_syllables + b * latin_syllables + c * pauses + d

Coefficients are fitted by non-negative least squares. ``loo_report`` gives the
leave-one-out error next to the generic syllable estimate, so the gain is measured
on lines the model did not see.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from ..core.text import count_syllables, estimate_duration, script_of_char

_PAUSE = re.compile(r"[,;:।॥.!?—–]")
_TOKEN = re.compile(r"\S+")


def features(text: str, lang: str = "hi") -> np.ndarray:
    lat, nat = [], []
    for tok in _TOKEN.findall(text or ""):
        letters = [c for c in tok if c.isalpha() or not c.isascii()]
        if letters and sum(script_of_char(c) == "latn" for c in letters) / len(letters) > 0.5:
            lat.append(tok)
        else:
            nat.append(tok)
    s_nat = count_syllables(" ".join(nat), lang) if nat else 0
    s_lat = count_syllables(" ".join(lat), "en") if lat else 0
    inner = _PAUSE.findall((text or "").rstrip(" ।॥.!?"))
    return np.array([s_nat, s_lat, len(inner), 1.0], dtype=float)


@dataclass
class VoiceDurationModel:
    coef: np.ndarray
    lang: str = "hi"

    def __call__(self, text: str) -> float:
        return float(max(0.05, features(text, self.lang) @ self.coef))

    @classmethod
    def fit(cls, texts: list[str], durations: list[float], lang: str = "hi") -> "VoiceDurationModel":
        from scipy.optimize import nnls

        X = np.stack([features(t, lang) for t in texts])
        y = np.asarray(durations, dtype=float)
        if len(y) < 4:
            raise ValueError("need at least 4 spoken lines to fit a duration model")
        coef, _ = nnls(X, y)
        return cls(coef, lang)


def loo_report(texts: list[str], durations: list[float], lang: str = "hi") -> dict:
    """Leave-one-out relative error of the fitted model vs the generic syllable estimate."""
    y = np.asarray(durations, dtype=float)
    fit_err, base_err = [], []
    for i in range(len(texts)):
        keep = [j for j in range(len(texts)) if j != i]
        m = VoiceDurationModel.fit([texts[j] for j in keep], [durations[j] for j in keep], lang)
        fit_err.append(abs(m(texts[i]) / y[i] - 1))
        base_err.append(abs(estimate_duration(texts[i], lang) / y[i] - 1))
    fit_err, base_err = np.array(fit_err), np.array(base_err)
    return {"n_lines": len(texts),
            "loo_rel_err_fitted": round(float(np.mean(fit_err)), 4),
            "loo_rel_err_syllable": round(float(np.mean(base_err)), 4),
            "pct_within_10_fitted": round(100 * float(np.mean(fit_err <= 0.10)), 1),
            "pct_within_10_syllable": round(100 * float(np.mean(base_err <= 0.10)), 1)}
