"""A transplant *target*: the handful of numbers Path A and Path C actually act on.

A :class:`Profile` is read off a measured :class:`~.fingerprint.Fingerprint`; it is
never typed in by hand. ``Profile.generic()`` is the one exception and exists only as
the language-agnostic *baseline* ("a plain falling intonation") that region-specific
profiles must beat.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .fingerprint import Fingerprint, TemplateLibrary, validate_fingerprint


class ProfileError(ValueError):
    """The fingerprint is missing, corrupted or too sparse to drive a transform."""


# Languages with lexical tone: F0 carries word meaning, so F0 is never reshaped for them
# (Punjabi; see docs/SOTA_P7_REGIONAL.md section 1.2).
TONAL_LANGS = frozenset({"pa"})


@dataclass
class Profile:
    name: str
    language: str = ""
    f0_std_st: float = float("nan")
    phrase_span_st: float = float("nan")
    declination_st_s: float = float("nan")
    final_shares: tuple = (0.0, 1.0, 0.0)          # rise, fall, level
    final_deltas: tuple = (2.0, -2.5, 0.0)         # mean F0 movement (st) of each class
    art_rate: float = float("nan")
    npvi_v: float = float("nan")
    final_lengthening: float = float("nan")
    pause_mean_s: float = float("nan")
    template_hist: np.ndarray | None = None
    library: TemplateLibrary | None = None
    source: str = ""
    extras: dict = field(default_factory=dict)

    @classmethod
    def from_fingerprint(cls, fp: Fingerprint, library: TemplateLibrary | None = None, name: str | None = None,
                         require: list[str] | None = None) -> "Profile":
        problems = validate_fingerprint(fp, require=require or ["art_rate", "phrase_span_st", "declination_st_s", "npvi_v"])
        if problems:
            raise ProfileError(f"fingerprint for {fp.language!r} is not usable: " + "; ".join(problems))
        if library is not None and library.id != fp.template_library_id:
            raise ProfileError(f"fingerprint was built with template library {fp.template_library_id}, got {library.id}")
        ft = fp.final_tone
        shares = tuple(float(ft[c]["share"]) for c in ("rise", "fall", "level"))
        defaults = {"rise": 2.0, "fall": -2.5, "level": 0.0}
        deltas = tuple(float(ft[c]["mean_delta_st"]) if np.isfinite(ft[c].get("mean_delta_st", np.nan)) else defaults[c]
                       for c in ("rise", "fall", "level"))
        return cls(name=name or fp.language, language=fp.language, f0_std_st=fp.feat("f0_std_st"), phrase_span_st=fp.feat("phrase_span_st"),
                   declination_st_s=fp.feat("declination_st_s"), final_shares=shares, final_deltas=deltas,
                   art_rate=fp.feat("art_rate"), npvi_v=fp.feat("npvi_v"), final_lengthening=fp.feat("final_lengthening"),
                   pause_mean_s=fp.feat("pause_mean_s"), template_hist=np.asarray(fp.template_hist, float), library=library,
                   source=f"{fp.language}: {fp.corpus.get('name', '?')} ({fp.n_clips} clips, {fp.n_speakers} {fp.bootstrap_unit}s)")

    @classmethod
    def generic(cls) -> "Profile":
        """Language-agnostic baseline: a mild falling declination and a falling phrase end, no rhythm change."""
        return cls(name="generic", phrase_span_st=6.0, declination_st_s=-1.5, final_shares=(0.0, 1.0, 0.0),
                   final_deltas=(2.0, -3.0, 0.0), source="hand-set generic ramp (baseline, not measured)")

    def expected_final_delta(self) -> float:
        s = np.asarray(self.final_shares, float)
        return float(np.dot(s / max(s.sum(), 1e-9), self.final_deltas))

    def validate(self) -> None:
        s = np.asarray(self.final_shares, float)
        if not np.isfinite(s).all() or s.sum() <= 0 or (s < 0).any():
            raise ProfileError("final-tone shares must be finite, non-negative and not all zero")
        if not np.isfinite(np.asarray(self.final_deltas, float)).all():
            raise ProfileError("final-tone deltas must be finite")
