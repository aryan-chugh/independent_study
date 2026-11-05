"""Path B - native-reference prompting.

Zero-shot TTS engines (IndicF5, F5-TTS) take a short reference clip and imitate its
prosody and voice. If the reference is a *typical native clip* for the target language
(and gender, and speaking rate), the output tends to inherit that clip's phrasing. This
module covers the parts that do not need a model:

1. **Retrieval** (:func:`select_references`): rank candidate clips of a language by
   distance to its fingerprint after quality filters (duration 4-10 s, SNR, voiced share,
   no clipping, optional gender).
2. **Retrieval benchmark** (:func:`selection_quality`): do the chosen references sit
   closer to *held-out speakers'* fingerprint than random picks do? No synthesis needed.
3. **Thin, lazy TTS wrappers** that fail with an actionable message when their package or
   weights are missing: :class:`IndicF5TTS`, :class:`F5TTS`, :class:`XTTSTTS`
   (Hindi only among the targets), :class:`ParlerDescriptionTTS`.
4. **Timbre last** (:func:`synthesize_with_reference`): optional tone-colour conversion
   (:class:`OpenVoiceTimbre`) that runs *after* prosody is fixed and is rejected, with the
   pre-conversion audio kept, if it flattens the pitch span or changes rate/duration.

What is NOT established: the literature has no measurement of how much prosody (as opposed
to accent and timbre) a reference transfers in these engines for Indic languages, so the
benchmark above checks the retrieval step only; the end-to-end effect needs listeners.
Voice cloning of real people needs their consent (IndicF5's card forbids cloning without it).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

from .features import analyse_clip, to_mono
from .fingerprint import ClipRecord, Fingerprint, TemplateLibrary, bootstrap_ci, fingerprint_distance


# --------------------------------------------------------------------------- retrieval


@dataclass
class RefFilters:
    min_s: float = 4.0
    max_s: float = 10.0
    min_snr_db: float = 15.0
    min_voiced_fraction: float = 0.4
    gender: str | None = None
    max_peak_clip: float = 0.0     # reject any clip with peak >= this fraction of full scale when > 0
    require_phrases: int = 1


def passes_filters(rec: ClipRecord, f: RefFilters) -> tuple[bool, str]:
    q = rec.quality
    if not q.get("usable", True):
        return False, "unusable"
    if not (f.min_s <= rec.duration_s <= f.max_s):
        return False, "duration"
    snr = q.get("snr_db", float("nan"))
    if np.isfinite(snr) and snr < f.min_snr_db:
        return False, "snr"
    if q.get("voiced_fraction", 1.0) < f.min_voiced_fraction:
        return False, "voiced"
    if f.gender and rec.gender and rec.gender != f.gender:
        return False, "gender"
    if q.get("n_phrases", 1) < f.require_phrases:
        return False, "phrases"
    if f.max_peak_clip > 0 and q.get("peak", 0.0) >= f.max_peak_clip:
        return False, "clipped"
    return True, ""


def select_references(records: list[ClipRecord], fp: Fingerprint, library: TemplateLibrary, k: int = 5,
                      filters: RefFilters | None = None) -> list[tuple[ClipRecord, float]]:
    """Top-``k`` clips closest to the fingerprint, with at most 2 per (proxy) speaker for variety."""
    f = filters or RefFilters()
    scored = []
    for r in records:
        ok, _ = passes_filters(r, f)
        if not ok:
            continue
        d = fingerprint_distance(r, fp, library)["total"]
        if np.isfinite(d):
            scored.append((d, r))
    scored.sort(key=lambda t: t[0])
    out, per_speaker = [], {}
    for d, r in scored:
        if per_speaker.get(r.speaker, 0) >= 2:
            continue
        per_speaker[r.speaker] = per_speaker.get(r.speaker, 0) + 1
        out.append((r, d))
        if len(out) >= k:
            break
    return out


def selection_quality(records: list[ClipRecord], library: TemplateLibrary, language: str, build_fp, k: int = 5,
                      n_random: int = 200, n_splits: int = 4, seed: int = 0, filters: RefFilters | None = None) -> dict:
    """Does retrieval beat random picks, judged against speakers the retrieval never saw?

    Speakers are split into a *bank* (candidates + fingerprint) and *held-out* (the truth). For
    each split we compare the distance of the chosen references (pooled) to the held-out
    speakers' fingerprint with the same quantity for ``n_random`` random same-size draws from the
    filtered pool. ``build_fp(records, language)`` builds a fingerprint.
    """
    rng = np.random.default_rng(seed)
    recs = [r for r in records if r.language == language]
    speakers = sorted({r.speaker for r in recs})
    if len(speakers) < 4:
        raise ValueError(f"{language}: need at least 4 (proxy) speakers for a held-out evaluation, have {len(speakers)}")
    f = filters or RefFilters(min_snr_db=0.0)
    rows = []
    for s in range(n_splits):
        held = set(rng.choice(speakers, size=max(1, len(speakers) // 3), replace=False))
        bank = [r for r in recs if r.speaker not in held]
        test = [r for r in recs if r.speaker in held]
        if len(bank) < 8 or len(test) < 5:
            continue
        fp_bank, fp_test = build_fp(bank, language), build_fp(test, language)
        pool = [r for r in bank if passes_filters(r, f)[0]]
        if len(pool) < k + 2:
            continue
        sel = [r for r, _ in select_references(bank, fp_bank, library, k, f)]
        if len(sel) < 2:
            continue
        d_sel = fingerprint_distance(sel, fp_test, library)["total"]
        d_rand = []
        for _ in range(n_random):
            pick = [pool[i] for i in rng.choice(len(pool), size=len(sel), replace=False)]
            d_rand.append(fingerprint_distance(pick, fp_test, library)["total"])
        d_rand = np.array(d_rand, float)
        rows.append({"split": s, "selected": d_sel, "random_mean": float(np.nanmean(d_rand)),
                     "beat_fraction": float(np.mean(d_rand > d_sel))})
    if not rows:
        raise ValueError(f"{language}: no usable split (too few filtered clips)")
    gaps = [np.array([r["random_mean"] - r["selected"]]) for r in rows]
    mean_gap, lo, hi = bootstrap_ci(gaps, n_boot=500, seed=seed)
    return {"language": language, "splits": rows, "mean_gap": mean_gap, "gap_ci95": [lo, hi],
            "mean_beat_fraction": float(np.mean([r["beat_fraction"] for r in rows])),
            "selected_mean": float(np.mean([r["selected"] for r in rows])),
            "random_mean": float(np.mean([r["random_mean"] for r in rows]))}


# --------------------------------------------------------------------------- TTS wrappers (lazy)


class MissingBackend(RuntimeError):
    """A TTS/VC engine is not installed or its weights/credentials are unavailable."""


@dataclass
class TTSResult:
    y: np.ndarray
    sr: int
    info: dict = field(default_factory=dict)


class ReferenceTTS:
    name = "base"
    languages: frozenset = frozenset()

    def check_language(self, language: str) -> None:
        if self.languages and language not in self.languages:
            raise ValueError(f"{self.name} does not support {language!r} (supports: {', '.join(sorted(self.languages))})")

    def synthesize(self, text: str, ref_audio: str, ref_text: str, language: str) -> TTSResult:  # pragma: no cover
        raise NotImplementedError


class IndicF5TTS(ReferenceTTS):
    """ai4bharat/IndicF5 (MIT card; gated on the Hub: accept the terms and log in first).

    The model ships its own modelling code, so loading requires ``trust_remote_code=True``;
    that executes code from the model repo and is therefore an explicit opt-in here.
    """

    name = "indicf5"
    languages = frozenset({"as", "bn", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te"})

    def __init__(self, trust_remote_code: bool = False, device: str | None = None, repo: str = "ai4bharat/IndicF5"):
        if not trust_remote_code:
            raise MissingBackend("IndicF5 needs trust_remote_code=True (it runs modelling code from the model repo); "
                                 "review https://huggingface.co/ai4bharat/IndicF5 and opt in explicitly")
        try:
            import torch
            from transformers import AutoModel
        except ImportError as e:
            raise MissingBackend("IndicF5 needs `pip install torch transformers`") from e
        try:
            self.model = AutoModel.from_pretrained(repo, trust_remote_code=True)
        except OSError as e:
            raise MissingBackend(f"could not load {repo} (gated: accept the terms at its model page and save a Hugging Face token): {e}") from e
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self.model.to(self.device)

    def synthesize(self, text: str, ref_audio: str, ref_text: str, language: str) -> TTSResult:
        self.check_language(language)
        out = self.model(text, ref_audio_path=ref_audio, ref_text=ref_text)
        y = np.asarray(out, dtype=np.float32)
        if y.dtype.kind == "i" or np.abs(y).max() > 1.5:
            y = y / 32768.0
        return TTSResult(y, 24000, {"engine": self.name, "ref": os.path.basename(ref_audio)})


class F5TTS(ReferenceTTS):
    """SWivid/F5-TTS base. Its weights are not Indic-trained and are CC-BY-NC-4.0: use IndicF5 for Indic text."""

    name = "f5-tts"

    def __init__(self, model: str = "F5TTS_v1_Base"):
        try:
            from f5_tts.api import F5TTS as _F5
        except ImportError as e:
            raise MissingBackend("F5-TTS needs `pip install f5-tts`; for Indic text prefer IndicF5") from e
        self.model = _F5(model=model)

    def synthesize(self, text: str, ref_audio: str, ref_text: str, language: str) -> TTSResult:
        wav, sr, _ = self.model.infer(ref_file=ref_audio, ref_text=ref_text, gen_text=text)
        return TTSResult(np.asarray(wav, dtype=np.float32), int(sr), {"engine": self.name, "note": "non-Indic base model"})


class XTTSTTS(ReferenceTTS):
    """coqui XTTS-v2: of the target languages only Hindi is supported (Coqui Public Model License)."""

    name = "xtts-v2"
    languages = frozenset({"hi"})

    def __init__(self, device: str | None = None):
        try:
            from TTS.api import TTS
        except ImportError as e:
            raise MissingBackend("XTTS needs `pip install coqui-tts` and acceptance of the Coqui Public Model License") from e
        import torch

        self.tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    def synthesize(self, text: str, ref_audio: str, ref_text: str, language: str) -> TTSResult:
        self.check_language(language)
        wav = self.tts.tts(text=text, speaker_wav=ref_audio, language=language)
        return TTSResult(np.asarray(wav, dtype=np.float32), 24000, {"engine": self.name})


class ParlerDescriptionTTS:
    """Indic Parler-TTS driven by a text description (see Path C); no reference audio."""

    name = "indic-parler"

    def __init__(self, device: str | None = None):
        try:
            from ..p3_prosody.path_c_cloning import IndicParlerTTS
        except ImportError as e:  # pragma: no cover
            raise MissingBackend("P3's Parler wrapper is unavailable") from e
        try:
            self._tts = IndicParlerTTS(device=device)
        except ImportError as e:
            raise MissingBackend(str(e)) from e
        except OSError as e:
            raise MissingBackend(f"could not load ai4bharat/indic-parler-tts (gated: accept terms, save token): {e}") from e

    def synthesize(self, text: str, description: str, out_path: str) -> str:
        return self._tts.synthesize(text, description, out_path)


class OpenVoiceTimbre:
    """OpenVoice v2 tone-colour converter: changes timbre only, in principle. Verified by the gate below."""

    name = "openvoice-tcc"

    def __init__(self, ckpt_dir: str, device: str | None = None):
        try:
            from openvoice.api import ToneColorConverter
        except ImportError as e:
            raise MissingBackend("OpenVoice needs `pip install git+https://github.com/myshell-ai/OpenVoice` and its checkpoints") from e
        cfg, ckpt = os.path.join(ckpt_dir, "config.json"), os.path.join(ckpt_dir, "checkpoint.pth")
        if not (os.path.exists(cfg) and os.path.exists(ckpt)):
            raise MissingBackend(f"OpenVoice checkpoints not found in {ckpt_dir} (need config.json and checkpoint.pth)")
        import torch

        self.conv = ToneColorConverter(cfg, device=device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.conv.load_ckpt(ckpt)

    def convert(self, src_wav: str, src_se, tgt_se, out_path: str) -> str:
        self.conv.convert(audio_src_path=src_wav, src_se=src_se, tgt_se=tgt_se, output_path=out_path)
        return out_path


# --------------------------------------------------------------------------- timbre gate


def check_prosody_preserved(before: np.ndarray, after: np.ndarray, sr: int, span_ratio_min: float = 0.85,
                            rate_tol: float = 0.10, duration_tol: float = 0.03) -> dict:
    """Did a timbre conversion keep the prosody? Compares F0 span, articulation rate and duration."""
    a, b = analyse_clip(before, sr), analyse_clip(after, sr)
    fa, fb = a.features(), b.features()
    span_ratio = fb["f0_range_st"] / fa["f0_range_st"] if np.isfinite(fa["f0_range_st"]) and fa["f0_range_st"] > 0.5 and np.isfinite(fb["f0_range_st"]) else float("nan")
    rate_ratio = fb["art_rate"] / fa["art_rate"] if np.isfinite(fa["art_rate"]) and np.isfinite(fb["art_rate"]) else float("nan")
    dur_ratio = len(to_mono(after)) / max(len(to_mono(before)), 1)
    problems = []
    if np.isfinite(fa["f0_range_st"]) and not np.isfinite(fb["f0_range_st"]):
        problems.append("pitch is no longer measurable after conversion")
    if np.isfinite(fa["art_rate"]) and not np.isfinite(fb["art_rate"]):
        problems.append("speech rhythm is no longer measurable after conversion")
    if np.isfinite(span_ratio) and span_ratio < span_ratio_min:
        problems.append(f"F0 span shrank to {span_ratio:.2f} of the original")
    if np.isfinite(rate_ratio) and abs(rate_ratio - 1) > rate_tol:
        problems.append(f"articulation rate changed by {100 * (rate_ratio - 1):+.0f}%")
    if abs(dur_ratio - 1) > duration_tol:
        problems.append(f"duration changed by {100 * (dur_ratio - 1):+.1f}%")
    return {"ok": not problems, "problems": problems, "span_ratio": span_ratio, "rate_ratio": rate_ratio, "duration_ratio": dur_ratio}


def synthesize_with_reference(tts: ReferenceTTS, text: str, ref_audio: str, ref_text: str, language: str,
                              timbre_fn=None) -> TTSResult:
    """Prosody from the reference first; timbre conversion (``timbre_fn(y, sr) -> (y, sr)``) strictly last.

    If the converter flattens the pitch span or alters rate/duration the pre-conversion audio is
    returned and ``info['timbre']`` says why.
    """
    res = tts.synthesize(text, ref_audio, ref_text, language)
    if timbre_fn is None:
        return res
    try:
        y2, sr2 = timbre_fn(res.y, res.sr)
    except Exception as e:  # noqa: BLE001 - a failing converter must never lose the synthesis
        res.info["timbre"] = f"converter failed ({type(e).__name__}: {e}); kept unconverted audio"
        return res
    if sr2 != res.sr:
        from .features import resample

        y2, sr2 = resample(to_mono(y2), sr2, res.sr), res.sr
    gate = check_prosody_preserved(res.y, y2, res.sr)
    res.info["timbre_gate"] = gate
    if gate["ok"]:
        return TTSResult(np.asarray(y2, dtype=np.float32), res.sr, {**res.info, "timbre": "converted"})
    res.info["timbre"] = "rejected: " + "; ".join(gate["problems"])
    return res
