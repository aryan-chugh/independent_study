"""Evaluation for P7: distance to a fingerprint, prosodic nativeness, and preservation checks.

Three questions, kept separate on purpose:

1. *Did the clip move toward the target?*  -> :func:`fingerprint_distance` (in
   ``fingerprint.py``) before vs after, with bootstrap CIs over clips.
2. *Does prosody alone identify the language here?*  -> :class:`NativenessClassifier`,
   a regularised logistic regression on the prosodic fingerprint features,
   cross-validated with whole speakers held out. If it cannot separate two
   languages the "nativeness" posterior for that pair is meaningless, and
   :func:`separability` says so.
3. *What did the transform cost?*  -> :func:`preservation` (duration, F0
   artefacts, timbre drift, optional ASR CER).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .features import HOP_S, analyse_clip, resample, to_mono
from .fingerprint import (CORE_FEATURES, ClipRecord, TemplateLibrary, bootstrap_ci, record_vector)


# --------------------------------------------------------------------------- records from audio


def record_from_audio(y: np.ndarray, sr: int, language: str = "?", clip_id: str = "clip", speaker: str = "spk") -> ClipRecord:
    cp = analyse_clip(y, sr)
    rec = ClipRecord.from_prosody(cp, clip_id, language, speaker)
    rec.features["_median_f0"] = float(cp.median_f0)
    return rec


# --------------------------------------------------------------------------- nativeness classifier


@dataclass
class CVReport:
    languages: list[str]
    accuracy: float
    chance: float
    macro_f1: float
    per_language_recall: dict
    confusion: np.ndarray                 # rows = true, cols = predicted
    n_clips: int
    n_groups: int
    permutation_p: float | None = None
    pairwise_auc: dict | None = None

    def to_dict(self) -> dict:
        return {"languages": self.languages, "accuracy": self.accuracy, "chance": self.chance, "macro_f1": self.macro_f1,
                "per_language_recall": self.per_language_recall, "confusion": self.confusion.tolist(),
                "n_clips": self.n_clips, "n_groups": self.n_groups, "permutation_p": self.permutation_p,
                "pairwise_auc": self.pairwise_auc}


class NativenessClassifier:
    """Prosody-only language identification: median-imputed, standardised logistic regression."""

    def __init__(self, library: TemplateLibrary, names: list[str] | None = None, C: float = 0.3):
        self.library = library
        self.names = names or CORE_FEATURES
        self.C = C
        self.model = None
        self.languages: list[str] = []

    def _X(self, records: list[ClipRecord]) -> np.ndarray:
        return np.vstack([record_vector(r, self.library, self.names) for r in records])

    def _pipe(self):
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                             LogisticRegression(C=self.C, max_iter=2000, class_weight="balanced"))

    def fit(self, records: list[ClipRecord]) -> "NativenessClassifier":
        y = np.array([r.language for r in records])
        self.languages = sorted(set(y))
        if len(self.languages) < 2:
            raise ValueError("need at least two languages")
        self.model = self._pipe().fit(self._X(records), y)
        return self

    def posterior(self, rec: ClipRecord) -> dict[str, float]:
        p = self.model.predict_proba(self._X([rec]))[0]
        return dict(zip(self.model.classes_, p.tolist()))

    def target_posterior(self, recs: list[ClipRecord], target: str) -> float:
        return float(np.mean([self.posterior(r).get(target, 0.0) for r in recs]))

    def cross_validate(self, records: list[ClipRecord], n_splits: int = 5, n_permutations: int = 0, seed: int = 0) -> CVReport:
        """Grouped CV: all clips of a (proxy) speaker are in the same fold, so speaker identity cannot leak."""
        from sklearn.metrics import f1_score, roc_auc_score
        from sklearn.model_selection import GroupKFold

        y = np.array([r.language for r in records])
        groups = np.array([r.speaker for r in records])
        langs = sorted(set(y))
        X = self._X(records)
        n_groups = len(set(groups))
        k = int(min(n_splits, n_groups))
        if k < 2:
            raise ValueError("need at least 2 speaker groups for cross-validation")
        pred, proba = self._cv_predict(X, y, groups, k, langs)
        conf = np.zeros((len(langs), len(langs)), int)
        for t, p in zip(y, pred):
            conf[langs.index(t), langs.index(p)] += 1
        acc = float((pred == y).mean())
        recalls = {l: float(conf[i, i] / max(conf[i].sum(), 1)) for i, l in enumerate(langs)}
        f1 = float(f1_score(y, pred, average="macro"))
        aucs = {}
        for i, a in enumerate(langs):
            for j, b in enumerate(langs):
                if i < j:
                    m = np.isin(y, [a, b])
                    if len(set(y[m])) == 2:
                        try:
                            aucs[f"{a}-{b}"] = float(roc_auc_score(y[m] == b, proba[m][:, j] - proba[m][:, i]))
                        except ValueError:
                            pass
        pval = None
        if n_permutations:
            rng = np.random.default_rng(seed)
            hits = 0
            for _ in range(n_permutations):
                # permute labels *between groups* so the speaker structure is preserved
                ug = sorted(set(groups))
                lab_of = {g: y[groups == g][0] for g in ug if len(set(y[groups == g])) == 1}
                if len(lab_of) != len(ug):
                    break
                perm = dict(zip(ug, rng.permutation([lab_of[g] for g in ug])))
                yp = np.array([perm[g] for g in groups])
                pp, _ = self._cv_predict(X, yp, groups, k, langs)
                hits += float((pp == yp).mean()) >= acc
            else:
                pval = (hits + 1) / (n_permutations + 1)
        chance = float(max(np.bincount([langs.index(v) for v in y])) / len(y))
        return CVReport(langs, acc, chance, f1, recalls, conf, len(records), n_groups, pval, aucs)

    def _cv_predict(self, X, y, groups, k, langs):
        from sklearn.model_selection import GroupKFold

        pred = np.empty(len(y), dtype=object)
        proba = np.zeros((len(y), len(langs)))
        for tr, te in GroupKFold(n_splits=k).split(X, y, groups):
            if len(set(y[tr])) < 2:
                pred[te] = y[tr][0]
                continue
            m = self._pipe().fit(X[tr], y[tr])
            pr = m.predict_proba(X[te])
            for ci, c in enumerate(m.classes_):
                proba[te, langs.index(c)] = pr[:, ci]
            pred[te] = m.classes_[pr.argmax(1)]
        return pred.astype(str), proba


def separability(report: CVReport, auc_threshold: float = 0.65) -> dict:
    """Which language pairs prosody alone can (not) tell apart in this data."""
    weak = {k: v for k, v in (report.pairwise_auc or {}).items() if v < auc_threshold}
    return {"separable": not weak and report.accuracy > report.chance + 0.1, "weak_pairs": weak,
            "note": ("prosody alone does not separate: " + ", ".join(weak)) if weak else "all pairs above threshold"}


def nativeness_shift(clf: NativenessClassifier, before: list[ClipRecord], after: list[ClipRecord], target: str,
                     n_boot: int = 500, seed: int = 0) -> dict:
    """Target-language posterior before vs after a transform, with a bootstrap CI over clips of the paired difference."""
    pb = np.array([clf.posterior(r).get(target, 0.0) for r in before])
    pa = np.array([clf.posterior(r).get(target, 0.0) for r in after])
    n = min(len(pb), len(pa))
    diff = pa[:n] - pb[:n]
    mean, lo, hi = bootstrap_ci([np.array([d]) for d in diff], n_boot=n_boot, seed=seed)
    return {"target_posterior_before": float(pb.mean()), "target_posterior_after": float(pa.mean()),
            "gain": mean, "gain_ci95": [lo, hi], "n": int(n)}


# --------------------------------------------------------------------------- preservation


def _mfcc_mean(y: np.ndarray, sr: int) -> np.ndarray:
    import librosa

    y16 = resample(to_mono(y), sr, 16000).astype(np.float32)
    return librosa.feature.mfcc(y=y16, sr=16000, n_mfcc=13, n_fft=512, hop_length=256)[1:].mean(axis=1)


def f0_artefacts(cp) -> dict:
    """Octave-jump rate and roughness of the F0 track (semitone steps between consecutive voiced frames)."""
    st = cp.semitones()
    v = np.isfinite(st)
    both = v[1:] & v[:-1]
    steps = np.abs(np.diff(st))[both]
    return {"octave_jump_rate": float((steps > 6.0).mean()) if len(steps) else float("nan"),
            "f0_step_p95_st": float(np.percentile(steps, 95)) if len(steps) else float("nan"),
            "voiced_fraction": float(v.sum() / max(cp.speech.sum(), 1)), "n_voiced": int(v.sum())}


def preservation(y_ref: np.ndarray, y_new: np.ndarray, sr: int, ref_cp=None, new_cp=None) -> dict:
    """What a transform changed besides prosody: length, F0 artefacts, voiced share, timbre, clipping."""
    ref_cp = ref_cp or analyse_clip(y_ref, sr)
    new_cp = new_cp or analyse_clip(y_new, sr)
    a, b = f0_artefacts(ref_cp), f0_artefacts(new_cp)
    ma, mb = _mfcc_mean(y_ref, sr), _mfcc_mean(y_new, sr)
    cos = float(np.dot(ma, mb) / (np.linalg.norm(ma) * np.linalg.norm(mb) + 1e-9))
    yn = to_mono(y_new)
    return {"duration_ratio": len(y_new) / max(len(y_ref), 1), "samples_delta": int(len(y_new) - len(y_ref)),
            "octave_jump_rate": b["octave_jump_rate"], "octave_jump_delta": b["octave_jump_rate"] - a["octave_jump_rate"],
            "f0_step_p95_st": b["f0_step_p95_st"], "voiced_fraction_delta": b["voiced_fraction"] - a["voiced_fraction"],
            # count ratio, not share: vocoders add aperiodic noise in gaps, which inflates the share's denominator
            "voiced_frame_ratio": b["n_voiced"] / max(a["n_voiced"], 1),
            "mfcc_cosine": cos, "clip_rate": float(np.mean(np.abs(yn) >= 0.999)),
            "peak": float(np.max(np.abs(yn)) if len(yn) else 0.0)}


_ASR_CACHE: dict = {}


def asr_available() -> bool:
    try:
        import faster_whisper  # noqa: F401

        return True
    except ImportError:
        return False


def asr_cer(y: np.ndarray, sr: int, reference: str, language: str, model_size: str = "small") -> float:
    """Character error rate of ``y`` against ``reference`` using faster-whisper (CPU, int8)."""
    import jiwer
    from faster_whisper import WhisperModel
    from faster_whisper.tokenizer import _LANGUAGE_CODES

    if language not in _LANGUAGE_CODES:
        raise ValueError(f"Whisper has no {language!r} model (Odia, for one, is not among its languages)")
    if model_size not in _ASR_CACHE:
        _ASR_CACHE[model_size] = WhisperModel(model_size, device="cpu", compute_type="int8")
    y16 = resample(to_mono(y), sr, 16000).astype(np.float32)
    segs, _ = _ASR_CACHE[model_size].transcribe(y16, language=language, beam_size=1, vad_filter=False)
    hyp = " ".join(s.text.strip() for s in segs)
    norm = lambda s: " ".join(s.replace("|", " ").split())  # noqa: E731
    return float(jiwer.cer(norm(reference), norm(hyp))) if reference.strip() else float("nan")
