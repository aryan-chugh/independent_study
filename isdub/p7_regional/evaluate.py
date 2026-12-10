"""Head-to-head evaluation of transform variants (Path A ablations) against measured fingerprints."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .fingerprint import ClipRecord, Fingerprint, TemplateLibrary, bootstrap_ci, fingerprint_distance
from .metrics import NativenessClassifier, preservation, record_from_audio
from .path_a_transplant import Limits, generic_ramp, transplant
from .profile import Profile

# A stand-in for "what a flat TTS does": almost no pitch movement, even rhythm, level phrase ends.
FLAT_PROFILE = Profile(name="flat", language="", phrase_span_st=1.2, declination_st_s=0.0, final_shares=(0.0, 0.0, 1.0),
                       final_deltas=(0.0, 0.0, 0.0), npvi_v=8.0, final_lengthening=1.0)


def flatten_prosody(y: np.ndarray, sr: int, f0_method: str = "dio") -> np.ndarray:
    """Make real speech TTS-flat (same words, voice, duration): squeeze pitch excursions and equalise rhythm.

    Used to build ground-truth recovery tests: the original clip is what a perfect transplant
    would restore.
    """
    res = transplant(y, sr, FLAT_PROFILE, 1.0, final_tone=True, use_templates=False, f0_method=f0_method,
                     limits=Limits.aggressive())
    return res.y


Variant = Callable[[np.ndarray, int, Profile], tuple[np.ndarray, dict]]


def standard_variants(f0_method: str = "harvest", seed: int = 0) -> dict[str, Variant]:
    """The Path A ablation ladder plus the controls; every entry maps (y, sr, profile) -> (y_out, info)."""
    def mk(**kw):
        alpha = kw.pop("alpha", 0.8)

        def run(y, sr, profile):
            r = transplant(y, sr, profile, alpha, f0_method=f0_method, seed=seed, **kw)
            return r.y, r.info
        return run

    def generic(y, sr, profile):
        r = generic_ramp(y, sr, 0.8, f0_method=f0_method, seed=seed)
        return r.y, r.info

    return {
        "baseline": lambda y, sr, p: (y, {}),
        "resynth(alpha=0)": mk(alpha=0.0),
        "generic-ramp": generic,
        "A:span+decl": mk(rhythm=False),
        "A:rhythm": mk(pitch=False),
        "A:default": mk(),
        "A:+final+templates": mk(final_tone=True, use_templates=True),
        "A:aggressive": mk(final_tone=True, use_templates=True, limits=Limits.aggressive()),
    }


@dataclass
class VariantResult:
    name: str
    metrics: dict          # metric -> (mean, lo, hi)
    n: int
    failures: int = 0


def _ci(values: list[float], n_boot: int, seed: int) -> tuple[float, float, float]:
    return bootstrap_ci([np.array([v]) for v in values if np.isfinite(v)], n_boot=n_boot, seed=seed)


def evaluate_variants(clips: list[dict], target_fp: Fingerprint, lib: TemplateLibrary, clf: NativenessClassifier | None,
                      variants: dict[str, Variant], profile: Profile, target_lang: str, cer_fn=None, n_boot: int = 300,
                      seed: int = 0, cer_for: set[str] | None = None) -> list[VariantResult]:
    """Apply each variant to every clip and report mean (and bootstrap CI over clips) of each metric.

    ``clips``: dicts with ``y``, ``sr`` and optionally ``text`` / ``language`` (for CER).
    Reported per variant: distance components to the target fingerprint (lower = closer),
    target-language posterior, duration/artefact/timbre preservation and optional CER.
    """
    results = []
    cache_ref = {}
    for name, fn in variants.items():
        rows: dict[str, list[float]] = {}
        fail = 0
        for ci, c in enumerate(clips):
            try:
                y_out, info = fn(c["y"], c["sr"], profile)
            except Exception:  # noqa: BLE001 - a crashing variant is a result, counted below
                fail += 1
                continue
            if str(info.get("status", "ok")).startswith(("failed", "skipped")):
                fail += 1
            rec = record_from_audio(y_out, c["sr"], "x")
            d = fingerprint_distance(rec, target_fp, lib)
            for k, v in d.items():
                rows.setdefault(f"dist_{k}", []).append(v)
            if clf is not None:
                rows.setdefault("target_posterior", []).append(clf.posterior(rec).get(target_lang, np.nan))
            ref_key = ci
            cache_ref.setdefault(ref_key, analyse_cached(c["y"], c["sr"]))
            p = preservation(c["y"], y_out, c["sr"], ref_cp=cache_ref[ref_key])
            for k in ("duration_ratio", "samples_delta", "octave_jump_delta", "voiced_fraction_delta", "mfcc_cosine"):
                rows.setdefault(k, []).append(p[k])
            if cer_fn is not None and c.get("text") and (cer_for is None or name in cer_for):
                try:
                    rows.setdefault("cer", []).append(cer_fn(y_out, c["sr"], c["text"], c.get("language", "")))
                except ValueError:
                    pass  # language not supported by the ASR model (e.g. Odia in Whisper)
        metrics = {k: _ci(v, n_boot, seed) for k, v in rows.items()}
        results.append(VariantResult(name, metrics, len(clips) - fail, fail))
    return results


def analyse_cached(y, sr):
    from .features import analyse_clip

    return analyse_clip(y, sr)


def format_results(results: list[VariantResult], keys: list[str] | None = None) -> str:
    keys = keys or ["dist_total", "dist_scalar", "dist_f0_w1", "dist_template_js", "dist_final_l1", "target_posterior",
                    "duration_ratio", "octave_jump_delta", "mfcc_cosine", "cer"]
    head = ["variant", "n", "fail"] + keys
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in results:
        cells = [r.name, str(r.n), str(r.failures)]
        for k in keys:
            if k in r.metrics:
                m, lo, hi = r.metrics[k]
                cells.append(f"{m:.3f} [{lo:.3f}, {hi:.3f}]" if np.isfinite(lo) else f"{m:.3f}")
            else:
                cells.append("")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def specificity_test(clips_by_lang: dict[str, list[dict]], fps: dict[str, Fingerprint], lib: TemplateLibrary,
                     alpha: float = 0.8, f0_method: str = "harvest", seed: int = 0, n_boot: int = 500, **transplant_kw) -> dict:
    """Is it the *language's* profile that helps, or just any plausible intonation?

    For each clip of language X (flattened real speech, or TTS) we measure the distance to X's own
    fingerprint after transplanting toward (a) X's profile (matched), (b) each other language's profile
    (mismatched) and (c) the language-agnostic generic ramp. Specificity is supported only if matched beats
    mismatched, paired by clip: ``gain_vs_mismatched = d(mismatched) - d(matched) > 0`` with a CI excluding 0.
    """
    langs = list(clips_by_lang)
    rows = []
    for x in langs:
        prof_x = Profile.from_fingerprint(fps[x], lib)
        for ci, c in enumerate(clips_by_lang[x]):
            def d_to_x(y):
                return fingerprint_distance(record_from_audio(y, c["sr"], x), fps[x], lib)["total"]

            base = d_to_x(c["y"])
            matched = d_to_x(transplant(c["y"], c["sr"], prof_x, alpha, f0_method=f0_method, seed=seed, **transplant_kw).y)
            generic = d_to_x(generic_ramp(c["y"], c["sr"], alpha, f0_method=f0_method, seed=seed).y)
            mism = {}
            for y_lang in langs:
                if y_lang != x:
                    prof_y = Profile.from_fingerprint(fps[y_lang], lib)
                    mism[y_lang] = d_to_x(transplant(c["y"], c["sr"], prof_y, alpha, f0_method=f0_method, seed=seed, **transplant_kw).y)
            rows.append({"lang": x, "clip": ci, "baseline": base, "matched": matched, "generic": generic, "mismatched": mism})

    def ci_of(vals):
        m, lo, hi = bootstrap_ci([np.array([v]) for v in vals if np.isfinite(v)], n_boot=n_boot, seed=seed)
        return {"mean": m, "ci95": [lo, hi], "n": int(np.isfinite(vals).sum())}

    def gain(vals):
        """Paired gain with a one-sided Wilcoxon signed-rank p-value (H1: gain > 0)."""
        e = ci_of(vals)
        v = np.asarray([x for x in vals if np.isfinite(x)], float)
        e["p_wilcoxon"] = float("nan")
        if v.size >= 6 and np.any(v != 0):
            from scipy.stats import wilcoxon

            e["p_wilcoxon"] = float(wilcoxon(v, alternative="greater", zero_method="wilcox").pvalue)
        return e

    out = {"per_language": {}, "alpha": alpha}
    for scope in langs + ["ALL"]:
        sel = [r for r in rows if scope == "ALL" or r["lang"] == scope]
        mm = [np.mean(list(r["mismatched"].values())) for r in sel]
        entry = {
            "baseline": ci_of([r["baseline"] for r in sel]), "matched": ci_of([r["matched"] for r in sel]),
            "generic": ci_of([r["generic"] for r in sel]), "mismatched": ci_of(mm),
            "gain_vs_baseline": gain([r["baseline"] - r["matched"] for r in sel]),
            "gain_vs_generic": gain([r["generic"] - r["matched"] for r in sel]),
            "gain_vs_mismatched": gain([m - r["matched"] for m, r in zip(mm, sel)]),
        }
        if scope == "ALL":
            out["overall"] = entry
        else:
            out["per_language"][scope] = entry
    out["rows"] = rows
    return out


def format_specificity(res: dict) -> str:
    def cell(e):
        lo, hi = e["ci95"]
        s = f"{e['mean']:+.3f} [{lo:+.3f}, {hi:+.3f}]" if np.isfinite(lo) else f"{e['mean']:+.3f}"
        p = e.get("p_wilcoxon", float("nan"))
        return s + (f" p={p:.3g}" if np.isfinite(p) else "")

    head = ["scope", "n", "baseline", "matched", "generic ramp", "mismatched", "gain vs baseline", "gain vs generic", "gain vs mismatched"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, e in list(res["per_language"].items()) + [("ALL", res["overall"])]:
        lines.append("| " + " | ".join([name, str(e["matched"]["n"])] + [f"{e[k]['mean']:.3f}" for k in ("baseline", "matched", "generic", "mismatched")]
                                        + [cell(e[k]) for k in ("gain_vs_baseline", "gain_vs_generic", "gain_vs_mismatched")]) + " |")
    return "\n".join(lines)
