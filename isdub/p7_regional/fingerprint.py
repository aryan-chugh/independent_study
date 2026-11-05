"""Prosodic fingerprints: per-language (or per-region) statistics measured from native speech.

A fingerprint is *measured*, never asserted: every number carries the corpus it came
from, the number of clips and speakers, and a bootstrap confidence interval taken
over speakers (or clips when there are too few speakers). Nothing here encodes a
belief about how a community speaks; if a measurement is not supported by the data
it comes out NaN and downstream code refuses to use it.

Contour shapes are compared through a shared :class:`TemplateLibrary` (k-means over
all phrase contours pooled across languages), so two languages' template usage
histograms live in the same space and can be compared directly.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass, field

import numpy as np

from .features import FINAL_FALL_ST, FINAL_RISE_ST, N_CONTOUR, ClipProsody

# Scalar features used for classification, distances and profiles (order matters).
FEATURES = ["f0_std_st", "f0_range_st", "phrase_span_st", "f0_dynamism_st", "phrase_level_std_st", "declination_st_s",
            "final_delta_st", "final_rise", "final_fall", "final_level", "art_rate", "speech_rate",
            "pause_rate", "pause_mean_s", "final_lengthening", "percent_v", "delta_c_ms", "varco_v",
            "npvi_v", "npvi_syl"]
# Subset that is comparable across recording set-ups (no pause statistics, which depend on how
# a corpus was segmented and read).
CORE_FEATURES = ["f0_std_st", "f0_range_st", "phrase_span_st", "f0_dynamism_st", "declination_st_s", "final_delta_st",
                 "final_rise", "final_fall", "art_rate", "final_lengthening", "percent_v", "varco_v",
                 "npvi_v", "npvi_syl"]
QUANTILE_POINTS = np.linspace(0.02, 0.98, 25)


# --------------------------------------------------------------------------- per-clip record


@dataclass
class ClipRecord:
    """What is kept of one analysed clip (no audio): enough to rebuild any fingerprint."""

    clip_id: str
    language: str
    speaker: str
    features: dict
    shapes: np.ndarray                    # (n_phrases, N_CONTOUR) mean-removed contours (st)
    final_deltas: np.ndarray
    st_quantiles: np.ndarray              # F0 (st re clip median) at QUANTILE_POINTS
    duration_s: float
    gender: str = ""
    corpus: str = ""
    quality: dict = field(default_factory=dict)
    mfcc_mean: np.ndarray | None = None   # used only to build pseudo-speaker ids

    @classmethod
    def from_prosody(cls, cp: ClipProsody, clip_id: str, language: str, speaker: str, **kw) -> "ClipRecord":
        st = cp.semitones()
        inside = np.concatenate([np.arange(a, b) for a, b in cp.phrases]) if cp.phrases else np.array([], int)
        vals = st[inside][np.isfinite(st[inside])] if len(inside) else np.array([])
        q = np.quantile(vals, QUANTILE_POINTS) if len(vals) > 20 else np.full(len(QUANTILE_POINTS), np.nan)
        shapes = np.vstack(cp.phrase_shapes) if cp.phrase_shapes else np.zeros((0, N_CONTOUR))
        return cls(clip_id=clip_id, language=language, speaker=speaker, features=cp.features(), shapes=shapes,
                   final_deltas=np.asarray(cp.final_deltas, float), st_quantiles=q, duration_s=cp.duration_s,
                   quality=dict(cp.quality), **kw)


# --------------------------------------------------------------------------- template library


@dataclass
class TemplateLibrary:
    centroids: np.ndarray    # (k, N_CONTOUR), each mean-removed
    source: str = ""         # human-readable provenance

    def __post_init__(self):
        # Round to the precision the JSON stores, so a library and its saved-then-loaded copy are
        # identical and share an id (otherwise every saved fingerprint would be refused on load).
        self.centroids = np.round(np.asarray(self.centroids, dtype=float), 4)

    @property
    def k(self) -> int:
        return len(self.centroids)

    @property
    def id(self) -> str:
        return hashlib.sha1(self.centroids.tobytes()).hexdigest()[:10]

    def assign(self, shapes: np.ndarray) -> np.ndarray:
        if len(shapes) == 0:
            return np.array([], int)
        d = ((shapes[:, None, :] - self.centroids[None]) ** 2).sum(-1)
        return d.argmin(1)

    def hist(self, shapes: np.ndarray) -> np.ndarray:
        idx = self.assign(shapes)
        h = np.bincount(idx, minlength=self.k).astype(float)
        return h / h.sum() if h.sum() else np.full(self.k, np.nan)

    def to_json(self) -> dict:
        return {"id": self.id, "source": self.source, "centroids": np.round(self.centroids, 4).tolist()}

    @classmethod
    def from_json(cls, d: dict) -> "TemplateLibrary":
        return cls(np.asarray(d["centroids"], float), d.get("source", ""))


def fit_template_library(shapes: np.ndarray, k: int = 8, seed: int = 0, source: str = "") -> TemplateLibrary:
    """k-means over phrase contour shapes (no neural network; ~100 lines of Lloyd iterations in sklearn)."""
    from sklearn.cluster import KMeans

    shapes = np.asarray(shapes, float)
    shapes = shapes[np.isfinite(shapes).all(1)]
    if len(shapes) < k * 5:
        raise ValueError(f"need at least {k * 5} phrase contours to fit {k} templates, got {len(shapes)}")
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(shapes)
    order = np.argsort(km.cluster_centers_[:, -1] - km.cluster_centers_[:, 0])  # stable, readable order: falling -> rising
    return TemplateLibrary(km.cluster_centers_[order], source or f"kmeans k={k} over {len(shapes)} contours")


# --------------------------------------------------------------------------- fingerprint


@dataclass
class Fingerprint:
    language: str
    corpus: dict
    n_clips: int
    n_speakers: int
    bootstrap_unit: str                     # "speaker" or "clip"
    speaker_proxy: str                      # how speakers were identified
    features: dict                          # name -> {mean, ci95, clip_std, n}
    final_tone: dict                        # class -> {share, ci95, mean_delta_st}
    template_hist: list
    template_library_id: str
    st_quantiles: list
    gender_counts: dict = field(default_factory=dict)
    schema: int = 1

    def feat(self, name: str) -> float:
        v = self.features.get(name, {}).get("mean", float("nan"))
        return float(v) if v is not None else float("nan")

    def to_json(self) -> dict:
        return json.loads(json.dumps(self.__dict__, default=_json_default))

    @classmethod
    def from_json(cls, d: dict) -> "Fingerprint":
        try:
            return cls(**d)
        except TypeError as e:
            raise ValueError(f"fingerprint JSON is malformed: {e}") from e

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_json(), f, ensure_ascii=False, indent=1)

    @classmethod
    def load(cls, path: str) -> "Fingerprint":
        with open(path, encoding="utf-8") as f:
            return cls.from_json(json.load(f))


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def _units(records: list[ClipRecord]) -> tuple[list[str], str]:
    speakers = sorted({r.speaker for r in records})
    if len(speakers) >= 8:
        return speakers, "speaker"
    return [r.clip_id for r in records], "clip"


def bootstrap_ci(values_by_unit: list[np.ndarray], stat=np.nanmean, n_boot: int = 1000, seed: int = 0,
                 alpha: float = 0.05) -> tuple[float, float, float]:
    """Mean and percentile CI, resampling whole units (speakers or clips) with replacement."""
    rng = np.random.default_rng(seed)
    units = [np.asarray(v, float) for v in values_by_unit]
    units = [u[np.isfinite(u)] for u in units]
    units = [u for u in units if len(u)]
    if not units:
        return float("nan"), float("nan"), float("nan")
    point = float(stat(np.concatenate(units)))
    if len(units) < 2:
        return point, float("nan"), float("nan")
    boots = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(units), len(units))
        boots.append(stat(np.concatenate([units[i] for i in pick])))
    lo, hi = np.nanpercentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, float(lo), float(hi)


def build_fingerprint(records: list[ClipRecord], library: TemplateLibrary, language: str, corpus: dict | None = None,
                      speaker_proxy: str = "corpus speaker ids", n_boot: int = 500, seed: int = 0) -> Fingerprint:
    records = [r for r in records if r.language == language and r.quality.get("usable", True)]
    if len(records) < 5:
        raise ValueError(f"{language}: only {len(records)} usable clips; need at least 5 for a fingerprint")
    units, unit_kind = _units(records)
    key = (lambda r: r.speaker) if unit_kind == "speaker" else (lambda r: r.clip_id)
    by_unit: dict[str, list[ClipRecord]] = {u: [] for u in units}
    for r in records:
        by_unit[key(r)].append(r)

    feats = {}
    for name in FEATURES:
        groups = [np.array([r.features.get(name, np.nan) for r in rs], float) for rs in by_unit.values()]
        mean, lo, hi = bootstrap_ci(groups, n_boot=n_boot, seed=seed)
        allv = np.concatenate(groups)
        allv = allv[np.isfinite(allv)]
        # percentiles, not just means: the survey (and common sense) says a profile is a distribution
        pct = [float(x) for x in np.percentile(allv, [10, 50, 90])] if len(allv) > 4 else [float("nan")] * 3
        feats[name] = {"mean": mean, "ci95": [lo, hi], "clip_std": float(np.std(allv)) if len(allv) > 2 else float("nan"),
                       "p10_p50_p90": pct, "n": int(len(allv))}

    # boundary tones: pooled over phrases, resampled by unit
    classes = ("rise", "fall", "level")

    def cls_of(d):
        return np.where(d > FINAL_RISE_ST, 0, np.where(d < FINAL_FALL_ST, 1, 2))  # 0 rise, 1 fall, 2 level

    final_tone = {}
    unit_deltas = [np.concatenate([r.final_deltas for r in rs]) if rs else np.array([]) for rs in by_unit.values()]
    for ci_, c in enumerate(classes):
        groups = [(cls_of(d) == ci_).astype(float) for d in unit_deltas if len(d)]
        mean, lo, hi = bootstrap_ci(groups, n_boot=n_boot, seed=seed + 1)
        pooled = np.concatenate([d for d in unit_deltas if len(d)]) if any(len(d) for d in unit_deltas) else np.array([])
        sel = pooled[cls_of(pooled) == ci_] if len(pooled) else np.array([])
        final_tone[c] = {"share": mean, "ci95": [lo, hi], "mean_delta_st": float(np.mean(sel)) if len(sel) else float("nan"),
                         "n_phrases": int(len(pooled))}

    all_shapes = np.vstack([r.shapes for r in records if len(r.shapes)]) if any(len(r.shapes) for r in records) else np.zeros((0, N_CONTOUR))
    hist = library.hist(all_shapes)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        q = np.nanmean(np.vstack([r.st_quantiles for r in records]), axis=0)
    genders: dict[str, int] = {}
    for r in records:
        genders[r.gender or "unknown"] = genders.get(r.gender or "unknown", 0) + 1
    return Fingerprint(language=language, corpus=corpus or {}, n_clips=len(records),
                       n_speakers=len({r.speaker for r in records}), bootstrap_unit=unit_kind, speaker_proxy=speaker_proxy,
                       features=feats, final_tone=final_tone, template_hist=[float(x) for x in hist],
                       template_library_id=library.id, st_quantiles=[float(x) for x in q], gender_counts=genders)


# --------------------------------------------------------------------------- distances


def js_distance(p: np.ndarray, q: np.ndarray) -> float:
    p, q = np.asarray(p, float), np.asarray(q, float)
    if not (np.isfinite(p).all() and np.isfinite(q).all()) or p.sum() <= 0 or q.sum() <= 0:
        return float("nan")
    p, q = p / p.sum(), q / q.sum()
    m = (p + q) / 2

    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    return math.sqrt(max(0.0, 0.5 * kl(p, m) + 0.5 * kl(q, m)))


def wasserstein_quantiles(qa: np.ndarray, qb: np.ndarray) -> float:
    """W1 between two distributions given at the same quantile points: mean absolute quantile gap."""
    qa, qb = np.asarray(qa, float), np.asarray(qb, float)
    ok = np.isfinite(qa) & np.isfinite(qb)
    return float(np.mean(np.abs(qa[ok] - qb[ok]))) if ok.sum() >= 5 else float("nan")


def record_vector(r: ClipRecord, library: TemplateLibrary, names: list[str] | None = None) -> np.ndarray:
    names = names or CORE_FEATURES
    h = library.hist(r.shapes) if len(r.shapes) else np.full(library.k, np.nan)
    return np.array([r.features.get(n, np.nan) for n in names] + list(h), float)


def fingerprint_distance(rec: ClipRecord | list[ClipRecord], fp: Fingerprint, library: TemplateLibrary,
                         names: list[str] | None = None) -> dict:
    """Distance of a clip (or the pooled set of clips) to a fingerprint, split into interpretable parts.

    ``scalar`` is the mean |z| over the scalar features (z uses the fingerprint's clip-level
    spread, capped at 5); ``f0_w1`` is the Wasserstein-1 gap of the F0 distribution in semitones;
    ``template_js`` compares contour-template usage; ``final_l1`` compares boundary-tone shares.
    ``total`` is their equal-weight mean after scaling each part to roughly [0, 1].
    """
    recs = rec if isinstance(rec, list) else [rec]
    names = names or CORE_FEATURES
    zs = []
    for n in names:
        vals = np.array([r.features.get(n, np.nan) for r in recs], float)
        vals = vals[np.isfinite(vals)]
        mu, sd = fp.feat(n), fp.features.get(n, {}).get("clip_std", np.nan)
        if len(vals) and np.isfinite(mu) and sd and np.isfinite(sd) and sd > 1e-9:
            zs.append(min(abs(vals.mean() - mu) / sd, 5.0))
    scalar = float(np.mean(zs)) if zs else float("nan")
    qs = np.vstack([r.st_quantiles for r in recs])
    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN columns: a clip with no usable F0
            q = np.nanmean(qs, axis=0)
    f0_w1 = wasserstein_quantiles(q, np.asarray(fp.st_quantiles, float))
    shapes = np.vstack([r.shapes for r in recs if len(r.shapes)]) if any(len(r.shapes) for r in recs) else np.zeros((0, N_CONTOUR))
    template_js = js_distance(library.hist(shapes), np.asarray(fp.template_hist, float)) if len(shapes) else float("nan")
    fd = np.concatenate([r.final_deltas for r in recs]) if recs else np.array([])
    if len(fd):
        shares = np.array([(fd > FINAL_RISE_ST).mean(), (fd < FINAL_FALL_ST).mean(), ((fd >= FINAL_FALL_ST) & (fd <= FINAL_RISE_ST)).mean()])
        ref = np.array([fp.final_tone[c]["share"] for c in ("rise", "fall", "level")], float)
        final_l1 = float(np.abs(shares - ref).sum() / 2) if np.isfinite(ref).all() else float("nan")
    else:
        final_l1 = float("nan")
    parts = [scalar / 2.0, (f0_w1 / 3.0) if np.isfinite(f0_w1) else np.nan, template_js, final_l1]
    parts = [p for p in parts if np.isfinite(p)]
    return {"scalar": scalar, "f0_w1": f0_w1, "template_js": template_js, "final_l1": final_l1,
            "total": float(np.mean(parts)) if parts else float("nan")}


def validate_fingerprint(fp: Fingerprint, require: list[str] | None = None) -> list[str]:
    """Return a list of problems (empty when the fingerprint is usable)."""
    problems = []
    if fp.schema != 1:
        problems.append(f"unsupported schema {fp.schema}")
    if fp.n_clips < 5:
        problems.append(f"only {fp.n_clips} clips")
    for n in (require or ["art_rate", "f0_std_st", "declination_st_s", "npvi_v"]):
        v = fp.feat(n)
        if not np.isfinite(v):
            problems.append(f"feature {n} is missing/NaN")
    h = np.asarray(fp.template_hist, float)
    if not len(h) or not np.isfinite(h).all() or abs(h.sum() - 1) > 1e-3:
        problems.append("template histogram is invalid")
    for c in ("rise", "fall", "level"):
        s = fp.final_tone.get(c, {}).get("share")
        if s is None or not np.isfinite(s) or not (0 <= s <= 1):
            problems.append(f"final-tone share {c!r} is invalid")
    if np.isfinite(fp.feat("art_rate")) and not (1.0 <= fp.feat("art_rate") <= 15.0):
        problems.append(f"art_rate {fp.feat('art_rate'):.2f} is outside the plausible 1-15 syllables/s")
    if np.isfinite(fp.feat("f0_std_st")) and not (0.1 <= fp.feat("f0_std_st") <= 12.0):
        problems.append(f"f0_std_st {fp.feat('f0_std_st'):.2f} is outside the plausible 0.1-12 st")
    return problems
