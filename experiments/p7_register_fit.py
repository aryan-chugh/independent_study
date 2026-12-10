"""Sounding like a native teacher, v2: fit TTS prosody to the teacher register under framing-matched judges.

    python experiments/p7_register_fit.py --lectures-json <78738>/p7_native/lectures.json --out runs/p7_register_fit
    python experiments/p7_register_fit.py --smoke --langs hi --out runs/p7_fit_smoke   # parameter-recovery test

Why v2 (job 79547, experiments/p7_teacher_prosody.py)
-----------------------------------------------------
v1 edited MMS-TTS toward the native-teacher medians of four features (pitch spread, phrase variation, pause rate
and length) and barely moved the lecture-vs-read judges. Two design faults, both fixed here:

1. *Wrong targets.* Plain MMS-TTS already matches or exceeds the teacher median on pitch spread and pause rate in
   most languages (hi/bn flat TTS: f0_std 3.8-4.5 st vs teacher 3.0-3.9; 0.33-0.65 pauses/s vs 0.31-0.40), so
   v1's one-sided edits were ~0. v2 fits all controllable dimensions, in both directions, to the measured
   register over all 18 register features.
2. *Framing confound.* Lecture clips were 8 s windows cut out of running speech; read clips (FLEURS) and TTS clips
   were whole utterances with clean starts and ends. Boundary-sensitive features (final rise/fall, declination,
   final lengthening, pause rate) then separate "window vs utterance", and TTS lands on the read side whatever
   its prosody. v2 cuts lecture, read and TTS audio into the same 8 s interior windows. A framing diagnostic
   reports how much the whole-utterance framing alone moved v1's judges.

Design
------
- Lectures per language are split in two halves by lecture: DEV lectures give the fitting targets, TEST lectures
  train the judges. Read windows (single FLEURS utterances >= 8.4 s of speech) are split the same way, and so
  are TTS passages (Shiksha target-language sentences, 40-64 words, MMS-TTS + WORLD).
- Edit space (WORLD, 5 ms frames), each parameter two-sided around "no change":
  pitch:  k (range scale), phr (phrase-level offsets, st), decl (added declination, st/s),
          fin (phrase-final rise/fall over the last word, st)
  timing: tempo (duration factor), flen (phrase-final word lengthening), dpause (s added to or cut from the gap
          at each phrase break)
- Fitting: coordinate descent over parameter grids (2 sweeps) minimising the robust standardised distance
  between the edited DEV passages' window feature medians and the DEV lecture medians (``teacher``), and the
  same toward DEV read medians (``readfit``, the reverse-direction control). No judge is used for fitting.
- Test conditions on TEST passages: flat, teacher, readfit, randdir (each fitted deviation applied with a
  random sign per parameter and passage: same edit size, no direction), teacher-pitch, teacher-timing.
- Judges trained on TEST lecture vs TEST read windows: ``summary`` (logistic regression on the 18 features, the
  same space the fit targets, so the circular one), ``fpca`` (phrase contour shapes) and ``tokens`` (prosodic
  token n-grams): the two judges the fit never sees.

Hypotheses (declared before the run; one-sided Wilcoxon over passages, Holm over languages per judge)
-------------------------------------------------------------------------------------------------------
  H1 teacher > flat in P(lecture) logit.        H2 teacher > randdir.
  H3 readfit < flat (the judges track the edit direction, not "any edit").
  H4 SQUIM MOS of teacher non-inferior to flat (margin 0.2).
  H5 distance to the held-out TEST lecture medians: teacher < flat.
Also reported: the 78738 register effects recomputed with framing-matched read windows.

v2 outcome (job 80516, hi and bn before an out-of-memory kill at mr)
-------------------------------------------------------------------
H1-H3 failed on the lecture-vs-read judges: the teacher edit LOWERED P(lecture) (hi summary 0.93 -> 0.51, fpca 0.68 ->
0.53; bn summary 0.62 -> 0.43, fpca 0.48 -> 0.47), while H5 held (distance to held-out lecture medians hi 0.37 -> 0.22,
bn 0.35 -> 0.25, CIs above 0) and H4 failed in hi (MOS -0.24). Diagnosis: flat MMS-TTS is not on the read side of the
lecture-read axis; it lies beyond the teachers (hi f0_range 13.1 st vs teachers 10.1 vs read 6.5; final fall -2.1 vs
-0.5 vs -0.1 st). Moving it toward real teachers therefore moves it toward read speech too, and a monotone
lecture-vs-read classifier scores that as "less lecture" while it rewards the TTS's overshoot. The lecture-vs-read
P(lecture) does not measure "closer to a teacher" for speech outside the segment between the two classes.

v3 (this file): changes declared before any v3 run
---------------------------------------------------
1. Primary measure = teacher-vs-TTS detectability. Each detector (summary / fpca / tokens) is trained on TEST lecture
   windows vs flat TTS windows of a third, disjoint passage set (DET, flat only, never edited or tested). TEST
   passages under each condition are scored; P(teacher) rising means harder to tell from a real teacher.
   Classifier-free check: mean distance to the k nearest TEST lecture (and read) windows in the 18 standardised features.
2. Smoother edits: interpolated WORLD frames on the warped time axis (v2 repeated frames; see warp_frames).
3. One process per language (orchestrate), so memory does not accumulate across languages.
4. Confirmatory languages: mr, gu, ta, te, kn, ml (no v2 judge result was seen for them). hi and bn are rerun as
   exploratory and reported separately; Holm is applied within each set.

v3 hypotheses (one-sided Wilcoxon over TEST passages; Holm over the six confirmatory languages)
  P1 (primary)   summary detector: teacher > flat in P(teacher) logit.
  P1r            fpca detector (contour shapes, a space the fit never targets): teacher > flat.
  P2             teacher > randdir on both detectors (direction, not edit size).
  P3             teacher > readfit on both detectors; and readfit nearer the read windows than flat (kNN).
  P4             SQUIM MOS teacher - flat non-inferior (margin 0.2).
  P5             kNN: teacher nearer TEST lecture windows than flat.
  P6 (added before the full run, after the quality check below)  teacher_half: summary detector half > flat,
                 and half MOS non-inferior (margin 0.2): the quality-safe operating point.
The tokens detector and the v2 lecture-vs-read judges are reported as secondary.

Quality check before the full v3 run (local, 6 hi passages, SQUIM): one parameter at a time, no setting costs more
than 0.11 MOS (k 1.5). But the combined v2 hi edit (k .8, phr 1.5, decl .6, fin 4, tempo 1.25) costs 0.19 against
the passage's own flat reference and 0.33 against an unrelated one, with the interpolated warp (0.26 / 0.41 with
v2's nearest-frame warp). So the warp fix recovers about a quarter of the loss, and the full edit may still fail P4.
Hence P6.
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from isdub.core import bench  # noqa: E402

from p7_teacher_prosody import (MMS, holm, judge_validity, logit, make_judge, make_passages,  # noqa: E402
                                paired, ramp_weights, shiksha_sentences, text_words)

SR = 16000
FP = 5.0
SPF = SR * FP / 1000
WIN_S = 8.0
# name: (neutral, grid, kind). kind "mul" reflects in log space for randdir, "add" around neutral, "mag" keeps size.
PARAMS = {
    "k": (1.0, [0.7, 0.8, 0.9, 1.0, 1.15, 1.3, 1.5, 1.75], "mul"),
    "phr": (0.0, [0.0, 0.5, 1.0, 1.5, 2.0, 3.0], "mag"),
    "decl": (0.0, [-2.0, -1.2, -0.6, 0.0, 0.6, 1.2], "add"),
    "fin": (0.0, [-4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 8.0], "add"),  # MMS ends phrases in a ~5 st fall
    "tempo": (1.0, [0.8, 0.88, 0.94, 1.0, 1.07, 1.15, 1.25], "mul"),
    "flen": (1.0, [0.8, 0.9, 1.0, 1.15, 1.3, 1.5, 1.75], "mul"),
    "dpause": (0.0, [-0.25, -0.12, 0.0, 0.15, 0.3, 0.45, 0.6], "add"),
}
PITCH, TIMING = ("k", "phr", "decl", "fin"), ("tempo", "flen", "dpause")
NEUTRAL = {p: v[0] for p, v in PARAMS.items()}
CONDS = ["flat", "teacher", "teacher_half", "readfit", "randdir", "teacher_pitch", "teacher_timing"]
DET_MIN_AUC = 0.6  # declared after the 82508 smoke (tokens detector AUC 0.21), before the full run 82603
RESULTS: list = []


def trial(args, path, fn, ev=None, variant="default", params=None):
    out, r = bench.run_trial("p7", path, fn, ev, variant=variant, params=params or {}, log_path=args.log)
    RESULTS.append(r)
    return out


# --------------------------------------------------------------------------- passage preparation and edits


def phrase_breaks_tts(text: str, spans: list, max_len: int = 12) -> tuple[list[int], bool]:
    """Phrase ends (after word b) at punctuation, aligned to the words MMS actually spoke. A phrase longer than
    ``max_len`` words is split at the TTS's own longest inter-word gap (its prosodic boundary), never at a fixed
    word count. Returns (breaks, aligned)."""
    words, br = text_words(text)
    n = len(spans)
    aligned = len(words) == n
    br = {b for b in br if b < n - 1} if aligned else set()
    gaps = [spans[i + 1][0] - spans[i][1] for i in range(n - 1)]
    while True:
        edges = [-1] + sorted(br) + [n - 1]
        long_ = [(a, b) for a, b in zip(edges[:-1], edges[1:]) if b - a > max_len]
        if not long_:
            break
        a, b = long_[0]
        br.add(max(range(a + 3, b - 2), key=lambda i: gaps[i]))
    return sorted(br), aligned


def prepare(y: np.ndarray, spans: list, words: list, text: str) -> dict:
    """WORLD analysis + word/phrase frame indices of one TTS passage (float32 storage; float64 on use)."""
    import pyworld as pw

    x = np.ascontiguousarray(y, dtype=np.float64)
    f0, t = pw.dio(x, SR, frame_period=FP)
    f0 = pw.stonemask(x, f0, t, SR)
    sp = pw.cheaptrick(x, f0, t, SR).astype(np.float32)
    ap = pw.d4c(x, f0, t, SR).astype(np.float32)
    st = np.where(f0 > 0, 12 * np.log2(np.maximum(f0, 1) / 100.0), np.nan)
    br, aligned = phrase_breaks_tts(text, spans)
    edges = [0] + [b + 1 for b in br] + [len(spans)]
    phrases = [(a, b) for a, b in zip(edges[:-1], edges[1:]) if b > a]
    n = len(f0)
    fr = lambda s: int(min(max(s / SPF, 0), n - 1))  # noqa: E731
    return {"n": n, "f0": f0, "sp": sp, "ap": ap, "st": st, "med": float(np.nanmedian(st)) if np.isfinite(st).any() else 0.0,
            "spans": [tuple(map(int, s)) for s in spans], "breaks": br, "aligned": aligned, "len": len(y),
            "phrases": [(fr(spans[a][0]), fr(spans[b - 1][1]) + 1) for a, b in phrases],
            "lastword": [(fr(spans[b - 1][0]), fr(spans[b - 1][1]) + 1) for a, b in phrases]}


def warp_frames(P: dict, f0e: np.ndarray, d: np.ndarray, cum: np.ndarray, n_out: int):
    """Resample WORLD frames onto the warped time axis by interpolation (v3).

    v2 picked the nearest source frame, so a 1.25x slow-down repeated every fourth frame verbatim; the resulting
    stepped spectra cost hi 0.24 SQUIM MOS (80516). Here the spectral envelope is interpolated in the log domain,
    aperiodicity linearly, and F0 in semitones between voiced neighbours (nearest frame at voicing edges).
    Identity warp (d == 1) returns the input frames exactly."""
    n = P["n"]
    t = np.arange(n_out) + 0.5
    i = np.minimum(np.searchsorted(cum, t), n - 1)
    frac = np.clip((t - (cum[i] - d[i])) / d[i], 0.0, 1.0)
    s = np.clip(i + frac - 0.5, 0.0, n - 1.0)
    lo = np.floor(s).astype(int)
    hi = np.minimum(lo + 1, n - 1)
    w = (s - lo)[:, None]
    sp = P["sp"].astype(np.float64)
    ap = P["ap"].astype(np.float64)
    lsp = np.log(np.maximum(sp, 1e-16))
    spw = np.exp((1 - w) * lsp[lo] + w * lsp[hi])
    apw = (1 - w) * ap[lo] + w * ap[hi]
    a, b, wv = f0e[lo], f0e[hi], w[:, 0]
    both = (a > 0) & (b > 0)
    f0w = np.where(wv < 0.5, a, b)
    f0w[both] = 2 ** ((1 - wv[both]) * np.log2(a[both]) + wv[both] * np.log2(b[both]))
    return np.ascontiguousarray(f0w), np.ascontiguousarray(spw), np.ascontiguousarray(apw)


def apply_edit(P: dict, th: dict, seed: int) -> tuple[np.ndarray, list]:
    """Edited audio and its word spans (samples). th holds every PARAMS key."""
    import pyworld as pw

    n, st = P["n"], P["st"]
    tt = np.arange(n) * FP / 1000
    s = P["med"] + th["k"] * (st - P["med"])
    rng = np.random.default_rng(seed)
    offs = rng.normal(0, 1, len(P["phrases"]))
    offs = (offs - offs.mean()) * th["phr"] if len(offs) > 1 else offs * 0
    add = np.zeros(n)
    for (fa, fb), (ga, gb), o in zip(P["phrases"], P["lastword"], offs):
        w = ramp_weights(n, fa, fb, 6)
        tc = tt[(fa + fb) // 2] if fb > fa else 0.0
        add += w * (o + th["decl"] * (tt - tc))
        if gb > ga + 1 and th["fin"]:  # boundary tone: a ramp over the last <= 250 ms of the phrase-final word
            r = np.zeros(n)
            g0 = max(ga, gb - int(250 / FP))
            r[g0:gb] = np.linspace(0, 1, gb - g0)
            add += th["fin"] * r
    s = s + add
    f0e = np.where(np.isfinite(s), 100.0 * 2 ** (np.nan_to_num(s) / 12), 0.0)
    # time warp: per-frame duration factor
    d = np.full(n, th["tempo"], float)
    if th["flen"] != 1.0:
        for ga, gb in P["lastword"]:
            d[ga:gb] *= th["flen"]
    cum = np.cumsum(d)
    n_out = max(1, int(round(cum[-1])))
    f0w, spw, apw = warp_frames(P, f0e, d, cum, n_out)
    y = pw.synthesize(f0w, spw, apw, SR, FP)

    def mp_(smp):
        x = smp / SPF
        i = int(min(max(np.floor(x), 0), n - 1))
        return ((cum[i - 1] if i else 0.0) + (x - i) * d[i]) * SPF

    spans = [(mp_(a), mp_(b)) for a, b in P["spans"]]
    if th["dpause"]:
        out, last, shift, new_spans = [], 0, 0.0, []
        floor = 10 ** (-60 / 20) * (np.std(y) + 1e-9)
        ops = {}
        for b in P["breaks"]:
            if b + 1 < len(spans):
                g0, g1 = spans[b][1], spans[b + 1][0]
                mid = int((g0 + g1) / 2)
                if th["dpause"] > 0:
                    ops[b] = (mid, int(th["dpause"] * SR))
                else:
                    cut = int(min(-th["dpause"], max((g1 - g0) / SR - 0.05, 0.0)) * SR)
                    if cut > 0:
                        ops[b] = (mid, -cut)
        cur = 0
        for b in sorted(ops, key=lambda q: ops[q][0]):
            at, m = ops[b]
            at = min(max(at, cur), len(y))
            if m > 0:
                out += [y[cur:at], rng.normal(0, floor, m)]
                cur = at
            else:
                a0 = max(cur, at + m // 2)  # m < 0: remove |m| samples centred on the gap
                out.append(y[cur:a0])
                cur = min(len(y), a0 - m)
        out.append(y[cur:])
        # span shifts
        for wi, (a, b) in enumerate(spans):
            sh = sum(m for bb, (at, m) in ops.items() if at <= a)
            new_spans.append((a + sh, b + sh))
        y, spans = np.concatenate(out), new_spans
    return y.astype(np.float64), spans


def window(y: np.ndarray, spans: list, ws: int) -> np.ndarray | None:
    """The 8 s window from the middle of word ``ws`` (a cut inside running speech, like the lecture windows)."""
    a = int((spans[ws][0] + spans[ws][1]) / 2)
    seg = y[a: a + int(WIN_S * SR)]
    return seg if len(seg) >= int(WIN_S * SR) - 1 else None


def start_word(P: dict) -> int | None:
    on = [a / SR for a, _ in P["spans"]]
    for i, t in enumerate(on):
        if t >= 1.0:
            # enough speech after the cut for the fastest tempo and the largest pause cut, so no grid point loses windows
            need = WIN_S / min(PARAMS["tempo"][1]) + 1.0
            return i if (P["len"] / SR - (P["spans"][i][0] + P["spans"][i][1]) / 2 / SR) >= need else None
    return None


# --------------------------------------------------------------------------- fitting (forked workers share PREPS)

PREPS: list = []


def _features_of(job):
    from isdub.p7_regional.features import analyse_clip

    i, th, seed = job
    P = PREPS[i]
    y, sp = apply_edit(P, th, seed)
    w = window(y, sp, P["ws"])
    if w is None:
        return None
    cp = analyse_clip(w, SR)
    return cp if cp.quality.get("usable") else None


POOL_OK = [True]


def eval_many(pool, jobs, timeout_s: float = 1800.0):
    """Parallel over forked workers; a hung pool (fork after torch threads) falls back to serial, never stalls the job."""
    if pool is not None and POOL_OK[0]:
        try:
            return pool.map_async(_features_of, jobs, chunksize=1).get(timeout=timeout_s)
        except mp.TimeoutError:
            POOL_OK[0] = False
            print(f"[p7fit] worker pool timed out after {timeout_s:.0f}s; continuing serially", flush=True)
    return [_features_of(j) for j in jobs]


def robust_scale(F: np.ndarray) -> np.ndarray:
    q = np.nanpercentile(F, [25, 75], axis=0)
    s = (q[1] - q[0]) / 1.349
    return np.where(np.isfinite(s) & (s > 1e-6), s, np.nan)


def distance(F: np.ndarray, target: np.ndarray, scale: np.ndarray) -> float:
    m = np.nanmedian(F, axis=0) if len(F) else np.full(len(target), np.nan)
    z = ((m - target) / scale) ** 2
    z = z[np.isfinite(z)]
    return float(np.mean(z)) if len(z) else float("inf")


def fit(pool, idx: list, target: np.ndarray, scale: np.ndarray, names: list, sweeps: int = 2, log=None) -> tuple[dict, float, list]:
    from p7_teacher_prosody import feat_matrix

    cache = {}

    def score(th):
        key = tuple(th[p] for p in PARAMS)
        if key not in cache:
            cps = [c for c in eval_many(pool, [(i, th, 1000 + i) for i in idx]) if c is not None]
            cache[key] = distance(feat_matrix(cps, names), target, scale) if len(cps) >= max(3, len(idx) // 2) else float("inf")
        return cache[key]

    th, path = dict(NEUTRAL), []
    best = score(th)
    path.append({"step": "start", "theta": dict(th), "D": best})
    for sw in range(sweeps):
        changed = False
        for p, (_, grid, _) in PARAMS.items():
            cands = [dict(th, **{p: v}) for v in grid]
            scores = [score(c) for c in cands]
            j = int(np.argmin(scores))
            if scores[j] < best - 1e-9:
                th, best, changed = cands[j], scores[j], True
            path.append({"step": f"sweep{sw + 1}:{p}", "theta": dict(th), "D": best})
            if log:
                log(f"  {p}: " + " ".join(f"{v:g}:{s:.3f}" for v, s in zip(grid, scores)) + f" -> {th[p]:g}")
        if not changed:
            break
    return th, best, path


def halfway(th: dict) -> dict:
    """Half the fitted edit (geometric for multiplicative parameters): the dose point between flat and teacher."""
    return {p: (n * np.sqrt(th[p] / n) if kind == "mul" else n + 0.5 * (th[p] - n)) for p, (n, _, kind) in PARAMS.items()}


def randdir(th: dict, rng) -> dict:
    out = {}
    for p, (n, _, kind) in PARAMS.items():
        s = rng.choice([-1.0, 1.0])
        v = th[p]
        out[p] = (n * (v / n) ** s if kind == "mul" else n + s * (v - n) if kind == "add" else v)
    return out


# --------------------------------------------------------------------------- data


def read_windows(lang: str, n: int, seed: int, smoke_src=None) -> list:
    """8 s interior windows of single FLEURS utterances with >= 8.4 s of speech (no speaker change in a window)."""
    from isdub.p7_regional.corpus import iter_fleurs
    from isdub.p7_regional.features import analyse_clip

    rng = np.random.default_rng(seed)
    out, seen = [], 0
    src = smoke_src if smoke_src is not None else ((rc.y, rc.sr) for rc in iter_fleurs(lang, "train", n_max=None, seed=seed))
    for y, sr in src:
        seen += 1
        if seen > 40 * n:
            break
        if sr != SR:
            import librosa

            y = librosa.resample(np.asarray(y, float), orig_sr=sr, target_sr=SR)
        y = np.asarray(y, float)
        hop = int(0.01 * SR)
        e = np.array([np.sqrt(np.mean(y[i:i + hop] ** 2) + 1e-12) for i in range(0, len(y) - hop, hop)])
        if len(e) == 0:
            continue
        on = np.where(20 * np.log10(e) > 20 * np.log10(e.max()) - 35)[0]
        if len(on) == 0:
            continue
        a, b = on[0] * hop, (on[-1] + 1) * hop
        if (b - a) / SR < WIN_S + 0.4:
            continue
        s0 = int(a + rng.uniform(0.2, (b - a) / SR - WIN_S - 0.2) * SR)
        cp = analyse_clip(y[s0: s0 + int(WIN_S * SR)], SR)
        if cp.quality.get("usable"):
            out.append(cp)
        if len(out) >= n:
            break
    return out


def cohen_d_cluster(L: np.ndarray, Lg: np.ndarray, R: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict:
    L, R = L[np.isfinite(L)], R[np.isfinite(R)]
    Lg = Lg[: len(L)] if len(Lg) >= len(L) else Lg

    def d(a, b):
        s = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2) + 1e-9
        return float((a.mean() - b.mean()) / s)

    if len(L) < 3 or len(R) < 3:
        return {"d": float("nan"), "ci95": [float("nan")] * 2}
    rng = np.random.default_rng(seed)
    gs = np.unique(Lg)
    bs = []
    for _ in range(n_boot):
        pick = rng.choice(gs, len(gs))
        a = np.concatenate([L[Lg == g] for g in pick])
        b = R[rng.integers(0, len(R), len(R))]
        if len(a) > 2:
            bs.append(d(a, b))
    return {"d": d(L, R), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}


# --------------------------------------------------------------------------- main


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--langs", default="hi,bn,mr,gu,ta,te,kn,ml")
    ap.add_argument("--lectures-json", default="", help="lectures.json from p7_native_register (audio paths)")
    ap.add_argument("--n-read", type=int, default=240, help="read windows per language")
    ap.add_argument("--n-dev", type=int, default=24, help="TTS passages for fitting")
    ap.add_argument("--n-test", type=int, default=60, help="TTS passages for testing")
    ap.add_argument("--n-det", type=int, default=40, help="TTS passages (flat only) that train the teacher-vs-TTS detectors")
    ap.add_argument("--confirm-langs", default="mr,gu,ta,te,kn,ml",
                    help="confirmatory languages for Holm (hi, bn were seen in v2 and are exploratory)")
    ap.add_argument("--knn", type=int, default=10)
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--judges", default="summary,fpca,tokens")
    ap.add_argument("--sweeps", type=int, default=3)
    ap.add_argument("--mos-margin", type=float, default=0.2)
    ap.add_argument("--kit", type=int, default=16)
    ap.add_argument("--dataset", default="SPRINGLab/shiksha")
    ap.add_argument("--hub", default="")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--smoke", action="store_true", help="parameter recovery: 'lectures' are TTS edited with a known theta")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/p7_register_fit")
    ap.add_argument("--log", default="runs/p7_register_fit.jsonl")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.perf_counter()
    langs_req = [l for l in args.langs.split(",") if l in MMS]
    if len(langs_req) > 1 and not args.child:
        return orchestrate(args, sys.argv[1:] if argv is None else list(argv), langs_req, t0)
    from isdub.core.audio import save_audio
    from isdub.p7_regional.features import analyse_clip

    from p3_emphasis_transfer import MMSTTS, Squim
    from p7_native_register import REG_FEATURES, lecture_clips
    from p7_teacher_prosody import feat_matrix

    langs = [l for l in args.langs.split(",") if l in MMS]
    kinds = [k for k in args.judges.split(",") if k]
    lectures = {}
    if args.lectures_json:
        with open(args.lectures_json, encoding="utf-8") as f:
            lectures = json.load(f)
    texts = {}
    if not args.smoke:
        texts = shiksha_sentences([MMS[l] for l in langs], args.dataset, args.hub or os.path.join(args.out, "hub"),
                                  args.n_dev + args.n_test + 20, 6, 22, args.seed)
    try:
        squim = Squim()
    except Exception as e:  # noqa: BLE001 - quality is then reported as unavailable, not invented
        squim = None
        print(f"[p7fit] SQUIM unavailable: {e}", flush=True)
    report = {"config": vars(args), "params": {p: {"neutral": v[0], "grid": v[1]} for p, v in PARAMS.items()}, "langs": {}}
    kit_key = []
    ctx = mp.get_context("fork") if hasattr(os, "fork") else None
    for l in langs:
        t1 = time.perf_counter()
        say = lambda m: print(f"[p7fit] {l}: {m}", flush=True)  # noqa: E731
        try:
            tts = MMSTTS(MMS[l])
        except Exception as e:  # noqa: BLE001
            say(f"no MMS-TTS ({e}); skipped")
            continue
        # ---- TTS passages
        if args.smoke:
            base = ["यह एक परीक्षण वाक्य है जिसमें कई शब्द हैं ।", "हम आज गणित के एक नए विषय पर बात करेंगे ।",
                    "इस समीकरण को ध्यान से देखिए और सोचिए कि इसका हल क्या होगा ।", "पहले हम परिभाषा लिखते हैं और फिर एक उदाहरण लेते हैं ।",
                    "अब इस परिणाम का उपयोग करके हम अगला चरण निकाल सकते हैं ।", "यह विचार बहुत सरल है लेकिन इसका प्रभाव गहरा है ।"]
            rs = np.random.default_rng(1)
            sents = [base[i] for i in rs.integers(0, len(base), 400)]
        else:
            sents = texts.get(MMS[l], [])
        n_need = args.n_dev + args.n_det + args.n_test
        passages = make_passages(sents, n_need + 20, (40, 64))
        preps = []
        for pi, text in enumerate(passages):
            try:
                y0, spans, words = tts(text, seed=pi)
            except Exception as e:  # noqa: BLE001
                say(f"TTS failed: {e}")
                continue
            if len(words) < 20:
                continue
            P = prepare(y0, spans, words, text)
            P["ws"], P["text"], P["pi"] = start_word(P), text, pi
            if P["ws"] is not None:
                preps.append(P)
            if len(preps) >= n_need:
                break
        if len(preps) < (12 if args.smoke else min(45, int(0.8 * n_need))):  # 82185: a fixed 45 skipped a 40-passage smoke
            say(f"only {len(preps)} usable passages; skipped")
            continue
        # disjoint passage sets: DEV (fitting), DET (flat negatives of the detectors), TEST (all conditions)
        n_dev = min(args.n_dev, len(preps) // 4)
        n_det = min(args.n_det, len(preps) // 4)
        dev_i = list(range(n_dev))
        det_i = list(range(n_dev, n_dev + n_det))
        test_i = list(range(n_dev + n_det, len(preps)))
        PREPS.clear()
        PREPS.extend(preps)
        pool = ctx.Pool(args.workers) if (ctx and args.workers > 1 and POOL_OK[0]) else None
        try:
            # ---- lecture and read windows (framing-matched), split by lecture / utterance into DEV and TEST
            if args.smoke:
                truth = {"k": 1.3, "phr": 1.5, "decl": -1.2, "fin": 4.0, "tempo": 1.15, "flen": 1.3, "dpause": 0.3}
                lec_cps, lec_g = [], []
                for j, P in enumerate(preps):
                    c = _features_of((j, truth, 5000 + j))
                    if c is not None:
                        lec_cps.append(c)
                        lec_g.append(f"L{j % 4}")
                read_cps = [c for c in eval_many(pool, [(j, NEUTRAL, 0) for j in range(len(preps))]) if c is not None]
                report.setdefault("smoke_truth", truth)
            else:
                lec_cps, lec_g = [], []
                for lec in lectures.get(l, []):
                    if os.path.exists(lec["path"]):
                        cps = lecture_clips(lec)
                        lec_cps += cps
                        lec_g += [lec["id"]] * len(cps)
                read_cps = read_windows(l, args.n_read, args.seed)
            ids = sorted(set(lec_g))
            if len(ids) < (2 if args.smoke else 4) or len(read_cps) < (4 if args.smoke else 40):
                say(f"not enough data (lectures {len(ids)}, read windows {len(read_cps)})")
                continue
            dev_ids = set(ids[0::2])
            Ld = [c for c, g in zip(lec_cps, lec_g) if g in dev_ids]
            Lt = [c for c, g in zip(lec_cps, lec_g) if g not in dev_ids]
            Lt_g = [g for g in lec_g if g not in dev_ids]
            Rd, Rt = read_cps[0::2], read_cps[1::2]
            F_Ld, F_Rd = feat_matrix(Ld, REG_FEATURES), feat_matrix(Rd, REG_FEATURES)
            F_Lt, F_Rt = feat_matrix(Lt, REG_FEATURES), feat_matrix(Rt, REG_FEATURES)
            scale = robust_scale(np.vstack([F_Ld, F_Rd]))
            say(f"{len(preps)} passages (dev {len(dev_i)}, test {len(test_i)}); lecture windows {len(Ld)} dev / {len(Lt)} test "
                f"from {len(ids)} lectures; read windows {len(Rd)} / {len(Rt)}")
            # ---- register re-check with framing-matched read windows (all windows)
            F_L, F_R = feat_matrix(lec_cps, REG_FEATURES), feat_matrix(read_cps, REG_FEATURES)
            reg = {f: cohen_d_cluster(F_L[:, i], np.array(lec_g), F_R[:, i]) for i, f in enumerate(REG_FEATURES)}
            # ---- fit (no judge involved)
            th_lec, D_lec, path_lec = fit(pool, dev_i, np.nanmedian(F_Ld, 0), scale, REG_FEATURES, args.sweeps, say)
            say(f"teacher fit {json.dumps(th_lec)} D {D_lec:.3f}")
            th_read, D_read, path_read = fit(pool, dev_i, np.nanmedian(F_Rd, 0), scale, REG_FEATURES, args.sweeps, say)
            say(f"readfit {json.dumps(th_read)} D {D_read:.3f}")
            # ---- test conditions
            rrng = np.random.default_rng(args.seed + 77)
            thetas = {"flat": dict(NEUTRAL), "teacher": th_lec, "readfit": th_read,
                      "teacher_pitch": {p: (th_lec[p] if p in PITCH else NEUTRAL[p]) for p in PARAMS},
                      "teacher_timing": {p: (th_lec[p] if p in TIMING else NEUTRAL[p]) for p in PARAMS},
                      "teacher_half": halfway(th_lec)}
            per_rand = {i: randdir(th_lec, rrng) for i in test_i}
            jobs, keys = [], []
            for i in test_i:
                for c in CONDS:
                    jobs.append((i, per_rand[i] if c == "randdir" else thetas[c], 1000 + i))
                    keys.append((i, c))
            for i in det_i:
                jobs.append((i, dict(NEUTRAL), 1000 + i))
                keys.append((i, "det_flat"))
            got = dict(zip(keys, eval_many(pool, jobs)))
        finally:
            if pool:
                if POOL_OK[0]:
                    pool.close()
                    pool.join()
                else:
                    pool.terminate()
        rows = [i for i in test_i if all(got[(i, c)] is not None for c in CONDS)]
        if len(rows) < (4 if args.smoke else 15):
            say(f"only {len(rows)} usable test passages; skipped")
            continue
        clips = {c: [got[(i, c)] for i in rows] for c in CONDS}
        # framing diagnostic: flat TTS analysed as a whole utterance (v1 framing)
        whole = []
        for i in rows:
            y, _ = apply_edit(PREPS[i], NEUTRAL, 1000 + i)
            whole.append(analyse_clip(y, SR))
        # ---- judges on TEST lecture vs TEST read windows
        cps = Lt + Rt
        yv = np.array([1] * len(Lt) + [0] * len(Rt))
        groups = np.array(Lt_g + [f"read{j % 5}" for j in range(len(Rt))])
        per_judge = {}
        for kname in kinds:
            try:
                val = judge_validity(kname, REG_FEATURES, cps, yv, groups, 25)
                jd = make_judge(kname, REG_FEATURES, 25).fit(cps, yv)
            except Exception as e:  # noqa: BLE001
                say(f"judge {kname} failed: {e}")
                continue
            lg = {c: logit(jd.p_lecture(clips[c])) for c in CONDS}
            ok_whole = [w for w in whole if w.quality.get("usable")]
            lg_whole = logit(jd.p_lecture(ok_whole)) if ok_whole else np.array([])
            gap = val["lecture_logit"] - val["read_logit"]
            tests = {"teacher_vs_flat": paired(lg["teacher"], lg["flat"]),
                     "teacher_vs_randdir": paired(lg["teacher"], lg["randdir"]),
                     "readfit_vs_flat": paired(lg["readfit"], lg["flat"], alternative="less"),
                     "half_vs_flat": paired(lg["teacher_half"], lg["flat"]),
                     "pitch_vs_flat": paired(lg["teacher_pitch"], lg["flat"]),
                     "timing_vs_flat": paired(lg["teacher_timing"], lg["flat"])}
            for t in tests.values():
                t["gap_closed"] = t["mean"] / gap if gap > 0 else float("nan")
            per_judge[kname] = {"validity": val, "gap_logit": gap, "tests": tests,
                                "p_lecture": {c: float(np.mean(1 / (1 + np.exp(-v)))) for c, v in lg.items()},
                                "p_lecture_flat_whole_utterance": float(np.mean(1 / (1 + np.exp(-lg_whole)))) if len(lg_whole) else None,
                                "share_judged_lecture": {c: float(np.mean(v > 0)) for c, v in lg.items()}}
        # ---- v3 primary: teacher-vs-TTS detectors. Positives: TEST lecture windows (speakers the fit never saw);
        # negatives: flat TTS windows of the DET passages (never edited, never tested). Scored on TEST passages.
        det_flat = [got[(i, "det_flat")] for i in det_i if got.get((i, "det_flat")) is not None]
        detectors = {}
        if len(det_flat) >= (4 if args.smoke else max(8, min(20, int(0.6 * len(det_i))))):
            dcps = Lt + det_flat
            dy = np.array([1] * len(Lt) + [0] * len(det_flat))
            dgroups = np.array(Lt_g + [f"tts{j % 5}" for j in range(len(det_flat))])
            for kname in kinds:
                try:
                    val = judge_validity(kname, REG_FEATURES, dcps, dy, dgroups, 25)
                    jd = make_judge(kname, REG_FEATURES, 25).fit(dcps, dy)
                except Exception as e:  # noqa: BLE001
                    say(f"detector {kname} failed: {e}")
                    continue
                lg = {c: logit(jd.p_lecture(clips[c])) for c in CONDS}
                gap = val["lecture_logit"] - val["read_logit"]  # here: teacher - TTS CV logit
                tests = {"teacher_vs_flat": paired(lg["teacher"], lg["flat"]),
                         "teacher_vs_randdir": paired(lg["teacher"], lg["randdir"]),
                         "teacher_vs_readfit": paired(lg["teacher"], lg["readfit"]),
                         "half_vs_flat": paired(lg["teacher_half"], lg["flat"]),
                         "pitch_vs_flat": paired(lg["teacher_pitch"], lg["flat"]),
                         "timing_vs_flat": paired(lg["teacher_timing"], lg["flat"])}
                for t in tests.values():
                    t["gap_closed"] = t["mean"] / gap if gap > 0 else float("nan")
                detectors[kname] = {"validity": {"cv_auc": val["cv_auc"], "teacher_logit": val["lecture_logit"],
                                                 "tts_logit": val["read_logit"], "cv_acc": val["cv_acc"]},
                                    "gap_logit": gap, "tests": tests,
                                    "p_teacher": {c: float(np.mean(1 / (1 + np.exp(-v)))) for c, v in lg.items()},
                                    "share_judged_teacher": {c: float(np.mean(v > 0)) for c, v in lg.items()}}
                say(f"[detector {kname}] AUC {val['cv_auc']:.3f}; P(teacher) flat {detectors[kname]['p_teacher']['flat']:.2f} "
                    f"half {detectors[kname]['p_teacher']['teacher_half']:.2f} teacher {detectors[kname]['p_teacher']['teacher']:.2f} "
                    f"readfit {detectors[kname]['p_teacher']['readfit']:.2f} randdir {detectors[kname]['p_teacher']['randdir']:.2f}; "
                    f"teacher>flat p {tests['teacher_vs_flat']['p']:.2g}")
        else:
            say(f"only {len(det_flat)} detector negatives; detectors skipped")
        # ---- v3 typicality without a classifier: mean distance to the k nearest TEST lecture (read) windows
        scale_k = robust_scale(np.vstack([F_Lt, F_Rt]))
        okc = np.isfinite(scale_k)
        fill = np.nanmedian(np.vstack([F_Lt, F_Rt]), 0)

        def _std(F):
            F = np.where(np.isfinite(F), F, fill)
            return (F[:, okc] - fill[okc]) / scale_k[okc]

        ZL, ZR = _std(F_Lt), _std(F_Rt)

        def knn(F, Z):
            D = np.sqrt(((_std(F)[:, None, :] - Z[None, :, :]) ** 2).sum(-1))
            k = min(args.knn, Z.shape[0])
            return np.sort(D, 1)[:, :k].mean(1)

        Fc0 = {c: feat_matrix(clips[c], REG_FEATURES) for c in CONDS}
        kl = {c: knn(Fc0[c], ZL) for c in CONDS}
        kr = {c: knn(Fc0[c], ZR) for c in CONDS}
        typicality = {"knn_to_lecture": {c: float(np.median(v)) for c, v in kl.items()},
                      "knn_to_read": {c: float(np.median(v)) for c, v in kr.items()},
                      "tests": {"teacher_nearer_lecture_than_flat": paired(kl["teacher"], kl["flat"], alternative="less"),
                                "teacher_nearer_lecture_than_randdir": paired(kl["teacher"], kl["randdir"], alternative="less"),
                                "teacher_nearer_lecture_than_readfit": paired(kl["teacher"], kl["readfit"], alternative="less"),
                                "readfit_nearer_read_than_flat": paired(kr["readfit"], kr["flat"], alternative="less"),
                                "readfit_nearer_read_than_teacher": paired(kr["readfit"], kr["teacher"], alternative="less")}}
        # ---- H5: distance to held-out lecture medians (bootstrap over passages)
        scale_t = robust_scale(np.vstack([F_Lt, F_Rt]))
        tgt_t, tgt_r = np.nanmedian(F_Lt, 0), np.nanmedian(F_Rt, 0)
        Fc = {c: feat_matrix(clips[c], REG_FEATURES) for c in CONDS}
        brng = np.random.default_rng(3)
        dist = {}
        for c in CONDS:
            dist[c] = {"to_lecture": distance(Fc[c], tgt_t, scale_t), "to_read": distance(Fc[c], tgt_r, scale_t)}
        bs = []
        for _ in range(1000):
            ii = brng.integers(0, len(rows), len(rows))
            bs.append(distance(Fc["flat"][ii], tgt_t, scale_t) - distance(Fc["teacher"][ii], tgt_t, scale_t))
        dist["flat_minus_teacher_to_lecture"] = [float(np.mean(bs)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        # ---- quality (full passages) and audio
        qrows = []
        # SQUIM's non-matching reference: flat TTS of a DET passage (never tested), so no test passage is scored
        # against its own flat rendering (v2 used test row 0's flat, which favoured flat on that row)
        ref = apply_edit(PREPS[det_i[0]], NEUTRAL, 7)[0].astype(np.float32) if det_i else None
        for n_, i in enumerate(rows):
            ys = {c: apply_edit(PREPS[i], per_rand[i] if c == "randdir" else thetas[c], 1000 + i)[0].astype(np.float32)
                  for c in ("flat", "teacher", "teacher_half", "readfit", "randdir")}
            if squim is not None:
                ref = ys["flat"] if ref is None else ref
                q = {}
                for c in ("flat", "teacher", "teacher_half", "randdir"):
                    try:
                        q.update({f"{c}_{m}": v for m, v in squim(ys[c], ref).items()})
                    except Exception as ex:  # noqa: BLE001
                        say(f"squim failed: {ex}")
                qrows.append(q)
            if n_ < args.kit:
                kd = os.path.join(args.out, "kit", l)
                os.makedirs(kd, exist_ok=True)
                order = ["flat", "teacher"]
                np.random.default_rng(9000 + i).shuffle(order)
                for kk, c in enumerate(order):
                    save_audio(os.path.join(kd, f"p{i:03d}_{'ab'[kk]}.wav"), ys[c], SR)
                kit_key.append({"lang": l, "item": f"p{i:03d}", "a": order[0], "b": order[1], "text": PREPS[i]["text"]})
            if n_ < 3:
                ed = os.path.join(args.out, "examples", l)
                os.makedirs(ed, exist_ok=True)
                for c in ("flat", "teacher_half", "teacher", "readfit"):
                    save_audio(os.path.join(ed, f"p{i:03d}_{c}.wav"), ys[c], SR)
        res = {"n_test": len(rows), "n_dev": len(dev_i), "share_breaks_aligned": float(np.mean([P["aligned"] for P in PREPS])), "n_lectures": len(ids), "n_lecture_windows": len(lec_cps),
               "n_read_windows": len(read_cps), "theta_teacher": th_lec, "theta_readfit": th_read,
               "fit": {"teacher": {"D_dev": D_lec, "path": path_lec}, "readfit": {"D_dev": D_read, "path": path_read}},
               "n_det": len(det_flat), "detectors": detectors, "typicality": typicality,
               "judges": per_judge, "distance": dist, "register_framing_matched": reg,
               "features": {c: {f: float(np.nanmedian(Fc[c][:, i])) for i, f in enumerate(REG_FEATURES)} for c in CONDS},
               "features_lecture_test": {f: float(tgt_t[i]) for i, f in enumerate(REG_FEATURES)},
               "features_read_test": {f: float(tgt_r[i]) for i, f in enumerate(REG_FEATURES)}}
        q = [r for r in qrows if "flat_mos" in r and "teacher_mos" in r]
        if q:
            d = np.array([r["teacher_mos"] - r["flat_mos"] for r in q])
            bq = [d[np.random.default_rng(b).integers(0, len(d), len(d))].mean() for b in range(2000)]
            res["quality"] = {c: {m: float(np.mean([r[f"{c}_{m}"] for r in q if f"{c}_{m}" in r])) for m in ("mos", "stoi", "pesq", "si_sdr")}
                              for c in ("flat", "teacher", "teacher_half", "randdir")}
            res["quality"]["teacher_minus_flat_mos"] = [float(d.mean()), float(np.percentile(bq, 2.5)), float(np.percentile(bq, 97.5))]
            res["quality"]["non_inferior"] = bool(np.percentile(bq, 2.5) > -args.mos_margin)
            qh = [r for r in q if "teacher_half_mos" in r]
            if qh:
                dh = np.array([r["teacher_half_mos"] - r["flat_mos"] for r in qh])
                bh = [dh[np.random.default_rng(b).integers(0, len(dh), len(dh))].mean() for b in range(2000)]
                res["quality"]["half_minus_flat_mos"] = [float(dh.mean()), float(np.percentile(bh, 2.5)), float(np.percentile(bh, 97.5))]
                res["quality"]["half_non_inferior"] = bool(np.percentile(bh, 2.5) > -args.mos_margin)
        report["langs"][l] = res
        for kname, pj in per_judge.items():
            t = pj["tests"]
            say(f"[{kname}] AUC {pj['validity']['cv_auc']:.3f}; P(lecture) whole-utterance flat {pj['p_lecture_flat_whole_utterance']} | "
                f"window flat {pj['p_lecture']['flat']:.2f} teacher {pj['p_lecture']['teacher']:.2f} readfit {pj['p_lecture']['readfit']:.2f} "
                f"randdir {pj['p_lecture']['randdir']:.2f}; gap closed {t['teacher_vs_flat']['gap_closed']:+.2f} (p {t['teacher_vs_flat']['p']:.2g})")
        say(f"distance to test lectures flat {dist['flat']['to_lecture']:.3f} -> teacher {dist['teacher']['to_lecture']:.3f}; "
            f"MOS diff {json.dumps(res.get('quality', {}).get('teacher_minus_flat_mos'))}; {time.perf_counter() - t1:.0f}s")
        trial(args, "register-fit", lambda r=res: r,
              lambda r: {f"gap_closed_{k}": v["tests"]["teacher_vs_flat"]["gap_closed"] for k, v in r["judges"].items()}, l)
        with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as f:  # incremental
            json.dump(report, f, ensure_ascii=False, indent=1, default=float)

    finalize(args, report)
    if kit_key:
        os.makedirs(os.path.join(args.out, "kit"), exist_ok=True)
        with open(os.path.join(args.out, "kit", "answer_key.csv"), "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(kit_key[0]))
            w.writeheader()
            w.writerows(kit_key)
    write_summary(args, report)
    print(f"[p7fit] done in {time.perf_counter() - t0:.0f}s")


def finalize(args, report):
    """Holm over languages, separately for the confirmatory set and the exploratory rest; writes report.json."""
    confirm = set(l for l in args.confirm_langs.split(",") if l)
    ls = list(report["langs"])
    sets = {"confirmatory": [l for l in ls if l in confirm], "exploratory": [l for l in ls if l not in confirm]}
    report["language_sets"] = sets
    for section in ("judges", "detectors"):
        for k in sorted({k for l in ls for k in report["langs"][l].get(section, {})}):
            for tn in sorted({t for l in ls for t in report["langs"][l].get(section, {}).get(k, {}).get("tests", {})}):
                for members in sets.values():
                    idx = [l for l in members if tn in report["langs"][l].get(section, {}).get(k, {}).get("tests", {})]
                    for l, q in zip(idx, holm([report["langs"][l][section][k]["tests"][tn]["p"] for l in idx]) if idx else []):
                        report["langs"][l][section][k]["tests"][tn]["p_holm"] = q
    for tn in sorted({t for l in ls for t in report["langs"][l].get("typicality", {}).get("tests", {})}):
        for members in sets.values():
            idx = [l for l in members if tn in report["langs"][l].get("typicality", {}).get("tests", {})]
            for l, q in zip(idx, holm([report["langs"][l]["typicality"]["tests"][tn]["p"] for l in idx]) if idx else []):
                report["langs"][l]["typicality"]["tests"][tn]["p_holm"] = q
    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1, default=float)


def _strip_opts(argv: list, names: set) -> list:
    out, skip = [], False
    for a in argv:
        if skip:
            skip = False
            continue
        key = a.split("=", 1)[0]
        if key in names:
            skip = "=" not in a
            continue
        out.append(a)
    return out


def orchestrate(args, argv: list, langs: list, t0: float):
    """One child process per language (80516 ran out of memory at the third language in one process), then
    merge their reports, apply Holm across languages and write the summary. A failed child is reported, not hidden."""
    import subprocess

    base = _strip_opts(argv, {"--langs", "--out", "--log"})
    report = {"config": vars(args), "params": {p: {"neutral": v[0], "grid": v[1]} for p, v in PARAMS.items()}, "langs": {},
              "children": {}}
    keys = []
    for l in langs:
        sub = os.path.join(args.out, f"lang_{l}")
        cmd = [sys.executable, os.path.abspath(__file__), *base, "--child", "--langs", l, "--out", sub,
               "--log", args.log]
        t1 = time.perf_counter()
        rc = subprocess.call(cmd)
        report["children"][l] = {"returncode": rc, "seconds": round(time.perf_counter() - t1)}
        rp = os.path.join(sub, "report.json")
        if rc == 0 and os.path.exists(rp):
            with open(rp, encoding="utf-8") as f:
                r = json.load(f)
            report["langs"].update(r.get("langs", {}))
            if l not in r.get("langs", {}):
                report["children"][l]["skipped"] = True
                print(f"[p7fit] {l}: child finished but produced no result (skipped inside; see its log lines)", flush=True)
            if r.get("smoke_truth"):
                report["smoke_truth"] = r["smoke_truth"]
            kp = os.path.join(sub, "kit", "answer_key.csv")
            if os.path.exists(kp):
                with open(kp, encoding="utf-8") as f:
                    keys += [dict(row, path=f"lang_{l}/kit/{row['lang']}/{row['item']}_[ab].wav") for row in csv.DictReader(f)]
        else:
            print(f"[p7fit] {l}: child failed (return code {rc})", flush=True)
        finalize(args, report)  # incremental merged report
    if keys:
        os.makedirs(os.path.join(args.out, "kit"), exist_ok=True)
        with open(os.path.join(args.out, "kit", "answer_key.csv"), "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(keys[0]))
            w.writeheader()
            w.writerows(keys)
    write_summary(args, report)
    print(f"[p7fit] done in {time.perf_counter() - t0:.0f}s")


def write_summary(args, report):
    def cell(t):
        return f"{t['gap_closed']:+.2f} (p={t.get('p_holm', t['p']):.2g})"

    def dcell(t):  # detectors: mean logit change with its bootstrap CI (gap-closed is undefined when the CV gap <= 0)
        return f"{t['mean']:+.2f} [{t['ci'][0]:+.2f}, {t['ci'][1]:+.2f}] (p={t.get('p_holm', t['p']):.2g})"

    sets = report.get("language_sets", {})
    md = ["# P7 v3: TTS prosody fitted to the native-teacher register", "",
          f"Confirmatory languages (Holm within this set): {', '.join(sets.get('confirmatory', [])) or '-'}; "
          f"exploratory (seen in v2): {', '.join(sets.get('exploratory', [])) or '-'}.", "",
          "## Primary: teacher-vs-TTS detectors", "",
          "Detector = classifier trained on TEST-lecture windows (teachers the fit never saw) vs flat TTS windows of DET passages",
          "(never edited or tested), 5-fold CV grouped by lecture. Scored on TEST passages. P(teacher) up = harder to tell from a",
          "real teacher. Cells: mean change in detector logit per passage [95% bootstrap CI] (p: one-sided Wilcoxon over",
          f"passages, Holm over languages within the set). A detector with CV AUC < {DET_MIN_AUC} cannot tell teachers from",
          "flat TTS, so its rows are marked INVALID and not used for any claim (declared before the full run).", "",
          "| lang | set | detector | AUC | P(teacher) flat -> half -> teacher (readfit, randdir) | teacher > flat | teacher > randdir | "
          "teacher > readfit | half > flat | pitch only | timing only |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for l, r in report["langs"].items():
        tag = "conf" if l in sets.get("confirmatory", []) else "expl"
        for k, pj in r.get("detectors", {}).items():
            t, p = pj["tests"], pj["p_teacher"]
            auc = pj["validity"]["cv_auc"]
            lab = f"{auc:.3f}" if auc >= DET_MIN_AUC else f"{auc:.3f} INVALID"
            md.append(f"| {l} | {tag} | {k} | {lab} | {p['flat']:.2f} -> {p['teacher_half']:.2f} -> {p['teacher']:.2f} "
                      f"({p['readfit']:.2f}, {p['randdir']:.2f}) | {dcell(t['teacher_vs_flat'])} | {dcell(t['teacher_vs_randdir'])} | "
                      f"{dcell(t['teacher_vs_readfit'])} | {dcell(t['half_vs_flat'])} | {dcell(t['pitch_vs_flat'])} | {dcell(t['timing_vs_flat'])} |")
    md += ["", "## Typicality without a classifier (mean distance to the 10 nearest TEST windows, 18 standardised features)", "",
           "| lang | set | to lecture: flat / teacher / randdir / readfit | teacher nearer lecture than flat | than randdir | "
           "than readfit | to read: flat / teacher / readfit | readfit nearer read than flat |", "|---|---|---|---|---|---|---|---|"]

    def pc(t):
        return f"{t['mean']:+.3f} (p={t.get('p_holm', t['p']):.2g})"

    for l, r in report["langs"].items():
        ty = r.get("typicality")
        if not ty:
            continue
        tag = "conf" if l in sets.get("confirmatory", []) else "expl"
        a, b, t = ty["knn_to_lecture"], ty["knn_to_read"], ty["tests"]
        md.append(f"| {l} | {tag} | {a['flat']:.2f} / {a['teacher']:.2f} / {a['randdir']:.2f} / {a['readfit']:.2f} | "
                  f"{pc(t['teacher_nearer_lecture_than_flat'])} | {pc(t['teacher_nearer_lecture_than_randdir'])} | "
                  f"{pc(t['teacher_nearer_lecture_than_readfit'])} | {b['flat']:.2f} / {b['teacher']:.2f} / {b['readfit']:.2f} | "
                  f"{pc(t['readfit_nearer_read_than_flat'])} |")
    md += ["", "## Secondary (v2 measure): lecture-vs-read judges", "",
           "These reward any move along the lecture-read axis, including overshoot beyond real teachers; v2 showed flat MMS-TTS",
           "already exceeds teachers in pitch spread, so they are kept for comparison only.", ""]
    md += [
          "",
          "All clips are 8 s windows cut inside running speech. Judges: TEST lectures vs TEST read windows, 5-fold CV grouped by",
          "lecture. Edits are fitted on DEV lectures/passages by feature-median distance (no judge). Gap closed = mean logit",
          "change / (lecture - read CV logit). p: one-sided Wilcoxon over test passages, Holm over languages.", "",
          "| lang | judge | AUC | P(lecture) flat whole-utt -> flat window -> half -> teacher (readfit, randdir) | teacher vs flat | "
          "half vs flat | teacher vs randdir | readfit vs flat (less) | pitch only | timing only |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for l, r in report["langs"].items():
        for k, pj in r["judges"].items():
            t, p = pj["tests"], pj["p_lecture"]
            w = pj["p_lecture_flat_whole_utterance"]
            md.append(f"| {l} | {k} | {pj['validity']['cv_auc']:.3f} | {w if w is None else round(w, 2)} -> {p['flat']:.2f} -> "
                      f"{p['teacher_half']:.2f} -> {p['teacher']:.2f} ({p['readfit']:.2f}, {p['randdir']:.2f}) | {cell(t['teacher_vs_flat'])} | "
                      f"{cell(t['half_vs_flat'])} | {cell(t['teacher_vs_randdir'])} | "
                      f"{cell(t['readfit_vs_flat'])} | {cell(t['pitch_vs_flat'])} | {cell(t['timing_vs_flat'])} |")
    md += ["", "Fitted edits, distance to held-out lecture medians, quality:", ""]
    for l, r in report["langs"].items():
        q = r.get("quality", {}).get("teacher_minus_flat_mos")
        dd = r["distance"]
        md.append(f"- {l}: teacher {json.dumps(r['theta_teacher'])}; readfit {json.dumps(r['theta_readfit'])}; distance to test lectures "
                  f"flat {dd['flat']['to_lecture']:.2f} -> teacher {dd['teacher']['to_lecture']:.2f} "
                  f"(diff {dd['flat_minus_teacher_to_lecture'][0]:+.2f} [{dd['flat_minus_teacher_to_lecture'][1]:+.2f}, "
                  f"{dd['flat_minus_teacher_to_lecture'][2]:+.2f}]); MOS teacher - flat " + (f"{q[0]:+.2f} [{q[1]:+.2f}, {q[2]:+.2f}]" if q else "n/a")
                  + "; half - flat " + (lambda h: f"{h[0]:+.2f} [{h[1]:+.2f}, {h[2]:+.2f}]" if h else "n/a")(r.get("quality", {}).get("half_minus_flat_mos")))
    md += ["", "Register effects with framing-matched read windows (Cohen's d lecture - read [95% CI], lecture-cluster bootstrap):", ""]
    for l, r in report["langs"].items():
        g = r["register_framing_matched"]
        md.append(f"- {l}: " + "; ".join(f"{f} {g[f]['d']:+.2f} [{g[f]['ci95'][0]:+.2f}, {g[f]['ci95'][1]:+.2f}]"
                                         for f in ("f0_range_st", "f0_std_st", "phrase_level_std_st", "pause_rate", "pause_mean_s", "art_rate")
                                         if f in g))
    if "smoke_truth" in report:
        md += ["", f"Smoke parameter recovery, truth {json.dumps(report['smoke_truth'])}"]
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
