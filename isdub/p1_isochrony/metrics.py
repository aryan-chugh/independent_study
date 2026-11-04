"""P1 evaluation: visual disruption, interpolation fidelity, duration fit."""
from __future__ import annotations

import time
from typing import Sequence

import numpy as np

from ..core.video import iter_frames
from .path_a_microhold import HoldSchedule
from .path_b_interpolate import Interpolator
from .path_c_constrained_mt import ConstrainedResult


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return float("inf") if mse == 0 else 10 * np.log10(255.0**2 / mse)


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Gray-scale SSIM (Wang et al. 2004) with an 11x11 Gaussian window."""
    import cv2

    if a.ndim == 3:
        a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
        b = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    a, b = a.astype(np.float64), b.astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2

    def g(x):
        return cv2.GaussianBlur(x, (11, 11), 1.5)

    mu_a, mu_b = g(a), g(b)
    va, vb, cov = g(a * a) - mu_a**2, g(b * b) - mu_b**2, g(a * b) - mu_a * mu_b
    m = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (va + vb + c2))
    return float(m.mean())


def leave_one_out(video: str, interp: Interpolator, n: int = 20, max_side: int | None = 480,
                  min_changed: float = 0.001, max_changed: float = 0.25) -> dict:
    """Drop frame k, rebuild it from k-1 and k+1 at t=0.5, compare to the truth.

    Only triplets with visible motion are scored: static triplets are trivially
    perfect and would inflate every backend equally, and triplets where more
    than ``max_changed`` of the pixels change are cuts, where interpolation is
    meaningless. Motion is measured as the fraction of pixels changing by more
    than 20 grey levels, which still registers a small moving pointer on an
    otherwise static slide.
    """
    frames = [f for _, f in iter_frames(video, max_side=max_side)]

    def changed(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.mean(np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=-1) > 20))

    idx = [k for k in range(1, len(frames) - 1) if min_changed < changed(frames[k - 1], frames[k + 1]) < max_changed]
    if not idx:
        return {"loo_n": 0}
    pick = np.linspace(0, len(idx) - 1, min(n, len(idx))).round().astype(int)
    ps, ss, ts = [], [], []
    for j in pick:
        k = idx[j]
        t0 = time.perf_counter()
        mid = interp(frames[k - 1], frames[k + 1], 0.5)
        ts.append(time.perf_counter() - t0)
        ps.append(min(psnr(mid, frames[k]), 60.0))
        ss.append(ssim(mid, frames[k]))
    return {"loo_n": len(pick), "loo_psnr": float(np.mean(ps)), "loo_ssim": float(np.mean(ss)),
            "loo_ms_per_frame": 1000 * float(np.mean(ts))}


def temporal_smoothness(video: str, max_side: int = 160) -> dict:
    """Consecutive-frame difference statistics of a rendered output.

    Holds show up as zero-difference runs followed by a jump (high spike
    ratio); good slow motion keeps differences small and even.
    """
    prev, diffs = None, []
    for _, f in iter_frames(video, max_side=max_side, gray=True):
        f = f.astype(np.int16)
        if prev is not None:
            diffs.append(float(np.mean(np.abs(f - prev))))
        prev = f
    d = np.asarray(diffs)
    if d.size == 0:
        return {}
    moving = d[d > 0.05]
    return {"diff_mean": float(d.mean()), "diff_std": float(d.std()),
            "spike_ratio": float(d.max() / (np.median(moving) if moving.size else 1e-6)),
            "frozen_frac": float(np.mean(d <= 0.05))}


def hold_metrics(s: HoldSchedule) -> dict:
    motion = s.motion
    mean_motion = float(motion.mean()) if motion.size else 0.0
    hold_motion = [float(motion[h.frame]) for h in s.holds]
    return {
        "total_hold_s": s.total_hold_s,
        "n_holds": len(s.holds),
        "max_hold_s": max((h.n_frames / s.fps for h in s.holds), default=0.0),
        "disruption": sum(float(motion[h.frame]) * h.n_frames / s.fps for h in s.holds),
        "pct_at_pause": 100.0 * sum(h.at_pause for h in s.holds) / len(s.holds) if s.holds else 0.0,
        "motion_at_holds_rel": (float(np.mean(hold_motion)) / mean_motion) if hold_motion and mean_motion else 0.0,
        "unabsorbed_s": sum(s.unabsorbed.values()),
    }


def duration_fit(results: Sequence[ConstrainedResult], tol: float = 0.10) -> dict:
    """Duration error with invalid outputs counted as total failures (error 1.0).

    An empty line "fits" any target with ratio 0, so averaging only valid
    results would reward a model that gives up; ``dur_err_mean`` charges them.
    """
    valid = [getattr(r, "valid", True) for r in results]
    ratios = np.array([r.ratio if v else 0.0 for r, v in zip(results, valid)])
    errs = np.where(valid, np.abs(ratios - 1), 1.0)
    fids = [r.fidelity for r in results if r.fidelity is not None]
    out = {
        "dur_err_mean": float(np.mean(errs)),
        "pct_within_tol": 100.0 * float(np.mean(errs <= tol)),
        "ratio_mean": float(ratios[np.array(valid, bool)].mean()) if any(valid) else 0.0,
        "pct_valid": 100.0 * float(np.mean(valid)),
        "rounds_mean": float(np.mean([r.rounds for r in results])),
    }
    if fids:
        out["chrf_vs_ref"] = float(np.mean(fids))
    return out
