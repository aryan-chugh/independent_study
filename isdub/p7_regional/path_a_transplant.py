"""Path A - profile transplant: move a TTS clip's prosody toward a measured profile, signal processing only.

Pipeline (all classical, no training):

1. WORLD analysis (F0 by Harvest, spectral envelope by CheapTrick, aperiodicity by D4C).
2. **Pitch**: per phrase, (a) scale the pitch excursions around the phrase's trend toward the
   profile's phrase span, (b) tilt the trend toward the profile's declination, and, only when
   asked for (``final_tone=True`` / ``use_templates=True``), (c) steer the phrase-final movement
   toward a boundary-tone class drawn from the profile's measured shares and (d) blend in a
   contour template drawn from its template histogram. (a)+(b) are the defaults because the
   literature supports span as the regionally varying pitch dimension while (c) and (d) rest on
   contested descriptions. Absolute F0 level is never changed. Every step is scaled by ``alpha``
   and the *change* is smoothed and hard-limited.
3. **Rhythm**: stretch/compress sonorant-voiced intervals in the log domain so their
   variability moves toward the profile's nPVI, lengthen the phrase-final interval toward
   the profile's final lengthening, then renormalise so the **total duration is unchanged**
   (``duration_neutral=True``, the default: P1's isochrony budgets depend on it).
4. WORLD resynthesis at the original length, original loudness.

``protect_spans`` (seconds) are left untouched with 50 ms cross-fades: pass the timestamps of
English technical terms embedded in a Bengali/Odia/Telugu sentence so they keep their own
(English) prosody.

Honest costs: WORLD resynthesis is not transparent (``alpha=0`` still passes through the
vocoder; use that as the control when measuring the cost of the transform), and the rhythm
proxy and contour surgery act on *measured* intervals, so on mis-measured input they can only
do as well as the measurement. Large alpha on extreme profiles is clamped by :class:`Limits`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .features import HOP_S, analyse_clip, fix_octave_errors, npvi, resample, to_mono
from .profile import TONAL_LANGS, Profile, ProfileError


@dataclass
class Limits:
    """Hard naturalness limits; these are what keep alpha=1 on an extreme profile intelligible.

    The defaults are deliberately small ("a couple of semitones of span, interval changes of
    about 15%"), following the survey's guidance that modest edits stay clean and that
    absolute F0 *level* is speaker-dominated and must not be touched. ``Limits.aggressive()``
    is the earlier, much larger envelope; it exists for ablations and the stress suite.
    """

    max_pitch_shift_st: float = 2.5        # |new - old| per frame
    max_span_change_st: float = 2.0        # change of the phrase span (p95 - p5), in semitones
    pitch_floor_st: float = -12.0          # absolute range re clip median
    pitch_ceil_st: float = 14.0
    max_range_scale: float = 1.5
    max_tilt_st: float = 2.0               # total added declination per phrase
    max_final_change_st: float = 3.0
    max_interval_scale: tuple = (0.85, 1.15)
    max_gamma: tuple = (0.7, 1.3)          # rhythm-variability exponent
    max_rate_scale: tuple = (0.9, 1.1)
    smooth_frames: int = 9                 # smoothing of the pitch *change* (45 ms)

    @classmethod
    def aggressive(cls) -> "Limits":
        return cls(max_pitch_shift_st=4.0, max_span_change_st=8.0, max_range_scale=1.8, max_tilt_st=4.0,
                   max_final_change_st=5.0, max_interval_scale=(0.6, 1.6), max_gamma=(0.5, 1.8), max_rate_scale=(0.8, 1.25))


@dataclass
class TransplantResult:
    y: np.ndarray
    sr: int
    info: dict = field(default_factory=dict)


def _protect_weights(spans, T: int, ramp_s: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """(smooth weight in [0,1] with 0 inside spans, boolean mask of frames inside spans)."""
    w = np.ones(T)
    mask = np.zeros(T, bool)
    r = max(1, int(ramp_s / HOP_S))
    for a, b in spans or []:
        a, b = float(a), float(b)
        if not (np.isfinite(a) and np.isfinite(b)) or b <= a:
            continue
        ia, ib = int(max(0, np.floor(a / HOP_S))), int(min(T, np.ceil(b / HOP_S)))
        if ib <= ia:
            continue
        mask[ia:ib] = True
        w[ia:ib] = 0.0
        lo, hi = max(0, ia - r), min(T, ib + r)
        if ia > lo:  # fade out before the span
            fade = 0.5 + 0.5 * np.cos(np.pi * (np.arange(ia - lo) + 1) / (ia - lo + 1))
            w[lo:ia] = np.minimum(w[lo:ia], fade)
        if hi > ib:  # fade back in after it
            fade = 0.5 - 0.5 * np.cos(np.pi * (np.arange(hi - ib) + 1) / (hi - ib + 1))
            w[ib:hi] = np.minimum(w[ib:hi], fade)
    return w, mask


def _smooth_delta(delta: np.ndarray, voiced: np.ndarray, k: int) -> np.ndarray:
    """Smooth a pitch-change field over voiced runs (gaps are bridged, then masked back out)."""
    if voiced.sum() < 3:
        return np.zeros_like(delta)
    x = np.arange(len(delta))
    filled = np.interp(x, x[voiced], delta[voiced])
    ker = np.bartlett(k + 2)[1:-1]
    ker = ker / ker.sum()
    sm = np.convolve(np.pad(filled, (k, k), mode="edge"), ker, mode="same")[k:-k]
    return np.where(voiced, sm, 0.0)


def _final_delta(seg: np.ndarray) -> float:
    v = np.isfinite(seg)
    vi = np.where(v)[0]
    if len(vi) < 30:
        return float("nan")
    idx = np.arange(len(seg))
    t_end = vi[-1]
    last = seg[(idx > t_end - int(0.15 / HOP_S)) & (idx <= t_end) & v]
    prev = seg[(idx > t_end - int(0.40 / HOP_S)) & (idx <= t_end - int(0.15 / HOP_S)) & v]
    return float(np.mean(last) - np.mean(prev)) if len(last) >= 8 and len(prev) >= 12 else float("nan")


def _modify_pitch(f0: np.ndarray, phrases, profile: Profile, alpha: float, lim: Limits, w_protect: np.ndarray,
                  rng: np.random.Generator, use_templates: bool, final_tone: bool, info: dict) -> np.ndarray:
    T = len(f0)
    voiced = f0 > 0
    if voiced.sum() < 20:
        return f0
    med = float(np.median(f0[voiced]))
    st = np.full(T, np.nan)
    st[voiced] = 12 * np.log2(f0[voiced] / med)
    delta = np.zeros(T)
    shares = np.asarray(profile.final_shares, float)
    shares = shares / shares.sum()
    n_mod, classes_used, range_factors = 0, [], []
    for pa, pb in phrases:
        pa, pb = int(max(pa, 0)), int(min(pb, T))
        seg = st[pa:pb]
        v = np.isfinite(seg)
        dur = (pb - pa) * HOP_S
        if dur < 0.4 or v.sum() < 20:
            continue
        t = np.arange(len(seg)) * HOP_S
        body = v & (t < dur - 0.3) if dur >= 1.1 else v
        if body.sum() > 15:
            slope, icpt = np.polyfit(t[body], seg[body], 1)
        else:
            slope, icpt = 0.0, float(np.nanmean(seg))
        trend = icpt + slope * t
        dev = np.where(v, seg - trend, 0.0)
        span_cur = float(np.percentile(seg[v], 95) - np.percentile(seg[v], 5))
        # (a) pitch excursions
        k_eff = 1.0
        if np.isfinite(profile.phrase_span_st) and span_cur > 0.3:
            k = float(np.clip(profile.phrase_span_st / span_cur, 1 / lim.max_range_scale, lim.max_range_scale))
            k_eff = k ** alpha
            # also bound the absolute change of the span (a couple of semitones at most)
            k_eff = float(np.clip(k_eff, 1 - lim.max_span_change_st / span_cur, 1 + lim.max_span_change_st / span_cur))
            k_eff = max(k_eff, 0.2)
            range_factors.append(k_eff)
        dev_new = dev * k_eff
        # (d) contour template, blended in at low weight
        if use_templates and profile.template_hist is not None and profile.library is not None and \
                np.isfinite(profile.template_hist).all() and alpha > 0:
            tpl = profile.library.centroids[int(rng.choice(len(profile.template_hist), p=profile.template_hist / profile.template_hist.sum()))]
            tpl_r = np.interp(np.linspace(0, len(tpl) - 1, len(seg)), np.arange(len(tpl)), tpl)
            rng_tpl = np.ptp(tpl_r) + 1e-6
            scale = float(np.clip((np.percentile(dev_new[v], 95) - np.percentile(dev_new[v], 5) + 1e-6) / rng_tpl, 0.3, 3.0))
            wgt = 0.35 * alpha
            dev_new = np.where(v, (1 - wgt) * dev_new + wgt * tpl_r * scale, 0.0)
        # (b) declination: move the trend slope toward the profile's, bounded
        tilt = np.zeros_like(t)
        if np.isfinite(profile.declination_st_s):
            d_slope = alpha * (profile.declination_st_s - slope)
            tc = float(np.mean(t[body])) if body.any() else dur / 2
            tilt = np.clip(d_slope * (t - tc), -lim.max_tilt_st, lim.max_tilt_st)
        new = trend + tilt + dev_new
        # (c) boundary tone (opt-in)
        if final_tone and dur >= 0.6:
            cls = int(rng.choice(3, p=shares))
            classes_used.append(("rise", "fall", "level")[cls])
            d_cur = _final_delta(np.where(v, new, np.nan))
            if np.isfinite(d_cur):
                change = float(np.clip(alpha * (profile.final_deltas[cls] - d_cur), -lim.max_final_change_st, lim.max_final_change_st))
                ramp = np.clip((t - (dur - 0.25)) / 0.25, 0, 1)
                new = new + change * (0.5 - 0.5 * np.cos(np.pi * ramp))
        d = np.where(v, new - seg, 0.0)
        delta[pa:pb] = d
        n_mod += 1
    if n_mod == 0:
        info["pitch_note"] = "no phrase long enough for pitch reshaping"
        return f0
    delta = _smooth_delta(delta, voiced, lim.smooth_frames)
    delta = np.clip(delta, -lim.max_pitch_shift_st, lim.max_pitch_shift_st) * w_protect
    new_st = np.where(voiced, np.nan_to_num(st) + delta, 0.0)
    clipped = np.clip(new_st, lim.pitch_floor_st, lim.pitch_ceil_st)
    # the absolute-range clamp must not itself become a large edit (a tracker outlier far outside
    # the range would otherwise be dragged back by more than the per-frame limit)
    delta = np.clip(np.where(voiced, clipped - np.nan_to_num(st), 0.0), -lim.max_pitch_shift_st, lim.max_pitch_shift_st)
    out = np.where(voiced, med * 2 ** ((np.nan_to_num(st) + delta) / 12), 0.0)
    # Keep the result where F0 trackers (ours included) can still follow it: a frame may not be moved
    # below 66 Hz or above 400 Hz unless it already was outside that band (a 70 Hz voice tilted down a
    # couple of semitones would otherwise fall under the 60 Hz floor and read as unvoiced).
    out = np.where(voiced, np.clip(out, np.minimum(f0, 66.0), np.maximum(f0, 400.0)), 0.0)
    info.update({"pitch_phrases_modified": n_mod, "pitch_mean_abs_shift_st": float(np.mean(np.abs(delta[voiced]))),
                 "pitch_max_abs_shift_st": float(np.max(np.abs(delta[voiced]))), "final_classes": classes_used,
                 "range_factors": [round(x, 3) for x in range_factors]})
    return out


def _plan_rhythm(cp, T: int, profile: Profile, alpha: float, lim: Limits, prot_mask: np.ndarray, duration_neutral: bool,
                 rate_mode: str, info: dict) -> tuple[np.ndarray, np.ndarray]:
    """Piecewise-linear time map (input knots -> output knots, both in frames)."""
    ident = (np.array([0.0, float(T)]), np.array([0.0, float(T)]))
    runs = [(int(a), int(min(b, T))) for a, b in cp.v_runs if a < T]
    groups = []
    for pa, pb in cp.phrases:
        g = [i for i, (a, b) in enumerate(runs) if a >= pa and b <= pb + 1]
        if len(g) >= 3:
            groups.append(g)
    if not groups:
        info["rhythm_note"] = "too few sonorant intervals for retiming"
        return ident
    dur_groups = [np.array([runs[i][1] - runs[i][0] for i in g], float) for g in groups]
    n_cur = npvi(dur_groups)
    gamma = 1.0
    if np.isfinite(profile.npvi_v) and np.isfinite(n_cur) and n_cur > 1.0:
        gamma = float(np.clip(profile.npvi_v / n_cur, *lim.max_gamma)) ** alpha
    scale = np.ones(len(runs))
    for g, d in zip(groups, dur_groups):
        logd = np.log(np.maximum(d, 1.0))
        mu = logd.mean()
        s = np.exp(mu + gamma * (logd - mu)) / d
        if np.isfinite(profile.final_lengthening) and len(d) >= 5:
            f_cur = d[-1] / (d[:-1].mean() + 1e-9)
            s[-1] *= float(np.clip(profile.final_lengthening / max(f_cur, 0.2), 0.7, 1.6)) ** alpha
        scale[g] = np.clip(s, *lim.max_interval_scale)
    for i, (a, b) in enumerate(runs):
        if prot_mask[a:b].any():
            scale[i] = 1.0
    # segments: V runs and the gaps between them
    bounds = [0]
    kinds = []
    for ri, (a, b) in enumerate(runs):
        if a > bounds[-1]:
            bounds.append(a)
            kinds.append(("gap", -1))
        if b <= bounds[-1]:
            continue  # overlaps the previous run after clipping
        bounds.append(b)
        kinds.append(("v", ri))
    if bounds[-1] < T:
        bounds.append(T)
        kinds.append(("gap", -1))
    bounds = np.asarray(bounds, float)
    lens = np.diff(bounds)
    scales = np.array([scale[i] if k == "v" else 1.0 for k, i in kinds])
    protected = np.array([prot_mask[int(bounds[j]):int(bounds[j + 1])].any() for j in range(len(lens))])
    out_len = lens * scales
    if rate_mode == "match" and np.isfinite(profile.art_rate) and cp.nuclei.size >= 4:
        speech = sum(b - a for a, b in cp.phrases) * HOP_S
        cur_rate = cp.nuclei.size / max(speech, 1e-3)
        r = float(np.clip(cur_rate / profile.art_rate, *lim.max_rate_scale)) ** alpha
        out_len = np.where(protected, out_len, out_len * r)
        info["rate_scale"] = r
    free = ~protected
    if duration_neutral and free.any():
        # Renormalise each stretch of free segments between protected spans to its own original
        # length, so every protected span (an English term, say) starts at exactly the same time
        # as before and word timestamps from the TTS stay valid.
        sect, start, cs = 0, 0, []
        for j in range(len(lens) + 1):
            if j == len(lens) or protected[j]:
                if j > start:
                    in_len, new_len = lens[start:j].sum(), out_len[start:j].sum()
                    if new_len > 0:
                        c = in_len / new_len
                        out_len[start:j] = out_len[start:j] * c
                        cs.append(float(c))
                start = j + 1
        info["neutral_renormalisation"] = float(np.mean(cs)) if cs else 1.0
        info["anchored_sections"] = len(cs)
    k_in = bounds
    k_out = np.concatenate([[0.0], np.cumsum(out_len)])
    info["rhythm_gamma"] = gamma
    info["npvi_v_before"] = n_cur
    info["intervals_retimed"] = int((np.abs(scale - 1) > 0.02).sum())
    return k_in, k_out


def _warp_frames(f0: np.ndarray, sp: np.ndarray, ap: np.ndarray, k_in: np.ndarray, k_out: np.ndarray):
    T_out = int(round(k_out[-1]))
    T = len(f0)
    j = np.arange(T_out, dtype=float)
    p = np.clip(np.interp(j, k_out, k_in), 0, T - 1)
    i0 = np.floor(p).astype(int)
    i1 = np.minimum(i0 + 1, T - 1)
    w = (p - i0)[:, None]
    sp_n = np.exp((1 - w) * np.log(sp[i0] + 1e-16) + w * np.log(sp[i1] + 1e-16))
    ap_n = (1 - w) * ap[i0] + w * ap[i1]
    v0, v1 = f0[i0] > 0, f0[i1] > 0
    wv = w[:, 0]
    st0 = np.log2(np.where(v0, f0[i0], 1.0))
    st1 = np.log2(np.where(v1, f0[i1], 1.0))
    both = v0 & v1
    mix = np.where(both, (1 - wv) * st0 + wv * st1, np.where(v0, st0, st1))
    voiced = np.where(wv < 0.5, v0, v1)
    f0_n = np.where(voiced, 2 ** mix, 0.0)
    return f0_n, sp_n, ap_n


def transplant(y: np.ndarray, sr: int, profile: Profile, alpha: float = 0.7, *, duration_neutral: bool = True,
               protect_spans: list[tuple[float, float]] | None = None, pitch: bool = True, rhythm: bool = True,
               rate_mode: str = "neutral", use_templates: bool = False, final_tone: bool = False,
               f0_method: str = "harvest", seed: int = 0, limits: Limits | None = None) -> TransplantResult:
    """Return ``y`` re-prosodied toward ``profile``. Always returns mono audio of the same sample rate.

    ``alpha`` in [0, 1] scales every modification (0 = vocoder round trip only). With
    ``duration_neutral=True`` the output has exactly ``len(y)`` samples (and ``rate_mode`` is ignored).
    Languages in :data:`~.profile.TONAL_LANGS` never get pitch reshaping.
    """
    lim = limits or Limits()
    alpha = float(np.clip(alpha, 0.0, 1.0))
    profile.validate()
    info: dict = {"alpha": alpha, "profile": profile.name, "status": "ok"}
    if pitch and profile.language in TONAL_LANGS:
        pitch = False
        info["pitch_note"] = f"{profile.language}: lexical tone, F0 reshaping disabled"
    if rate_mode == "match" and duration_neutral:
        raise ValueError("rate_mode='match' changes the duration; pass duration_neutral=False")
    x0 = np.nan_to_num(to_mono(y), nan=0.0, posinf=0.0, neginf=0.0)
    n_in = len(x0)
    peak = float(np.max(np.abs(x0))) if n_in else 0.0
    if n_in < int(0.3 * sr) or peak < 1e-5:
        info["status"] = "skipped: too short or silent"
        return TransplantResult(x0.astype(np.float32), sr, info)
    # WORLD's aperiodicity estimator (D4C) degenerates below ~16 kHz (no bands above 3 kHz to estimate),
    # so low-rate input is processed at 16 kHz and brought back; very high rates are capped at 24 kHz.
    sr_work = int(min(max(sr, 16000), 24000))
    x = resample(x0, sr, sr_work) if sr_work != sr else x0
    try:
        import pyworld as pw

        xw = np.ascontiguousarray(x / max(peak, 1e-9) * 0.9, dtype=np.float64)
        if f0_method == "harvest":
            f0, t = pw.harvest(xw, sr_work, f0_floor=60.0, f0_ceil=450.0, frame_period=HOP_S * 1000)
        else:
            f0, t = pw.dio(xw, sr_work, f0_floor=60.0, f0_ceil=450.0, frame_period=HOP_S * 1000)
            f0 = pw.stonemask(xw, f0, t, sr_work)
        # trackers occasionally jump an octave; resynthesising that jump would bake it into the audio
        f0 = np.nan_to_num(fix_octave_errors(np.where(f0 > 0, f0, np.nan)), nan=0.0)
        sp = pw.cheaptrick(xw, f0, t, sr_work)
        ap = pw.d4c(xw, f0, t, sr_work)
        T = len(f0)
        cp = analyse_clip(x, sr_work)
        phrases = [(a, min(b, T)) for a, b in cp.phrases if a < T]
        if not phrases or int((f0 > 0).sum()) < 20:
            info["status"] = "skipped: no voiced speech to reshape"
            return TransplantResult(x0.astype(np.float32), sr, info)
        w_protect, prot_mask = _protect_weights(protect_spans, T)
        rng = np.random.default_rng(seed)
        f0_new = f0
        if pitch and alpha > 0 and phrases:
            f0_new = _modify_pitch(f0, phrases, profile, alpha, lim, w_protect, rng, use_templates, final_tone, info)
        k_in, k_out = np.array([0.0, float(T)]), np.array([0.0, float(T)])
        if rhythm and alpha > 0 and phrases:
            k_in, k_out = _plan_rhythm(cp, T, profile, alpha, lim, prot_mask, duration_neutral, rate_mode, info)
        if len(k_in) > 2 or abs(k_out[-1] - T) > 1e-6:
            f0_w, sp_w, ap_w = _warp_frames(f0_new, sp, ap, k_in, k_out)
        else:
            f0_w, sp_w, ap_w = f0_new, sp, ap
        out = pw.synthesize(np.ascontiguousarray(f0_w), np.ascontiguousarray(sp_w), np.ascontiguousarray(ap_w), sr_work, HOP_S * 1000)
    except Exception as e:  # noqa: BLE001 - never lose the user's audio to a vocoder failure
        info["status"] = f"failed: {type(e).__name__}: {e}"
        return TransplantResult(x0.astype(np.float32), sr, info)
    target_len = len(x) if duration_neutral else int(round(len(x) * (k_out[-1] / T)))
    if len(out) >= target_len:
        out = out[:target_len]
    else:
        out = np.pad(out, (0, target_len - len(out)))
    # restore loudness (WORLD output level differs), then guard against clipping
    rms_in = np.sqrt(np.mean(xw ** 2) + 1e-12)
    rms_out = np.sqrt(np.mean(out ** 2) + 1e-12)
    out = out * (rms_in / rms_out) * (peak / 0.9)
    m = float(np.max(np.abs(out)))
    if m > 0.999:
        out = out / m * 0.999
    if sr_work != sr:
        out = resample(out, sr_work, sr)
    n_target = n_in if duration_neutral else int(round(n_in * (k_out[-1] / T)))
    out = out[:n_target] if len(out) >= n_target else np.pad(out, (0, n_target - len(out)))
    info["frames"] = T
    info["samples_delta"] = int(len(out) - n_in)
    return TransplantResult(out.astype(np.float32), sr, info)


def generic_ramp(y: np.ndarray, sr: int, alpha: float = 0.7, **kw) -> TransplantResult:
    """The stronger baseline: a language-agnostic falling intonation, no rhythm change."""
    return transplant(y, sr, Profile.generic(), alpha, rhythm=False, use_templates=False, final_tone=True, **kw)
