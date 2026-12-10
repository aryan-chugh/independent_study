"""P6 research question: is placing a dub in the lecture room really a blind problem?

Blind estimation (Path B) guesses the room from free decays in running speech. A dub is not blind in that way: the
transcript says exactly what the lecturer said, and a cloning TTS can say it again, dry. Once the dry signal and the
recording are time-aligned, the room becomes a **system-identification** problem with a known excitation. Its
impulse response can be estimated directly, and the dub rendered *through* it.

This module provides the ground-truth benchmark that the idea has to win on:

* rooms with a known impulse response (measured RIRs from a folder of WAVs, or simulated shoeboxes when none are
  available), so RT60 and DRR have true values (Schroeder backward integration);
* :func:`informed_ir`, a regularised cross-spectral (H1 / Wiener) deconvolution of the recording by the dry source.
  With the true dry source it is the **oracle upper bound**; with a cloned re-synthesis (GPU, later) it is the real
  method. The gap between the two is exactly what voice cloning costs;
* matching quality measured against the **oracle in-room dub** (the dub convolved with the true RIR), not against
  proxies.
"""
from __future__ import annotations

import glob
import os

import numpy as np
from scipy import signal

from .common import to_mono

BAND = (500.0, 4000.0)


def _band(x: np.ndarray, sr: int, band=BAND) -> np.ndarray:
    hi = min(band[1], 0.45 * sr)
    return signal.sosfiltfilt(signal.butter(4, [band[0], hi], btype="band", fs=sr, output="sos"), x)


def edc_db(ir: np.ndarray, sr: int, band=BAND) -> np.ndarray:
    e = _band(np.asarray(ir, float), sr, band) ** 2
    s = np.cumsum(e[::-1])[::-1]
    return 10 * np.log10(s / max(s[0], 1e-30) + 1e-30)


def truncate_noise_floor(ir: np.ndarray, sr: int, band=BAND, win_s: float = 0.01, margin_db: float = 5.0) -> np.ndarray:
    """Cut a measured IR where its decay meets the noise floor (a simplified Lundeby truncation).

    Schroeder integration over a noise tail bends the decay curve flat and turns a 0.8 s room into a "31 s" one
    (SLR28 job 77002). The floor is the mean power of the last 10% of the IR; the cut is the first 10 ms window
    within ``margin_db`` of it."""
    e = _band(np.asarray(ir, float), sr, band) ** 2
    w = max(1, int(win_s * sr))
    n = len(e) // w
    if n < 10:
        return np.asarray(ir, float)
    env = e[: n * w].reshape(n, w).mean(1)
    floor = env[-max(1, n // 10):].mean()
    k = int(np.argmax(env))
    above = np.flatnonzero(10 * np.log10(env[k:] / max(floor, 1e-30) + 1e-30) <= margin_db)
    cut = (k + above[0]) * w if len(above) else len(ir)
    return np.asarray(ir, float)[: max(cut, int(0.05 * sr))]


def rt60_from_ir(ir: np.ndarray, sr: int, band=BAND, fit=(-5.0, -25.0)) -> float:
    """T20-based RT60 from the Schroeder energy decay curve (ISO 3382 style), from the direct-sound peak on,
    after cutting the noise tail (:func:`truncate_noise_floor`)."""
    ir = truncate_noise_floor(ir, sr, band)
    k = int(np.argmax(np.abs(ir)))
    d = edc_db(ir[k:], sr, band)
    i0 = np.flatnonzero(d <= fit[0])
    i1 = np.flatnonzero(d <= fit[1])
    if not len(i0) or not len(i1) or i1[0] - i0[0] < 5:
        return float("nan")
    t = np.arange(i0[0], i1[0]) / sr
    slope = np.polyfit(t, d[i0[0]: i1[0]], 1)[0]
    return float(-60.0 / slope) if slope < 0 else float("nan")


def drr_db(ir: np.ndarray, sr: int, direct_ms: float = 2.5) -> float:
    ir = np.asarray(ir, float)
    k = int(np.argmax(np.abs(ir)))
    w = int(direct_ms / 1000 * sr)
    direct = np.sum(ir[max(0, k - w): k + w + 1] ** 2)
    late = np.sum(ir[k + w + 1:] ** 2)
    return float(10 * np.log10(direct / max(late, 1e-30)))


def informed_ir(dry: np.ndarray, wet: np.ndarray, sr: int, ir_s: float = 1.5, eps_rel: float = 1e-3) -> np.ndarray:
    """Room response of ``wet`` given its dry source ``dry`` (same timeline), by averaged cross-spectra.

    ``H = sum(conj(X) Y) / (sum |X|^2 + eps)`` over overlapping frames at least twice the IR length, then
    truncated to ``ir_s`` seconds. The regulariser is relative to the mean source power, so silent bands do not
    explode. Noise in ``wet`` that is uncorrelated with ``dry`` averages out.
    """
    x = to_mono(dry).astype(np.float64)
    y = to_mono(wet).astype(np.float64)
    n = min(len(x), len(y))
    x, y = x[:n], y[:n]
    L = int(ir_s * sr)
    nfft = int(2 ** np.ceil(np.log2(max(4 * L, 1024))))
    hop = nfft // 4
    win = np.hanning(nfft)
    Sxy = np.zeros(nfft // 2 + 1, complex)
    Sxx = np.zeros(nfft // 2 + 1)
    for s in range(0, max(1, n - nfft + 1), hop):
        X = np.fft.rfft(win * x[s: s + nfft], nfft)
        Y = np.fft.rfft(win * y[s: s + nfft], nfft)
        Sxy += np.conj(X) * Y
        Sxx += np.abs(X) ** 2
    H = Sxy / (Sxx + eps_rel * Sxx.mean() + 1e-30)
    h = np.fft.irfft(H, nfft)
    return h[:L]


# --------------------------------------------------------------------------- coloration and dereverberation
#
# The first benchmark (job 77002) showed that knowing a room's *decay* (envelope oracle) does not improve the
# match at all, while knowing its *waveform* does (4.03 -> 1.19 dB). The difference is coloration: early
# reflections and the microphone give every room a frequency response that a generic reverb tail lacks. These
# estimators recover it from the lecture recording alone.


def speech_psd_db(x: np.ndarray, sr: int, n_fft: int = 1024, active_db: float = -35.0) -> np.ndarray:
    """Long-term power spectrum (dB) over speech-active frames (frames within ``active_db`` of the loudest)."""
    f, t, Z = signal.stft(to_mono(x).astype(np.float64), sr, nperseg=n_fft, noverlap=n_fft // 2)
    p = np.abs(Z) ** 2
    e = 10 * np.log10(p.sum(0) + 1e-30)
    act = e >= e.max() + active_db
    return 10 * np.log10(p[:, act].mean(1) + 1e-30)


def smooth_octave(db: np.ndarray, sr: int, frac: float = 1 / 3) -> np.ndarray:
    """Fractional-octave smoothing of a spectrum on a linear frequency grid (power domain)."""
    n = len(db)
    f = np.linspace(0, sr / 2, n)
    p = 10 ** (db / 10)
    out = np.empty(n)
    for i in range(n):
        lo, hi = f[i] * 2 ** (-frac / 2), f[i] * 2 ** (frac / 2)
        m = (f >= lo) & (f <= max(hi, f[min(i + 1, n - 1)]))
        out[i] = p[m].mean() if m.any() else p[i]
    return 10 * np.log10(out + 1e-30)


def minimum_phase_fir(mag_db: np.ndarray, n_taps: int = 512) -> np.ndarray:
    """Minimum-phase FIR whose magnitude response is ``mag_db`` (on an rfft grid), by the real-cepstrum method."""
    n_fft = 2 * (len(mag_db) - 1)
    logmag = np.log(10 ** (mag_db / 20) + 1e-12)
    c = np.fft.irfft(logmag, n_fft)
    w = np.zeros(n_fft)
    w[0] = 1.0
    w[1: n_fft // 2] = 2.0
    w[n_fft // 2] = 1.0
    h = np.fft.irfft(np.exp(np.fft.rfft(c * w, n_fft)), n_fft)
    return h[:n_taps] * np.hanning(2 * n_taps)[n_taps:]


def room_eq(wet: np.ndarray, ref_psd_db: np.ndarray, sr: int, n_fft: int = 1024, max_db: float = 15.0,
            band=(100.0, 7000.0), smooth: float = 1 / 3, strength: float = 1.0) -> np.ndarray:
    """Blind room+microphone coloration: long-term spectrum of the lecture minus a *reference* speech spectrum
    (other speakers; ideally another language), 1/3-octave smoothed, zero-mean in ``band``, clipped to
    +-``max_db`` and returned as a minimum-phase FIR. Speaker differences from the reference remain as error;
    they are smooth and a few dB, while room coloration is what the generic tail is missing."""
    d = smooth_octave(speech_psd_db(wet, sr, n_fft) - ref_psd_db, sr, smooth)
    f = np.linspace(0, sr / 2, len(d))
    m = (f >= band[0]) & (f <= min(band[1], 0.45 * sr))
    d = strength * np.clip(d - d[m].mean(), -max_db, max_db)  # strength < 1 shrinks toward flat (speaker error)
    d[f < band[0]] = d[m][0]
    d[f > band[1]] = d[m][-1]
    return minimum_phase_fir(d)


def wpe_dry(wet: np.ndarray, sr: int, taps: int = 10, delay: int = 3, iterations: int = 3, n_fft: int = 512) -> np.ndarray:
    """Single-channel WPE dereverberation (Nakatani et al. 2010; nara_wpe). Removes late reverberation and keeps
    the direct sound and early reflections; the output is sample-coherent with ``wet``."""
    from nara_wpe.wpe import wpe

    x = to_mono(wet).astype(np.float64)
    _, _, Z = signal.stft(x, sr, nperseg=n_fft, noverlap=3 * n_fft // 4)
    Zd = wpe(Z[:, None, :], taps=taps, delay=delay, iterations=iterations, statistics_mode="full")  # (F, D, T)
    _, y = signal.istft(Zd[:, 0, :], sr, nperseg=n_fft, noverlap=3 * n_fft // 4)
    y = y[: len(x)]
    return np.pad(y, (0, len(x) - len(y)))


def band_envelopes(x: np.ndarray, sr: int, bands=((350, 700), (700, 1400), (1400, 2800), (2800, 5600)),
                   hop_s: float = 0.01) -> tuple[np.ndarray, float]:
    """(n_bands, n_frames) power envelopes, ``hop_s`` resolution."""
    x = to_mono(x).astype(np.float64)
    hop = int(hop_s * sr)
    env = []
    for lo, hi in bands:
        hi = min(hi, 0.45 * sr)
        b = signal.sosfiltfilt(signal.butter(4, [lo, hi], btype="band", fs=sr, output="sos"), x) ** 2
        n = len(b) // hop
        env.append(b[: n * hop].reshape(n, hop).mean(1))
    return np.array(env), hop_s


def envelope_informed(dry: np.ndarray, wet: np.ndarray, sr: int, rt_grid=None, max_lag_s: float = 0.05) -> dict:
    """Room RT60 and DRR from *power envelopes* of a source and its in-room recording.

    Phase-free: for an incoherent re-synthesis (a cloned TTS voice is never sample-identical to the original),
    band power adds approximately linearly, so ``wet_env(t) ~ a * dry_env(t) + b * (dry_env * exp(-13.8 t / RT60))(t)``.
    For each RT60 on a grid, (a, b) is fitted by non-negative least squares; the RT60 with the lowest error wins,
    per band, and the median over bands is returned. A small lag search absorbs alignment error.
    """
    from scipy.optimize import nnls

    rt_grid = np.round(np.arange(0.15, 2.01, 0.05), 3) if rt_grid is None else rt_grid
    Ed, hop = band_envelopes(dry, sr)
    Ew, _ = band_envelopes(wet, sr)
    n = min(Ed.shape[1], Ew.shape[1])
    Ed, Ew = Ed[:, :n], Ew[:, :n]
    rts, drrs = [], []
    for bi in range(Ed.shape[0]):
        d, w = Ed[bi], Ew[bi]
        if d.max() <= 0 or w.max() <= 0:
            continue
        best = (np.inf, np.nan, np.nan)
        for lag in range(0, int(max_lag_s / hop) + 1):
            dd = np.r_[np.zeros(lag), d[: n - lag]]
            for rt in rt_grid:
                k = np.exp(-13.8155 * np.arange(int(3 * rt / hop) + 1) * hop / rt)
                late = signal.fftconvolve(dd, k)[:n]
                A = np.column_stack([dd, late])
                sc = A.max(0) + 1e-30
                coef, res = nnls(A / sc, w)
                if res < best[0]:
                    a, b = coef / sc
                    best = (res, rt, 10 * np.log10(max(a, 1e-30) / max(b * k.sum(), 1e-30)))
        if np.isfinite(best[1]):
            rts.append(best[1])
            if -20.0 <= best[2] <= 30.0:  # a fit with one term at zero gives a meaningless ratio
                drrs.append(best[2])
    return {"rt60": float(np.median(rts)) if rts else float("nan"), "drr_db": float(np.median(drrs)) if drrs else float("nan"),
            "rt60_bands": rts}


def clone_proxy(dry: np.ndarray, sr: int, mag_err_db: float = 0.0, seed: int = 0, n_fft: int = 1024) -> np.ndarray:
    """A stand-in for a cloned re-synthesis: same STFT magnitudes with *random phase* (so it is not sample-coherent
    with the original), plus a random smooth spectral error of about ``mag_err_db`` (frequency and slow time)."""
    rng = np.random.default_rng(seed)
    f, t, Z = signal.stft(to_mono(dry).astype(np.float64), sr, nperseg=n_fft, noverlap=3 * n_fft // 4)
    mag = np.abs(Z)
    if mag_err_db > 0:
        ff = rng.standard_normal(6)
        tt = rng.standard_normal(max(2, Z.shape[1] // 50))
        err_f = np.interp(np.linspace(0, 5, len(f)), np.arange(6), ff)
        err_t = np.interp(np.linspace(0, len(tt) - 1, Z.shape[1]), np.arange(len(tt)), tt)
        e = err_f[:, None] + 0.5 * err_t[None, :]
        mag = mag * 10 ** (mag_err_db * e / np.std(e) / 20)
    ph = np.exp(1j * rng.uniform(0, 2 * np.pi, Z.shape))
    _, y = signal.istft(mag * ph, sr, nperseg=n_fft, noverlap=3 * n_fft // 4)
    y = y[: len(dry)]
    return np.pad(y, (0, len(dry) - len(y))).astype(np.float32)


def spectrogram_lsd(ref: np.ndarray, est: np.ndarray, sr: int, n_fft: int = 512, floor_db: float = 60.0) -> float:
    """Frame-wise log-spectral distance (dB), level-matched: sensitive to reverberant smearing in time,
    which a long-term spectrum distance cannot see. Bins more than ``floor_db`` below the reference peak are floored."""
    n = min(len(ref), len(est))
    _, _, A = signal.stft(np.asarray(ref[:n], np.float64), sr, nperseg=n_fft, noverlap=3 * n_fft // 4)
    _, _, B = signal.stft(np.asarray(est[:n], np.float64), sr, nperseg=n_fft, noverlap=3 * n_fft // 4)
    a = 10 * np.log10(np.abs(A) ** 2 + 1e-20)
    b = 10 * np.log10(np.abs(B) ** 2 + 1e-20)
    b += 10 * np.log10((np.abs(A) ** 2).mean() / max((np.abs(B) ** 2).mean(), 1e-30))  # level-match
    top = a.max()
    a, b = np.maximum(a, top - floor_db), np.maximum(b, top - floor_db)
    return float(np.mean(np.sqrt(np.mean((a - b) ** 2, axis=0))))


def render(dry: np.ndarray, ir: np.ndarray) -> np.ndarray:
    return signal.fftconvolve(to_mono(dry).astype(np.float64), ir)[: len(dry)].astype(np.float32)


# --------------------------------------------------------------------------- rooms


def load_rirs(directory: str, sr: int, max_n: int = 60, max_s: float = 2.0, seed: int = 0) -> list[tuple[str, np.ndarray]]:
    """Measured RIRs (any WAVs under ``directory``), resampled to ``sr``, first channel, at most ``max_s`` long."""
    import soundfile as sf
    from scipy.signal import resample_poly

    paths = sorted(glob.glob(os.path.join(directory, "**", "*.wav"), recursive=True))
    rng = np.random.default_rng(seed)
    out = []
    for p in rng.permutation(paths)[: max_n * 3]:
        try:
            ir, r = sf.read(p, dtype="float64", always_2d=True)
        except Exception:  # noqa: BLE001 - skip unreadable files
            continue
        ir = ir[:, 0]
        if r != sr:
            g = np.gcd(int(r), int(sr))
            ir = resample_poly(ir, sr // g, int(r) // g)
        ir = ir[: int(max_s * sr)]
        if np.max(np.abs(ir)) <= 0 or not np.isfinite(rt60_from_ir(ir, sr)):
            continue
        out.append((os.path.relpath(p, directory), ir / np.max(np.abs(ir))))
        if len(out) >= max_n:
            break
    return out


def simulated_rirs(sr: int, n: int = 40, seed: int = 0) -> list[tuple[str, np.ndarray]]:
    """Shoebox rooms by the image-source method (pyroomacoustics) when installed, else exponential-noise tails
    with a direct path and sparse early reflections. Lecture-room sizes, RT60 roughly 0.25-1.2 s."""
    rng = np.random.default_rng(seed)
    out = []
    try:
        import pyroomacoustics as pra
    except ImportError:
        pra = None
    for k in range(n):
        target = float(rng.uniform(0.25, 1.2))
        if pra is not None:
            dims = np.array([rng.uniform(6, 15), rng.uniform(5, 12), rng.uniform(3, 5)])
            try:
                e_abs, max_order = pra.inverse_sabine(target, dims)
                room = pra.ShoeBox(dims, fs=sr, materials=pra.Material(e_abs), max_order=min(max_order, 30))
                src = dims * np.array([rng.uniform(0.2, 0.4), rng.uniform(0.3, 0.7), 0.45])
                mic = dims * np.array([rng.uniform(0.5, 0.85), rng.uniform(0.3, 0.7), 0.35])
                room.add_source(src)
                room.add_microphone(mic)
                room.compute_rir()
                ir = np.asarray(room.rir[0][0], float)
                out.append((f"sim{k:02d}_pra_rt{target:.2f}", ir / np.max(np.abs(ir))))
                continue
            except Exception:  # noqa: BLE001 - fall back to the parametric model for this room
                pass
        from .path_b_room_tone import synth_ir

        tail = synth_ir(target, sr, seed=int(rng.integers(1 << 30)))
        ir = np.zeros(len(tail) + int(0.02 * sr))
        d = int(rng.uniform(0.003, 0.008) * sr)
        ir[d] = 1.0
        for _ in range(8):
            ir[d + int(rng.uniform(0.002, 0.04) * sr)] += float(rng.uniform(-0.5, 0.5))
        drr_target = float(rng.uniform(-3, 8))
        ir[d + int(0.003 * sr): d + int(0.003 * sr) + len(tail)] += tail * 10 ** (-drr_target / 20)
        out.append((f"sim{k:02d}_param_rt{target:.2f}", ir / np.max(np.abs(ir))))
    return out
