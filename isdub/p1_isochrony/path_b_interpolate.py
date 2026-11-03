"""Path B - generative frame interpolation: smooth slow motion instead of holds.

Each segment with a residual is slowed by ``s = (duration + residual) / duration``
and the missing in-between frames are synthesised at fractional source times.

Backends
--------
* ``linear``     – cross-fade of the two neighbours (ghosting baseline).
* ``dis``        – OpenCV DIS optical flow, bidirectional backward warping with
                   the Super SloMo flow approximation and forward-backward
                   consistency weights to suppress occlusion ghosts. CPU-only,
                   ~10-30 ms/frame at 720p with the fast preset.
* ``rife``       – RIFE via the ``rife-ncnn-vulkan`` binary (Vulkan, any GPU/iGPU).
* ``rife-torch`` – RIFE v4.26 in PyTorch (CUDA or CPU), see :mod:`.rife_torch`; the
                   route on clusters without Vulkan.
* ``ffmpeg-mci`` – ffmpeg ``minterpolate`` motion-compensated interpolation,
                   applied per slowed segment.
"""
from __future__ import annotations

import math
import os
import shutil
import subprocess
import tempfile
import time
from typing import Protocol

import numpy as np

from ..core.audio import ffmpeg_bin
from ..core.video import FFmpegWriter, iter_frames, probe
from .timing import TimingPlan


class Interpolator(Protocol):
    name: str

    def __call__(self, f0: np.ndarray, f1: np.ndarray, t: float) -> np.ndarray: ...


class LinearBlend:
    name = "linear"

    def __call__(self, f0, f1, t):
        return ((1 - t) * f0.astype(np.float32) + t * f1.astype(np.float32)).round().astype(np.uint8)


class DISFlowInterpolator:
    """Flow-based interpolation with OpenCV's Dense Inverse Search.

    Flow is estimated once per frame pair (cached), on a downscaled copy when
    the frame is large, so synthesising several frames between the same pair
    costs only the warps.
    """

    name = "dis"

    def __init__(self, preset: str = "fast", flow_max_side: int = 640, sigma: float = 1.5):
        import cv2

        presets = {"ultrafast": cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST, "fast": cv2.DISOPTICAL_FLOW_PRESET_FAST,
                   "medium": cv2.DISOPTICAL_FLOW_PRESET_MEDIUM}
        self._dis = cv2.DISOpticalFlow_create(presets[preset])
        self.flow_max_side = flow_max_side
        self.sigma = sigma
        self._refs: tuple[np.ndarray, np.ndarray] | None = None
        self._cache: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None

    def _flows(self, f0: np.ndarray, f1: np.ndarray):
        import cv2

        if self._refs is not None and self._refs[0] is f0 and self._refs[1] is f1:
            return self._cache
        h, w = f0.shape[:2]
        s = min(1.0, self.flow_max_side / max(h, w))
        g0 = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)
        g1 = cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY)
        if s < 1.0:
            g0 = cv2.resize(g0, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            g1 = cv2.resize(g1, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        f01 = self._dis.calc(g0, g1, None)
        f10 = self._dis.calc(g1, g0, None)
        if s < 1.0:
            f01 = cv2.resize(f01, (w, h), interpolation=cv2.INTER_LINEAR) / s
            f10 = cv2.resize(f10, (w, h), interpolation=cv2.INTER_LINEAR) / s
        # Forward-backward consistency: a pixel whose round trip does not come
        # back is likely occluded in the other frame.
        e0 = np.linalg.norm(f01 + _warp(f10, f01), axis=2)
        e1 = np.linalg.norm(f10 + _warp(f01, f10), axis=2)
        self._refs, self._cache = (f0, f1), (f01, f10, e0, e1)
        return self._cache

    def __call__(self, f0, f1, t):
        if t <= 0:
            return f0
        if t >= 1:
            return f1
        f01, f10, e0, e1 = self._flows(f0, f1)
        # Super SloMo (Jiang et al. 2018) approximation of flows from time t.
        ft0 = -(1 - t) * t * f01 + t * t * f10
        ft1 = (1 - t) * (1 - t) * f01 - t * (1 - t) * f10
        g0 = _warp(f0.astype(np.float32), ft0)
        g1 = _warp(f1.astype(np.float32), ft1)
        w0 = (1 - t) * np.exp(-_warp(e0, ft0) / self.sigma)
        w1 = t * np.exp(-_warp(e1, ft1) / self.sigma)
        wsum = w0 + w1 + 1e-6
        out = (g0 * (w0 / wsum)[..., None] + g1 * (w1 / wsum)[..., None])
        return np.clip(out, 0, 255).round().astype(np.uint8)


_GRIDS: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}


def _warp(img: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """Backward warp: ``out(x) = img(x + flow(x))``."""
    import cv2

    h, w = flow.shape[:2]
    if (h, w) not in _GRIDS:
        _GRIDS[(h, w)] = tuple(np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)))
    gx, gy = _GRIDS[(h, w)]
    return cv2.remap(img, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class RifeNcnnInterpolator:
    """RIFE through the ``rife-ncnn-vulkan`` CLI (github.com/nihui/rife-ncnn-vulkan).

    One process per synthesised frame is slow but keeps the dependency optional;
    for production batch the whole segment with ``-i dir -o dir``.
    """

    name = "rife"

    def __init__(self, binary: str | None = None, model: str = "rife-v4.6"):
        self.binary = binary or shutil.which("rife-ncnn-vulkan")
        if not self.binary:
            raise RuntimeError("rife-ncnn-vulkan not found on PATH; use backend 'dis' or install it")
        # The release zip keeps its model folders next to the binary; -m is resolved against the cwd.
        beside = os.path.join(os.path.dirname(self.binary), model)
        self.model = beside if not os.path.isabs(model) and os.path.isdir(beside) else model

    def __call__(self, f0, f1, t):
        import cv2

        with tempfile.TemporaryDirectory() as d:
            a, b, o = (os.path.join(d, n) for n in ("0.png", "1.png", "o.png"))
            cv2.imwrite(a, f0)
            cv2.imwrite(b, f1)
            subprocess.run([self.binary, "-0", a, "-1", b, "-o", o, "-s", f"{t:.4f}", "-m", self.model],
                           check=True, capture_output=True)
            return cv2.imread(o)


class RifeTorchInterpolator:
    """RIFE v4.26 through PyTorch; weights load lazily on first use."""

    name = "rife-torch"

    def __init__(self, **kw):
        from .rife_torch import RifeTorch

        self._rife = RifeTorch(**kw)

    def __call__(self, f0, f1, t):
        return self._rife(f0, f1, t)


def get_interpolator(name: str, **kw) -> Interpolator:
    if name == "linear":
        return LinearBlend()
    if name == "dis":
        return DISFlowInterpolator(**kw)
    if name == "rife":
        return RifeNcnnInterpolator(**kw)
    if name == "rife-torch":
        return RifeTorchInterpolator(**kw)
    raise ValueError(f"unknown interpolator {name!r} (ffmpeg-mci is handled by render_slowmo)")


def retime_schedule(plan: TimingPlan, fps: float, n_src: int) -> list[float]:
    """Source-time positions (in frames, fractional) of every output frame.

    Segments with a residual are slowed uniformly so they last
    ``duration + residual``; everything else plays 1:1.
    """
    slow = sorted(((int(round(s.start * fps)), int(round(s.end * fps)), s.residual) for s in plan.segments
                   if s.residual > 0), key=lambda x: x[0])
    out: list[float] = []
    i = 0
    for a, b, res in slow:
        a, b = max(a, i), min(b, n_src - 1)
        if b <= a:
            continue
        out.extend(float(k) for k in range(i, a))
        n_out = int(round((b - a) + res * fps))
        out.extend(a + j * (b - a) / n_out for j in range(n_out))
        i = b
    out.extend(float(k) for k in range(i, n_src))
    return out


def render_slowmo(video: str, plan: TimingPlan, out_path: str, backend: str = "dis",
                  audio: str | None = None, **kw) -> dict:
    """Write the slowed video. Returns timing stats and the output schedule."""
    info = probe(video)
    sched = retime_schedule(plan, info.fps, info.n_frames)
    if backend == "ffmpeg-mci":
        return _render_mci(video, plan, out_path, info, sched, audio)
    interp = get_interpolator(backend, **kw)
    frames = iter_frames(video)
    buf: dict[int, np.ndarray] = {}
    t0 = time.perf_counter()
    synth_time, n_synth = 0.0, 0

    def need(k: int) -> np.ndarray:
        while k not in buf:
            try:
                idx, fr = next(frames)
            except StopIteration:  # container frame count can overstate by one
                return buf[max(buf)]
            buf[idx] = fr
            for old in [j for j in buf if j < idx - 1]:
                del buf[old]
        return buf[k]

    with FFmpegWriter(out_path, info.fps, info.width, info.height, audio=audio) as wr:
        for pos in sched:
            k = int(math.floor(pos))
            frac = pos - k
            if frac < 1e-3 or k + 1 >= info.n_frames:
                wr.write(need(k))
                continue
            f0, f1 = need(k), need(k + 1)
            ts = time.perf_counter()
            wr.write(interp(f0, f1, frac))
            synth_time += time.perf_counter() - ts
            n_synth += 1
    total = time.perf_counter() - t0
    return {"frames_out": len(sched), "frames_synth": n_synth,
            "ms_per_synth_frame": 1000 * synth_time / n_synth if n_synth else 0.0,
            "render_s": total, "schedule": sched}


def _render_mci(video, plan, out_path, info, sched, audio) -> dict:
    """ffmpeg minterpolate on each slowed span, spliced into a 1:1 copy."""
    t0 = time.perf_counter()
    fps = info.fps
    spans = [(int(round(s.start * fps)), int(round(s.end * fps)), s.residual) for s in plan.segments if s.residual > 0]
    with tempfile.TemporaryDirectory() as d, FFmpegWriter(out_path, fps, info.width, info.height, audio=audio) as wr:
        clips = {}
        for a, b, res in spans:
            factor = ((b - a) / fps + res) / ((b - a) / fps)
            clip = os.path.join(d, f"{a}.mp4")
            subprocess.run([ffmpeg_bin(), "-y", "-v", "error", "-i", video, "-vf",
                            f"trim=start_frame={a}:end_frame={b},setpts={factor:.6f}*(PTS-STARTPTS),"
                            f"minterpolate=fps={fps}:mi_mode=mci:mc_mode=aobmc:vsbmc=1",
                            "-an", "-c:v", "libx264", "-crf", "12", "-preset", "veryfast", clip], check=True)
            clips[a] = (b, clip)
        skip_until = -1
        for i, fr in iter_frames(video):
            if i < skip_until:
                continue
            if i in clips:
                b, clip = clips[i]
                for _, cf in iter_frames(clip):
                    wr.write(cf)
                skip_until = b
                continue
            wr.write(fr)
        n_out = wr.frames
    return {"frames_out": n_out, "frames_synth": n_out - info.n_frames, "render_s": time.perf_counter() - t0,
            "ms_per_synth_frame": float("nan"), "schedule": sched}
