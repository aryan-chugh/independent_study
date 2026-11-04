"""Video I/O helpers: probing, frame iteration and ffmpeg-piped writing.

OpenCV is used for decoding (fast, frame-accurate for CFR lecture video) and
ffmpeg for encoding (proper H.264 + yuv420p, unlike ``cv2.VideoWriter``).
"""
from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from typing import Iterator

import numpy as np

from .audio import ffmpeg_bin


@dataclass
class VideoInfo:
    fps: float
    n_frames: int
    width: int
    height: int

    @property
    def duration(self) -> float:
        return self.n_frames / self.fps if self.fps else 0.0


def probe(path: str) -> VideoInfo:
    import cv2

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(path)
    info = VideoInfo(
        fps=cap.get(cv2.CAP_PROP_FPS) or 25.0,
        n_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    cap.release()
    return info


def iter_frames(path: str, *, step: int = 1, max_side: int | None = None, gray: bool = False,
                start: int = 0, stop: int | None = None) -> Iterator[tuple[int, np.ndarray]]:
    """Yield ``(frame_index, frame)`` in BGR (or gray), optionally downscaled."""
    import cv2

    cap = cv2.VideoCapture(path)
    if start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    i = start
    try:
        while stop is None or i < stop:
            ok = cap.grab()
            if not ok:
                break
            if (i - start) % step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                if max_side and max(frame.shape[:2]) > max_side:
                    s = max_side / max(frame.shape[:2])
                    frame = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                if gray:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                yield i, frame
            i += 1
    finally:
        cap.release()


def read_frame(path: str, index: int) -> np.ndarray:
    import cv2

    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise IndexError(f"frame {index} not readable in {path}")
    return frame


class FFmpegWriter:
    """Pipe raw BGR frames into ffmpeg. Use as a context manager."""

    def __init__(self, path: str, fps: float, width: int, height: int, crf: int = 18,
                 preset: str = "veryfast", audio: str | None = None):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        cmd = [ffmpeg_bin(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{width}x{height}", "-r", f"{fps}", "-i", "-"]
        if audio:
            cmd += ["-i", audio, "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "192k", "-shortest"]
        # yuv420p needs even dimensions: pad an odd edge by one black pixel rather than fail.
        pad = ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"] if width % 2 or height % 2 else []
        cmd += pad + ["-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p", path]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self.size = (width, height)
        self.frames = 0

    def write(self, frame: np.ndarray) -> None:
        assert frame.shape[1] == self.size[0] and frame.shape[0] == self.size[1], "frame size mismatch"
        self.proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
        self.frames += 1

    def close(self) -> None:
        if self.proc.stdin:
            self.proc.stdin.close()
        if self.proc.wait() != 0:
            raise RuntimeError("ffmpeg encode failed")

    def __enter__(self) -> "FFmpegWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def mux(video: str, audio: str, out: str) -> None:
    """Replace the audio track of ``video`` without re-encoding the picture."""
    subprocess.run([ffmpeg_bin(), "-y", "-v", "error", "-i", video, "-i", audio, "-map", "0:v", "-map", "1:a",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", out], check=True, stdin=subprocess.DEVNULL)


def motion_energy(path: str, max_side: int = 160) -> tuple[np.ndarray, float]:
    """Per-frame mean absolute luminance difference to the previous frame (0-255).

    Computed on a downscaled gray copy: ~1-2 ms per frame on CPU, which is what
    makes pixel-variance gating (P1 Path A) essentially free.
    """
    info = probe(path)
    prev = None
    vals = []
    for _, f in iter_frames(path, max_side=max_side, gray=True):
        f = f.astype(np.int16)
        vals.append(0.0 if prev is None else float(np.mean(np.abs(f - prev))))
        prev = f
    return np.asarray(vals, dtype=np.float32), info.fps


def synthetic_lecture_video(path: str, seconds: float = 6.0, fps: int = 25, size: tuple[int, int] = (640, 360),
                            text: str = "Gradient Descent", static_spans: list[tuple[float, float]] | None = None) -> str:
    """Write a small test clip: a slide with text and a moving 'pointer' blob.

    The pointer stays still inside ``static_spans`` so motion-aware algorithms
    have ground truth to find. Used by tests and ``--synthetic`` experiment runs.
    """
    import cv2

    w, h = size
    static_spans = static_spans or [(1.5, 3.0), (4.5, 5.2)]
    pos = np.array([60.0, h * 0.7])
    with FFmpegWriter(path, fps, w, h) as wr:
        for k in range(int(seconds * fps)):
            t = k / fps
            frame = np.full((h, w, 3), 245, np.uint8)
            cv2.putText(frame, text, (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (30, 30, 30), 3, cv2.LINE_AA)
            cv2.putText(frame, "x(t+1) = x(t) - lr * grad f", (40, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (60, 60, 160), 2, cv2.LINE_AA)
            if not any(a <= t < b for a, b in static_spans):
                pos += np.array([6.0, 2.5 * np.sin(t * 3)])
                pos[0] = 60 + (pos[0] - 60) % (w - 120)
            cv2.circle(frame, (int(pos[0]), int(pos[1])), 18, (40, 120, 220), -1)
            wr.write(frame)
    return path
