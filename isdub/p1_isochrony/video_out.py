"""Encoder wrapper that accepts any frame size.

libx264 with yuv420p (what :class:`isdub.core.video.FFmpegWriter` emits)
rejects odd widths/heights. Screen recordings and cropped lectures do have odd
sizes, so frames are edge-padded by one pixel where needed; the extra row or
column is a copy of its neighbour, never black.
"""
from __future__ import annotations

import numpy as np

from ..core.video import FFmpegWriter


class EvenFFmpegWriter(FFmpegWriter):
    def __init__(self, path: str, fps: float, width: int, height: int, **kw):
        self.src_size = (width, height)
        self.pad_w, self.pad_h = width % 2, height % 2
        super().__init__(path, fps, width + self.pad_w, height + self.pad_h, **kw)

    def write(self, frame: np.ndarray) -> None:
        if self.pad_w or self.pad_h:
            frame = np.pad(frame, ((0, self.pad_h), (0, self.pad_w), (0, 0)), mode="edge")
        super().write(frame)
