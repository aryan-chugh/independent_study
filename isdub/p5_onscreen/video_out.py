"""Encoder wrapper that accepts any frame size.

libx264 with yuv420p (what :class:`isdub.core.video.FFmpegWriter` emits)
rejects odd widths/heights; frames are edge-padded by one pixel where needed.
Same fix as :mod:`isdub.p1_isochrony.video_out`, kept local so P5 does not
depend on P1. Both disappear once the core writer pads itself.
"""
from __future__ import annotations

import numpy as np

from ..core.video import FFmpegWriter


class EvenFFmpegWriter(FFmpegWriter):
    def __init__(self, path: str, fps: float, width: int, height: int, **kw):
        self.pad_w, self.pad_h = width % 2, height % 2
        super().__init__(path, fps, width + self.pad_w, height + self.pad_h, **kw)

    def write(self, frame: np.ndarray) -> None:
        if self.pad_w or self.pad_h:
            frame = np.pad(frame, ((0, self.pad_h), (0, self.pad_w), (0, 0)), mode="edge")
        super().write(frame)
