"""Path A - pixel-level replacement: erase the English, paint the translation.

Per slide interval (not per frame):
1. detect text lines on the keyframe;
2. build a *glyph* mask inside each box (2-means colour clustering, dilated)
   rather than erasing the whole rectangle, so gradients/diagrams behind the
   text survive;
3. inpaint (OpenCV Telea/Navier-Stokes, or LaMa when installed);
4. render the translation in the estimated text colour at the largest size
   that fits the original line box;
5. composite only the box regions of that localised keyframe onto every frame
   of the interval.

Step 5 is what makes this tractable on a 50-minute lecture, and also its main
failure mode: a lecturer or pointer that moves over the text region is
overwritten by the static patch.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..core.video import FFmpegWriter, iter_frames, probe, read_frame
from .detect import Detector, TextBox
from .keyframes import SlideTrack, detect_slides
from .render import draw_texts, estimate_colors, find_font, fit_font_size


@dataclass
class LocalizedSlide:
    boxes: list[TextBox]
    translations: list[str]
    cleaned: np.ndarray        # inpainted keyframe, before text rendering
    rendered: np.ndarray       # final localised keyframe
    mask: np.ndarray           # glyph mask that was inpainted (uint8 0/255)
    region: np.ndarray         # union of box regions to composite (bool)
    timings: dict = field(default_factory=dict)


def text_mask(frame: np.ndarray, boxes: list[TextBox], dilate: int = 3) -> np.ndarray:
    import cv2

    mask = np.zeros(frame.shape[:2], np.uint8)
    for b in boxes:
        bb = b.padded(2, frame.shape)
        _, _, m = estimate_colors(frame[bb.slice()])
        mask[bb.slice()][m] = 255
    if dilate:
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate + 1, 2 * dilate + 1)))
    return mask


def inpaint(frame: np.ndarray, mask: np.ndarray, backend: str = "telea", radius: int = 5) -> np.ndarray:
    """``telea`` / ``ns`` (OpenCV, CPU, ms) or ``lama`` (big-LaMa via simple-lama-inpainting)."""
    import cv2

    if backend == "telea":
        return cv2.inpaint(frame, mask, radius, cv2.INPAINT_TELEA)
    if backend == "ns":
        return cv2.inpaint(frame, mask, radius, cv2.INPAINT_NS)
    if backend == "lama":
        try:
            from PIL import Image
            from simple_lama_inpainting import SimpleLama
        except ImportError as e:
            raise ImportError("LaMa backend needs `pip install simple-lama-inpainting`; use 'telea'") from e
        lama = _lama_singleton(SimpleLama)
        out = lama(Image.fromarray(frame[..., ::-1]), Image.fromarray(mask))
        out = np.asarray(out)[..., ::-1]
        return np.ascontiguousarray(out[: frame.shape[0], : frame.shape[1]])
    raise ValueError(f"unknown inpaint backend {backend!r}")


_LAMA = {}


def _lama_singleton(cls):
    if "m" not in _LAMA:
        _LAMA["m"] = cls()
    return _LAMA["m"]


def localize_frame(frame: np.ndarray, boxes: list[TextBox], translations: list[str], *,
                   inpaint_backend: str = "telea", font_path: str | None = None,
                   text_backend: str = "auto", left_pad: int = 2) -> LocalizedSlide:
    font_path = font_path or find_font()
    t0 = time.perf_counter()
    mask = text_mask(frame, boxes)
    t1 = time.perf_counter()
    cleaned = inpaint(frame, mask, inpaint_backend)
    t2 = time.perf_counter()
    items = []
    for b, tr in zip(boxes, translations):
        if not tr:
            continue
        color, _, _ = estimate_colors(frame[b.padded(2, frame.shape).slice()])
        size = fit_font_size(tr, b.w + 4 * left_pad, b.h + 6, font_path)
        items.append((tr, b.x, b.y + max(0, (b.h - size) // 2), size, tuple(int(c) for c in color)))
    rendered = draw_texts(cleaned, items, font_path, text_backend)
    t3 = time.perf_counter()
    # Everything that changed must be composited, including glyph parts
    # (descenders, matras above the headline) that spill outside the line box.
    region = np.any(rendered != frame, axis=-1)
    for b in boxes:
        region[b.padded(4, frame.shape).slice()] = True
    return LocalizedSlide(boxes, translations, cleaned, rendered, mask, region,
                          {"mask_s": t1 - t0, "inpaint_s": t2 - t1, "render_s": t3 - t2})


class CachedTranslate:
    """Translate each distinct string once (slides repeat lines a lot)."""

    def __init__(self, translate: Callable[[str], str]):
        self._t = translate
        self.cache: dict[str, str] = {}

    def __call__(self, text: str) -> str:
        if not text.strip():
            return ""
        if text not in self.cache:
            self.cache[text] = self._t(text)
        return self.cache[text]


def localize_video(video: str, out_path: str, detector: Detector, translate: Callable[[str], str], *,
                   track: SlideTrack | None = None, inpaint_backend: str = "telea", font_path: str | None = None,
                   box_text: Callable[[int, list[TextBox]], list[TextBox]] | None = None) -> dict:
    """Localise every slide interval of ``video`` and write ``out_path``.

    ``box_text`` lets a caller fill in text for a detection-only backend
    (oracle OCR in synthetic runs). Returns per-slide objects and timings.
    """
    info = probe(video)
    track = track or detect_slides(video)
    tr = translate if isinstance(translate, CachedTranslate) else CachedTranslate(translate)
    slides: dict[int, LocalizedSlide] = {}
    by_interval: list[LocalizedSlide] = []
    t_key = 0.0
    for iv in track.intervals:
        if iv.slide_id in slides:
            by_interval.append(slides[iv.slide_id])
            continue
        ts = time.perf_counter()
        key = read_frame(video, iv.keyframe)
        boxes = detector(key)
        if box_text:
            boxes = box_text(iv.keyframe, boxes)
        loc = localize_frame(key, boxes, [tr(b.text) for b in boxes], inpaint_backend=inpaint_backend,
                             font_path=font_path)
        t_key += time.perf_counter() - ts
        slides[iv.slide_id] = loc
        by_interval.append(loc)
    ts = time.perf_counter()
    j = 0
    with FFmpegWriter(out_path, info.fps, info.width, info.height) as wr:
        for i, f in iter_frames(video):
            while j + 1 < len(track.intervals) and i >= track.intervals[j].end:
                j += 1
            loc = by_interval[j] if by_interval else None
            if loc is not None and loc.region.any():
                f = f.copy()
                f[loc.region] = loc.rendered[loc.region]
            wr.write(f)
        n = wr.frames
    t_comp = time.perf_counter() - ts
    return {"slides": slides, "track": track, "keyframe_s": t_key, "composite_s": t_comp, "frames": n,
            "ms_per_frame": 1000 * (t_key + t_comp) / max(n, 1)}
