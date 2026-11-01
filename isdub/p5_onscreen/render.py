"""Indic text rendering into a box: font lookup, size fitting, colour estimation.

Devanagari needs *shaping* (matra reordering, conjuncts). Pillow only shapes
when built with libraqm, which Windows wheels usually lack, so drawing has two
backends: ``pil`` (used when raqm is present) and ``ffmpeg`` (``drawtext``
with libharfbuzz, present in standard ffmpeg builds). Width measurement uses
uharfbuzz when installed so size fitting matches the shaped result.
"""
from __future__ import annotations

import functools
import os
import shutil
import subprocess
import tempfile

import numpy as np

from ..core.audio import ffmpeg_bin

FONT_CANDIDATES = [
    "C:/Windows/Fonts/Nirmala.ttf",
    "C:/Windows/Fonts/NirmalaS.ttf",
    "C:/Windows/Fonts/mangal.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
    "/usr/share/fonts/noto/NotoSansDevanagari-Regular.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansDevanagari-Regular.otf",
    "/Library/Fonts/NotoSansDevanagari-Regular.ttf",
    "/System/Library/Fonts/Supplemental/DevanagariMT.ttc",
]


@functools.lru_cache(maxsize=None)
def find_font(lang: str = "hi") -> str:
    """Path to a font covering ``lang``. ``ISDUB_FONT`` overrides everything."""
    env = os.environ.get("ISDUB_FONT")
    if env and os.path.exists(env):
        return env
    for p in FONT_CANDIDATES:
        if os.path.exists(p):
            return p
    if shutil.which("fc-match"):
        out = subprocess.run(["fc-match", f":lang={lang}", "-f", "%{file}"], capture_output=True, text=True)
        if out.returncode == 0 and os.path.exists(out.stdout.strip()):
            return out.stdout.strip()
    raise FileNotFoundError("No Devanagari font found; set ISDUB_FONT to a .ttf (e.g. Noto Sans Devanagari)")


def has_raqm() -> bool:
    from PIL import features

    return bool(features.check("raqm"))


@functools.lru_cache(maxsize=8)
def _hb_font(path: str):
    import uharfbuzz as hb

    face = hb.Face(hb.Blob.from_file_path(path))
    return hb, face, hb.Font(face)


def text_width(text: str, size: int, font_path: str) -> float:
    """Shaped advance width in pixels (uharfbuzz), else Pillow's estimate."""
    try:
        hb, face, font = _hb_font(font_path)
        buf = hb.Buffer()
        buf.add_str(text)
        buf.guess_segment_properties()
        hb.shape(font, buf, {})
        return sum(p.x_advance for p in buf.glyph_positions) * size / face.upem
    except ImportError:
        from PIL import ImageFont

        return ImageFont.truetype(font_path, size).getlength(text)


def fit_font_size(text: str, box_w: int, box_h: int, font_path: str, min_size: int = 8,
                  height_ratio: float = 0.8) -> int:
    """Largest size whose shaped width fits ``box_w`` and whose height fits ``box_h``.

    Binary search: width is monotonic in size. Devanagari glyphs sit higher
    than Latin x-height text, so ``height_ratio`` keeps the headline (shirorekha)
    and descenders inside the original line box.
    """
    lo, hi = min_size, max(min_size, int(box_h / height_ratio))
    best = min_size
    while lo <= hi:
        mid = (lo + hi) // 2
        if text_width(text, mid, font_path) <= box_w and mid * height_ratio <= box_h:
            best, lo = mid, mid + 1
        else:
            hi = mid - 1
    return best


def estimate_colors(patch: np.ndarray, k_iters: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """2-means colour clustering of a text box.

    Returns ``(text_bgr, bg_bgr, text_mask)``. The background cluster is the one
    that dominates the box border, which is right for slides even when the text
    covers more than half the box.
    """
    px = patch.reshape(-1, 3).astype(np.float32)
    lum = px.mean(axis=1)
    c = np.stack([px[lum <= np.percentile(lum, 10)].mean(0), px[lum >= np.percentile(lum, 90)].mean(0)])
    for _ in range(k_iters):
        lab = np.argmin(((px[:, None, :] - c[None]) ** 2).sum(-1), axis=1)
        for j in (0, 1):
            if np.any(lab == j):
                c[j] = px[lab == j].mean(0)
    lab = lab.reshape(patch.shape[:2])
    border = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    bg = int(np.bincount(border, minlength=2).argmax())
    return c[1 - bg].round().astype(np.uint8), c[bg].round().astype(np.uint8), (lab != bg)


def draw_texts(img: np.ndarray, items: list[tuple[str, int, int, int, tuple]], font_path: str,
               backend: str = "auto") -> np.ndarray:
    """Draw several ``(text, x, y, em_size, color_bgr)`` items (top-left anchored).

    ``auto`` uses Pillow when it can shape (libraqm), else libass through ffmpeg
    (one process per image, so batch all boxes of a keyframe in one call).
    """
    if not items:
        return img.copy()
    if backend == "auto":
        backend = "pil" if has_raqm() else "ass"
    if backend in ("pil", "pil-basic"):
        from PIL import Image, ImageDraw, ImageFont

        layout = ImageFont.Layout.RAQM if backend == "pil" and has_raqm() else ImageFont.Layout.BASIC
        im = Image.fromarray(img[..., ::-1].copy())
        draw = ImageDraw.Draw(im)
        for text, x, y, size, color in items:
            font = ImageFont.truetype(font_path, size, layout_engine=layout)
            draw.text((x, y), text, font=font, fill=tuple(int(v) for v in np.asarray(color)[::-1]))
        return np.asarray(im)[..., ::-1].copy()
    if backend == "ass":
        import cv2

        from .ass import AssEvent, ass_filter, build_ass

        h, w = img.shape[:2]
        events = [AssEvent(0, 10, t, x, y, s, tuple(c)) for t, x, y, s, c in items]
        with tempfile.TemporaryDirectory() as d:
            src, dst, sub = (os.path.join(d, n) for n in ("in.png", "out.png", "t.ass"))
            cv2.imwrite(src, img)
            with open(sub, "w", encoding="utf-8") as f:
                f.write(build_ass(w, h, events, font_path))
            # Stay in RGB end to end; letting ffmpeg pick yuv420p would blur the
            # chroma of the whole image, not just where text is drawn.
            subprocess.run([ffmpeg_bin(), "-y", "-v", "error", "-i", src, "-vf",
                            f"format=rgb24,{ass_filter(sub, font_path)},format=rgb24",
                            "-frames:v", "1", "-pix_fmt", "rgb24", dst], check=True)
            return cv2.imread(dst)
    raise ValueError(f"unknown text backend {backend!r}")
