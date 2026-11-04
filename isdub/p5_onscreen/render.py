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


LINE_GAP = 1.2  # minimum line pitch in em when a translation wraps


@functools.lru_cache(maxsize=4096)
def ink_extent(text: str, font_path: str) -> tuple[float, float, float]:
    """``(line_ascent, ink_above, ink_below)`` in em, relative to the baseline.

    Devanagari ink spans the head-line and top matras down to subscript vowel
    signs (कु, प्र), about 1.3 em with Nirmala/Noto, far more than Latin
    x-height text. Sizing and placing by this measured ink, rather than a fixed
    ratio of the em, is what keeps a translation inside the English line box.
    Unshaped bboxes are fine here: shaping moves matras sideways, not vertically.
    """
    from PIL import ImageFont

    f = ImageFont.truetype(font_path, 100)
    asc, _ = f.getmetrics()
    _, top, _, bottom = f.getbbox(text or "क", anchor="ls")
    return asc / 100.0, max(0.0, -top / 100.0), max(0.0, bottom / 100.0)


def line_tops(lines: list[str], size: int, box_y: int, box_h: int, font_path: str) -> list[int]:
    """Top-left ``y`` (line-box top, as Pillow's default anchor and ASS ``\\an7`` use) of
    each wrapped line, so the block's *ink* is centred on the original box."""
    if not lines:
        return []
    asc, above, below = ink_extent(" ".join(lines), font_path)
    pitch = max(LINE_GAP, 1.05 * (above + below))
    block = (above + below + (len(lines) - 1) * pitch) * size
    baseline0 = box_y + (box_h - block) / 2 + above * size
    return [int(round(baseline0 + k * pitch * size - asc * size)) for k in range(len(lines))]


def _pack(widths: list[float], space: float, limit: float) -> list[list[int]]:
    lines: list[list[int]] = [[]]
    cur = 0.0
    for i, w in enumerate(widths):
        add = w if not lines[-1] else cur + space + w
        if lines[-1] and add > limit:
            lines.append([i])
            cur = w
        else:
            lines[-1].append(i)
            cur = add
    return lines


def fit_text_layout(text: str, box_w: int, box_h: int, font_path: str, *, max_lines: int = 3,
                    min_size: int = 8) -> tuple[list[str], int, bool]:
    """Wrap ``text`` into 1..``max_lines`` lines at the largest size that fits the box.

    Hindi lines often run 30-60 % wider than the English they replace; shrinking
    a single line until it fits makes it unreadable long before it fits, so a
    two- or three-line layout at a larger size usually wins. Widths are shaped
    once at 100 px and scaled (advances are linear in size); height uses the
    measured ink extent (:func:`ink_extent`). Returns ``(lines, em_size,
    overflow)``; ``overflow`` means even ``min_size`` does not fit and the text
    will spill outside the box. Place the lines with :func:`line_tops`.
    """
    words = text.split()
    if not words:
        return [], min_size, False
    ref = 100.0
    widths = [text_width(w, int(ref), font_path) for w in words]
    space = text_width(" ", int(ref), font_path) or 0.25 * ref
    _, above, below = ink_extent(text, font_path)
    ink, pitch = above + below, max(LINE_GAP, 1.05 * (above + below))
    best: tuple[int, list[str], float] | None = None
    for n in range(1, min(max_lines, len(words)) + 1):
        # Narrowest packing into at most n lines: binary search on the line-width limit.
        lo, hi = max(widths), sum(widths) + space * (len(words) - 1)
        for _ in range(30):
            mid = (lo + hi) / 2
            if len(_pack(widths, space, mid)) <= n:
                hi = mid
            else:
                lo = mid
        groups = _pack(widths, space, hi)
        w100 = max(sum(widths[i] for i in g) + space * (len(g) - 1) for g in groups)
        size_w = box_w * ref / w100
        size_h = box_h / (ink + (len(groups) - 1) * pitch)
        size = min(size_w, size_h)
        lines = [" ".join(words[i] for i in g) for g in groups]
        # A wrap must buy a clearly larger font; otherwise keep fewer lines.
        if best is None or size > best[0] * 1.15:
            best = (size, lines, w100)
    size, lines, w100 = best
    final = max(min_size, int(size))
    overflow = (w100 * final / ref > box_w + 0.5
                or final * (ink + (len(lines) - 1) * pitch) > box_h + 0.5)
    return lines, final, bool(overflow)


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
