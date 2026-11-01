"""Minimal Advanced SubStation (ASS) writer.

ASS is used twice in P5: as the Path B deliverable (positioned, boxed
subtitles a player renders over the video) and as the text renderer for Path A,
because libass shapes Indic scripts with HarfBuzz/FriBidi on every platform,
unlike Pillow builds without libraqm or ffmpeg's ``drawtext``.
"""
from __future__ import annotations

import functools
import os
from dataclasses import dataclass

import numpy as np


def ass_color(bgr, alpha: int = 0) -> str:
    """``&HAABBGGRR`` (alpha 0 = opaque)."""
    b, g, r = (int(v) for v in np.asarray(bgr).ravel()[:3])
    return f"&H{alpha:02X}{b:02X}{g:02X}{r:02X}"


def tag_color(bgr) -> str:
    """Colour in override-tag form (``&HBBGGRR&``)."""
    b, g, r = (int(v) for v in np.asarray(bgr).ravel()[:3])
    return f"&H{b:02X}{g:02X}{r:02X}&"


def ass_time(t: float) -> str:
    t = max(0.0, t)
    cs = int(round(t * 100))
    h, rem = divmod(cs, 360000)
    m, rem = divmod(rem, 6000)
    s, cs = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def ass_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "(").replace("}", ")").replace("\n", "\\N")


@functools.lru_cache(maxsize=None)
def font_family(path: str) -> str:
    from PIL import ImageFont

    return ImageFont.truetype(path, 20).getname()[0]


@functools.lru_cache(maxsize=None)
def ass_size_factor(path: str) -> float:
    """ASS ``\\fs`` is the line height (ascent + descent), not the em size.

    Multiply an em size by this factor to get the ``\\fs`` that renders glyphs
    at that em size.
    """
    from PIL import ImageFont

    asc, desc = ImageFont.truetype(path, 100).getmetrics()
    return (asc + desc) / 100.0


@dataclass
class AssEvent:
    start: float
    end: float
    text: str
    x: int
    y: int
    size: int                   # em size in pixels
    color: tuple = (255, 255, 255)
    box_color: tuple | None = None  # opaque box behind the text (BorderStyle 3)
    pad: int = 4
    style: str = "Default"
    cover: tuple[int, int] | None = None  # (w, h) opaque rectangle at (x, y) under the text


def build_ass(width: int, height: int, events: list[AssEvent], font_path: str) -> str:
    fam = font_family(font_path)
    k = ass_size_factor(font_path)
    head = (
        "[Script Info]\nScriptType: v4.00+\nWrapStyle: 2\nScaledBorderAndShadow: yes\n"
        f"PlayResX: {width}\nPlayResY: {height}\n\n"
        "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,{fam},32,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1\n"
        f"Style: Boxed,{fam},32,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,3,4,0,7,0,0,0,1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    lines = []
    for e in events:
        tags = [r"\an7", f"\\pos({e.x},{e.y})", f"\\fs{max(1, round(e.size * k))}", f"\\1c{tag_color(e.color)}"]
        style = e.style
        if e.box_color is not None:
            style = "Boxed"
            tags += [f"\\3c{tag_color(e.box_color)}", f"\\bord{e.pad}", r"\shad0"]
        if e.cover is not None and e.box_color is not None:
            # Drawing-mode rectangle: hides the full source line even when the
            # translation is shorter than the English it replaces.
            w, h = e.cover[0] + 2 * e.pad, e.cover[1] + 2 * e.pad
            lines.append(f"Dialogue: 0,{ass_time(e.start)},{ass_time(e.end)},Default,,0,0,0,,"
                         + "{" + rf"\an7\pos({e.x - e.pad},{e.y - e.pad})\p1\bord0\shad0\1c{tag_color(e.box_color)}"
                         + "}" + f"m 0 0 l {w} 0 {w} {h} 0 {h}" + r"{\p0}")
        lines.append(f"Dialogue: 1,{ass_time(e.start)},{ass_time(e.end)},{style},,0,0,0,,{{{''.join(tags)}}}"
                     f"{ass_escape(e.text)}")
    return head + "\n".join(lines) + "\n"


def filter_path(p: str) -> str:
    """Escape a path for an ffmpeg filter option (Windows drive colons)."""
    return "'" + os.path.abspath(p).replace("\\", "/").replace(":", "\\:") + "'"


@functools.lru_cache(maxsize=None)
def private_fonts_dir(font_path: str) -> str:
    """A temp dir holding only ``font_path``.

    Pointing libass at the system fonts folder makes it index hundreds of
    fonts on every ffmpeg call (~2 s on Windows); a one-font dir takes ~50 ms.
    """
    import shutil
    import tempfile

    d = tempfile.mkdtemp(prefix="isdub_font_")
    shutil.copy(font_path, d)
    return d


def ass_filter(ass_path: str, font_path: str) -> str:
    return f"ass=filename={filter_path(ass_path)}:fontsdir={filter_path(private_fonts_dir(font_path))}"
