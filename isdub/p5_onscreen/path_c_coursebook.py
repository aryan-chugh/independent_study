"""Path C - key-frame coursebook: leave the video alone, ship a localised handout.

Unique slides (scene changes, revisits merged by dHash) are exported once each
with their OCR'd lines and translations, as an HTML page (no dependencies,
correct Indic shaping in any browser) and a PDF via fpdf2 (shaped when
``uharfbuzz`` is installed). Timestamps link every page back to the lecture.
"""
from __future__ import annotations

import html
import os
from dataclasses import dataclass, field
from typing import Callable

from ..core.video import read_frame
from .detect import Detector, TextBox
from .keyframes import SlideTrack, detect_slides
from .path_a_inpaint import is_target_script
from .render import find_font


@dataclass
class CoursePage:
    slide_id: int
    image: str
    times: list[float]
    lines: list[str]
    translations: list[str] = field(default_factory=list)


def extract_pages(video: str, out_dir: str, detector: Detector, translate: Callable[[str], str], *,
                  track: SlideTrack | None = None,
                  box_text: Callable[[int, list[TextBox]], list[TextBox]] | None = None,
                  tgt: str = "hi") -> tuple[list[CoursePage], SlideTrack]:
    import cv2

    track = track or detect_slides(video)
    os.makedirs(out_dir, exist_ok=True)
    pages: dict[int, CoursePage] = {}
    for iv in track.intervals:
        t = iv.start / track.fps
        if iv.slide_id in pages:
            pages[iv.slide_id].times.append(t)
            continue
        frame = read_frame(video, iv.keyframe)
        boxes = detector(frame)
        if box_text:
            boxes = box_text(iv.keyframe, boxes)
        lines = [b.text for b in boxes if b.text.strip()]
        img = os.path.join(out_dir, f"slide_{iv.slide_id:03d}.jpg")
        # cv2.imwrite returns False (no exception) on paths it cannot open, e.g.
        # non-ASCII or >260-char paths on Windows; encode in memory, write with Python.
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise RuntimeError(f"could not encode keyframe {iv.keyframe}")
        with open(img, "wb") as f:
            f.write(buf.tobytes())
        # Lines already in the target script are carried over, not sent to MT.
        pages[iv.slide_id] = CoursePage(iv.slide_id, img, [t], lines,
                                        [x if is_target_script(x, tgt) else translate(x) for x in lines])
    return sorted(pages.values(), key=lambda p: p.times[0]), track


def _ts(t: float) -> str:
    m, s = divmod(int(t), 60)
    return f"{m:02d}:{s:02d}"


def write_html(pages: list[CoursePage], path: str, title: str = "Lecture coursebook", lang: str = "hi") -> str:
    rows = []
    for p in pages:
        pairs = "".join(f"<tr><td>{html.escape(a)}</td><td lang='{lang}'>{html.escape(b)}</td></tr>"
                        for a, b in zip(p.lines, p.translations))
        rows.append(
            f"<section><h2>Slide {p.slide_id + 1} <small>({', '.join(_ts(t) for t in p.times)})</small></h2>"
            f"<img src='{html.escape(os.path.relpath(p.image, os.path.dirname(os.path.abspath(path))))}' alt=''>"
            f"<table><tr><th>Original</th><th>Translation</th></tr>{pairs}</table></section>")
    doc = (f"<!doctype html><html lang='{lang}'><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
           "<style>body{font-family:'Noto Sans Devanagari','Nirmala UI',sans-serif;max-width:960px;margin:auto;"
           "padding:16px}img{max-width:100%;border:1px solid #ccc}table{width:100%;border-collapse:collapse;"
           "margin:8px 0 32px}td,th{border:1px solid #ddd;padding:6px;vertical-align:top}"
           "section{page-break-after:always}</style></head><body>"
           f"<h1>{html.escape(title)}</h1>{''.join(rows)}</body></html>")
    with open(path, "w", encoding="utf-8") as f:
        f.write(doc)
    return path


def write_pdf(pages: list[CoursePage], path: str, title: str = "Lecture coursebook",
              font_path: str | None = None) -> tuple[str, bool]:
    """A4 PDF, one slide per page. Returns ``(path, shaped)``.

    Without ``uharfbuzz`` fpdf2 cannot reorder Devanagari matras, so ``shaped``
    tells the caller whether the Indic text in the PDF is trustworthy.
    """
    from fpdf import FPDF

    font_path = font_path or find_font()
    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(True, margin=12)
    pdf.add_font("Indic", "", font_path)
    shaped = False
    try:
        import uharfbuzz  # noqa: F401

        pdf.set_text_shaping(True)
        shaped = True
    except ImportError:
        pass
    for p in pages:
        pdf.add_page()
        pdf.set_font("Indic", size=14)
        pdf.cell(0, 8, f"{title} - slide {p.slide_id + 1} ({', '.join(_ts(t) for t in p.times)})",
                 new_x="LMARGIN", new_y="NEXT")
        pdf.image(p.image, w=pdf.epw)
        pdf.ln(3)
        pdf.set_font("Indic", size=11)
        for a, b in zip(p.lines, p.translations):
            pdf.multi_cell(0, 6, a, new_x="LMARGIN", new_y="NEXT")
            pdf.set_text_color(20, 60, 140)
            pdf.multi_cell(0, 6, b, new_x="LMARGIN", new_y="NEXT")
            pdf.set_text_color(0, 0, 0)
            pdf.ln(1)
    pdf.output(path)
    return path, shaped


def build_coursebook(video: str, out_dir: str, detector: Detector, translate: Callable[[str], str], *,
                     pdf: bool = True, **kw) -> dict:
    pages, track = extract_pages(video, os.path.join(out_dir, "slides"), detector, translate, **kw)
    out = {"pages": pages, "track": track, "html": write_html(pages, os.path.join(out_dir, "coursebook.html"))}
    if pdf:
        try:
            out["pdf"], out["pdf_shaped"] = write_pdf(pages, os.path.join(out_dir, "coursebook.pdf"))
        except ImportError:
            out["pdf"] = None  # fpdf2 missing: the HTML coursebook is the deliverable
    return out
