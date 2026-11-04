"""Path B - dynamic bounding-box subtitles: never touch the pixels.

Each detected line gets an opaque, high-contrast box carrying its translation,
positioned over the original text for the lifetime of the slide. Output is an
``.ass`` track any libass player (mpv, VLC, browsers via JASSUB) renders on top
of the video, plus a JSON track for a custom web-player overlay, so the
original frames, and the lecturer's gestures over them, stay untouched and the
overlay can be toggled.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from ..core.audio import ffmpeg_bin
from ..core.video import probe, read_frame
from .ass import AssEvent, ass_filter, build_ass
from .detect import Detector, TextBox
from .keyframes import SlideTrack, detect_slides
from .path_a_inpaint import is_target_script, needs_replacement
from .render import find_font, fit_text_layout


@dataclass
class Overlay:
    start: float
    end: float
    box: TextBox
    source: str
    text: str            # translation, lines joined with "\n" when wrapped
    size: int
    overflow: bool = False


def build_overlays(video: str, detector: Detector, translate: Callable[[str], str], *,
                   track: SlideTrack | None = None, font_path: str | None = None,
                   box_text: Callable[[int, list[TextBox]], list[TextBox]] | None = None, tgt: str = "hi") -> dict:
    info = probe(video)
    track = track or detect_slides(video)
    font_path = font_path or find_font()
    per_slide: dict[int, list[tuple[TextBox, str, int, bool]]] = {}
    overlays: list[Overlay] = []
    n_boxes = n_skipped_native = 0
    for iv in track.intervals:
        if iv.slide_id not in per_slide:
            key = read_frame(video, iv.keyframe)
            boxes = detector(key)
            if box_text:
                boxes = box_text(iv.keyframe, boxes)
            items = []
            for b in boxes:
                if is_target_script(b.text, tgt):
                    n_skipped_native += 1  # already readable: covering it would hide the original
                    continue
                tr = translate(b.text) if b.text.strip() else ""
                if needs_replacement(b.text, tr, tgt):
                    lines, size, over = fit_text_layout(tr, int(b.w * 1.15), b.h + 6, font_path)
                    items.append((b, "\n".join(lines), size, over))
            per_slide[iv.slide_id] = items
            n_boxes += len(boxes)
        for b, tr, size, over in per_slide[iv.slide_id]:
            overlays.append(Overlay(iv.start / info.fps, iv.end / info.fps, b, b.text, tr, size, over))
    return {"overlays": overlays, "track": track, "n_detected": n_boxes, "n_native_skipped": n_skipped_native,
            "width": info.width, "height": info.height, "font_path": font_path}


def write_ass(result: dict, path: str, text_color=(255, 255, 255), box_color=(40, 30, 20)) -> str:
    events = [AssEvent(o.start, o.end, o.text, o.box.x, o.box.y, o.size, text_color, box_color,
                       cover=(o.box.w, o.box.h)) for o in result["overlays"]]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(build_ass(result["width"], result["height"], events, result["font_path"]))
    return path


def write_json(result: dict, path: str) -> str:
    """Overlay track for a web player: boxes in source pixels plus times in seconds."""
    data = {"width": result["width"], "height": result["height"],
            "overlays": [{"start": round(o.start, 3), "end": round(o.end, 3),
                          "box": [o.box.x, o.box.y, o.box.w, o.box.h], "source": o.source, "text": o.text,
                          "font_px": o.size} for o in result["overlays"]]}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    return path


def burn_in(video: str, ass_path: str, out_path: str, font_path: str | None = None) -> float:
    """Optional hard-subbed render (ffmpeg + libass). Returns seconds taken."""
    t0 = time.perf_counter()
    # pad to even size: yuv420p H.264 rejects odd widths/heights.
    vf = ass_filter(ass_path, font_path or find_font()) + ",pad=ceil(iw/2)*2:ceil(ih/2)*2"
    subprocess.run([ffmpeg_bin(), "-y", "-v", "error", "-i", video, "-vf", vf, "-c:v", "libx264", "-crf", "18",
                    "-preset", "veryfast", "-pix_fmt", "yuv420p", "-c:a", "copy", out_path], check=True)
    return time.perf_counter() - t0


def occlusion_ratio(result: dict) -> float:
    """Mean fraction of the frame covered by overlay boxes while they are shown."""
    by_time: dict[tuple[float, float], int] = {}
    for o in result["overlays"]:
        by_time[(o.start, o.end)] = by_time.get((o.start, o.end), 0) + o.box.area
    if not by_time:
        return 0.0
    frame = result["width"] * result["height"]
    return float(np.mean([a / frame for a in by_time.values()]))
