"""Text detection / OCR backends behind one :class:`TextBox` interface.

* ``opencv``    – built-in, detection only (no recognition): morphological
                  gradient -> Otsu -> horizontal closing -> connected components.
                  Slides are high-contrast and axis-aligned, so this classic
                  pipeline finds text lines in ~5 ms per 720p frame.
* ``easyocr``   – CRAFT detector + CRNN recogniser (``pip install easyocr``).
* ``tesseract`` – Tesseract LSTM via ``pytesseract`` (needs the binary).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ..core.device import default_device


@dataclass
class TextBox:
    x: int
    y: int
    w: int
    h: int
    text: str = ""
    conf: float = 1.0

    @property
    def area(self) -> int:
        return self.w * self.h

    def slice(self) -> tuple[slice, slice]:
        return slice(self.y, self.y + self.h), slice(self.x, self.x + self.w)

    def padded(self, pad: int, shape: tuple[int, ...]) -> "TextBox":
        x0, y0 = max(0, self.x - pad), max(0, self.y - pad)
        x1, y1 = min(shape[1], self.x + self.w + pad), min(shape[0], self.y + self.h + pad)
        return TextBox(x0, y0, x1 - x0, y1 - y0, self.text, self.conf)


def iou(a: TextBox, b: TextBox) -> float:
    x0, y0 = max(a.x, b.x), max(a.y, b.y)
    x1, y1 = min(a.x + a.w, b.x + b.w), min(a.y + a.h, b.y + b.h)
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    union = a.area + b.area - inter
    return inter / union if union else 0.0


class Detector(Protocol):
    name: str
    recognises: bool

    def __call__(self, frame: np.ndarray) -> list[TextBox]: ...


class OpenCVTextDetector:
    name = "opencv"
    recognises = False

    def __init__(self, close_w: float = 0.025, min_h: int = 8, max_h_frac: float = 0.25, min_aspect: float = 1.3,
                 min_fill: float = 0.15):
        self.close_w = close_w
        self.min_h = min_h
        self.max_h_frac = max_h_frac
        self.min_aspect = min_aspect
        self.min_fill = min_fill

    def __call__(self, frame: np.ndarray) -> list[TextBox]:
        import cv2

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        H, W = gray.shape
        grad = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        _, bw = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        kw = max(3, int(W * self.close_w))
        closed = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kw, 3)))
        n, _, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
        boxes = []
        for i in range(1, n):
            x, y, w, h, _ = stats[i]
            if h < self.min_h or h > H * self.max_h_frac or w / max(h, 1) < self.min_aspect:
                continue
            fill = float(np.count_nonzero(bw[y : y + h, x : x + w])) / (w * h)
            if fill < self.min_fill:
                continue
            boxes.append(TextBox(int(x), int(y), int(w), int(h), conf=fill))
        return sorted(boxes, key=lambda b: (b.y, b.x))


class EasyOCRDetector:
    name = "easyocr"
    recognises = True

    # "hi" is loaded alongside "en" so Hindi already on a slide is read as
    # Devanagari and left alone; an English-only reader turns it into Latin
    # gibberish that Paths A/B would then "translate" and paint over.
    def __init__(self, langs: tuple[str, ...] = ("en", "hi"), gpu: bool | None = None, min_conf: float = 0.3):
        try:
            import easyocr
        except ImportError as e:
            raise ImportError("easyocr backend needs `pip install easyocr`; use detector 'opencv' instead") from e
        if gpu is None:
            gpu = default_device() == "cuda"
        self._reader = easyocr.Reader(list(langs), gpu=gpu)
        self.min_conf = min_conf

    def __call__(self, frame):
        out = []
        for pts, text, conf in self._reader.readtext(frame[..., ::-1], paragraph=False):
            if conf < self.min_conf:
                continue
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            out.append(TextBox(int(min(xs)), int(min(ys)), int(max(xs) - min(xs)), int(max(ys) - min(ys)),
                               text, float(conf)))
        return merge_lines(out)


class TesseractDetector:
    name = "tesseract"
    recognises = True

    def __init__(self, lang: str = "eng", min_conf: float = 50):
        try:
            import pytesseract
        except ImportError as e:
            raise ImportError("tesseract backend needs `pip install pytesseract` and the tesseract binary") from e
        self._t = pytesseract
        self.lang = lang
        self.min_conf = min_conf

    def __call__(self, frame):
        d = self._t.image_to_data(frame[..., ::-1], lang=self.lang, output_type=self._t.Output.DICT)
        words = [TextBox(d["left"][i], d["top"][i], d["width"][i], d["height"][i], d["text"][i].strip(),
                         float(d["conf"][i]) / 100) for i in range(len(d["text"]))
                 if d["text"][i].strip() and float(d["conf"][i]) >= self.min_conf]
        return merge_lines(words)


def merge_lines(boxes: list[TextBox], y_tol: float = 0.5, gap_h: float = 1.5) -> list[TextBox]:
    """Join word boxes on the same baseline into line boxes (texts joined by spaces)."""
    lines: list[TextBox] = []
    for b in sorted(boxes, key=lambda b: (b.y + b.h / 2, b.x)):
        for ln in lines:
            same_row = abs((ln.y + ln.h / 2) - (b.y + b.h / 2)) < y_tol * max(ln.h, b.h)
            close = b.x - (ln.x + ln.w) < gap_h * max(ln.h, b.h)
            if same_row and close and b.x >= ln.x:
                x1, y1 = max(ln.x + ln.w, b.x + b.w), max(ln.y + ln.h, b.y + b.h)
                ln.y = min(ln.y, b.y)
                ln.w, ln.h = x1 - ln.x, y1 - ln.y
                ln.text = f"{ln.text} {b.text}".strip()
                ln.conf = min(ln.conf, b.conf)
                break
        else:
            lines.append(TextBox(b.x, b.y, b.w, b.h, b.text, b.conf))
    return sorted(lines, key=lambda b: (b.y, b.x))


def get_detector(name: str = "auto", **kw) -> Detector:
    """``auto`` prefers a recognising backend and falls back to OpenCV."""
    if name in ("auto", "easyocr"):
        try:
            return EasyOCRDetector(**kw)
        except ImportError:
            if name == "easyocr":
                raise
    if name in ("auto", "tesseract"):
        try:
            import shutil

            if name == "auto" and not shutil.which("tesseract"):
                raise ImportError("no tesseract binary")
            return TesseractDetector(**kw)
        except ImportError:
            if name == "tesseract":
                raise
    return OpenCVTextDetector(**kw)


def attach_text(pred: list[TextBox], reference: list[TextBox], min_iou: float = 0.3) -> list[TextBox]:
    """Copy text from best-overlapping reference boxes (oracle OCR for synthetic runs)."""
    for p in pred:
        best = max(reference, key=lambda r: iou(p, r), default=None)
        if best is not None and iou(p, best) >= min_iou:
            p.text = best.text
    return pred


def box_recall(pred: list[TextBox], gt: list[TextBox], thr: float = 0.5) -> float:
    if not gt:
        return 1.0
    return sum(any(iou(g, p) >= thr for p in pred) for g in gt) / len(gt)
