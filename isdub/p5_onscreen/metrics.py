"""P5 evaluation: erasure quality, seam visibility, coverage and slide recall."""
from __future__ import annotations

import numpy as np

from .detect import Detector, TextBox, iou


def residual_text_ratio(cleaned: np.ndarray, boxes: list[TextBox], detector: Detector) -> float:
    """Fraction of the original text-box area still detected as text after erasure.

    0 means the detector no longer finds anything where the English was.
    """
    if not boxes:
        return 0.0
    after = detector(cleaned)
    covered = 0
    for b in boxes:
        hit = np.zeros((b.h, b.w), bool)
        for a in after:
            x0, y0 = max(a.x, b.x), max(a.y, b.y)
            x1, y1 = min(a.x + a.w, b.x + b.w), min(a.y + a.h, b.y + b.h)
            if x1 > x0 and y1 > y0:
                hit[y0 - b.y : y1 - b.y, x0 - b.x : x1 - b.x] = True
        covered += int(hit.sum())
    return covered / sum(b.area for b in boxes)


def seam_score(cleaned: np.ndarray, mask: np.ndarray, ring: int = 3) -> float:
    """Gradient energy on the inpainting boundary relative to the band just outside.

    ~1 means the fill blends in; values well above 1 indicate a visible seam
    or smear along the mask edge.
    """
    import cv2

    if not mask.any():
        return 1.0
    g = cv2.cvtColor(cleaned, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mag = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring + 1, 2 * ring + 1))
    m = mask > 0
    edge = (cv2.dilate(mask, k) > 0) & ~(cv2.erode(mask, k) > 0)
    outer = (cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (6 * ring + 1, 6 * ring + 1))) > 0) & ~(
        cv2.dilate(mask, k) > 0) & ~m
    o = float(mag[outer].mean()) if outer.any() else 0.0
    return float(mag[edge].mean()) / (o + 1.0)


def detection_scores(pred: list[TextBox], gt: list[TextBox], thr: float = 0.5) -> dict:
    tp_gt = sum(any(iou(g, p) >= thr for p in pred) for g in gt)
    tp_p = sum(any(iou(g, p) >= thr for g in gt) for p in pred)
    r = tp_gt / len(gt) if gt else 1.0
    pr = tp_p / len(pred) if pred else 1.0
    return {"det_recall": r, "det_precision": pr, "det_f1": 2 * r * pr / (r + pr) if r + pr else 0.0}


# ----------------------------------------------------------------------------- read-back of the rendered target text


def _norm(s: str) -> str:
    import unicodedata

    return "".join(unicodedata.normalize("NFC", s or "").split()).lower()


def cer(hyp: str, ref: str) -> float:
    """Character error rate (Levenshtein / len(ref)) ignoring whitespace and case."""
    h, r = _norm(hyp), _norm(ref)
    if not r:
        return 0.0 if not h else 1.0
    prev = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        cur = [i] + [0] * len(h)
        for j, hc in enumerate(h, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rc != hc))
        prev = cur
    return prev[-1] / len(r)


def _read(reader: Detector, img: np.ndarray) -> str:
    boxes = sorted(reader(img), key=lambda b: (round(b.y / max(b.h, 1)), b.x))
    return " ".join(b.text for b in boxes)


def readback(slides, reader: Detector, font_path: str, pad: float = 0.35) -> dict:
    """OCR the rendered translation back and compare it with what was meant to be drawn.

    For every replaced box, the region of the localised keyframe around it is read with a
    target-script OCR (``reader``). As a control, the same text is drawn with the same
    layout on a plain white card and read by the same OCR: ``readback_cer_control`` is the
    OCR's own error, so ``readback_cer - readback_cer_control`` is what the slide rendering
    (background, colour, size, wrapping) adds. Survey P5 metric: "OCR read-back accuracy".
    """
    from .render import draw_texts, fit_text_layout, line_tops

    errs, ctrl, over = [], [], []
    for s in slides:
        k = 0
        for b, tr, rep in zip(s.boxes, s.translations, s.replaced or [True] * len(s.boxes)):
            if not rep or not tr.strip():
                continue
            ov = s.overflow[k] if k < len(s.overflow) else False
            k += 1
            H, W = s.rendered.shape[:2]
            py, px = int(pad * b.h) + 4, int(pad * b.h) + 4
            y0, y1 = max(0, b.y - py), min(H, b.y + b.h + py)
            x0, x1 = max(0, b.x - px), min(W, b.x + b.w + px)
            errs.append(cer(_read(reader, s.rendered[y0:y1, x0:x1]), tr))
            card = np.full((y1 - y0, x1 - x0, 3), 255, np.uint8)
            lines, size, _ = fit_text_layout(tr, b.w + 8, b.h + 6, font_path)
            items = [(ln, b.x - x0, y - y0, size, (0, 0, 0))
                     for ln, y in zip(lines, line_tops(lines, size, b.y, b.h, font_path))]
            ctrl.append(cer(_read(reader, draw_texts(card, items, font_path)), tr))
            over.append(bool(ov))
    if not errs:
        return {"readback_n": 0}
    return {"readback_n": len(errs), "readback_cer": float(np.mean(errs)),
            "readback_cer_control": float(np.mean(ctrl)),
            "readback_pct_ok": 100.0 * float(np.mean(np.array(errs) <= 0.05)),
            "pct_overflow": 100.0 * float(np.mean(over))}
