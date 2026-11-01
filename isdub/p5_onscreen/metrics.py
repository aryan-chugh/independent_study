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
