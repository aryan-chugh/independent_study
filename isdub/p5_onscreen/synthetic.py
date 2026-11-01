"""Synthetic slide video with known text boxes and slide changes, plus a scripted MT."""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from ..core.llm import LLMTranslator, ScriptedLLM
from ..core.video import FFmpegWriter
from .detect import TextBox, attach_text

SLIDES: list[list[tuple[str, float]]] = [
    [("Gradient Descent", 1.3), ("Update rule: move against the gradient", 0.8), ("Learning rate controls step size", 0.8)],
    [("Convex Functions", 1.3), ("Every local minimum is global", 0.8), ("Gradient descent converges", 0.8)],
]
TRANSLATIONS = {
    "Gradient Descent": "ग्रेडिएंट डिसेंट",
    "Update rule: move against the gradient": "Update rule: gradient की उल्टी दिशा में चलें",
    "Learning rate controls step size": "Learning rate step का आकार तय करता है",
    "Convex Functions": "उत्तल फलन (Convex Functions)",
    "Every local minimum is global": "हर local minimum global होता है",
    "Gradient descent converges": "Gradient descent converge करता है",
}


@dataclass
class SyntheticSlides:
    video: str
    fps: int
    order: list[int]                 # slide index shown in each interval
    change_frames: list[int]
    gt_boxes: dict[int, list[TextBox]]  # slide index -> boxes with text

    def slide_at(self, frame: int) -> int:
        k = sum(frame >= c for c in self.change_frames)
        return self.order[k]

    def oracle(self, frame: int, boxes: list[TextBox]) -> list[TextBox]:
        """Oracle OCR: attach ground-truth text to detected boxes by IoU."""
        return attach_text(boxes, self.gt_boxes[self.slide_at(frame)])


def _draw_slide(lines, size, color=(35, 35, 35)):
    import cv2

    w, h = size
    img = np.full((h, w, 3), (250, 247, 240), np.uint8)
    cv2.rectangle(img, (0, 0), (w, 8), (150, 90, 40), -1)
    boxes, y = [], 70
    for text, scale in lines:
        thick = 3 if scale > 1 else 2
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        x = 40
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)
        boxes.append(TextBox(x, y - th, tw, th + base, text))
        y += th + base + 40
    return img, boxes


def synthetic_slides_video(out_dir: str, *, fps: int = 25, seconds_per_slide: float = 2.4,
                           size: tuple[int, int] = (854, 480), order: tuple[int, ...] = (0, 1, 0),
                           seed: int = 0) -> SyntheticSlides:
    """Slides A, B, A (a revisit, to exercise de-duplication) with a moving pointer and sensor noise."""
    import cv2

    rng = np.random.default_rng(seed)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "synthetic_slides.mp4")
    rendered = {i: _draw_slide(SLIDES[i], size) for i in set(order)}
    n_per = int(seconds_per_slide * fps)
    w, h = size
    with FFmpegWriter(path, fps, w, h) as wr:
        for k, sid in enumerate(order):
            base = rendered[sid][0]
            for j in range(n_per):
                f = base.copy()
                px = int(w * 0.75 + 60 * np.sin((k * n_per + j) / 12))
                cv2.circle(f, (px, int(h * 0.85)), 10, (40, 40, 220), -1)
                f = np.clip(f.astype(np.int16) + rng.integers(-2, 3, f.shape), 0, 255).astype(np.uint8)
                wr.write(f)
    return SyntheticSlides(path, fps, list(order), [n_per * k for k in range(1, len(order))],
                           {i: rendered[i][1] for i in set(order)})


def scripted_translator() -> LLMTranslator:
    def respond(prompt: str, _system: str | None) -> str:
        text = prompt.rsplit("Text:\n", 1)[-1].strip()
        return TRANSLATIONS.get(text, text)

    return LLMTranslator(ScriptedLLM(respond))
