"""P5 (on-screen text) adversarial slide videos with ground truth.

Every text line is drawn on its own and its ground-truth box is the bounding box
of the pixels it changed, so boxes are exact for any renderer: OpenCV Hershey
text, Pillow (math symbols), libass (shaped Devanagari) and rotated layers.

Cases cover contrast/background (low contrast, gradient, photo, dark mode),
geometry (rotation, tiny, huge, multi-column, 4:3, 16:9, odd size), content
(math symbols, Hindi already on the slide, Hindi much longer than the box) and
time (hand occluding text, animated builds, sub-second slides, near-duplicate
slides that differ by one word).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import zlib
from dataclasses import dataclass, field
import numpy as np

from ..p5_onscreen.detect import TextBox

SYMBOL_FONT_CANDIDATES = ["C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                          "/Library/Fonts/Arial Unicode.ttf"]


@dataclass
class Line:
    text: str
    x: int
    y: int                 # baseline for Hershey, top for TTF/ass renderers
    scale: float = 0.8
    color: tuple = (35, 35, 35)
    renderer: str = "hershey"   # hershey | pil | ass
    lang: str = "en"


@dataclass
class SlideSpec:
    lines: list[Line]
    bg: str = "flat"            # flat | gradient | photo | dark
    bg_color: tuple = (250, 247, 240)
    rotate_deg: float = 0.0


@dataclass
class P5Case:
    name: str
    tags: list[str]
    video: str
    fps: int
    size: tuple[int, int]
    order: list[int]                       # slide index per interval
    change_frames: list[int]
    gt_boxes: dict[int, list[TextBox]]     # slide index -> boxes (text set; .conf unused)
    gt_lang: dict[int, list[str]]          # slide index -> language of each box
    n_unique: int
    probe_frames: dict[int, int]           # slide index -> a frame where the full slide is visible
    truth: dict = field(default_factory=dict)

    def slide_at(self, frame: int) -> int:
        return self.order[sum(frame >= c for c in self.change_frames)]

    def oracle(self, frame: int, boxes: list[TextBox]) -> list[TextBox]:
        from ..p5_onscreen.detect import attach_text

        return attach_text(boxes, self.gt_boxes[self.slide_at(frame)])


# --------------------------------------------------------------------------- rendering


def _background(spec: SlideSpec, size, rng) -> np.ndarray:
    import cv2

    w, h = size
    if spec.bg == "dark":
        return np.full((h, w, 3), (38, 32, 28), np.uint8)
    img = np.full((h, w, 3), spec.bg_color, np.uint8)
    if spec.bg == "gradient":
        ramp = np.linspace(0, 1, w)[None, :, None]
        img = (np.array([250, 230, 200]) * (1 - ramp) + np.array([120, 170, 240]) * ramp).astype(np.uint8)
        img = np.repeat(img, h, axis=0)
    elif spec.bg == "photo":
        tex = rng.integers(0, 255, (h // 8 + 1, w // 8 + 1, 3)).astype(np.uint8)
        tex = cv2.resize(tex, (w, h), interpolation=cv2.INTER_CUBIC)
        tex = cv2.GaussianBlur(tex, (0, 0), 6)
        img[:, w // 3:] = tex[:, w // 3:]
    return np.ascontiguousarray(img)


def _draw_line(img: np.ndarray, ln: Line) -> np.ndarray:
    import cv2

    out = img.copy()
    if ln.renderer == "hershey":
        thick = max(1, int(round(ln.scale * 2.2)))
        cv2.putText(out, ln.text, (ln.x, ln.y), cv2.FONT_HERSHEY_SIMPLEX, ln.scale, ln.color, thick, cv2.LINE_AA)
    elif ln.renderer == "pil":
        from PIL import Image, ImageDraw, ImageFont

        font = next((p for p in SYMBOL_FONT_CANDIDATES if os.path.exists(p)), None)
        if font is None:
            cv2.putText(out, ln.text.encode("ascii", "replace").decode(), (ln.x, ln.y + 24),
                        cv2.FONT_HERSHEY_SIMPLEX, ln.scale, ln.color, 2, cv2.LINE_AA)
            return out
        im = Image.fromarray(out[..., ::-1].copy())
        ImageDraw.Draw(im).text((ln.x, ln.y), ln.text, font=ImageFont.truetype(font, int(36 * ln.scale)),
                                fill=tuple(int(c) for c in ln.color[::-1]))
        out = np.asarray(im)[..., ::-1].copy()
    elif ln.renderer == "ass":
        from ..p5_onscreen.render import draw_texts, find_font

        out = draw_texts(out, [(ln.text, ln.x, ln.y, int(36 * ln.scale), ln.color)], find_font(), "ass")
    else:
        raise ValueError(ln.renderer)
    return out


def render_slide(spec: SlideSpec, size, seed: int = 0) -> tuple[np.ndarray, list[TextBox], list[str]]:
    """Slide image plus exact per-line boxes (bbox of the pixels each line changed)."""
    import cv2

    rng = np.random.default_rng(seed)
    bg = _background(spec, size, rng)
    w, h = size
    M = cv2.getRotationMatrix2D((w / 2, h / 2), spec.rotate_deg, 1.0) if spec.rotate_deg else None
    img = bg.copy()
    boxes, langs = [], []
    for ln in spec.lines:
        layer = _draw_line(bg, ln)
        if M is not None:
            layer = cv2.warpAffine(layer, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
            base = cv2.warpAffine(bg, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        else:
            base = bg
        # No noise is added at render time, so any change is the line (low-contrast text changes ~30).
        changed = np.abs(layer.astype(np.int16) - base.astype(np.int16)).max(-1) > 8
        if not changed.any():
            continue
        ys, xs = np.nonzero(changed)
        boxes.append(TextBox(int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1),
                             ln.text))
        langs.append(ln.lang)
        img[changed] = layer[changed]
    if M is not None:
        # Background of a rotated slide is the rotated background (text pasted above).
        rot_bg = cv2.warpAffine(bg, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        text_px = np.abs(img.astype(np.int16) - bg.astype(np.int16)).max(-1) > 0
        img = np.where(text_px[..., None], img, rot_bg)
    return img, boxes, langs


def write_video(path: str, frames, fps: int, size) -> str:
    w, h = size
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    p = subprocess.Popen([shutil.which("ffmpeg"), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                          "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                          "-crf", "14", "-pix_fmt", "yuv444p", path], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f, np.uint8).tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError(f"could not encode {path}")
    return path


def hand_mask(frame_idx: int, size, start: int, speed: float) -> np.ndarray:
    """Skin-coloured ellipse sweeping left-to-right across the text block."""
    import cv2

    w, h = size
    m = np.zeros((h, w), np.uint8)
    if frame_idx >= start:
        cx = int(-0.1 * w + speed * (frame_idx - start))
        cv2.ellipse(m, (cx, int(h * 0.42)), (int(w * 0.09), int(h * 0.22)), 15, 0, 360, 255, -1)
    return m > 0


def build_case(name: str, tags: list[str], out_dir: str, slides: list[SlideSpec], *, order: list[int],
               size=(854, 480), fps: int = 25, seconds_per: float | list[float] = 2.0,
               occluder: dict | None = None, builds: dict[int, list[float]] | None = None, seed: int = 0,
               truth: dict | None = None) -> P5Case:
    """Render a case video. ``builds[s] = [t0, t1, ...]`` makes line k of slide s appear at t_k
    seconds into each of its intervals (animated build)."""
    rng = np.random.default_rng(seed)
    rendered = {i: render_slide(s, size, seed + i) for i, s in enumerate(slides)}
    per = seconds_per if isinstance(seconds_per, list) else [seconds_per] * len(order)
    n_per = [int(round(p * fps)) for p in per]
    change = [int(x) for x in np.cumsum(n_per)[:-1]]
    path = os.path.join(out_dir, f"{name}.mp4")
    probe: dict[int, int] = {}
    hand_frames: list[np.ndarray] = []

    def frames():
        k = 0
        for iv, sid in enumerate(order):
            img, boxes, _ = rendered[sid]
            partial = None
            if builds and sid in builds:
                bg_img = _background(slides[sid], size, np.random.default_rng(seed + sid))
                partial = [render_slide(SlideSpec(slides[sid].lines[: j + 1], slides[sid].bg, slides[sid].bg_color,
                                                  slides[sid].rotate_deg), size, seed + sid)[0]
                           for j in range(len(slides[sid].lines))]
                partial = [bg_img] + partial
            for j in range(n_per[iv]):
                t = j / fps
                if partial is not None:
                    shown = sum(t >= tb for tb in builds[sid])
                    f = partial[shown].copy()
                else:
                    f = img.copy()
                if occluder:
                    m = hand_mask(k, size, occluder["start"], occluder["speed"])
                    if m.any():
                        f[m] = (120, 160, 205)
                    hand_frames.append(m)
                f = np.clip(f.astype(np.int16) + rng.integers(-2, 3, f.shape), 0, 255).astype(np.uint8)
                probe.setdefault(sid, k + n_per[iv] - 2)
                k += 1
                yield f

    if os.path.exists(path):
        os.remove(path)
    write_video(path, frames(), fps, size)
    t = dict(truth or {})
    if occluder:
        t["hand_masks"] = hand_frames
    if builds:
        t["builds"] = {s: [int(round(x * fps)) for x in v] for s, v in builds.items()}
    return P5Case(name, tags, path, fps, size, list(order), change,
                  {i: r[1] for i, r in rendered.items()}, {i: r[2] for i, r in rendered.items()},
                  len(set(order)), probe, t)


# --------------------------------------------------------------------------- the cases


def _std_lines(size, color=(35, 35, 35), title="Gradient Descent", scale=1.0) -> list[Line]:
    w, h = size
    s = h / 480 * scale
    return [Line(title, int(40 * s), int(80 * s), 1.4 * s, color),
            Line("Update rule: move against the gradient", int(40 * s), int(160 * s), 0.85 * s, color),
            Line("Learning rate controls step size", int(40 * s), int(230 * s), 0.85 * s, color)]


def all_cases(out_dir: str, quick: bool = False) -> list[P5Case]:
    size = (640, 360) if quick else (854, 480)
    w, h = size
    s = h / 480
    sec = 1.6 if quick else 2.0
    C = []
    two = [SlideSpec(_std_lines(size)), SlideSpec(_std_lines(size, title="Convex Functions"))]
    C.append(build_case("baseline_two_slides", ["control"], out_dir, two, order=[0, 1, 0], size=size,
                        seconds_per=sec))
    C.append(build_case("low_contrast", ["contrast"], out_dir,
                        [SlideSpec(_std_lines(size, color=(196, 196, 196)), bg_color=(226, 226, 226))],
                        order=[0], size=size, seconds_per=sec))
    C.append(build_case("gradient_bg", ["background"], out_dir, [SlideSpec(_std_lines(size), bg="gradient")],
                        order=[0], size=size, seconds_per=sec))
    C.append(build_case("photo_bg", ["background"], out_dir, [SlideSpec(_std_lines(size, color=(255, 255, 255)),
                                                                        bg="photo")],
                        order=[0], size=size, seconds_per=sec))
    C.append(build_case("dark_mode", ["polarity"], out_dir,
                        [SlideSpec(_std_lines(size, color=(235, 235, 235)), bg="dark")],
                        order=[0], size=size, seconds_per=sec))
    for deg in (8, 20):
        C.append(build_case(f"rotated_{deg}deg", ["rotation"], out_dir, [SlideSpec(_std_lines(size), rotate_deg=deg)],
                            order=[0], size=size, seconds_per=sec))
    C.append(build_case("tiny_text", ["tiny"], out_dir, [SlideSpec(
        [Line(t, int(40 * s), int((60 + 22 * k) * s), 0.32 * s) for k, t in
         enumerate(["Footnote: see Boyd and Vandenberghe, ch. 9", "Proof of convergence in appendix B",
                    "Slides adapted from CS229 notes"])])], order=[0], size=size, seconds_per=sec))
    C.append(build_case("huge_title", ["huge"], out_dir, [SlideSpec(
        [Line("Backprop", int(30 * s), int(250 * s), 3.4 * s, (20, 20, 20))])],
        order=[0], size=size, seconds_per=sec))
    C.append(build_case("multi_column", ["layout"], out_dir, [SlideSpec(
        [Line("Supervised", int(40 * s), int(90 * s), 0.9 * s), Line("Unsupervised", int(470 * s), int(90 * s), 0.9 * s),
         Line("labels given", int(40 * s), int(160 * s), 0.8 * s), Line("clusters found", int(470 * s), int(160 * s), 0.8 * s),
         Line("regression", int(40 * s), int(230 * s), 0.8 * s), Line("embeddings", int(470 * s), int(230 * s), 0.8 * s)])],
        order=[0], size=size, seconds_per=sec))
    C.append(build_case("math_symbols", ["symbols"], out_dir, [SlideSpec(
        [Line("f(x) = x² + 2x → ∑ aᵢ", int(40 * s), int(60 * s), 1.0 * s, renderer="pil"),
         Line("∀ε > 0 ∃δ : |x − a| < δ", int(40 * s), int(150 * s), 1.0 * s, renderer="pil"),
         Line("O(n log n) ≤ c · n²", int(40 * s), int(240 * s), 1.0 * s, renderer="pil")])],
        order=[0], size=size, seconds_per=sec))
    C.append(build_case("bilingual_devanagari", ["native-text"], out_dir, [SlideSpec(
        [Line("Gradient Descent", int(40 * s), int(80 * s), 1.4 * s),
         Line("प्रवणता अवरोहण की परिभाषा", int(40 * s), int(130 * s), 1.0 * s, renderer="ass", lang="hi"),
         Line("Learning rate controls step size", int(40 * s), int(270 * s), 0.85 * s)])],
        order=[0], size=size, seconds_per=sec, truth={"native_lang": "hi"}))
    n_total = int(round(sec * 2 * 25))
    C.append(build_case("hand_occlusion", ["occlusion"], out_dir, [SlideSpec(_std_lines(size))], order=[0],
                        size=size, seconds_per=sec * 2,
                        occluder={"start": int(0.4 * 25), "speed": 1.2 * w / n_total}))
    C.append(build_case("animated_build", ["animation"], out_dir, [SlideSpec(_std_lines(size))], order=[0],
                        size=size, seconds_per=sec * 2, builds={0: [0.0, sec * 0.6, sec * 1.2]}))
    fast = [SlideSpec(_std_lines(size, title=t)) for t in ("Eigenvalues", "Eigenvectors", "Diagonalisation", "SVD")]
    C.append(build_case("fast_changes", ["timing"], out_dir, fast, order=[0, 1, 2, 3], size=size, seconds_per=0.6))
    a = _std_lines(size)
    a2 = [a[0], Line("Update rule: move along the gradient", a[1].x, a[1].y, a[1].scale), a[2]]
    C.append(build_case("near_duplicate", ["dedup"], out_dir, [SlideSpec(a), SlideSpec(a2)], order=[0, 1, 0],
                        size=size, seconds_per=sec))
    C.append(build_case("long_translation", ["overflow"], out_dir, [SlideSpec(_std_lines(size))], order=[0],
                        size=size, seconds_per=sec, truth={"translation_scale": 3}))
    for nm, sz in (("aspect_4x3", (640, 480)), ("aspect_16x9", (854, 480)), ("odd_853x479", (853, 479))):
        if quick and nm == "aspect_16x9":
            continue
        C.append(build_case(nm, ["aspect"], out_dir, [SlideSpec(_std_lines(sz))], order=[0], size=sz,
                            seconds_per=sec))
    return C


# --------------------------------------------------------------------------- scripted MT

_HI_WORDS = ["यह", "का", "नियम", "दिशा", "में", "चलना", "है", "दर", "आकार", "नियंत्रित", "करता", "और", "कदम",
             "फलन", "उत्तल", "समूह", "परिभाषा", "सीखना", "मान", "प्रमाण"]


def pseudo_hindi(text: str, scale: float = 1.0) -> str:
    """Deterministic Hindi-looking rendering: keeps capitalised/technical words, maps the rest."""
    out = []
    for wd in text.split():
        core = wd.strip(".,:;()")
        if core[:1].isupper() or any(c.isdigit() for c in core) or not core.isascii() or not core.isalpha():
            out.append(wd)
        else:
            out.append(_HI_WORDS[zlib.crc32(core.lower().encode()) % len(_HI_WORDS)])
    hi = " ".join(out)
    if scale > 1:
        hi = " ".join([hi] * int(scale)) + " " + "और इसका विस्तृत अर्थ"
    return hi


class CountingTranslator:
    """``translate(text)`` with call accounting, so tests can assert what was sent to MT."""

    def __init__(self, scale: float = 1.0):
        self.scale = scale
        self.calls: list[str] = []

    def __call__(self, text: str) -> str:
        self.calls.append(text)
        return pseudo_hindi(text, self.scale)


def translator_for(case: P5Case) -> CountingTranslator:
    return CountingTranslator(case.truth.get("translation_scale", 1.0))


def native_boxes(case: P5Case, slide: int) -> list[TextBox]:
    return [b for b, lg in zip(case.gt_boxes[slide], case.gt_lang[slide]) if lg != "en"]


def english_boxes(case: P5Case, slide: int) -> list[TextBox]:
    return [b for b, lg in zip(case.gt_boxes[slide], case.gt_lang[slide]) if lg == "en"]


__all__: list[str] = ["P5Case", "SlideSpec", "Line", "all_cases", "build_case", "render_slide", "hand_mask",
                      "pseudo_hindi", "CountingTranslator", "translator_for", "native_boxes", "english_boxes"]
