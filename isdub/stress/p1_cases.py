"""P1 (isochrony) adversarial cases with ground truth.

Three families:

* :func:`video_cases`  – clips + timing segments that break video-side paths:
  no static frames, huge/negative overflow, a hard cut inside a slowed span,
  dubs without pauses, sub-0.4 s back-to-back lines, 24-60 fps, 1080p, odd sizes.
* :func:`interp_sequences` – frame sequences for a head-to-head leave-one-out
  benchmark of the interpolators (large/small motion, occlusion, text scroll, zoom).
* :func:`mt_cases` / :data:`SYLLABLE_CASES` – pathological LLM replies for
  Path C and hand-counted syllables for the duration estimator.

Sources are encoded yuv444p so odd frame sizes are representable.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..core.llm import ScriptedLLM
from ..core.types import Segment
from ..p1_isochrony.synthetic import SENTENCES


@dataclass
class P1Case:
    name: str
    tags: list[str]
    video: str
    segments: list[Segment]
    fps: float
    n_frames: int
    size: tuple[int, int]
    truth: dict = field(default_factory=dict)


def write_clip(path: str, frames, fps: float, size: tuple[int, int]) -> str:
    w, h = size
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    p = subprocess.Popen([shutil.which("ffmpeg"), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                          "-s", f"{w}x{h}", "-r", f"{fps}", "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                          "-crf", "16", "-pix_fmt", "yuv444p", path], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f, np.uint8).tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError(f"could not encode {path}")
    return path


def _slide(size, title: str, bg=(245, 245, 245), fg=(30, 30, 30)) -> np.ndarray:
    import cv2

    w, h = size
    img = np.full((h, w, 3), bg, np.uint8)
    s = h / 360
    cv2.putText(img, title, (int(30 * s), int(70 * s)), cv2.FONT_HERSHEY_SIMPLEX, 1.3 * s, fg, max(1, int(3 * s)),
                cv2.LINE_AA)
    for k, line in enumerate(["x(t+1) = x(t) - lr * grad f", "converges if lr < 2/L", "momentum adds inertia"]):
        cv2.putText(img, line, (int(30 * s), int((140 + 50 * k) * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * s,
                    (60, 60, 160), max(1, int(2 * s)), cv2.LINE_AA)
    return img


def clip_frames(size, n: int, fps: float, *, motion: str = "pointer", static_spans=(), cut_at: int | None = None,
                seed: int = 0):
    """Yield frames: ``static`` (noise only), ``pointer`` (dot that rests in static_spans)
    or ``high`` (whole-frame pan plus a dot, nothing ever still)."""
    import cv2

    rng = np.random.default_rng(seed)
    w, h = size
    a = _slide(size, "Gradient Descent")
    b = _slide(size, "Fourier Transform", bg=(40, 50, 70), fg=(240, 240, 240))
    tex = cv2.GaussianBlur(rng.integers(0, 255, (h, w * 3, 3)).astype(np.uint8), (0, 0), 3)
    pos = np.array([w * 0.15, h * 0.75])
    for k in range(n):
        t = k / fps
        base = b if cut_at is not None and k >= cut_at else a
        f = base.copy()
        if motion == "high":
            off = int((k * 9) % (w * 2))
            f = cv2.addWeighted(f, 0.6, tex[:, off: off + w], 0.4, 0)
        if motion in ("pointer", "high"):
            if motion == "high" or not any(s <= t < e for s, e in static_spans):
                pos += np.array([w / 60, 2.0 * np.sin(t * 4)])
                pos[0] = w * 0.1 + (pos[0] - w * 0.1) % (w * 0.8)
            cv2.circle(f, (int(pos[0]), int(pos[1])), max(4, h // 20), (40, 120, 220), -1)
        f = np.clip(f.astype(np.int16) + rng.integers(-1, 2, f.shape), 0, 255).astype(np.uint8)
        yield f


def _segs(spans, overflow, pauses=None, translation="") -> list[Segment]:
    out = []
    for i, (a, b) in enumerate(spans):
        ov = overflow[i] if isinstance(overflow, (list, tuple)) else overflow
        meta = {"dubbed_duration": round((b - a) * ov, 4)}
        if pauses is not None:
            meta["pauses"] = list(pauses)
        out.append(Segment(a, b, f"line {i}", translation or "यह एक परीक्षण वाक्य है, जो रुकता है।", meta=meta))
    return out


def video_cases(out_dir: str, quick: bool = False) -> list[P1Case]:
    """Every case writes its own clip into ``out_dir`` (reused if present)."""
    base = (480, 270) if quick else (640, 360)
    cases: list[P1Case] = []

    def add(name, tags, segs, *, seconds=4.0, fps=25.0, size=base, motion="pointer", static_spans=((1.0, 2.2),),
            cut_at_s=None, truth=None):
        n = int(round(seconds * fps))
        path = os.path.join(out_dir, f"{name}.mp4")
        cut = int(round(cut_at_s * fps)) if cut_at_s is not None else None
        if not os.path.exists(path):
            write_clip(path, clip_frames(size, n, fps, motion=motion, static_spans=static_spans, cut_at=cut), fps, size)
        t = dict(truth or {})
        if cut is not None:
            t["cut_frame"] = cut
        cases.append(P1Case(name, tags, path, segs, fps, n, size, t))

    std = [(0.3, 1.4), (1.5, 2.6), (2.7, 3.7)]
    add("static_slide", ["holds-free"], _segs(std, 1.35), motion="static", truth={"static": True})
    add("high_motion", ["no-static-frames"], _segs(std, 1.35), motion="high", truth={"no_static": True})
    add("overflow_80", ["large-overflow"], _segs(std, 1.8))
    add("overflow_100", ["large-overflow"], _segs(std, 2.0))
    add("dub_shorter", ["negative-overflow"], _segs(std, 0.7), truth={"expect_extra_frames": 0})
    add("cut_inside_slowed", ["scene-cut"], _segs([(0.4, 3.4)], 1.4), cut_at_s=2.0)
    add("zero_pauses", ["no-pauses"], _segs(std, 1.4, pauses=[]), truth={"no_pauses": True})
    tiny = [(0.5 + 0.3 * k, 0.8 + 0.3 * k) for k in range(8)]  # 0.3 s lines, back to back
    add("short_back_to_back", ["short-segments", "no-gaps"], _segs(tiny, 1.5))
    for fps in (24.0, 30.0, 50.0, 60.0):
        add(f"fps_{int(fps)}", ["fps", "exactness"], _segs(std, 1.37), fps=fps, seconds=3.0 if quick else 4.0)
    add("hd_1080p", ["resolution", "exactness"], _segs([(0.3, 1.2), (1.3, 1.9)], 1.4), seconds=2.0,
        size=(960, 540) if quick else (1920, 1080))
    add("odd_size_641x361", ["odd-resolution"], _segs(std, 1.35), size=(641, 361))
    add("non64_size_700x394", ["odd-resolution"], _segs(std, 1.35), size=(700, 394))
    return cases


# --------------------------------------------------------------------------- interpolation sequences


@dataclass
class InterpSeq:
    name: str
    frames: list[np.ndarray]
    tags: list[str] = field(default_factory=list)


def interp_sequences(quick: bool = False) -> list[InterpSeq]:
    import cv2

    w, h = (320, 180) if quick else (480, 270)
    n = 7 if quick else 11
    rng = np.random.default_rng(3)
    slide = _slide((w, h), "Gradient Descent")
    seqs = []

    def disc(step):
        out = []
        for k in range(n):
            f = slide.copy()
            x = int(40 + step * k)
            cv2.circle(f, (x % w, h // 2), h // 9, (40, 120, 220), -1)
            cv2.circle(f, ((x - 8) % w, h // 2 - 8), h // 40 + 1, (255, 255, 255), -1)
            out.append(f)
        return out

    seqs.append(InterpSeq("large_motion_24px", disc(24), ["large-motion"]))
    seqs.append(InterpSeq("small_motion_2px", disc(2), ["small-motion"]))
    occ = []
    for k in range(n):
        f = slide.copy()
        x = int(20 + 18 * k)
        cv2.rectangle(f, (x, 0), (x + w // 8, h), (90, 70, 50), -1)  # a bar sweeping over the text
        occ.append(f)
    seqs.append(InterpSeq("occlusion_bar", occ, ["occlusion"]))
    tall = np.vstack([_slide((w, h), "Gradient Descent"), _slide((w, h), "Momentum"), _slide((w, h), "Adam")])
    seqs.append(InterpSeq("text_scroll_6px", [tall[6 * k: 6 * k + h].copy() for k in range(n)], ["text-scroll"]))
    zoom = []
    for k in range(n):
        s = 1 + 0.02 * k
        M = cv2.getRotationMatrix2D((w / 2, h / 2), 0, s)
        zoom.append(cv2.warpAffine(slide, M, (w, h), borderMode=cv2.BORDER_REPLICATE))
    seqs.append(InterpSeq("zoom_2pct", zoom, ["zoom"]))
    noise = [np.clip(f.astype(np.int16) + rng.integers(-6, 7, f.shape), 0, 255).astype(np.uint8)
             for f in disc(8)]
    seqs.append(InterpSeq("noisy_motion_8px", noise, ["sensor-noise"]))
    return seqs


# --------------------------------------------------------------------------- Path C


@dataclass
class MTCase:
    name: str
    llm: ScriptedLLM
    expect_valid: bool
    note: str


def mt_cases() -> list[MTCase]:
    """Scripted LLMs that misbehave in one specific way each, on the bundled sentences."""
    good = {e: v for e, v in SENTENCES.items()}

    def make(fn: Callable[[str, str], str]) -> ScriptedLLM:
        def respond(prompt, _s):
            src = next((e for e in good if e in prompt), None)
            return fn(prompt, src) if src else ""
        return ScriptedLLM(respond)

    return [
        MTCase("empty_reply", make(lambda p, s: ""), False, "model returns nothing"),
        MTCase("english_echo", make(lambda p, s: s), False, "model copies the English source"),
        MTCase("prompt_echo", make(lambda p, s: p), False, "model repeats the whole prompt"),
        MTCase("runaway_long", make(lambda p, s: " ".join([good[s][2]] * 8)), False, "8x repeated output"),
        MTCase("preamble_then_answer", make(lambda p, s: "Here is the translation:\n" + good[s][1]), True,
               "chatty first line, answer on line 2"),
        MTCase("labelled_answer", make(lambda p, s: f'Hindi: "{good[s][0]}"'), True, "label + quotes"),
        MTCase("note_after_answer", make(lambda p, s: good[s][1] + "\nNote: I kept technical terms in English."),
               True, "answer followed by an English note"),
        MTCase("refuses_first_then_ok",
               make(lambda p, s: good[s][0] if "Be concise" in p else s), True,
               "first reply untranslated; the retry/variants recover"),
        # Two *different* phrasings back to back: the same sentence twice is a decoding loop, which
        # candidate_problem rejects since jobs 58335/75009 showed such loops reaching the dub.
        MTCase("too_long_always", make(lambda p, s: good[s][2] + " " + good[s][1]), True,
               "valid Hindi but always ~2x the budget"),
        MTCase("sentence_twice", make(lambda p, s: good[s][2] + " " + good[s][2]), False,
               "the whole translation repeated: a short decoding loop"),
    ]


# (text, lang, hand-counted spoken syllables, what it probes)
SYLLABLE_CASES: list[tuple[str, str, int, str]] = [
    ("कमल", "hi", 2, "final schwa deletion"),
    ("ज़रूरत", "hi", 3, "nukta (za-roo-rat)"),
    ("हाँ", "hi", 1, "chandrabindu"),
    ("अँधेरा", "hi", 3, "chandrabindu on vowel (an-dhe-raa)"),
    ("क़िस्मत", "hi", 2, "nukta + conjunct (qis-mat)"),
    ("विद्यार्थी", "hi", 3, "conjuncts (vid-yaar-thii)"),
    ("విద్యార్థి", "te", 3, "Telugu conjuncts, no schwa deletion"),
    ("ప్రశ్న", "te", 2, "Telugu (pra-shna)"),
    ("ବିଦ୍ୟାଳୟ", "od", 4, "Odia keeps final vowel (bi-dyaa-la-ya)"),
    ("ଓଡ଼ିଆ", "od", 3, "Odia nukta (o-di-aa)"),
    ("matrix", "hi", 2, "Latin word"),
    ("GPU", "hi", 3, "acronym spelled out"),
    ("CUDA", "hi", 2, "acronym read as a word (koo-da)"),
    ("NPTEL", "hi", 5, "acronym spelled (en-pee-tee-ee-el)"),
    ("2024", "hi", 5, "number read 'do ha-zaar chau-bees' (5); English 'twen-ty twen-ty four' is also 5"),
    ("3.14", "hi", 4, "decimal 'three point one four'"),
    ("https://nptel.ac.in", "hi", 8, "URL read 'en-pee-tel dot ay-see dot in' (scheme not spoken); approximate"),
    ("O(n log n)", "hi", 5, "complexity notation (o-of-n-log-n)"),
]
