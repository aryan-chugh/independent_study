"""Regression tests for the bugs the P5 stress suite found (each one failed before its fix)."""
import numpy as np
import pytest

from isdub.p5_onscreen.detect import TextBox
from isdub.p5_onscreen.keyframes import detect_slides
from isdub.p5_onscreen.path_a_inpaint import (
    LocalizedSlide,
    composite,
    is_target_script,
    localize_frame,
    needs_replacement,
)
from isdub.p5_onscreen.render import find_font, fit_text_layout, text_width
from isdub.stress.p5_cases import Line, SlideSpec, build_case, render_slide


def _font():
    try:
        return find_font()
    except FileNotFoundError:
        pytest.skip("no Devanagari font")


def test_long_translation_wraps_instead_of_shrinking():
    font = _font()
    text = "Learning rate यह तय करता है कि हर एक step में हम कितनी बड़ी छलांग लगाएंगे"
    lines, size, over = fit_text_layout(text, 300, 60, font)
    assert len(lines) >= 2 and not over
    assert max(text_width(ln, size, font) for ln in lines) <= 300 + 1


def test_overflow_is_reported_when_nothing_fits():
    font = _font()
    _, size, over = fit_text_layout("एक बहुत लंबा वाक्य " * 20, 60, 12, font)
    assert over and size == 8


@pytest.mark.parametrize("src,tr,expect", [
    ("Gradient Descent", "", False),                       # no translation: keep the original pixels
    ("Gradient Descent", "Gradient Descent", False),       # code-mixed kept as is
    ("प्रवणता अवरोहण", "प्रवणता अवरोहण", False),            # already Hindi
    ("Learning rate", "Learning rate दर", True),
])
def test_needs_replacement(src, tr, expect):
    assert needs_replacement(src, tr) is expect


def test_target_script_counts_vowel_signs():
    assert is_target_script("उत्तल फलन (Convex Functions)")
    assert not is_target_script("Gradient Descent")


def test_box_without_translation_is_not_erased():
    img, boxes, _ = render_slide(SlideSpec([Line("Gradient Descent", 20, 50, 1.0)]), (320, 120))
    loc = localize_frame(img, boxes, [""], font_path=_font())
    assert not loc.mask.any() and np.array_equal(loc.rendered, img)


def test_composite_keeps_occluders():
    h, w = 40, 60
    key = np.full((h, w, 3), 240, np.uint8)
    rendered = key.copy()
    rendered[10:20, 10:50] = 0
    region = np.zeros((h, w), bool)
    region[10:20, 10:50] = True
    loc = LocalizedSlide([], [], key, rendered, np.zeros((h, w), np.uint8), region, source=key)
    frame = key.copy()
    frame[5:25, 30:40] = (120, 160, 205)  # a hand over the right half of the line
    out = composite(frame, loc)
    assert (out[12, 15] == 0).all()                       # patch pasted where the slide is visible
    assert (out[12, 35] == (120, 160, 205)).all()         # the hand stays on top


def _line_slides(titles, second_line):
    return [SlideSpec([Line(t, 20, 40, 0.9), Line(l2, 20, 90, 0.6)]) for t, l2 in zip(titles, second_line)]


def test_near_duplicate_slides_are_not_merged(tmp_path):
    slides = _line_slides(["Gradient Descent"] * 2, ["move against the gradient", "move along the gradient"])
    c = build_case("near_dup", [], str(tmp_path), slides, order=[0, 1, 0], size=(426, 240), seconds_per=1.6)
    tr = detect_slides(c.video)
    assert len(tr.intervals) == 3 and tr.n_unique == 2


def test_sub_second_slides_are_kept(tmp_path):
    slides = _line_slides(["Eigenvalues", "Eigenvectors", "SVD"], ["a", "b", "c"])
    c = build_case("fast", [], str(tmp_path), slides, order=[0, 1, 2], size=(426, 240), seconds_per=0.6)
    tr = detect_slides(c.video)
    assert len(tr.intervals) == 3


def test_moving_hand_does_not_cut_the_slide(tmp_path):
    c = build_case("hand", [], str(tmp_path), [SlideSpec([Line("Gradient Descent", 20, 60, 1.0)])], order=[0],
                   size=(426, 240), seconds_per=3.0, occluder={"start": 5, "speed": 6.0})
    assert len(detect_slides(c.video).intervals) == 1


def test_coursebook_writes_images(tmp_path):
    from isdub.p5_onscreen import OpenCVTextDetector, build_coursebook

    c = build_case("cb", [], str(tmp_path), _line_slides(["Gradient Descent"], ["step size"]), order=[0],
                   size=(426, 240), seconds_per=1.0)
    res = build_coursebook(c.video, str(tmp_path / "book"), OpenCVTextDetector(), lambda t: "अनुवाद",
                           box_text=c.oracle, pdf=False)
    assert res["pages"] and all(__import__("os").path.getsize(p.image) > 0 for p in res["pages"])


def test_box_unused_import_guard():
    assert TextBox(0, 0, 1, 1).area == 1
