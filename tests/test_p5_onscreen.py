import json
import os

import numpy as np
import pytest

from isdub.core.video import probe, read_frame
from isdub.p5_onscreen import (
    CachedTranslate,
    OpenCVTextDetector,
    TextBox,
    build_coursebook,
    build_overlays,
    change_recall,
    detect_slides,
    dhash,
    estimate_colors,
    find_font,
    fit_font_size,
    hamming,
    iou,
    localize_frame,
    localize_video,
    write_ass,
    write_json,
)
from isdub.p5_onscreen.ass import ass_time, build_ass, AssEvent
from isdub.p5_onscreen.detect import merge_lines
from isdub.p5_onscreen.metrics import detection_scores, residual_text_ratio, seam_score
from isdub.p5_onscreen.synthetic import TRANSLATIONS, _draw_slide, scripted_translator, synthetic_slides_video


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    return synthetic_slides_video(str(tmp_path_factory.mktemp("p5")), seconds_per_slide=1.2, size=(640, 360))


@pytest.fixture(scope="module")
def translate():
    tr = scripted_translator()
    return CachedTranslate(lambda t: tr.translate(t))


def test_iou_and_merge_lines():
    a, b = TextBox(0, 0, 10, 10), TextBox(5, 0, 10, 10)
    assert iou(a, b) == pytest.approx(50 / 150)
    words = [TextBox(10, 10, 30, 12, "Hello"), TextBox(45, 11, 40, 12, "world"), TextBox(10, 50, 30, 12, "Next")]
    lines = merge_lines(words)
    assert [l.text for l in lines] == ["Hello world", "Next"]


def test_opencv_detector_finds_all_lines():
    img, gt = _draw_slide([("Gradient Descent", 1.3), ("Learning rate controls step size", 0.8)], (854, 480))
    s = detection_scores(OpenCVTextDetector()(img), gt)
    assert s["det_recall"] == 1.0 and s["det_precision"] == 1.0


def test_estimate_colors_separates_text_from_background():
    img, gt = _draw_slide([("Gradient Descent", 1.3)], (400, 120))
    text, bg, mask = estimate_colors(img[gt[0].slice()])
    assert text.mean() < 100 and bg.mean() > 200
    assert 0.05 < mask.mean() < 0.6


def test_fit_font_size_respects_box():
    fp = find_font()
    s = fit_font_size("ग्रेडिएंट डिसेंट", 200, 40, fp)
    from isdub.p5_onscreen.render import text_width

    assert text_width("ग्रेडिएंट डिसेंट", s, fp) <= 200 and s * 0.8 <= 40
    assert text_width("ग्रेडिएंट डिसेंट", s + 2, fp) > 200 or (s + 2) * 0.8 > 40


def test_dhash_is_noise_robust():
    img, _ = _draw_slide([("Gradient Descent", 1.3)], (320, 180))
    noisy = np.clip(img.astype(int) + np.random.default_rng(0).integers(-3, 4, img.shape), 0, 255).astype(np.uint8)
    assert hamming(dhash(img), dhash(noisy)) <= 4


def test_slide_segmentation_and_revisit_dedup(synth):
    tr = detect_slides(synth.video)
    rec, prec = change_recall(tr.change_frames, synth.change_frames, tol=5)
    assert rec == 1.0 and prec == 1.0
    assert [iv.slide_id for iv in tr.intervals] == [0, 1, 0]


def test_localize_frame_erases_and_renders(synth, translate):
    key = read_frame(synth.video, 10)
    boxes = synth.oracle(10, OpenCVTextDetector()(key))
    loc = localize_frame(key, boxes, [translate(b.text) for b in boxes])
    det = OpenCVTextDetector()
    assert residual_text_ratio(loc.cleaned, boxes, det) < 0.05
    assert residual_text_ratio(key, boxes, det) > 0.5
    assert seam_score(loc.cleaned, loc.mask) < 3.0
    assert np.abs(loc.rendered.astype(int) - loc.cleaned.astype(int)).sum() > 0  # translation drawn
    assert np.array_equal(loc.rendered[~loc.region], key[~loc.region])  # outside the boxes is bit-exact


def test_localize_video_keeps_length(synth, translate, tmp_path):
    out = str(tmp_path / "a.mp4")
    res = localize_video(synth.video, out, OpenCVTextDetector(), translate, box_text=synth.oracle)
    assert probe(out).n_frames == probe(synth.video).n_frames
    assert len(res["slides"]) == 2  # the revisited slide is processed once


def test_overlay_ass_and_json(synth, translate, tmp_path):
    res = build_overlays(synth.video, OpenCVTextDetector(), translate, box_text=synth.oracle)
    assert len(res["overlays"]) == 9  # 3 lines x 3 intervals
    ass = open(write_ass(res, str(tmp_path / "o.ass")), encoding="utf-8").read()
    assert TRANSLATIONS["Gradient Descent"] in ass and r"\p1" in ass and "PlayResX: 640" in ass
    data = json.load(open(write_json(res, str(tmp_path / "o.json")), encoding="utf-8"))
    assert data["overlays"][0]["box"][2] > 0


def test_ass_helpers():
    assert ass_time(3661.256) == "1:01:01.26"
    doc = build_ass(100, 50, [AssEvent(0, 1, "a{b}", 1, 2, 10)], find_font())
    assert "a(b)" in doc and r"\pos(1,2)" in doc


def test_coursebook(synth, translate, tmp_path):
    try:
        import fpdf  # noqa: F401

        want_pdf = True
    except ImportError:
        want_pdf = False
    res = build_coursebook(synth.video, str(tmp_path), OpenCVTextDetector(), translate, box_text=synth.oracle,
                           pdf=want_pdf)
    assert len(res["pages"]) == 2 and len(res["pages"][0].times) == 2
    html = open(res["html"], encoding="utf-8").read()
    assert TRANSLATIONS["Convex Functions"] in html
    assert all(os.path.exists(p.image) for p in res["pages"])
    if want_pdf:
        assert os.path.getsize(res["pdf"]) > 1000


# ----------------------------------------------------------------------------- read-back CER


def test_cer_ignores_space_and_case_and_counts_edits():
    from isdub.p5_onscreen.metrics import cer

    assert cer("बीम का moment", "बीम का Moment") == 0.0
    assert cer("बीमका", "बीम का") == 0.0
    assert cer("", "abc") == 1.0 and cer("", "") == 0.0
    assert cer("abd", "abc") == pytest.approx(1 / 3)


def test_readback_separates_ocr_error_from_rendering_error():
    from isdub.p5_onscreen.detect import TextBox
    from isdub.p5_onscreen.metrics import readback
    from isdub.p5_onscreen.path_a_inpaint import LocalizedSlide

    img = np.full((120, 400, 3), 255, np.uint8)
    box = TextBox(20, 40, 300, 30, "Bending moment")
    slide = LocalizedSlide([box], ["झुकाव moment"], img, img, np.zeros((120, 400), np.uint8),
                           np.zeros((120, 400), bool), overflow=[False], replaced=[True])

    class Perfect:  # an OCR that reads the intended text everywhere
        def __call__(self, frame):
            return [TextBox(0, 0, 10, 10, "झुकाव moment")]

    class Garbled:  # reads the white card correctly but the slide badly
        def __init__(self):
            self.calls = 0

        def __call__(self, frame):
            self.calls += 1
            return [TextBox(0, 0, 10, 10, "झुकाव moment" if self.calls % 2 == 0 else "ज्ञ mom")]

    from isdub.p5_onscreen.render import find_font

    try:
        font = find_font("hi")
    except Exception:  # noqa: BLE001
        pytest.skip("no Devanagari font on this machine")
    ok = readback([slide], Perfect(), font)
    assert ok["readback_n"] == 1 and ok["readback_cer"] == 0 and ok["readback_cer_control"] == 0
    bad = readback([slide], Garbled(), font)
    assert bad["readback_cer"] > 0.3 and bad["readback_cer_control"] == 0
