"""Regression tests for the bugs the P1 stress suite found (each one failed before its fix)."""
import numpy as np
import pytest

from isdub.core.types import Segment
from isdub.core.video import iter_frames, probe
from isdub.p1_isochrony.metrics import duration_fit
from isdub.p1_isochrony.path_a_microhold import Hold, HoldSchedule, plan_holds
from isdub.p1_isochrony.path_b_interpolate import (
    get_interpolator,
    is_hard_cut,
    render_slowmo,
    retime_schedule,
    slowed_spans,
)
from isdub.p1_isochrony.path_c_constrained_mt import (
    ConstrainedResult,
    DurationConstrainedTranslator,
    candidate_problem,
)
from isdub.p1_isochrony.synthetic import SENTENCES
from isdub.p1_isochrony.timing import plan_timing
from isdub.p1_isochrony.video_out import EvenFFmpegWriter
from isdub.stress.p1_cases import clip_frames, interp_sequences, mt_cases, write_clip


def _plan(spans, overflow, fps_total=None):
    segs = [Segment(a, b, meta={"dubbed_duration": (b - a) * overflow, "pauses": []}) for a, b in spans]
    return plan_timing(segs, total_duration=fps_total)


def test_holds_on_the_same_frame_add_up():
    s = HoldSchedule([Hold(10, 3, 0, 0.1, True), Hold(10, 2, 1, 0.1, True)], 25.0, np.zeros(40))
    assert s.extra_frames() == {10: 5}
    assert len(s.frame_map(40)) == 45


def test_plan_holds_is_frame_exact_over_many_tiny_residuals():
    # 12 back-to-back 0.3 s lines, each overflowing by a fraction of a frame after the audio budget.
    spans = [(0.2 + 0.3 * k, 0.5 + 0.3 * k) for k in range(12)]
    plan = _plan(spans, 1.3)
    sched = plan_holds(plan, np.zeros(200, np.float32), 25.0, min_spacing_s=0.0)
    assert sum(h.n_frames for h in sched.holds) + round(sum(sched.unabsorbed.values()) * 25) == round(
        plan.total_residual * 25)


def test_max_motion_refuses_busy_frames():
    plan = _plan([(0.2, 2.0)], 1.5)
    busy = np.full(100, 2.0, np.float32)
    s = plan_holds(plan, busy, 25.0, max_motion=1.0)
    assert not s.holds and sum(s.unabsorbed.values()) == pytest.approx(plan.total_residual, abs=1 / 25)


def test_slowed_spans_carry_rounding():
    plan = _plan([(0.1 + 0.25 * k, 0.3 + 0.25 * k) for k in range(10)], 1.3)
    spans = slowed_spans(plan, 25.0, 200)
    extra = sum(n - (b - a) for a, b, n in spans)
    assert extra == round(plan.total_residual * 25)
    assert len(retime_schedule(plan, 25.0, 200)) == 200 + extra


def test_hard_cut_detection():
    seqs = {s.name: s.frames for s in interp_sequences(quick=True)}
    small = seqs["small_motion_2px"]
    assert not is_hard_cut(small[0], small[1])
    a = small[0]
    b = 255 - a
    assert is_hard_cut(a, b)


def test_slowmo_never_blends_across_a_cut(tmp_path):
    fps, size = 25.0, (160, 96)
    video = write_clip(str(tmp_path / "cut.mp4"), clip_frames(size, 40, fps, motion="static", cut_at=20), fps, size)
    plan = _plan([(0.2, 1.4)], 1.5)
    st = render_slowmo(video, plan, str(tmp_path / "out.mp4"), backend="linear")
    assert st["cut_holds"] > 0
    src = [f for _, f in iter_frames(video)]
    out = [f for _, f in iter_frames(str(tmp_path / "out.mp4"))]
    for j, pos in enumerate(st["schedule"]):
        if int(pos) == 19 and pos % 1 > 1e-3:
            d = min(np.abs(out[j].astype(int) - src[19]).mean(), np.abs(out[j].astype(int) - src[20]).mean())
            assert d < 4


def test_odd_sizes_encode(tmp_path):
    with EvenFFmpegWriter(str(tmp_path / "odd.mp4"), 25, 161, 91) as wr:
        for k in range(5):
            wr.write(np.full((91, 161, 3), 40 * k, np.uint8))
    i = probe(str(tmp_path / "odd.mp4"))
    assert (i.width, i.height, i.n_frames) == (162, 92, 5)


def test_dis_has_no_black_holes_under_occlusion():
    f = {s.name: s.frames for s in interp_sequences(quick=True)}["occlusion_bar"]
    out = get_interpolator("dis")(f[2], f[4], 0.5)
    black = (out.max(axis=-1) < 15) & (f[3].max(axis=-1) > 60)
    assert black.mean() < 0.01


@pytest.mark.parametrize("text,ok", [
    ("", False),
    ("Gradient descent updates the parameters.", False),
    ("Translate into Hindi ... about 12 syllables", False),
    ("Gradient descent parameters को update करता है।", True),
])
def test_candidate_problem(text, ok):
    assert (candidate_problem(text, "Gradient descent updates the parameters.", "hi") == "") is ok


def test_clean_strips_preambles_and_labels():
    c = DurationConstrainedTranslator._clean
    assert c("Here is the translation:\nयह ठीक है।") == "यह ठीक है।"
    assert c('Hindi: "यह ठीक है।"') == "यह ठीक है।"
    assert c("यह ठीक है।\nNote: I kept technical terms.") == "यह ठीक है।"


@pytest.mark.parametrize("case", mt_cases(), ids=lambda c: c.name)
def test_garbage_llm_output_is_never_accepted(case):
    mt = DurationConstrainedTranslator(case.llm, n_samples=1)
    for strat in ("prompt", "nbest-rerank", "iterative"):
        r = mt.translate(next(iter(SENTENCES)), 4.0, strat)
        assert r.valid is case.expect_valid, (strat, r.problem)
        if r.valid:
            assert candidate_problem(r.text, next(iter(SENTENCES)), "hi") == ""


def test_duration_fit_charges_invalid_results():
    good = ConstrainedResult("s", "यह", 1.0, 1.0, "prompt")
    bad = ConstrainedResult("s", "", 1.0, 0.0, "prompt", valid=False)
    m = duration_fit([good, bad])
    assert m["dur_err_mean"] == pytest.approx(0.5) and m["pct_valid"] == 50.0
