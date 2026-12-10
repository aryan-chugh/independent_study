import numpy as np
import pytest

from isdub.core.types import Segment
from isdub.core.video import probe, synthetic_lecture_video
from isdub.p1_isochrony import (
    DISFlowInterpolator,
    DurationConstrainedTranslator,
    LinearBlend,
    pause_fractions,
    plan_holds,
    plan_timing,
    render_holds,
    render_slowmo,
    retime_schedule,
    uniform_stretch_report,
)
from isdub.p1_isochrony.metrics import duration_fit, hold_metrics, psnr, ssim
from isdub.p1_isochrony.synthetic import SENTENCES, scripted_translator


def seg(a, b, dub, **meta):
    return Segment(a, b, meta={"dubbed_duration": dub, **meta})


def test_plan_speeds_up_then_uses_gap_then_residual():
    plan = plan_timing([seg(0, 2, 3.0), seg(2.5, 4, 1.5)], total_duration=5)
    s0, s1 = plan.segments
    assert s0.speed == pytest.approx(1.15)
    assert s0.gap_used == pytest.approx(0.5)
    assert s0.residual == pytest.approx(3.0 / 1.15 - 2.5)
    assert s1.residual == 0 and s1.speed == pytest.approx(1.0)


def test_gap_first_spends_silence_before_voice():
    plan = plan_timing([seg(0, 2, 2.4), seg(3, 4, 1)], gap_first=True, total_duration=5)
    assert plan.segments[0].gap_used == pytest.approx(0.4) and plan.segments[0].speed == pytest.approx(1.0)


def test_short_dub_is_slowed_at_most_8_percent():
    plan = plan_timing([seg(0, 2, 1.0)], total_duration=2)
    assert plan.segments[0].speed == pytest.approx(0.92)


def test_uniform_stretch_report():
    plan = plan_timing([seg(0, 1, 1.3), seg(1, 2, 1.1)], total_duration=2)
    r = uniform_stretch_report(plan)
    assert r["pct_over_cap"] == 50 and r["max_stretch"] == pytest.approx(1.3)


def test_pause_fractions_follow_punctuation():
    f = pause_fractions("अगर learning rate बड़ा है, तो algorithm diverge कर सकता है।")
    assert len(f) == 1 and 0.3 < f[0] < 0.7


def test_holds_prefer_static_frames_at_pauses():
    fps = 25
    motion = np.full(100, 10.0, np.float32)
    motion[40:60] = 0.0  # static span 1.6-2.4 s
    plan = plan_timing([seg(0, 4, 4.0 * 1.15 + 0.4, pauses=[0.5])], total_duration=4)
    s = plan_holds(plan, motion, fps, max_hold_s=0.3, min_spacing_s=0.2)
    assert sum(s.unabsorbed.values()) == pytest.approx(0)
    assert s.total_hold_s == pytest.approx(plan.segments[0].residual, abs=1 / fps)
    assert all(40 <= h.frame < 60 for h in s.holds)
    assert max(s.holds, key=lambda h: h.n_frames).at_pause
    assert max(h.n_frames for h in s.holds) <= round(0.3 * fps)
    assert hold_metrics(s)["disruption"] == 0


def test_hold_frame_map_and_render(tmp_path):
    video = synthetic_lecture_video(str(tmp_path / "v.mp4"), seconds=2.0)
    plan = plan_timing([seg(0.2, 1.8, 1.6 * 1.15 + 0.2)], total_duration=2.0)
    from isdub.core.video import motion_energy

    motion, fps = motion_energy(video)
    sched = plan_holds(plan, motion, fps)
    stats = render_holds(video, sched, str(tmp_path / "out.mp4"))
    assert stats["frames_out"] == stats["frames_in"] + round(sched.total_hold_s * fps)
    assert probe(str(tmp_path / "out.mp4")).n_frames == stats["frames_out"]
    assert len(sched.frame_map(stats["frames_in"])) == stats["frames_out"]


def test_retime_schedule_lengthens_only_slow_segments():
    plan = plan_timing([seg(1, 2, 2 * 1.15 + 0.0)], total_duration=3)  # residual 0.15 s
    s = retime_schedule(plan, 20, 60)
    assert len(s) == 60 + round(plan.segments[0].residual * 20)
    assert all(b >= a for a, b in zip(s, s[1:]))
    assert s[:20] == [float(k) for k in range(20)]


def _blob(x):
    import cv2

    f = np.full((120, 200, 3), 240, np.uint8)
    cv2.circle(f, (int(x), 60), 12, (30, 90, 200), -1)
    return f


def test_dis_beats_linear_blend_on_motion():
    a, mid, b = _blob(60), _blob(70), _blob(80)
    dis, lin = DISFlowInterpolator(), LinearBlend()
    assert psnr(dis(a, b, 0.5), mid) > psnr(lin(a, b, 0.5), mid) + 5
    assert ssim(dis(a, b, 0.5), mid) > 0.95


def test_render_slowmo_frame_count(tmp_path):
    video = synthetic_lecture_video(str(tmp_path / "v.mp4"), seconds=2.0)
    plan = plan_timing([seg(0.4, 1.4, 1.0 * 1.15 + 0.2)], total_duration=1.4)
    stats = render_slowmo(video, plan, str(tmp_path / "o.mp4"), backend="linear")
    extra = round(25 + plan.segments[0].residual * 25) - 25
    assert extra > 0
    assert probe(str(tmp_path / "o.mp4")).n_frames == stats["frames_out"] == 50 + extra


@pytest.mark.parametrize("strategy", ["prompt", "nbest-rerank", "iterative"])
def test_constrained_mt_strategies(strategy):
    llm = scripted_translator()
    mt = DurationConstrainedTranslator(llm, n_samples=2)
    src = next(iter(SENTENCES))
    normal = SENTENCES[src][1]
    target = mt.duration_fn(normal)
    r = mt.translate(src, target, strategy, reference=SENTENCES[src][2])
    assert r.text in SENTENCES[src]
    if strategy != "prompt":
        assert abs(r.ratio - 1) <= abs(mt.duration_fn(SENTENCES[src][2]) / target - 1)
    assert duration_fit([r])["dur_err_mean"] == pytest.approx(abs(r.ratio - 1))


def test_iterative_compresses_until_tolerance():
    mt = DurationConstrainedTranslator(scripted_translator(), tolerance=0.05, max_rounds=3)
    src = next(iter(SENTENCES))
    target = mt.duration_fn(SENTENCES[src][0])
    r = mt.translate(src, target, "iterative")
    assert r.text == SENTENCES[src][0] and r.rounds >= 2


@pytest.mark.slow
def test_rife_torch_beats_linear_on_large_motion():
    pytest.importorskip("torch")
    cv2 = pytest.importorskip("cv2")
    from isdub.p1_isochrony.path_b_interpolate import get_interpolator

    try:
        rife = get_interpolator("rife-torch")
    except OSError as e:  # weights not downloadable here
        pytest.skip(f"RIFE weights unavailable: {e}")

    def frame(x):
        f = np.full((128, 192, 3), 235, np.uint8)
        cv2.circle(f, (int(x), 64), 20, (40, 120, 220), -1)
        return f

    f0, f1, f2 = frame(50), frame(75), frame(100)
    err = lambda a: float(np.mean(np.abs(a.astype(float) - f1.astype(float))))  # noqa: E731
    assert err(rife(f0, f2, 0.5)) < 0.5 * err(get_interpolator("linear")(f0, f2, 0.5))


# ----------------------------------------------------------------------------- elasticity ladder / duration model


def test_ladder_uses_free_layers_before_rate_and_video():
    from isdub.p1_isochrony.ladder import run_ladder

    # line 0: 2 s span, 1 s gap, dub 3.5 s with 0.6 s of compressible pause
    # gap 1.0 -> lead 0 (first line has nothing before it... but lead is free at t=5) -> pauses -> rate
    r = run_ladder([5.0, 8.0], [7.0, 10.0], [3.5, 1.5], [[0.75], []], max_lead=0.3, min_pause=0.15, max_rate=1.10)
    a = r.lines[0].absorbed
    assert a["gap"] == pytest.approx(1.0)
    assert a["lead"] == pytest.approx(0.3)
    assert a["pauses"] == pytest.approx(0.2)  # only 0.2 s still over after gap + lead
    assert "rate" not in a and a["video"] == 0
    assert r.lines[1].overflow == 0 and r.lines[1].absorbed["video"] == 0
    s = r.summary()
    assert s["video_s"] == 0 and s["gap_share"] == pytest.approx(1.0 / 1.5, abs=1e-3)


def test_ladder_caps_rate_and_leaves_residual_for_video():
    from isdub.p1_isochrony.ladder import run_ladder

    r = run_ladder([0.0], [2.0], [4.0], total_s=2.0, max_lead=0.3, max_rate=1.10)  # no gap, no lead at t=0
    ln = r.lines[0]
    assert ln.speed == pytest.approx(1.10)
    assert ln.absorbed["rate"] == pytest.approx(4.0 - 4.0 / 1.1, abs=1e-3)
    assert ln.absorbed["video"] == pytest.approx(4.0 / 1.1 - 2.0, abs=1e-3)
    assert r.summary()["pct_lines_need_video"] == 100.0


def test_ladder_lead_needs_previous_dub_finished():
    from isdub.p1_isochrony.ladder import run_ladder

    # line 0 overflows into the gap and ends exactly at line 1's start, so line 1 gets no lead-in
    r = run_ladder([0.0, 3.0], [2.0, 4.0], [3.0, 1.5], max_lead=0.3, max_rate=1.0, total_s=10)
    assert r.lines[0].absorbed["gap"] == pytest.approx(1.0)
    assert r.lines[1].absorbed.get("lead", 0.0) == 0.0
    assert r.lines[1].absorbed["gap"] == pytest.approx(0.5)


def test_voice_duration_model_beats_syllables_on_a_slow_voice():
    from isdub.core.text import estimate_duration
    from isdub.p1_isochrony.duration_model import VoiceDurationModel, features, loo_report

    texts = ["यह beam का bending moment है", "अब हम shear force देखेंगे, और फिर deflection",
             "इस equation को ध्यान से देखिए", "हमारे पास तीन supports हैं", "चलिए अगला example लेते हैं",
             "यहाँ load uniformly distributed है, इसलिए moment parabolic होगा", "यह बहुत important result है",
             "अब boundary conditions लगाते हैं"]
    # A voice 40% slower than the generic rate, with 0.3 s per inner pause.
    durs = [1.4 * estimate_duration(t, "hi", pause_per_comma=0.0) + 0.3 * features(t)[2] for t in texts]
    m = VoiceDurationModel.fit(texts, durs)
    assert all(abs(m(t) / d - 1) < 0.15 for t, d in zip(texts, durs))
    rep = loo_report(texts, durs)
    assert rep["loo_rel_err_fitted"] < rep["loo_rel_err_syllable"]


def test_referential_plan_needs_no_hold_where_isochrony_does():
    """P1's measured operating point, as the demo uses it: one slide, two lines, the first one too long for its slot.
    Isochrony must freeze the video; referential sync lets the second line slide later on the same slide."""
    import numpy as np

    from isdub.p1_isochrony import anchors as A

    starts, ends, dubs = [0.0, 2.2], [2.0, 4.0], [3.0, 1.5]
    motion, fps = np.zeros(250), 25.0
    iso, pi = A.plan_isochrony(starts, ends, dubs, motion, fps, 10.0)
    ref, pr = A.plan_referential(starts, ends, dubs, [(0.0, 10.0)], motion, fps, 10.0)
    assert iso.status == ref.status == "optimal"
    assert iso.summary(pi)["video_hold_s"] > 0.1
    assert ref.summary(pr)["video_hold_s"] < 0.01 and A.holds_of(ref, pr) == []
    assert ref.summary(pr)["max_speed"] <= A.MAX_RATE + 1e-6
