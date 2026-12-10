import numpy as np
import pytest

from isdub.p6_ambience import (
    add_reverb,
    estimate_rt60,
    evaluate_bed,
    gated_ambience,
    log_spectral_distance,
    mix_under,
    noise_profile,
    room_tone_ambience,
    synth_ir,
    synth_room_tone,
)
from isdub.p6_ambience.common import active_rms, loop_to_length, rms
from isdub.p6_ambience.metrics import leakage
from isdub.p6_ambience.path_a_stems import granular_texture
from isdub.p6_ambience.synthetic import make_classroom


@pytest.fixture(scope="module")
def room():
    return make_classroom(seconds=10, rt60=0.6, seed=0)


@pytest.mark.parametrize("rt60", [0.3, 0.6, 1.0])
def test_rt60_estimate_within_20_percent(rt60):
    c = make_classroom(seconds=12, rt60=rt60, seed=0)
    est = estimate_rt60(c.source, c.sr)
    assert est.n_decays >= 2
    assert est.rt60 == pytest.approx(rt60, rel=0.2)


def test_synth_ir_decay_matches_rt60():
    sr, rt60 = 16000, 0.5
    ir = synth_ir(rt60, sr, band_scale=None, predelay_ms=0)
    edc = np.cumsum(ir[::-1] ** 2)[::-1]
    edc_db = 10 * np.log10(edc / edc[0])
    t = np.arange(len(ir)) / sr
    sel = (edc_db < -5) & (edc_db > -25)
    slope = np.polyfit(t[sel], edc_db[sel], 1)[0]
    assert -60 / slope == pytest.approx(rt60, rel=0.1)
    assert np.sum(ir**2) == pytest.approx(1.0)


def test_room_tone_matches_noise_spectrum(room):
    prof = noise_profile(room.source, room.sr, room.speech)
    gen = synth_room_tone(prof, len(room.source), seed=1)
    white = np.random.default_rng(0).standard_normal(len(room.source)) * rms(room.noise)
    lsd_gen = log_spectral_distance(room.noise, gen, room.sr)[1]
    lsd_white = log_spectral_distance(room.noise, white, room.sr)[1]
    assert lsd_gen < 4.0 < lsd_white
    assert rms(gen) == pytest.approx(prof.rms, rel=0.05)


def test_gated_bed_has_no_voice_but_raw_does(room):
    bed = gated_ambience(room.source, room.sr, seed=0).bed
    gated = leakage(bed, room.source, room.sr, room.speech)
    raw = leakage(room.source, room.source, room.sr, room.speech)
    assert abs(gated["leak_db"]) < 3.0
    assert raw["leak_db"] > 15.0
    assert log_spectral_distance(room.noise, bed, room.sr)[0] < 5.0


def test_granular_texture_preserves_level():
    rng = np.random.default_rng(0)
    pool = rng.standard_normal(8000) * 0.01
    tex = granular_texture(pool, 48000, 16000, rng=rng)
    assert len(tex) == 48000
    assert rms(tex) == pytest.approx(rms(pool), rel=0.1)


def test_mix_under_sets_level_and_ducks():
    sr = 16000
    t = np.arange(sr * 4) / sr
    voice = np.where((t > 1) & (t < 2.5), 0.3 * np.sin(2 * np.pi * 200 * t), 0.0)
    bed = np.random.default_rng(0).standard_normal(sr) * 0.1  # shorter: must loop
    mix, b = mix_under(voice, bed, sr, bed_level_db=-20, duck_db=6)
    assert len(mix) == len(voice) == len(b)
    quiet = rms(b[(t > 3.2)])
    during = rms(b[(t > 1.5) & (t < 2.3)])
    assert 20 * np.log10(quiet / during) == pytest.approx(6, abs=1.5)
    assert 20 * np.log10(active_rms(voice, sr) / quiet) == pytest.approx(20, abs=3)


def test_loop_to_length_has_no_gap():
    x = np.ones(1000)
    y = loop_to_length(x, 3500, 1000, xfade_s=0.1)
    assert len(y) == 3500 and y.min() > 0.9


def test_reverb_keeps_length_and_adds_tail():
    sr = 16000
    dry = np.zeros(sr)
    dry[1000:1200] = 0.5
    wet = add_reverb(dry, sr, 0.5, wet_db=-6)
    assert len(wet) == len(dry)
    assert rms(wet[4000:8000]) > 100 * rms(dry[4000:8000]) + 1e-6


def test_room_tone_pipeline(room):
    res = room_tone_ambience(room.source, room.sr, room.dub, speech=room.speech)
    assert len(res.mix) == len(room.dub)
    assert res.rt60.rt60 == pytest.approx(0.6, rel=0.2)
    m = evaluate_bed(res.raw_bed, room.sr, reference=room.noise, source=room.source, speech=room.speech,
                     voice=room.dub)
    assert abs(m["leak_db"]) < 2.0 and m["lsd_shape_db"] < 4.0


# ----------------------------------------------------------------------------- acoustic matching


def test_acoustic_match_closes_timbre_and_tail_gaps():
    from scipy import signal as sg

    from isdub.p6_ambience.acoustic_match import match_report, tail_ratio_db
    from isdub.p6_ambience.path_b_room_tone import room_tone_ambience
    from isdub.p6_ambience.synthetic import make_classroom

    room = make_classroom(sr=16000, seconds=12.0, rt60=0.6, seed=3)
    sr = room.sr
    # A lapel mic: low-cut and a 3 kHz presence peak that the dry TTS does not have.
    sos = np.vstack([sg.butter(2, 250, "high", fs=sr, output="sos"),
                     sg.butter(2, [2500, 3500], "band", fs=sr, output="sos")])
    hp = sg.sosfilt(sos[:1], room.source)
    src = (hp + 1.5 * sg.sosfilt(sos[1:], room.source)).astype(np.float32)

    plain = room_tone_ambience(src, sr, room.dub, speech=room.speech, seed=0)
    match = room_tone_ambience(src, sr, room.dub, speech=room.speech, seed=0, match=True)
    r_dry = match_report(src, room.dub, sr, room.speech)
    r_plain = match_report(src, plain.wet_voice, sr, room.speech)
    r_match = match_report(src, match.wet_voice, sr, room.speech)
    assert match.matched and np.isfinite(match.wet_db_used)
    # measured: timbre 5.5 -> 3.5 dB, tail gap 3.5 -> 0.5 dB, RT60 unchanged
    assert r_match["ltass_dist_db"] < 0.75 * r_plain["ltass_dist_db"]
    assert r_match["tail_gap_db"] < 0.5 * r_plain["tail_gap_db"]
    assert r_match["rt60_gap"] < 0.1 and r_plain["rt60_gap"] < 0.1 < r_dry["rt60_gap"]
    assert np.isfinite(tail_ratio_db(src, sr, room.speech, rt60=0.6))
