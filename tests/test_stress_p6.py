"""Regression tests for the bugs the P6 stress suite found."""
import numpy as np
import pytest

from isdub.p6_ambience import gated_ambience, mix_under, room_tone_ambience
from isdub.p6_ambience.common import to_mono
from isdub.p6_ambience.metrics import leakage, log_spectral_distance
from isdub.p6_ambience.path_b_room_tone import noise_profile, offset_t20_rt60
from isdub.p6_ambience.synthetic import make_classroom
from isdub.stress.p6_cases import hum


@pytest.fixture(scope="module")
def room():
    return make_classroom(seed=0, seconds=6.0)


def test_stereo_input_both_paths(room):
    stereo = np.stack([room.source, 0.8 * room.source], axis=1)
    assert gated_ambience(stereo, room.sr).bed.ndim == 1
    assert gated_ambience(stereo.T, room.sr).bed.shape == (len(room.source),)  # (ch, n) layout too
    res = room_tone_ambience(stereo, room.sr, np.stack([room.dub, room.dub], axis=1))
    assert res.mix.shape == (len(room.dub),)


@pytest.mark.parametrize("src_sr,dub_sr", [(8000, 16000), (44100, 16000)])
def test_sample_rate_mismatch(src_sr, dub_sr):
    r = make_classroom(sr=src_sr, seconds=5.0, seed=1)
    from scipy.signal import resample_poly
    from math import gcd

    g = gcd(src_sr, dub_sr)
    dub = resample_poly(r.dub.astype(np.float64), dub_sr // g, src_sr // g)
    res = room_tone_ambience(r.source, src_sr, dub, dub_sr=dub_sr)
    assert len(res.mix) == len(dub) and len(res.bed) == len(dub)
    mix, _ = mix_under(dub, gated_ambience(r.source, src_sr).bed, dub_sr, bed_sr=src_sr)
    assert len(mix) == len(dub)


def test_dc_offset_is_not_carried(room):
    bed = gated_ambience(room.source + 0.05, room.sr).bed
    assert abs(float(np.mean(bed))) < 1e-3
    assert abs(float(np.mean(room_tone_ambience(room.source + 0.05, room.sr, room.dub).mix))) < 1e-3


def test_short_clip_does_not_crash():
    r = make_classroom(seconds=2.5, seed=9)
    assert len(gated_ambience(r.source, r.sr).bed) == len(r.source)
    assert len(room_tone_ambience(r.source, r.sr, r.dub).mix) == len(r.dub)


def test_dry_studio_gets_no_reverb():
    r = make_classroom(rt60=0.1, seed=4)
    res = room_tone_ambience(r.source, r.sr, r.dub)
    assert res.rt60_used == 0.0 and res.rt60_source == "offsets"
    assert offset_t20_rt60(r.source.astype(np.float64), r.sr, r.speech) == pytest.approx(0.1, abs=0.05)


def test_wall_to_wall_speech_uses_minimum_statistics():
    r = make_classroom(seconds=10, gap=(0.02, 0.06), seed=1)
    prof = noise_profile(r.source, r.sr)
    assert prof.method == "minimum-statistics"
    res = gated_ambience(r.source, r.sr)
    assert "min-stats" in res.method
    assert log_spectral_distance(r.noise, res.bed, r.sr)[1] < 6.0
    assert leakage(res.bed, r.source, r.sr, r.speech)["leak_env_corr"] < 0.3


def test_hum_is_kept_in_the_bed(room):
    h = hum(len(room.source), room.sr, -38.0)
    bed = gated_ambience(room.source + h, room.sr).bed
    assert log_spectral_distance(room.noise + h, bed, room.sr)[1] < 4.0


def test_to_mono_layouts():
    x = np.random.default_rng(0).standard_normal((1000, 2))
    assert np.allclose(to_mono(x), x.mean(1)) and np.allclose(to_mono(x.T), x.mean(1))
