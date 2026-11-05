"""P7 regional tonality: measurement, fingerprints, nativeness classifier, Paths A/B/C. Offline, synthetic ground truth."""
import json

import numpy as np
import pytest

pytest.importorskip("pyworld")

from isdub.p7_regional import (NativenessClassifier, Profile, ProfileError, analyse_clip, build_rules, build_set,  # noqa: E402
                               fingerprint_distance, generic_ramp, record_from_audio, to_ssml, transplant,
                               validate_fingerprint)
from isdub.p7_regional import path_b_reference as pb  # noqa: E402
from isdub.p7_regional.features import fix_octave_errors  # noqa: E402
from isdub.p7_regional.fingerprint import ClipRecord, Fingerprint, bootstrap_ci, js_distance  # noqa: E402
from isdub.p7_regional.synthetic import SYNTH_LANGS, flat_tts_clip, synth_clip, synth_corpus  # noqa: E402


@pytest.fixture(scope="module")
def world():
    """Four synthetic 'languages', 8 clips each over 4 speakers; built once for the whole module."""
    recs, truth = [], {}
    for name, prof in SYNTH_LANGS.items():
        for i, c in enumerate(synth_corpus(prof, n_clips=8, n_speakers=4, seed=7)):
            cp = analyse_clip(c.y, c.sr)
            recs.append(ClipRecord.from_prosody(cp, f"{name}-{i}", name, c.speaker))
            truth.setdefault(name, []).append(c.truth)
    meta = {l: {"name": "synthetic", "speaker_proxy": "synthetic ids"} for l in SYNTH_LANGS}
    lib, fps = build_set(recs, list(SYNTH_LANGS), meta, k=5, n_boot=60)
    return {"recs": recs, "truth": truth, "lib": lib, "fps": fps}


# --------------------------------------------------------------------------- measurement


def test_features_recover_rate_and_ordering(world):
    fps, truth = world["fps"], world["truth"]
    for lang in SYNTH_LANGS:
        true_rate = np.mean([t["art_rate"] for t in truth[lang]])
        assert fps[lang].feat("art_rate") == pytest.approx(true_rate, rel=0.15)
    # rhythm and declination orderings follow the generating profiles
    assert fps["synB"].feat("npvi_v") > fps["synD"].feat("npvi_v") + 15
    assert fps["synB"].feat("declination_st_s") < fps["synC"].feat("declination_st_s") - 1.0
    assert fps["synA"].final_tone["fall"]["share"] > fps["synA"].final_tone["rise"]["share"]


def test_silence_and_short_audio_are_unusable_not_crashes():
    for y in (np.zeros(16000), np.zeros(100), np.full(16000, 0.3)):
        cp = analyse_clip(y, 16000)
        assert not cp.quality["usable"] or not cp.phrases
        assert np.isnan(cp.features()["art_rate"])


def test_octave_fix_pulls_back_a_jump():
    f0 = np.full(200, 120.0)
    f0[80:100] = 240.0
    fixed = fix_octave_errors(f0)
    assert np.nanmax(np.abs(12 * np.log2(fixed / 120.0))) < 1.0


def test_stereo_and_other_sample_rates_analyse_consistently():
    c = flat_tts_clip(seed=2)
    ref = analyse_clip(c.y, c.sr).features()["art_rate"]
    from scipy.signal import resample_poly

    for sr in (8000, 44100):
        y = resample_poly(c.y, sr // 1000, 16)
        assert analyse_clip(y, sr).features()["art_rate"] == pytest.approx(ref, rel=0.1)
    stereo = np.stack([c.y, c.y * 0.5], axis=1)
    assert analyse_clip(stereo, c.sr).features()["art_rate"] == pytest.approx(ref, rel=0.1)


# --------------------------------------------------------------------------- fingerprints


def test_fingerprint_ci_contains_point_and_roundtrips(world, tmp_path):
    fp = world["fps"]["synB"]
    f = fp.features["art_rate"]
    assert f["ci95"][0] <= f["mean"] <= f["ci95"][1]
    assert len(f["p10_p50_p90"]) == 3 and f["p10_p50_p90"][0] <= f["p10_p50_p90"][2]
    assert validate_fingerprint(fp) == []
    p = tmp_path / "fp.json"
    fp.save(str(p))
    back = Fingerprint.load(str(p))
    assert back.feat("art_rate") == fp.feat("art_rate") and back.template_library_id == fp.template_library_id
    assert fp.n_speakers == 4 and fp.bootstrap_unit in ("speaker", "clip")


def test_corrupted_fingerprints_are_rejected(world):
    base = world["fps"]["synB"].to_json()
    for mutate in (lambda d: d["features"]["art_rate"].update(mean=float("nan")),
                   lambda d: d.update(template_hist=[0.9, 0.9]),
                   lambda d: d["final_tone"]["rise"].update(share=-1.0),
                   lambda d: d.update(n_clips=1)):
        d = json.loads(json.dumps(base))
        mutate(d)
        with pytest.raises(ProfileError):
            Profile.from_fingerprint(Fingerprint.from_json(d))
    d = json.loads(json.dumps(base))
    d.pop("template_hist")
    with pytest.raises(ValueError, match="malformed"):
        Fingerprint.from_json(d)


def test_js_distance_is_a_metric_like_quantity():
    p = np.array([0.5, 0.5, 0.0])
    assert js_distance(p, p) == pytest.approx(0.0, abs=1e-9)
    assert js_distance(p, np.array([0.0, 0.0, 1.0])) == pytest.approx(1.0, abs=1e-6)
    assert np.isnan(js_distance(np.array([np.nan, 1.0]), np.array([0.5, 0.5])))


def test_bootstrap_ci_shrinks_with_more_units():
    rng = np.random.default_rng(0)
    few = bootstrap_ci([rng.normal(0, 1, 5) for _ in range(4)], n_boot=300)
    many = bootstrap_ci([rng.normal(0, 1, 5) for _ in range(40)], n_boot=300)
    assert (many[2] - many[1]) < (few[2] - few[1])


def test_distance_prefers_the_matching_language(world):
    lib, fps = world["lib"], world["fps"]
    own = [r for r in world["recs"] if r.language == "synB"]
    d_own = np.nanmean([fingerprint_distance(r, fps["synB"], lib)["total"] for r in own])
    d_other = np.nanmean([fingerprint_distance(r, fps["synD"], lib)["total"] for r in own])
    assert d_own < d_other


# --------------------------------------------------------------------------- classifier


def test_prosody_only_classifier_beats_chance_with_speakers_held_out(world):
    clf = NativenessClassifier(world["lib"])
    rep = clf.cross_validate(world["recs"], n_splits=5)
    assert rep.accuracy > rep.chance + 0.3
    assert rep.n_groups >= 8 and rep.confusion.shape == (4, 4)
    assert set(rep.pairwise_auc) and min(rep.pairwise_auc.values()) > 0.5


def test_classifier_input_checks(world):
    one = [r for r in world["recs"] if r.language == "synA"]
    with pytest.raises(ValueError):
        NativenessClassifier(world["lib"]).fit(one)
    same = [ClipRecord(**{**r.__dict__, "speaker": "x"}) for r in world["recs"]]
    with pytest.raises(ValueError):
        NativenessClassifier(world["lib"]).cross_validate(same)


# --------------------------------------------------------------------------- Path A


def test_transplant_is_duration_neutral_and_moves_toward_target(world):
    lib, fps = world["lib"], world["fps"]
    prof = Profile.from_fingerprint(fps["synB"], lib)
    clip = flat_tts_clip(seed=4, base_f0=135)
    res = transplant(clip.y, clip.sr, prof, 0.8, f0_method="dio")
    assert res.info["status"] == "ok" and len(res.y) == len(clip.y) and res.y.dtype == np.float32
    assert np.isfinite(res.y).all() and np.abs(res.y).max() <= 1.0
    d0 = fingerprint_distance(record_from_audio(clip.y, clip.sr), fps["synB"], lib)["total"]
    d1 = fingerprint_distance(record_from_audio(res.y, clip.sr), fps["synB"], lib)["total"]
    assert d1 < d0
    assert res.info["pitch_max_abs_shift_st"] <= 2.5 + 1e-6      # conservative limit holds


def test_alpha_zero_is_a_vocoder_round_trip_only(world):
    prof = Profile.from_fingerprint(world["fps"]["synB"], world["lib"])
    clip = flat_tts_clip(seed=5)
    res = transplant(clip.y, clip.sr, prof, 0.0, f0_method="dio")
    assert len(res.y) == len(clip.y)
    a, b = analyse_clip(clip.y, clip.sr).features(), analyse_clip(res.y, clip.sr).features()
    assert b["art_rate"] == pytest.approx(a["art_rate"], rel=0.08)
    # the round trip follows the resynthesis tracker, whose track is smoother than the DIO track the
    # input was measured with: the measured span may shrink slightly but must never be inflated
    assert b["f0_range_st"] <= a["f0_range_st"] + 0.5
    assert a["f0_range_st"] - b["f0_range_st"] < 2.0


def test_protected_spans_keep_their_pitch_and_timing(world):
    from isdub.p7_regional.features import HOP_S, extract_f0

    prof = Profile.from_fingerprint(world["fps"]["synB"], world["lib"])
    clip = synth_clip(SYNTH_LANGS["synA"], base_f0=130, seed=21)
    dur = len(clip.y) / clip.sr
    span = (0.4 * dur, 0.6 * dur)
    res = transplant(clip.y, clip.sr, prof, 1.0, protect_spans=[span], f0_method="dio", final_tone=True)
    a, b = int(span[0] / HOP_S), int(span[1] / HOP_S)
    f_in, f_out = extract_f0(clip.y.astype(np.float64), clip.sr, "dio")[a:b], extract_f0(res.y.astype(np.float64), clip.sr, "dio")[a:b]
    ok = np.isfinite(f_in) & np.isfinite(f_out)
    assert ok.sum() > 10
    assert np.median(np.abs(12 * np.log2(f_out[ok] / f_in[ok]))) < 0.6


def test_silence_noise_floor_and_tonal_guard(world):
    prof = Profile.from_fingerprint(world["fps"]["synB"], world["lib"])
    out = transplant(np.zeros(16000, np.float32), 16000, prof, 0.8)
    assert out.info["status"].startswith("skipped") and len(out.y) == 16000
    out = transplant(np.full(16000, 0.3, np.float32), 16000, prof, 0.8, f0_method="dio")
    assert out.info["status"].startswith("skipped")
    pa = Profile.generic()
    pa.language = "pa"
    clip = flat_tts_clip(seed=6)
    res = transplant(clip.y, clip.sr, pa, 1.0, f0_method="dio")
    assert "lexical tone" in res.info.get("pitch_note", "") and "pitch_phrases_modified" not in res.info


def test_conflicting_options_are_refused():
    clip = flat_tts_clip(seed=7)
    with pytest.raises(ValueError):
        transplant(clip.y, clip.sr, Profile.generic(), 0.5, rate_mode="match", duration_neutral=True)


def test_generic_ramp_baseline_runs():
    clip = flat_tts_clip(seed=8)
    res = generic_ramp(clip.y, clip.sr, 0.7, f0_method="dio")
    assert len(res.y) == len(clip.y) and res.info["status"] == "ok"


# --------------------------------------------------------------------------- Path B


def test_retrieval_filters_and_selection(world):
    recs, lib, fps = world["recs"], world["lib"], world["fps"]
    pool = [r for r in recs if r.language == "synA"]
    got = pb.select_references(pool, fps["synA"], lib, k=3, filters=pb.RefFilters(min_snr_db=0.0, min_s=1.0, max_s=30.0))
    assert 1 <= len(got) <= 3 and all(g[1] >= 0 for g in got)
    assert len({r.speaker for r, _ in got}) >= 2 or len(got) < 3
    assert pb.select_references(pool, fps["synA"], lib, 3, pb.RefFilters(min_s=60, max_s=90)) == []
    ok, why = pb.passes_filters(pool[0], pb.RefFilters(min_s=60, max_s=90))
    assert not ok and why == "duration"


def test_wrappers_fail_clearly_and_xtts_is_hindi_only():
    with pytest.raises(pb.MissingBackend, match="trust_remote_code"):
        pb.IndicF5TTS()
    x = pb.XTTSTTS.__new__(pb.XTTSTTS)
    x.check_language("hi")
    with pytest.raises(ValueError, match="does not support 'te'"):
        x.check_language("te")
    with pytest.raises(pb.MissingBackend):
        pb.OpenVoiceTimbre("/nonexistent")


class _FakeTTS(pb.ReferenceTTS):
    name = "fake"
    languages = frozenset({"hi", "bn"})

    def synthesize(self, text, ref_audio, ref_text, language):
        self.check_language(language)
        c = synth_clip(SYNTH_LANGS["synB"], base_f0=125, seed=2)
        return pb.TTSResult(c.y, c.sr, {})


def test_timbre_runs_last_and_is_gated():
    tts = _FakeTTS()
    ok = pb.synthesize_with_reference(tts, "t", "r.wav", "r", "hi", timbre_fn=lambda y, sr: (y, sr))
    assert ok.info["timbre"] == "converted"
    flat = pb.synthesize_with_reference(tts, "t", "r.wav", "r", "hi", timbre_fn=lambda y, sr: (np.full_like(y, 0.1), sr))
    assert flat.info["timbre"].startswith("rejected") and "no longer measurable" in flat.info["timbre"]
    longer = pb.synthesize_with_reference(tts, "t", "r.wav", "r", "hi", timbre_fn=lambda y, sr: (np.concatenate([y, y]), sr))
    assert longer.info["timbre"].startswith("rejected")

    def boom(y, sr):
        raise RuntimeError("converter crashed")

    kept = pb.synthesize_with_reference(tts, "t", "r.wav", "r", "hi", timbre_fn=boom)
    assert "converter failed" in kept.info["timbre"] and np.isfinite(kept.y).all()
    with pytest.raises(ValueError):
        tts.synthesize("t", "r.wav", "r", "te")


# --------------------------------------------------------------------------- Path C


def test_rules_come_from_measurements_and_ssml_is_safe(world):
    rules = build_rules(world["fps"], tts_art_rate=5.5)
    assert set(rules) == set(SYNTH_LANGS)
    for rs in rules.values():
        assert -15.0 <= rs.rate_pct <= 15.0 and (rs.pause_ms is None or 150 <= rs.pause_ms <= 600)
        assert rs.evidence["n_languages_in_group"] == 4
    # slowest measured language gets the largest slow-down
    assert rules["synB"].rate_pct == min(r.rate_pct for r in rules.values())
    text = ["<break time='5s'/> A & B, \x00\x1b ok। gradient descent."]
    for dialect in ("google", "azure"):
        x = to_ssml(text, rules["synB"], dialect, voice='bad" attr', english_terms=["gradient descent", "A & B"])
        assert pb is not None and __import__("isdub.p7_regional.path_c_rules", fromlist=["validate_ssml"]).validate_ssml(x)
        assert "<break time='5s'/>" not in x and "&amp;" in x
        assert 'xml:lang="en-IN"' in x
    with pytest.raises(ValueError):
        build_rules({})
    with pytest.raises(ValueError):
        to_ssml(["x"], rules["synB"], "polly")


def test_descriptors_only_claim_what_the_data_supports(world):
    rules = build_rules(world["fps"])
    # synthetic profiles differ strongly in rate, so at least one language gets a non-moderate speed
    assert {r.descriptors["speed"] for r in rules.values()} - {"moderate"}
    # nobody gets a descriptor for pitch *level*
    from isdub.p7_regional.path_c_rules import parler_description

    d = parler_description(rules["synB"], "male")
    assert "moderate pitch" in d and "pace" in d


def test_low_sample_rate_input_keeps_its_voicing():
    """Regression: WORLD's D4C degenerates at 8 kHz; the transplant now works at >= 16 kHz internally."""
    from scipy.signal import resample_poly

    clip = flat_tts_clip(seed=3)
    y8 = resample_poly(clip.y, 1, 2)
    res = transplant(y8, 8000, Profile.generic(), 0.8, f0_method="dio")
    assert len(res.y) == len(y8)
    before = np.isfinite(analyse_clip(y8, 8000).f0_hz).sum()
    after = np.isfinite(analyse_clip(res.y, 8000).f0_hz).sum()
    assert after > 0.8 * before


def test_pitch_change_limit_holds_even_for_tracker_outliers():
    """Regression: an F0 outlier beyond the absolute range must not be dragged back by more than the per-frame limit."""
    clip = synth_clip(SYNTH_LANGS["synA"], base_f0=130, seed=21)
    res = transplant(clip.y, clip.sr, Profile.generic(), 1.0, f0_method="harvest", final_tone=True)
    assert res.info.get("pitch_max_abs_shift_st", 0.0) <= 2.5 + 1e-6


def test_committed_fingerprints_load_validate_and_drive_a_profile():
    """The measured FLEURS fingerprints that ship with the repo must stay loadable and self-consistent."""
    from isdub.p7_regional.build import available_sets, load_set

    sets = [n for n in available_sets() if n.startswith("fleurs_")]
    if not sets:
        pytest.skip("no committed fingerprint set")
    lib, fps = load_set(sets[0])
    assert set(fps) >= {"bn", "or", "te", "hi"} or len(fps) >= 2
    for lang, fp in fps.items():
        assert validate_fingerprint(fp) == [], (lang, validate_fingerprint(fp))
        assert fp.template_library_id == lib.id and fp.corpus.get("name") == "google/fleurs"
        assert fp.n_clips >= 100 and fp.features["art_rate"]["ci95"][0] <= fp.feat("art_rate") <= fp.features["art_rate"]["ci95"][1] or fp.bootstrap_unit == "clip"
        Profile.from_fingerprint(fp, lib)


def test_template_library_id_survives_a_json_round_trip(world):
    """Regression: the id used to be hashed at 3 decimals while the JSON stores 4, so loaded sets were refused."""
    from isdub.p7_regional.fingerprint import TemplateLibrary

    lib = world["lib"]
    back = TemplateLibrary.from_json(json.loads(json.dumps(lib.to_json())))
    assert back.id == lib.id and np.array_equal(back.centroids, lib.centroids)
    fp = world["fps"]["synB"]
    Profile.from_fingerprint(fp, back)          # would raise ProfileError on an id mismatch


@pytest.mark.slow
def test_specificity_test_pairs_clips_and_reports_gains(world):
    """Matched vs mismatched vs generic: paired by clip, with CIs; matched wins where the profile is distinctive."""
    from isdub.p7_regional.evaluate import format_specificity, specificity_test

    lib, fps = world["lib"], world["fps"]
    langs = ["synB", "synD"]
    clips = {l: [{"y": flat_tts_clip(seed=s, base_f0=130).y, "sr": 16000} for s in range(2)] for l in langs}
    res = specificity_test(clips, {l: fps[l] for l in langs}, lib, 0.8, "dio", n_boot=60)
    assert set(res["per_language"]) == set(langs) and res["overall"]["matched"]["n"] == 4
    e = res["per_language"]["synB"]
    assert e["gain_vs_baseline"]["mean"] > 0                      # moved toward its own fingerprint
    assert e["gain_vs_mismatched"]["mean"] > 0                    # and more than a different language's profile does
    assert len(res["rows"]) == 4 and all(set(r["mismatched"]) == ({"synB", "synD"} - {r["lang"]}) for r in res["rows"])
    assert "gain vs mismatched" in format_specificity(res)


def test_speech_without_pauses_is_usable_but_noise_is_not():
    """Regression: with no silence the 10th-percentile level is speech, and 'floor + 10 dB' used to exceed every frame."""
    from scipy.ndimage import uniform_filter1d

    clip = synth_clip(SYNTH_LANGS["synA"], base_f0=130, seed=31)
    y = clip.y.astype(np.float64)
    agc = y / (uniform_filter1d(np.abs(y), 800) + 1e-3)             # automatic gain control: ~constant level, no pauses
    agc = (agc / np.abs(agc).max() * 0.9).astype(np.float32)
    cp = analyse_clip(agc, clip.sr)
    assert cp.quality["usable"] and cp.phrases and np.isfinite(cp.features()["f0_std_st"])
    noise = np.random.default_rng(0).normal(0, 0.1, 4 * 16000).astype(np.float32)
    assert not analyse_clip(noise, 16000).quality["usable"]          # speech-like level, but nothing voiced


def test_low_voice_stays_trackable_after_pitch_tilt():
    """Regression: a 70 Hz voice tilted down by the transform used to fall under the 60 Hz tracker floor."""
    clip = synth_clip(SYNTH_LANGS["synA"], base_f0=70.0, seed=4)
    prof = Profile("steep", phrase_span_st=6.0, declination_st_s=-6.0)
    res = transplant(clip.y, clip.sr, prof, 1.0, f0_method="dio", rhythm=False)
    before = np.isfinite(analyse_clip(clip.y, clip.sr).f0_hz).sum()
    after = np.isfinite(analyse_clip(res.y, clip.sr).f0_hz).sum()
    assert after >= 0.85 * before
