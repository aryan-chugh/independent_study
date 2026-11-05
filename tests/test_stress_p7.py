"""P7 stress suite: case generators and the guarantees the runner checks. Offline and fast."""
import importlib.util
import os
import types

import numpy as np
import pytest

pytest.importorskip("pyworld")

from isdub.p7_regional import Profile, analyse_clip, build_set  # noqa: E402
from isdub.p7_regional.fingerprint import ClipRecord  # noqa: E402
from isdub.p7_regional.path_a_transplant import Limits  # noqa: E402
from isdub.p7_regional.synthetic import SYNTH_LANGS, synth_corpus  # noqa: E402
from isdub.stress.p7_cases import audio_cases, corrupted_fingerprints, extreme_profiles  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


@pytest.fixture(scope="module")
def runner():
    spec = importlib.util.spec_from_file_location("stress_p7", os.path.join(ROOT, "experiments", "stress_p7.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def world():
    recs = []
    for name, prof in SYNTH_LANGS.items():
        for i, c in enumerate(synth_corpus(prof, n_clips=8, n_speakers=4, seed=11)):
            recs.append(ClipRecord.from_prosody(analyse_clip(c.y, c.sr), f"{name}-{i}", name, c.speaker))
    meta = {l: {"name": "synthetic", "speaker_proxy": "synthetic ids"} for l in SYNTH_LANGS}
    lib, fps = build_set(recs, list(SYNTH_LANGS), meta, k=5, n_boot=40)
    return recs, lib, fps


@pytest.fixture()
def suite(runner, tmp_path):
    return runner.Suite(types.SimpleNamespace(out=str(tmp_path / "out"), log=str(tmp_path / "log.jsonl")))


@pytest.fixture(scope="module")
def cases():
    return {c.name: c for c in audio_cases(quick=True)}


def test_case_generator_covers_the_promised_failure_modes(cases):
    for name in ("whispered", "creaky-low-70Hz", "very-low-55Hz", "very-high-380Hz", "octave-trap", "noise-0dB", "clipped",
                 "sr-8000", "sr-22050", "sr-44100", "stereo", "silence-2s", "dc-only", "nan-samples", "short-0.25s",
                 "short-0.5s", "len-0.2s", "len-5s", "english-term-protected", "protect-whole-clip", "protect-bad-spans"):
        assert name in cases, name
    assert cases["stereo"].y.ndim == 2 and cases["sr-8000"].sr == 8000
    assert np.isnan(cases["nan-samples"].y).any()
    assert cases["reference"].base_f0 and 100 < cases["reference"].base_f0 < 160     # the true median, not the start pitch


def test_corrupted_fingerprint_catalogue_is_complete(world):
    fps = world[2]
    cat = corrupted_fingerprints(fps["synB"])
    assert sum(must for _, must in cat.values()) >= 10 and cat["unmodified"][1] is False


def test_extreme_profiles_include_absurd_and_empty_targets():
    ex = extreme_profiles()
    assert {"huge-span", "steep-decline", "wild-rhythm", "empty"} <= set(ex)
    assert np.isnan(ex["empty"].phrase_span_st)


def test_degenerate_inputs_never_break_the_transplant_guarantees(runner, suite, world, cases):
    _, lib, fps = world
    prof = Profile.from_fingerprint(fps["synB"], lib)
    lim = Limits()
    names = ["silence-2s", "dc-only", "nan-samples", "stereo", "short-0.25s"]
    for n in names:
        c = cases[n]
        suite.trial("A-default", n, lambda c=c: runner.run_transplant(c, prof, 0.8, lim, "dio"), runner.eval_transplant(c),
                    runner.check_transplant(c, False, lim, runner.control_for(c, "dio")))
    assert suite.fails == [], suite.fails


def test_protected_span_check_catches_a_modified_span(runner, world, cases):
    """The runner's own protect check must flag an output whose protected span was changed."""
    _, lib, fps = world
    c = cases["english-term-protected"]
    prof = Profile.from_fingerprint(fps["synB"], lib)
    y_ok, info_ok = runner.run_transplant(c, prof, 1.0, Limits(), "dio")
    m = runner.eval_transplant(c)((y_ok, info_ok))
    assert m["protect_f0_diff_st"] < runner.THRESH["protect_f0_st"]
    unprotected = types.SimpleNamespace(**{**c.__dict__, "protect_spans": None})
    y_bad, info_bad = runner.run_transplant(unprotected, prof, 1.0, Limits.aggressive(), "dio", True, True)
    m_bad = runner.eval_transplant(c)((y_bad, info_bad))
    assert m_bad["protect_f0_diff_st"] > m["protect_f0_diff_st"]


def test_extreme_profiles_respect_the_limits(runner, suite, world, cases):
    _, lib, _ = world
    c = cases["reference"]
    for name in ("huge-span", "wild-rhythm"):
        p = extreme_profiles()[name]
        suite.trial("A-extreme", name, lambda p=p: runner.run_transplant(c, p, 1.0, Limits(), "dio", True, False),
                    runner.eval_transplant(c), runner.check_transplant(c, False, Limits(), runner.control_for(c, "dio")))
    assert suite.fails == [], suite.fails


def test_ssml_and_rules_sections_pass(runner, suite, world):
    _, _, fps = world
    runner.section_rules(suite, fps)
    assert suite.fails == [], suite.fails
    assert any(r[0] == "C-ssml" for r in suite.rows)


def test_reference_and_classifier_sections_pass(runner, suite, world):
    recs, lib, fps = world
    runner.section_reference(suite, recs, lib, fps)
    runner.section_classifier(suite, recs, lib)
    assert suite.fails == [], suite.fails


def test_fingerprint_section_rejects_every_corrupted_case(runner, suite, world):
    runner.section_fingerprints(suite, world[2])
    assert suite.fails == [], suite.fails


def test_summary_is_written_with_a_failure_analysis(runner, suite, tmp_path):
    suite.rows.append(("demo", "case", "WEAK"))
    suite.weak.append("**demo / case**: beyond the method")
    runner.write_summary(suite, types.SimpleNamespace(out=suite.out_dir))
    text = open(os.path.join(suite.out_dir, "summary.md"), encoding="utf-8").read()
    assert "Failure analysis" in text and "beyond the method" in text and "Verdicts by path" in text
