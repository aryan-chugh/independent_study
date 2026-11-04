"""Regression tests for the bugs the P3 stress suite found (fast: NumPy YIN only)."""
import json
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from isdub.core.llm import ScriptedLLM
from isdub.p3_prosody.analysis import extract_prosody, word_prosody
from isdub.p3_prosody.metrics import dtw, evaluate_dub
from isdub.p3_prosody.path_a_ssml import (
    LLMAligner,
    SSMLConfig,
    align_emphasis,
    align_sentences,
    render_sentence,
    validate_ssml,
    wrap_speak,
)
from isdub.p3_prosody.path_b_semantic import SemanticProsodyTagger, render_ssml, SentenceStyle
from isdub.p3_prosody.path_c_cloning import select_reference
from isdub.stress import p3_cases as C


@pytest.mark.parametrize("name,text", C.SSML_HAZARDS)
@pytest.mark.parametrize("dialect", ["google", "azure"])
def test_ssml_survives_hazards(name, text, dialect):
    cfg = SSMLConfig(dialect=dialect, voice='hi-IN-"Madhur"&<Neural>')
    ssml = wrap_speak(render_sentence(text, [], {"rate": "+5%"}, cfg), cfg)
    assert validate_ssml(ssml), ssml
    root = ET.fromstring(ssml)
    assert sum(1 for e in root.iter() if e.tag.endswith("break")) == 0  # literal <break/> stays text
    expected = " ".join("".join(ch if ord(ch) >= 0x20 else " " for ch in text).split())
    assert " ".join("".join(root.itertext()).split()) == expected


def test_path_b_ssml_survives_control_chars():
    assert validate_ssml(render_ssml(["a b"], ["पहला\x0cदूसरा\x00"], [SentenceStyle("emphatic", 0.8, ["a"])]))


def _tagger(reply):
    def responder(p, s):
        if isinstance(reply, Exception):
            raise reply
        return reply
    return SemanticProsodyTagger(ScriptedLLM(responder), batch_size=20)


SENTS = [s.text for s in C.STRESS_SENTENCES]
GOLD = [s.style for s in C.STRESS_SENTENCES]
ITEMS = [{"i": i, "style": g, "intensity": 0.6, "emphasis_words": ["x"]} for i, g in enumerate(GOLD)]


@pytest.mark.parametrize("reply", [
    json.dumps(ITEMS),                                                               # bare list (crashed)
    json.dumps({str(i): {k: v for k, v in it.items() if k != "i"} for i, it in enumerate(ITEMS)}),  # index-keyed
    json.dumps({"items": [{**it, "style": f" {it['style'].upper()} "} for it in ITEMS]}),           # case/space
    json.dumps({"items": [{**it, "i": f"{it['i']}.0"} for it in ITEMS]}),                           # "1.0" index
])
def test_tagger_recovers_well_meant_replies(reply):
    styles = _tagger(reply).classify(SENTS)
    assert [s.style for s in styles] == GOLD and all(s.source == "llm" for s in styles)


def test_tagger_sanitises_fields_and_survives_exceptions():
    bad = json.dumps({"items": [{**it, "intensity": "NaN", "emphasis_words": C.STRESS_SENTENCES[i].words[0]}
                                for i, it in enumerate(ITEMS)]})
    for s in _tagger(bad).classify(SENTS):
        assert s.intensity == 0.5 and all(len(w) > 1 for w in s.emphasis_words)
    t = _tagger(RuntimeError("CUDA out of memory"))
    styles = t.classify(SENTS)
    assert len(styles) == len(SENTS) and all(s.source == "rules" for s in styles) and t.failures == 1


def test_llm_aligner_accepts_string_indices():
    al = LLMAligner(ScriptedLLM(lambda p, s: json.dumps({"gradient": "2"})))
    marks = align_emphasis("Today we will study gradient descent.".split(), [(4, "strong")],
                           "आज हम प्रवणता अवतरण पढ़ेंगे।", aligner=al)
    assert [(m.tgt_index, m.method) for m in marks] == [(2, "llm")]


@pytest.mark.parametrize("case", C.sentence_mismatch_cases(), ids=lambda c: c.name)
def test_align_sentences_recovers_merges_and_splits(case):
    assert align_sentences(case.inputs["src"], case.inputs["translations"]) == case.truth["pairs"]


def test_reference_selection_avoids_noisy_half():
    sr = 16000
    a = C.render_source(C.STRESS_SENTENCES[:6], sr=sr, seed=31, emph_st=3.0, level_jitter_db=1.5)
    b = C.render_source(C.STRESS_SENTENCES[4:], sr=sr, seed=32, emph_st=3.0, level_jitter_db=1.5)
    noisy = C.add_at_snr(a.y, C.white(len(a.y), 5), 5, a.voiced_true)
    ch = select_reference(np.concatenate([noisy, b.y]), sr, min_s=4.0, max_s=6.0, hop_s=1.0)
    assert ch.start >= len(a.y) / sr - 0.5


def test_slope_constraint_limits_pile_ups():
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal(80), rng.standard_normal(80)
    for x, y in ((a, b), (b, a)):
        _, p_free = dtw(x, y, constrained=False)
        _, p_con = dtw(x, y)
        run = lambda p: max(np.bincount(p[:, 0]).max(), np.bincount(p[:, 1]).max())  # noqa: E731
        assert run(p_con) <= 2 < run(p_free)


@pytest.mark.slow
def test_constrained_dtw_and_null_excess():
    cases = {c.name: c for c in C.contour_cases()}
    res = {}
    for name in ("contour-identical", "contour-other-sentences", "contour-inverted"):
        c = cases[name]
        res[name] = evaluate_dub(extract_prosody(c.inputs["src"], 16000, method="fastyin"),
                                 extract_prosody(c.inputs["dub"], 16000, method="fastyin"), c.inputs["pairs"])
    assert res["contour-identical"]["f0_corr_dtw_excess"] > 0.3
    assert res["contour-other-sentences"]["f0_corr_dtw_excess"] < 0.1
    assert res["contour-inverted"]["f0_corr_dtw"] < 0.3
    a = np.sin(np.linspace(0, 6, 50))
    _, path = dtw(a, np.repeat(a, 2))  # beyond the 2x slope limit: unconstrained fallback
    assert path[0].tolist() == [0, 0] and path[-1].tolist() == [49, 99]


def test_monotone_speaker_gets_no_invented_emphasis():
    r = C.render_source(sr=16000, flat=True, level_jitter_db=1.5)
    wp = word_prosody(extract_prosody(r.y, 16000, method="fastyin"), r.words)
    assert sum(w.emphasised for w in wp) / len(wp) <= 0.05
