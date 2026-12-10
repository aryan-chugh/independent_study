import json

import numpy as np
import pytest

from isdub.core.llm import ScriptedLLM
from isdub.p3_prosody import (
    SemanticProsodyTagger,
    SSMLConfig,
    align_emphasis,
    analyse,
    build_ssml,
    evaluate_dub,
    extract_prosody,
    fuse,
    render_description,
    render_ssml,
    render_tags,
    rule_style,
    select_reference,
    validate_ssml,
    word_prosody,
)
from isdub.p3_prosody.metrics import dtw, selection_scores
from isdub.p3_prosody.synthetic import CANNED_STYLES, LEXICON, make_synthetic


@pytest.fixture(scope="module")
def syn():
    return make_synthetic(seed=0)


@pytest.fixture(scope="module")
def analysed(syn):
    return analyse(syn.source.y, syn.sr, syn.source.words, method="fastyin")


def test_fastyin_tracks_known_glide():
    sr = 16000
    t = np.arange(sr * 2) / sr
    f = 150 * 2 ** (3 * np.sin(2 * np.pi * 0.5 * t) / 12)
    y = 0.3 * np.sin(2 * np.pi * np.cumsum(f) / sr) + 0.1 * np.sin(4 * np.pi * np.cumsum(f) / sr)
    tr = extract_prosody(y.astype(np.float32), sr, method="fastyin")
    ok = np.isfinite(tr.f0_hz)
    assert ok.mean() > 0.95
    err = np.abs(12 * np.log2(tr.f0_hz[ok] / np.interp(tr.times[ok], t, f)))
    assert np.median(err) < 0.1


def test_emphasis_detection_finds_stressed_words(syn, analysed):
    _, sents, _ = analysed
    got = {w.index for s in sents for w in s.emphasised}
    assert selection_scores(got, set(syn.source.emph_global))["f1"] == 1.0


def test_question_rise_detected(analysed):
    _, sents, _ = analysed
    assert [s.rising for s in sents] == [False, False, True, False]


def test_alignment_strategies():
    src = "The learning rate is extremely important.".split()
    tgt = "learning rate बेहद ज़रूरी है।"
    # retained English term is found verbatim
    m = align_emphasis(src, [(1, "strong")], tgt)
    assert m[0].tgt_index == 0 and m[0].method == "retained-term"
    # lexicon beats position for a translated word
    assert align_emphasis(src, [(4, "strong")], tgt, lexicon=LEXICON)[0].tgt_index == 2
    # an aligner callable is used before the positional fallback
    m = align_emphasis(src, [(4, "strong")], tgt, aligner=lambda s, t, w: {"extremely": 2})
    assert m[0].method == "llm" and m[0].tgt_index == 2
    # positional fallback never lands on a function word
    m = align_emphasis(src, [(4, "moderate")], tgt)
    assert m[0].method == "position" and tgt.split()[m[0].tgt_index] not in ("है।",)


def test_ssml_is_valid_and_marks_terms(syn, analysed):
    _, sents, base = analysed
    for dialect in ("google", "azure"):
        res = build_ssml(sents, syn.translations, base, SSMLConfig(dialect=dialect), lexicon=LEXICON)
        assert res.valid
        assert '<emphasis level="strong">gradient</emphasis>' in res.ssml
        assert "<break" in res.ssml
    azure = build_ssml(sents, syn.translations, base, SSMLConfig(dialect="azure"))
    assert "contour=" in azure.ssml and "<voice" in azure.ssml


def test_ssml_escapes_markup():
    from isdub.p3_prosody.path_a_ssml import render_sentence, wrap_speak

    s = wrap_speak(render_sentence("a < b & c", [], {}, SSMLConfig()), SSMLConfig())
    assert validate_ssml(s)


def test_semantic_tagger_validates_llm_output(syn):
    llm = ScriptedLLM(lambda p, s: json.dumps(CANNED_STYLES))
    styles = SemanticProsodyTagger(llm, batch_size=8).classify([s.text for s in syn.sentences])
    assert [s.style for s in styles] == [s.style for s in syn.sentences]
    assert "hallucinated" not in styles[3].emphasis_words  # not in the sentence -> dropped
    assert len(llm.prompts) == 1  # one batched call


def test_semantic_tagger_falls_back_to_rules_on_garbage():
    styles = SemanticProsodyTagger(ScriptedLLM(lambda p, s: "not json")).classify(["Why does this work?"])
    assert styles[0].style == "questioning" and styles[0].source == "rules"


def test_rule_style_cues():
    assert rule_style("Be careful with the sign here.").style == "cautionary"
    assert rule_style("This is extremely important.").style == "emphatic"


def test_renderers(syn):
    styles = [rule_style(s.text) for s in syn.sentences]
    assert render_tags("नमस्ते", styles[2]).startswith("[questioning]")
    assert "pace" in render_description(styles[1])
    assert validate_ssml(render_ssml([s.text for s in syn.sentences], syn.translations, styles))


def test_fusion_uses_acoustics(analysed):
    _, sents, base = analysed
    from isdub.p3_prosody.path_b_semantic import SentenceStyle

    fused = fuse(sents[2], SentenceStyle("neutral", 0.3, []), base)
    assert fused.style == "questioning"  # acoustic final rise overrides a neutral label
    assert "loss" in fused.emphasis_words


def test_metrics_rank_expressive_over_flat(syn, analysed):
    track, _, _ = analysed
    res = {}
    for name, r in (("flat", syn.flat), ("expr", syn.expressive)):
        d = extract_prosody(r.y, syn.sr, method="fastyin")
        res[name] = evaluate_dub(track, d, list(zip(syn.source.spans, r.spans)),
                                 dub_words=word_prosody(d, r.words), expected_emphasis=r.emph_global)
    assert res["expr"]["f0_corr_dtw"] > res["flat"]["f0_corr_dtw"]
    assert res["expr"]["range_ratio"] > 0.5 > res["flat"]["range_ratio"]
    assert res["expr"]["dub_emph_recall"] > res["flat"]["dub_emph_recall"]


def test_dtw_identity_and_path():
    a = np.sin(np.linspace(0, 6, 50))
    cost, path = dtw(a, a)
    assert cost == pytest.approx(0) and (path[:, 0] == path[:, 1]).all()
    _, path = dtw(a, np.repeat(a, 2))
    assert path[0].tolist() == [0, 0] and path[-1].tolist() == [49, 99]


def test_reference_selection_avoids_silence():
    sr = 16000
    rng = np.random.default_rng(0)
    t = np.arange(sr * 12) / sr
    y = 1e-3 * rng.standard_normal(len(t))
    m = (t >= 5) & (t < 9)
    f = 140 * 2 ** (4 * np.sin(2 * np.pi * 0.7 * t[m]) / 12)
    y[m] += 0.3 * np.sin(2 * np.pi * np.cumsum(f) / sr)
    ref = select_reference(y.astype(np.float32), sr, min_s=3, max_s=4)
    assert 4.5 <= ref.start <= 6.0


# ----------------------------------------------------------------------------- emphasis realisation (sub-utterances)


def test_split_for_emphasis_keeps_clitics_with_the_stressed_word():
    from isdub.p3_prosody.emphasis_tts import split_for_emphasis

    ch = split_for_emphasis("तो इस beam का bending moment निकालते हैं।", {2})
    assert [c.text for c in ch] == ["तो इस", "beam का", "bending moment निकालते हैं।"]
    assert [c.emphasised for c in ch] == [False, True, False]
    assert ch[1].tokens == [2, 3]
    assert [c.text for c in split_for_emphasis("beam का moment", {0, 2})] == ["beam का", "moment"]


def test_descriptions_differ_only_in_emphasis_attributes():
    from isdub.p3_prosody.emphasis_tts import descriptions

    base, emph = descriptions()
    assert base.startswith("Rohit") and emph.startswith("Rohit")
    assert "high pitch" in emph and "very expressive" in emph and "high pitch" not in base


def test_chunk_contrast_sees_a_louder_higher_chunk():
    from isdub.p3_prosody.analysis import extract_prosody
    from isdub.p3_prosody.emphasis_tts import Chunk, assemble, chunk_contrast

    sr = 16000

    def tone(f0, amp, dur):
        t = np.arange(int(dur * sr)) / sr
        return (amp * sum(np.sin(2 * np.pi * k * f0 * t) / k for k in range(1, 6))).astype(np.float32)

    audio, spans = assemble([tone(120, 0.1, 0.6), tone(150, 0.3, 0.5), tone(120, 0.1, 0.6)], sr)
    tr = extract_prosody(audio, sr, method="fastyin")
    chunks = [Chunk("क ख", [0, 1], False), Chunk("ग", [2], True), Chunk("घ ङ", [3, 4], False)]
    c = chunk_contrast(tr, chunks, spans)
    assert c["f0_contrast_st"] > 3.0 and c["energy_contrast_db"] > 6.0
