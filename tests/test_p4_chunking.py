import numpy as np
import pytest

from isdub.core.types import Segment, Word
from isdub.p4_chunking import metrics as M
from isdub.p4_chunking.baseline import _split_long, fixed_interval, sentence_greedy, silence_greedy
from isdub.p4_chunking.common import chunk_duration, pauses_after, sentence_ends, to_segments
from isdub.p4_chunking.dp import segment_dp
from isdub.p4_chunking.path_a_hybrid import confirm_pauses_with_vad
from isdub.p4_chunking.path_b_causal import fuse_with_pauses, heuristic_boundary_probs, lm_dp_chunk, threshold_chunk
from isdub.p4_chunking.synthetic import load_sentences, synthesize


def uniform_words(n: int, dur: float = 0.4, gap: float = 0.1, long_gaps: dict[int, float] | None = None) -> list[Word]:
    out, t = [], 0.0
    for i in range(n):
        out.append(Word(f"w{i}", t, t + dur))
        t += dur + (long_gaps or {}).get(i, gap)
    return out


@pytest.fixture(scope="module")
def lecture():
    return synthesize(seed=0)


# ----------------------------------------------------------------------------- synthetic data


def test_synthetic_lecture_shape(lecture):
    assert len(lecture.gold_ends) == len(load_sentences()) >= 60
    assert 300 < lecture.gold_words[-1].end < 700
    starts = np.array([w.start for w in lecture.gold_words])
    assert np.all(np.diff(starts) > 0)
    asr_ends, gold_ends = set(sentence_ends(lecture.asr_words)), set(lecture.gold_ends)
    assert asr_ends != gold_ends  # ASR punctuation is noisy by construction
    assert any(w.text in ("um", "uh") for w in lecture.gold_words)


# ----------------------------------------------------------------------------- DP


def test_dp_hits_target_and_prefers_cheap_boundaries():
    words = uniform_words(300)  # 0.5 s per word -> 150 s
    cost = np.ones(300)
    cost[[58, 120, 178, 240]] = 0.0  # cheap cuts near every 30 s
    bounds = segment_dp(words, range(299), cost, target=30, min_dur=8, max_dur=45)
    assert bounds[:-1] == [58, 120, 178, 240] and bounds[-1] == 299


def test_dp_respects_max_and_relaxes_when_infeasible():
    words = uniform_words(200)
    bounds = segment_dp(words, [], np.zeros(200), target=30, min_dur=8, max_dur=40)  # no candidates at all
    s = 0
    for b in bounds:
        assert chunk_duration(words, s, b) <= 40
        s = b + 1


def test_dp_chunk_cost_is_vectorised():
    words = uniform_words(120)
    calls = []

    def cc(starts, e):
        calls.append(len(starts))
        return np.zeros(len(starts))

    segment_dp(words, range(119), np.zeros(120), target=10, min_dur=2, max_dur=20, chunk_cost=cc)
    assert max(calls) > 1


# ----------------------------------------------------------------------------- baselines


def test_sentence_greedy_closest_to_target():
    words = uniform_words(100)
    for i in (19, 39, 59, 79):  # 10 s sentences
        words[i] = Word(words[i].text + ".", words[i].start, words[i].end)
    assert sentence_greedy(words, target=30)[:-1] == [59]


def test_split_long_cuts_at_longest_pause():
    words = uniform_words(100, long_gaps={33: 1.5})
    assert _split_long(words, 0, 99, max_dur=40) == [33, 99]


def test_naive_baselines(lecture):
    w = lecture.asr_words
    for bounds in (fixed_interval(w), silence_greedy(w)):
        assert bounds[-1] == len(w) - 1 and bounds == sorted(set(bounds))


# ----------------------------------------------------------------------------- metrics


def test_metrics():
    assert M.clean_cut_rate([10, 20, 30], [10, 25], tol=1) == 0.5
    assert M.detection_prf([5, 9], [5, 20]) == {"det_precision": 0.5, "det_recall": 0.5, "det_f1": 0.5}
    words = uniform_words(100)
    st = M.duration_stats(words, [59, 99], target=30)
    assert st["n_chunks"] == 2 and st["dur_max"] == pytest.approx(29.9)
    assert M.mid_clause_split_rate([3, 9], np.array([0, 0, 0, 2, 0, 0, 0, 0, 0, 0])) == 1.0


def test_vad_confirmed_pauses():
    words = [Word("a", 0.0, 1.0), Word("b", 1.2, 2.0), Word("c", 3.0, 4.0)]
    speech = [Segment(0.0, 1.5), Segment(2.9, 4.0)]  # ASR thinks a/b gap is 0.2 s, VAD says speech runs on
    p = confirm_pauses_with_vad(words, speech)
    assert p[0] < 0.1 and p[1] > 0.8 and np.isinf(p[-1])


# ----------------------------------------------------------------------------- Path B (model-free parts)


def test_heuristic_decoders(lecture):
    w = lecture.asr_words
    p = heuristic_boundary_probs(w)
    assert p.shape == (len(w),) and np.all((p > 0) & (p < 1))
    b = lm_dp_chunk(w, p)
    assert M.clean_cut_rate(b, lecture.gold_ends) >= 0.8
    t = threshold_chunk(w, p, theta=0.5, min_dur=20, max_dur=45)
    s = 0
    for e in t[:-1]:
        assert chunk_duration(w, s, e) <= 45.5
        s = e + 1


def test_fusion_raises_scores_at_pauses():
    words = uniform_words(10, long_gaps={4: 1.0})
    fused = fuse_with_pauses(np.full(10, 0.1), words)
    assert fused[4] > 0.5 > fused[3]
    assert pauses_after(words)[-1] == np.inf


# ----------------------------------------------------------------------------- spaCy / LM (slow)


@pytest.mark.slow
def test_syntax_features_and_path_a(lecture):
    pytest.importorskip("spacy")
    from isdub.p4_chunking.common import load_spacy, syntax_features
    from isdub.p4_chunking.path_a_hybrid import HybridConfig, hybrid_chunk

    try:
        load_spacy()
    except OSError:
        pytest.skip("en_core_web_sm not installed")
    words = [Word(t, i, i + 0.5) for i, t in enumerate("The beam is fixed. We compute the um moment.".split())]
    f = syntax_features(words)
    assert f.crossing[3] == 0 and f.crossing[1] > 0     # after "fixed." vs inside "The beam"
    assert f.dangling[6] and f.dangling[7]               # after "the" and after "the um"
    bounds, info = hybrid_chunk(lecture.asr_words, HybridConfig())
    assert M.clean_cut_rate(bounds, lecture.gold_ends) >= 0.85
    assert info["n_candidates"] > 0


@pytest.mark.slow
def test_causal_lm_boundary_probs():
    pytest.importorskip("transformers")
    from isdub.p4_chunking.path_b_causal import CausalBoundaryLM

    try:
        lm = CausalBoundaryLM("distilgpt2", window=32, stride=16)
    except Exception as e:  # noqa: BLE001 - offline: no model download possible
        pytest.skip(f"distilgpt2 unavailable: {e}")
    text = ("thank you very much for listening and see you in the next class " * 4).split()
    p = lm.boundary_probs(text)
    assert p.shape == (len(text),) and np.all(np.isfinite(p)) and np.all(p > 0)
    i_class = [i for i, t in enumerate(text) if t == "class"][1]
    i_the = i_class - 1
    assert p[i_class] > p[i_the]  # "...the next class|" ends; "...the|" cannot


def test_to_segments_roundtrip(lecture):
    w = lecture.asr_words
    segs = to_segments(w, [99, len(w) - 1])
    assert len(segs) == 2 and segs[0].words[-1] is w[99] and segs[1].end == w[-1].end


# ----------------------------------------------------------------------------- Path C (SaT)


def test_sat_char_to_word_probs_maps_last_char_and_space():
    from isdub.p4_chunking.path_c_sat import char_to_word_probs, word_char_spans

    text, spans = word_char_spans(["so", "the", "beam", "bends", "now"])
    assert text == "so the beam bends now"
    cp = np.zeros(len(text))
    cp[spans[3][1]] = 0.9      # boundary mass on the space after "bends"
    cp[spans[1][1] - 1] = 0.4  # on the last character of "the"
    p = char_to_word_probs(cp, spans)
    assert p[3] == pytest.approx(0.9) and p[1] == pytest.approx(0.4)
    assert p[0] == 0 and p[2] == 0 and p[4] == 0


def test_sat_path_decodes_with_dp_using_a_fake_model(lecture):
    from isdub.p4_chunking.path_c_sat import SaTBoundary, word_char_spans

    gold = set(lecture.gold_ends)

    class FakeSaT:  # a perfect segmenter: probability 1 after every true sentence end
        def predict_proba(self, text):
            toks = text.split(" ")
            _, spans = word_char_spans(toks)
            cp = np.zeros(len(text))
            for i, (_, e) in enumerate(spans):
                if i in gold:
                    cp[e - 1] = 1.0
            return cp

    m = SaTBoundary.__new__(SaTBoundary)
    m.model_name, m.strip_punct, m.sat = "fake", True, FakeSaT()
    probs = m.boundary_probs([w.text for w in lecture.asr_words])
    assert set(np.flatnonzero(probs > 0.5)) == gold
    bounds = lm_dp_chunk(lecture.asr_words, probs, target=30, min_dur=8, max_dur=45)
    assert M.clean_cut_rate(bounds, lecture.gold_ends) == 1.0
