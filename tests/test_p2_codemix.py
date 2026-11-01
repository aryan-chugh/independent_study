import importlib.util
import json
import os

import pytest

from isdub.core.llm import LLMTranslator, ScriptedLLM
from isdub.p2_codemix import metrics as M
from isdub.p2_codemix.constrained import translate_constrained
from isdub.p2_codemix.hybrid import hybrid_translate
from isdub.p2_codemix.path_a_debate import STUDENT_SYSTEM, debate, debate_translate
from isdub.p2_codemix.path_c_frequency import CorpusFrequency, FrequencySelector, keyness_terms
from isdub.p2_codemix.synthetic import fake_translate, synthetic_llm
from isdub.p2_codemix.terms import (
    TermMatcher,
    glossary_terms,
    latin_contains,
    load_eval_set,
    mask_terms,
    normalize_token,
    unmask_terms,
)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


# ----------------------------------------------------------------------------- terms


@pytest.mark.parametrize("a,b", [("matrices", "matrix"), ("eigenvalues", "eigenvalue"), ("Dijkstra's", "dijkstra"),
                                 ("process", "process"), ("analysis", "analysis"), ("queries", "query")])
def test_normalize_token(a, b):
    assert normalize_token(a) == b


def test_matcher_longest_match_and_morphology():
    m = TermMatcher(["neural network", "convolutional neural network", "Bellman-Ford", "matrix"])
    hits = m.find("Convolutional neural networks and Bellman Ford use matrices.")
    assert [h.term for h in hits] == ["convolutional neural network", "Bellman-Ford", "matrix"]
    assert hits[0].surface == "Convolutional neural networks"


def test_mask_unmask_roundtrip_and_tolerance():
    masked, mapping = mask_terms("The eigenvalues of a symmetric matrix are real.", ["eigenvalue", "symmetric matrix"])
    assert "eigenvalues" not in masked and len(mapping) == 2
    # an MT system that respaces and re-brackets one placeholder and drops the other
    mangled = masked.replace("⟦T1⟧", "[ T1 ]").replace("⟦T2⟧", "")
    restored, missing = unmask_terms(mangled, mapping)
    assert "eigenvalues" in restored and missing == ["symmetric matrix"]


def test_bundled_data_is_consistent():
    assert len(glossary_terms()) >= 250
    items = load_eval_set()
    assert len(items) >= 25
    for it in items:
        for t in it["keep"]:
            assert latin_contains(it["ref"], t), (it["id"], t)


# ----------------------------------------------------------------------------- constrained MT


def test_masking_enforces_constraints_on_naive_mt():
    tr = LLMTranslator(synthetic_llm())
    src = "The determinant of this matrix is zero."
    plain = translate_constrained(tr, src, [], method="none")
    masked = translate_constrained(tr, src, ["determinant", "matrix"], method="mask")
    assert not latin_contains(plain.out, "matrix")
    assert latin_contains(masked.out, "matrix") and latin_contains(masked.out, "determinant")
    assert masked.missing_terms == [] and masked.sentinel_failures == 0


def test_lost_sentinel_falls_back_to_prompt():
    def mt(prompt, system):
        text = prompt.split("Text:\n", 1)[1]
        return "कुछ नहीं" if "⟦" in text else "matrix का determinant शून्य है।"

    res = translate_constrained(LLMTranslator(ScriptedLLM(mt)), "The determinant of this matrix is zero.",
                                ["matrix", "determinant"], method="mask")
    assert res.sentinel_failures == 2 and res.fell_back and res.missing_terms == []


# ----------------------------------------------------------------------------- metrics


def test_cmi_bounds():
    assert M.cmi("यह एक वाक्य है") == 0
    assert M.cmi("matrix का rank") == pytest.approx(100 / 3)
    assert M.cmi("matrix का rank है") == pytest.approx(50)


def test_recall_and_over_retention():
    outs = ["हर student को assignment जमा करना है।"]
    assert M.term_recall(outs, [["assignment"]]) == 1.0
    pytest.importorskip("wordfreq")
    assert M.over_retention(outs, [["assignment"]]) > 0  # "student" is everyday English
    assert M.over_retention(["हर छात्र को assignment जमा करना है।"], [["assignment"]]) == 0


# ----------------------------------------------------------------------------- Path A


def test_debate_converges_and_records_trajectory():
    replies = iter([
        '{"approve": false, "hard_words": ["आव्यूह"], "too_english": [], "comment": "hard"}',
        '{"approve": true, "hard_words": [], "too_english": [], "comment": "ok"}',
    ])

    def responder(prompt, system):
        if system == STUDENT_SYSTEM:
            return next(replies)
        return "matrix का rank" if "Student feedback" in prompt else "आव्यूह की कोटि"

    tr = debate("The rank of the matrix.", ScriptedLLM(responder))
    assert tr.consensus and len(tr.rounds) == 2 and tr.trajectory == [1, 0] and tr.final == "matrix का rank"


def test_debate_batch_mode_splits_numbered_lines():
    llm = synthetic_llm()
    sents = ["The matrix is symmetric.", "Please remember the assignment."]
    outs, traces = debate_translate(sents, llm, batch_size=2, max_rounds=3)
    assert len(outs) == 2 and len(traces) == 1 and all(outs)
    assert latin_contains(outs[0], "matrix")  # student flagged आव्यूह


# ----------------------------------------------------------------------------- Path B


@pytest.mark.slow  # importing spaCy pulls in torch via thinc: ~1-20 s depending on the machine
def test_pos_rules_keep_nouns_and_filter_common_words():
    pytest.importorskip("spacy")
    from isdub.p2_codemix.path_b_pos import load_spacy, pos_keep_terms, pos_keep_terms_filtered

    try:
        load_spacy()
    except OSError:
        pytest.skip("en_core_web_sm not installed")
    s = "Please remember that every student must compute the eigenvalues of a symmetric matrix."
    b1 = [t.lower() for t in pos_keep_terms(s)]
    assert "student" in b1 and "symmetric matrix" in b1
    b2 = [t.lower() for t in pos_keep_terms_filtered(s, tau=4.5)]
    assert "student" not in b2 and "symmetric matrix" in b2


# ----------------------------------------------------------------------------- Path C


class FakeFreq:
    table = {("matrix", "en"): 4.1, ("आव्यूह", "hi"): 0.0, ("student", "en"): 5.0, ("छात्र", "hi"): 5.1,
             ("pagerank", "en"): 2.0}

    def zipf(self, term, lang):
        return self.table.get((term.lower(), lang), 3.0)


def test_frequency_decisions():
    sel = FrequencySelector(tau_fam=3.8, tau_tech=4.3, source=FakeFreq())
    assert sel.decide("matrix").keep          # Hindi rendering unknown to students
    assert not sel.decide("student").keep     # छात्र is everyday Hindi
    assert sel.decide("PageRank").keep        # no rendering, rare in English
    assert all(d.reason for d in sel.decisions)


def test_corpus_frequency_and_keyness():
    cf = CorpusFrequency()
    cf.add_text("the matrix rank and the matrix trace", "en")
    assert cf.zipf("matrix", "en") > cf.zipf("rank", "en") > 0 == cf.zipf("tensor", "en")
    text = "The Jacobian matrix. We compute the Jacobian matrix again. The weather is nice."
    terms = dict(keyness_terms(text, min_count=2, source=FakeFreq()))
    assert "Jacobian matrix" in terms and "weather" not in terms


# ----------------------------------------------------------------------------- hybrid + experiment


def test_hybrid_survives_tier2_failure():
    llm = ScriptedLLM(lambda p, s: "not json at all" if "JSON array" in p else fake_translate(p.split("Text:\n")[-1]))
    res = hybrid_translate(["The matrix is symmetric."], LLMTranslator(llm), llm, glossary=["matrix"])
    assert res.tier2_failed and latin_contains(res.outputs[0].out, "matrix")


def test_experiment_smoke(tmp_path):
    spec = importlib.util.spec_from_file_location("p2exp", os.path.join(ROOT, "experiments", "p2_codemix.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    log = tmp_path / "p2.jsonl"
    res = mod.main(["--synthetic", "--paths", "baseline,hybrid", "--out", str(tmp_path), "--log", str(log)])
    by = {r.variant: r for r in res}
    assert by["btp-4tier[llm,mask]"].metrics["term_recall"] > by["mt-codemixed"].metrics["term_recall"]
    assert all(r.error is None for r in res)
    assert len(log.read_text(encoding="utf-8").splitlines()) == len(res)
    assert json.loads((tmp_path / "baseline_mt-codemixed.jsonl").read_text(encoding="utf-8").splitlines()[0])["out"]
