"""Regression tests for the bugs the P2 stress suite found, plus a quick suite run."""
import json

import pytest

from isdub.core.llm import ScriptedLLM
from isdub.p2_codemix import TermMatcher, debate, translate_constrained
from isdub.p2_codemix.constrained import clean_mt_output, is_untranslated
from isdub.p2_codemix.terms import code_spans, mask_terms, normalize_token, unmask_report
from isdub.stress.p2_cases import AdversarialTranslator, all_cases, truth_problems


@pytest.mark.parametrize("plural,singular", [("biases", "bias"), ("bias", "bias"), ("lenses", "lens"),
                                             ("buses", "bus"), ("viruses", "virus"), ("aliases", "alias")])
def test_s_final_singulars_normalise(plural, singular):
    assert normalize_token(plural) == normalize_token(singular) == singular


def test_hyphenated_and_closed_compounds_match():
    m = TermMatcher(["eigenvalue", "eigen-vector"])
    assert [x.surface for x in m.find("eigen-values and eigenvalues")] == ["eigen-values", "eigenvalues"]
    assert [x.surface for x in m.find("eigenvectors, eigen-vectors")] == ["eigenvectors", "eigen-vectors"]


def test_accented_latin_is_one_word():
    m = TermMatcher(["Schrödinger equation", "Fréchet derivative"])
    assert len(m.find("Schrödinger's equation and the Fréchet derivative")) == 2


@pytest.mark.parametrize("mangled", ["⟦T1⟧ को ⟦T2⟧", "[T1] को [T2]", "⟦T 1⟧ को ⟦t2⟧", "T1 को T2", "<T1> को {T2}",
                                     "⟦T１⟧ को ⟦T२⟧", "⟦टी1⟧ को टी2", "(T1) को 【T2】"])
def test_mangled_sentinels_are_recovered(mangled):
    _, mp = mask_terms("compute the FFT using CUDA", ["FFT", "CUDA"])
    r = unmask_report(mangled, mp)
    assert r.text == "FFT को CUDA" and not r.missing


def test_duplicated_sentinel_is_removed_and_logged():
    _, mp = mask_terms("compute the FFT using CUDA", ["FFT", "CUDA"])
    r = unmask_report("⟦T1⟧ ⟦T1⟧ और ⟦T2⟧", mp)
    assert r.text.split().count("FFT") == 1 and r.duplicated == ["FFT"]


def test_code_and_maths_are_protected_exactly():
    s = "Call numpy.array on x_i in O(n log n) time; 5 kN/m, 10^-3 and 3.14 m."
    assert [s[a:b] for a, b in code_spans(s)] == ["numpy.array", "x_i", "O(n log n)", "kN/m", "10^-3", "3.14"]
    res = translate_constrained(AdversarialTranslator("none"), s, [])
    for span in ["numpy.array", "x_i", "O(n log n)", "kN/m", "10^-3", "3.14"]:
        assert span in res.out


def test_empty_source_makes_no_model_call():
    tr = AdversarialTranslator("none")
    assert translate_constrained(tr, "   ", ["GPU"]).out == "" and tr.calls == 0


def test_flaky_sentinel_drop_is_retried_not_fallen_back():
    tr = AdversarialTranslator("flaky-drop")
    res = translate_constrained(tr, "We run CUDA on the GPU.", ["CUDA", "GPU"])
    assert res.retries == 1 and not res.fell_back and not res.missing_terms


def test_persistent_drop_falls_back_to_prompt():
    res = translate_constrained(AdversarialTranslator("drop"), "We run CUDA on the GPU.", ["CUDA", "GPU"])
    assert res.fell_back and res.sentinel_failures == 1


def test_echoed_english_is_flagged_untranslated():
    res = translate_constrained(AdversarialTranslator("echo"), "We run CUDA on the GPU today.", ["CUDA"])
    assert res.untranslated and res.retries == 1


def test_danda_alone_is_not_a_translation():
    assert is_untranslated("Bellman-Ford handles negative edges.", "Bellman-Ford handles negative edges।",
                           ["Bellman-Ford"])
    assert not is_untranslated("a b c d", "यह ठीक है।", [])


def test_commentary_is_stripped():
    out, stripped = clean_mt_output("Here is the translation:\nहम GPU चलाते हैं।\nNote: terms kept.", "We run GPUs.")
    assert stripped and out == "हम GPU चलाते हैं।"


def _persona(student_reply, revision=None):
    def respond(prompt, system):
        if "first-year undergraduate" in (system or "").lower():
            return student_reply
        if "Student feedback" in prompt and revision is not None:
            return revision
        return "पहला draft"

    return ScriptedLLM(respond)


def test_debate_string_fields_are_not_split_into_characters():
    llm = _persona(json.dumps({"approve": "false", "hard_words": "आव्यूह, सदिश", "too_english": None}), "दूसरा draft")
    tr = debate("The matrix and the vector.", llm, max_rounds=1)
    assert tr.rounds[0].hard_words == ["आव्यूह", "सदिश"]


def test_debate_stops_on_unparseable_critique():
    llm = _persona("looks fine to me")
    tr = debate("The matrix.", llm, max_rounds=4)
    assert tr.stop_reason == "critique_unparseable" and len(tr.rounds) == 1


def test_debate_stops_when_translator_stalls():
    llm = _persona(json.dumps({"approve": False, "hard_words": ["x"], "too_english": []}), "पहला draft")
    tr = debate("The matrix.", llm, max_rounds=4)
    assert tr.stop_reason == "translator_stalled" and tr.final == "पहला draft"


def test_debate_respects_max_rounds():
    n = {"k": 0}

    def respond(prompt, system):
        if "first-year undergraduate" in (system or "").lower():
            return json.dumps({"approve": False, "hard_words": ["x"], "too_english": []})
        n["k"] += 1
        return f"draft {n['k']}"

    tr = debate("The matrix.", ScriptedLLM(respond), max_rounds=3)
    assert tr.stop_reason == "max_rounds" and len(tr.rounds) == 3


def test_path_b_keeps_hyphenated_words_whole_and_ignores_devanagari():
    pytest.importorskip("spacy")
    from isdub.p2_codemix import pos_keep_terms

    assert "eigen-values" in pos_keep_terms("The eigen-values of a symmetric matrix are real.")
    assert all(t.isascii() for t in pos_keep_terms("यह matrix का determinant है।"))


def test_path_c_candidates_are_latin_only():
    pytest.importorskip("spacy")
    pytest.importorskip("wordfreq")
    from isdub.p2_codemix import FrequencySelector

    keep = FrequencySelector().keep_terms("यह matrix का उदाहरण है।")
    assert keep and all(t.isascii() for t in keep)


def test_oracle_detects_missing_duplicate_and_untranslated():
    assert truth_problems("We use CUDA and the GPU.", "हम CUDA CUDA का उपयोग।", ["CUDA", "GPU"]) == [
        "duplicated:CUDA", "missing:GPU"]
    assert truth_problems("We use CUDA and the GPU today.", "We use CUDA and the GPU today.", ["CUDA"]) == [
        "untranslated"]


def test_case_gold_spans_exist():
    assert len(all_cases()) >= 25


@pytest.mark.slow
def test_quick_suite_runs_without_crashes_and_detects_all_enforcement_failures(tmp_path):
    pytest.importorskip("spacy")
    pytest.importorskip("wordfreq")
    import importlib.util
    import os

    spec = importlib.util.spec_from_file_location(
        "stress_p2", os.path.join(os.path.dirname(__file__), "..", "experiments", "stress_p2.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    res = mod.main(["--quick", "--out", str(tmp_path), "--log", str(tmp_path / "s.jsonl")])
    assert not [r for r in res if r.error]
    adversarial = [r for r in res if r.variant.startswith("mt-") and "flag_recall" in r.metrics]
    assert adversarial and all(r.metrics["flag_recall"] == 1.0 for r in adversarial)
    assert (tmp_path / "summary.md").read_text(encoding="utf-8").count("## Failure analysis") == 1
