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


# ----------------------------------------------------------------------------- soft constraints + post-edit


def test_soft_method_hints_terms_and_post_edits_dropped_ones():
    from isdub.p2_codemix.constrained import translate_constrained

    class Fake:  # drops "eigenvalue" on the first call, keeps it when asked to post-edit
        def __init__(self):
            self.calls = []

        def translate(self, text, src="en", tgt="hi", mode="code-mixed", keep_terms=None, extra=None):
            self.calls.append({"text": text, "keep": keep_terms, "extra": extra})
            if extra and "previous translation" in extra:
                return "इस matrix का eigenvalue निकालिए"
            return "इस matrix का अभिलक्षणिक मान निकालिए"

    tr = Fake()
    res = translate_constrained(tr, "Find the eigenvalue of this matrix", ["eigenvalue", "matrix"], method="soft")
    assert "⟦" not in tr.calls[0]["text"]               # ordinary nouns are hinted, never masked
    assert set(tr.calls[0]["keep"]) == {"eigenvalue", "matrix"}
    assert res.out == "इस matrix का eigenvalue निकालिए" and res.missing_terms == [] and res.retries == 1


def test_soft_method_still_masks_code_spans():
    from isdub.p2_codemix.constrained import translate_constrained

    class Echo:
        def __init__(self):
            self.seen = None

        def translate(self, text, src="en", tgt="hi", mode="code-mixed", keep_terms=None, extra=None):
            self.seen = text
            return text.replace("Call", "कॉल करें").replace("with the input", "input के साथ")

    tr = Echo()
    res = translate_constrained(tr, "Call numpy.linalg.eig(A) with the input", [], method="soft")
    assert "numpy.linalg.eig(A)" not in tr.seen and "⟦" in tr.seen
    assert "numpy.linalg.eig(A)" in res.out and res.sentinel_failures == 0


# ----------------------------------------------------------------------------- lexicon mining (Shiksha)


def test_skeleton_matcher_finds_transliterations_not_translations():
    from isdub.p2_codemix.lexicon_mining import transliterated_in

    for en, hi in [("matrix", "मैट्रिक्स"), ("algorithm", "एल्गोरिदम"), ("eigenvalue", "आइगेनवैल्यू"),
                   ("bending moment", "बेंडिंग मोमेंट"), ("deflection", "डिफ्लेक्शन"), ("gradient", "ग्रेडिएंट")]:
        assert transliterated_in(en, f"यहाँ {hi} देखिए"), en
    for en, hi in [("matrix", "आव्यूह"), ("structure", "संरचना"), ("deflection", "विक्षेपण"),
                   ("stiffness", "कठोरता"), ("algorithm", "कलन विधि")]:
        assert not transliterated_in(en, f"यहाँ {hi} देखिए"), en


def test_mining_counts_latin_transliterated_and_translated():
    import importlib.util
    import os

    from isdub.p2_codemix.lexicon_mining import mine

    pairs = [("The matrix is square.", "यह matrix वर्गाकार है।"),
             ("Invert the matrix.", "मैट्रिक्स को invert कीजिए।"),
             ("This matrix is singular.", "यह आव्यूह अव्युत्क्रमणीय है।"),
             ("The structure is stable.", "यह संरचना स्थिर है।")]
    ev = mine(pairs, ["matrix", "structure"])
    assert (ev["matrix"].n, ev["matrix"].latin, ev["matrix"].translit) == (3, 1, 1)
    assert ev["matrix"].keep_rate == pytest.approx(2 / 3)
    assert ev["structure"].keep_rate == 0.0

    spec = importlib.util.spec_from_file_location(
        "p2_mine_lexicon", os.path.join(os.path.dirname(__file__), "..", "experiments", "p2_mine_lexicon.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    rows = [{"id": 1, "translation": {"en": "The matrix is square here.", "hi": "यह matrix यहाँ वर्गाकार है।"}}]
    assert list(m.pairs_from_rows(rows)) == [("The matrix is square here.", "यह matrix यहाँ वर्गाकार है।")]
    tr = m.gold_translated([{"src": "Today we study the gradient descent algorithm for beginners.",
                             "keep": ["gradient descent", "algorithm"]}])
    assert "today" in tr and "beginners" in tr and "gradient" not in tr and "algorithm" not in tr


def test_shiksha_rows_are_filtered_to_english_hindi():
    import importlib.util
    import os

    spec = importlib.util.spec_from_file_location(
        "p2_mine_lexicon", os.path.join(os.path.dirname(__file__), "..", "experiments", "p2_mine_lexicon.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    rows = [{"src_lang": 0, "tgt_lang": 6, "src_text": "The matrix is square here.", "tgt_text": "हे मॅट्रिक्स चौरस आहे इथे."},
            {"src_lang": 2, "tgt_lang": 7, "src_text": "લગભગ અડધી, 3 થી 3.5", "tgt_text": "வேகம் மெதுவாக"},
            {"src_lang": 0, "tgt_lang": 3, "src_text": "The matrix is square here.", "tgt_text": "यह matrix यहाँ वर्गाकार है।"}]
    assert list(m.pairs_from_rows(rows)) == [("The matrix is square here.", "यह matrix यहाँ वर्गाकार है।")]


def test_multiword_terms_match_each_word_and_need_all_parts_kept():
    """Regression for job 82078: transliterated multiword terms ("लॉजिस्टिक रिग्रेशन") were scored as
    translations, because no single word sounds like the whole term. A partial rendering is a translation."""
    from isdub.p2_codemix import term_propensity as TP

    c = TP.Corpus("hin")
    pairs = [("We fit a logistic regression model.", "हम एक लॉजिस्टिक रिग्रेशन मॉडल फिट करते हैं।", "c1"),
             ("Use the Taylor series here.", "यहाँ टेलर श्रृंखला का उपयोग करें।", "c1"),
             ("Use the Taylor series here again.", "यहाँ फिर से टेलर सीरीज का उपयोग करें।", "c2"),
             ("A partial differential equation.", "एक आंशिक अवकल समीकरण।", "c4")] * 4
    for e, t, co in pairs:
        c.add(e, t, co)
    c.add("unrelated sentence", "असंबंधित वाक्य", "c9")
    c.build()
    assert TP.mine_term(c, "logistic regression").keep_rate == 1.0
    assert TP.mine_term(c, "taylor series").keep_rate == 0.5  # टेलर श्रृंखला translated, टेलर सीरीज kept
    assert TP.mine_term(c, "partial differential equation").keep_rate == 0.0
    assert not TP.part_match(TP.skeleton_en_v("series"), TP.skeleton_indic("श्रृंखला"))


def test_gries_dp_spread_vs_concentrated():
    from collections import Counter

    from isdub.p2_codemix import term_propensity as TP

    size = Counter({"a": 100, "b": 100, "c": 200})
    dp = TP.gries_dp({"even": Counter({"a": 1, "b": 1, "c": 2}), "one": Counter({"c": 5}),
                      "only_a": Counter({"a": 3})}, size)
    assert dp["even"] == pytest.approx(0.0)
    assert dp["one"] == pytest.approx(0.5)      # all in c (s=0.5): 0.5*(|1-.5| + .25 + .25)
    assert dp["only_a"] == pytest.approx(0.75)  # all in a (s=0.25): 0.5*(.75 + .25 + .5)


# ----------------------------------------------------------------------------- keep lexicon (the P2 result as data)


def test_shipped_keep_lexicon_matches_the_82219_findings():
    from isdub.p2_codemix import keep_lexicon as K

    hi = K.load("hi")
    assert hi["input"].keep_rate >= 0.99 and hi["input"].spelling == "इनपुट"
    assert hi["output"].spelling == "आउटपुट"
    assert hi["displacement"].keep_rate < 0.5          # translated (विस्थापन), so not kept
    assert "input" in K.keep_terms("hi") and "displacement" not in K.keep_terms("hi")
    assert K.load("hin") == hi                          # 2- and 3-letter codes agree
    for lang in ("hi", "bn", "mr", "gu", "ta", "te", "kn", "ml"):
        assert len(K.keep_terms(lang)) > 300


def test_keep_lexicon_rejects_a_native_word_as_spelling(tmp_path):
    from isdub.p2_codemix import keep_lexicon as K

    tbl = {"tam": {"graph": {"keep_rate": 0.9, "decided": 50,
                             "renderings": [["வரைபடத்தில்", 0.5, 9.0, True], ["கிராஃப்", 0.4, 8.0, True]]},
                   "rare": {"keep_rate": 0.9, "decided": 3, "renderings": []}}}
    (tmp_path / "t.json").write_text(json.dumps(tbl, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "pron_lexicon_tam.json").write_text(json.dumps({"graph": {"spelling": "வரைபடத்தில்"}}, ensure_ascii=False),
                                                    encoding="utf-8")
    out = tmp_path / "lex.json"
    K.build(str(tmp_path / "t.json"), str(tmp_path), str(out))
    lex = K.load("ta", str(out))
    assert lex["graph"].spelling == "கிராஃப்"          # "in the graph" is a translation, not a spelling
    assert "rare" not in lex                             # too few decided occurrences


def test_constrained_mt_writes_kept_terms_in_native_script():
    tr = LLMTranslator(synthetic_llm())
    src = "The determinant of this matrix is zero."
    sp = {"matrix": "मैट्रिक्स", "determinant": "डिटर्मिनेंट"}
    res = translate_constrained(tr, src, ["determinant", "matrix"], method="mask", spellings=sp)
    assert "मैट्रिक्स" in res.out and "डिटर्मिनेंट" in res.out
    assert not latin_contains(res.out, "matrix")
    assert res.missing_terms == []                       # verification accepts the native spelling


def test_label_made_only_of_kept_terms_skips_the_mt_call():
    calls = []

    class Spy:
        def translate(self, text, src="en", tgt="hi", mode="code-mixed", keep_terms=None, extra=None):
            calls.append(text)
            return "भार"

    res = translate_constrained(Spy(), "LOADS", ["loads"], method="mask", spellings={"loads": "लोड"})
    assert res.out == "लोड" and calls == []
    res = translate_constrained(Spy(), "(input)", ["input"], method="mask", spellings={"input": "इनपुट"})
    assert res.out == "(इनपुट)" and calls == []


# ----------------------------------------------------------------------------- per-language enforcement (job 87310)


class _Spy:
    def __init__(self, reply):
        self.calls, self.reply = [], reply

    def translate(self, text, src="en", tgt="hi", mode="code-mixed", keep_terms=None, extra=None):
        self.calls.append(text)
        return self.reply(text) if callable(self.reply) else self.reply


def test_auto_method_follows_the_measured_rule():
    from isdub.p2_codemix.constrained import auto_method

    assert [auto_method(l) for l in ("ml", "kn", "ta", "mal", "kan", "tam")] == ["inline"] * 6
    assert [auto_method(l) for l in ("hi", "bn", "mr", "gu", "te", "hin")] == ["mask"] * 6


def test_inline_writes_the_spelling_into_the_source_without_placeholders():
    spy = _Spy(lambda t: t.replace("The ", "").replace(" of this ", " ").replace(" is zero.", " പൂജ്യമാണ്."))
    sp = {"matrix": "മാട്രിക്സ്"}
    res = translate_constrained(spy, "The determinant of this matrix is zero.", ["matrix"], method="auto", tgt="ml",
                                spellings=sp)
    assert res.method == "inline" and len(spy.calls) == 1
    assert "മാട്രിക്സ്" in spy.calls[0] and "⟦" not in spy.calls[0] and "matrix" not in spy.calls[0]
    assert "മാട്രിക്സ്" in res.out and res.missing_terms == []


def test_inline_label_needs_no_model_call_and_terms_without_spelling_are_masked():
    spy = _Spy("x")
    res = translate_constrained(spy, "(output)", ["output"], method="inline", tgt="ta", spellings={"output": "அவுட்புட்"})
    assert res.out == "(அவுட்புட்)" and spy.calls == []
    spy = _Spy(lambda t: t.replace("We use", "நாங்கள் பயன்படுத்துகிறோம்"))
    res = translate_constrained(spy, "We use the input with Dijkstra", ["input", "Dijkstra"], method="inline", tgt="ta",
                                spellings={"input": "இன்புட்"})
    assert "இன்புட்" in spy.calls[0] and "⟦T1⟧" in spy.calls[0]       # no spelling for Dijkstra: masked
    assert "Dijkstra" in res.out and "இன்புட்" in res.out and res.missing_terms == []


def test_inline_without_spellings_behaves_like_mask():
    tr = LLMTranslator(synthetic_llm())
    a = translate_constrained(tr, "The determinant of this matrix is zero.", ["matrix"], method="inline")
    b = translate_constrained(tr, "The determinant of this matrix is zero.", ["matrix"], method="mask")
    assert a.out == b.out and a.method == "mask"
