"""Unit tests for the three CPU research studies (P1 anchors, P2 term propensity, P7 independent judges)."""
import numpy as np
import pytest

# --------------------------------------------------------------------------- P1 anchors

from isdub.p1_isochrony import anchors as A


def _prob(windows, dubs, motion=None, **kw):
    starts, ends = [0.0, 4.0, 8.0], [3.0, 7.0, 11.0]
    motion = np.zeros(300) if motion is None else motion
    grid, cost = A.hold_grid_from_motion(motion, 25.0, 12.0)
    return A.Problem(starts, ends, dubs, 12.0, windows, grid, cost, **kw)


def test_iso_lp_respects_order_and_its_own_windows():
    starts, ends = [0.0, 4.0, 8.0], [3.0, 7.0, 11.0]
    wins = A.isochrony_windows(starts, ends)
    p = _prob(wins, [4.5, 4.5, 4.5])
    sol = A.solve(p)
    assert sol.status == "optimal"
    assert np.all(sol.holds >= -1e-9)
    o, l = sol.starts_out, sol.lengths
    assert np.all(o[1:] >= o[:-1] + l[:-1] + p.min_gap - 1e-6)
    assert A.violations(sol, p, wins)["violated"] == 0
    assert np.all(l >= np.array(p.dubs) / p.max_rate - 1e-6)


def test_state_windows_need_no_more_video_than_isochrony():
    starts, ends = [0.0, 4.0, 8.0], [3.0, 7.0, 11.0]
    dubs = [6.0, 3.0, 6.0]
    iso = A.solve(_prob(A.isochrony_windows(starts, ends), dubs))
    state = A.solve(_prob(A.state_windows(starts, ends, [(0.0, 12.0)]), dubs))
    assert iso.status == state.status == "optimal"
    assert state.holds.sum() <= iso.holds.sum() + 1e-6
    # 15 s of speech at most 10% faster, plus gaps, cannot fit 12 s without holds
    assert state.holds.sum() >= 15.0 / 1.1 + 0.1 - 12.0 - 1e-6


def test_holds_go_to_static_video():
    starts, ends = [0.0, 4.0, 8.0], [3.0, 7.0, 11.0]
    motion = np.r_[np.full(150, 5.0), np.zeros(150)]  # busy first 6 s, static after
    sol = A.solve(_prob(A.state_windows(starts, ends, [(0.0, 12.0)]), [6.0, 6.0, 6.0], motion=motion))
    grid = A.hold_grid_from_motion(motion, 25.0, 12.0)[0]
    assert sol.holds[grid >= 6.0].sum() > 0.9 * sol.holds.sum()


def test_drift_bound_and_deictic_window():
    starts, ends = [0.0, 4.0, 8.0], [3.0, 7.0, 11.0]
    motion = np.zeros(300)
    motion[20:40] = 4.0  # pointer moves around t = 1 s
    words = [{"text": "this", "start": 0.9, "end": 1.1}, {"text": "matrix", "start": 5.0, "end": 5.5}]
    dw = A.deictic_windows(starts, ends, words, motion, 25.0)
    assert len(dw) == 1 and dw[0].line == 0 and 0.2 < dw[0].phi_lo < 0.5
    p = _prob(A.state_windows(starts, ends, [(0.0, 12.0)]) + dw, [6.0, 6.0, 6.0], max_drift=1.0, tau=0.5)
    sol = A.solve(p)
    assert sol.status == "optimal"
    assert sol.summary(p)["max_abs_drift_s"] <= 1.0 + 1e-6


# --------------------------------------------------------------------------- P2 term propensity

from isdub.p2_codemix import term_propensity as TP


@pytest.mark.parametrize("term,word,ok", [
    ("algorithm", "அல்காரிதத்தை", True), ("algorithm", "അൽഗോരിതം", True), ("vector", "ভেক্টর", True),
    ("array", "ऐरे", True), ("queue", "क्यू", True), ("equation", "समीकरण", False), ("tree", "वृक्ष", False),
])
def test_cross_script_phonetic_match(term, word, ok):
    assert TP.phonetic_match(term, word) is ok


def test_nukta_adds_no_consonant():
    assert TP.skeleton_indic("ज़ीरो") == TP.skeleton_indic("जीरो") == "CR"


def test_lang_codes():
    assert TP.lang_code(3) == "hin" and TP.lang_code("hin_Deva") == "hin" and TP.lang_code("ta") == "tam"
    assert TP.lang_code("0") == "eng"


def _toy_corpus():
    c = TP.Corpus("hin")
    filler = ["यह एक उदाहरण वाक्य है", "हम आज पढ़ेंगे", "इसे ध्यान से देखिए", "अगला भाग शुरू होता है"]
    for k in range(40):
        c.add(f"we store values in an array number {k}", f"हम मान एक ऐरे में रखते हैं {k}", f"c{k % 4}")
        c.add(f"solve the equation number {k}", f"समीकरण को हल कीजिए {k}" if k % 4 else f"equation को हल कीजिए {k}", f"c{k % 4}")
        c.add(f"plain sentence {k}", filler[k % 4], f"c{k % 4}")
    c.build()
    return c


def test_renderings_and_labels_on_toy_corpus():
    c = _toy_corpus()
    arr = TP.mine_term(c, "array")
    assert any(r.word == "ऐरे" and r.translit for r in arr.renderings)
    assert arr.counts["translit"] == 40 and arr.keep_rate == 1.0
    eq = TP.mine_term(c, "equation")
    assert any(r.word == "समीकरण" and not r.translit for r in eq.renderings)
    assert eq.counts["latin"] == 10 and eq.counts["translated"] == 30
    assert abs(eq.keep_rate - 0.25) < 1e-9


def test_generalisation_analyses_run():
    c = _toy_corpus()
    res = {t: TP.mine_term(c, t) for t in ("array", "equation")}
    terms, langs, M = TP.keep_matrix({"hin": res, "tam": res}, min_decided=5)
    assert M.shape == (2, 2) and np.allclose(M[:, 0], M[:, 1])
    fl = TP.flip_rate(res, min_courses=3, min_each=5)
    assert fl["terms_tested"] == 2
    f = TP.english_features("binary search tree", ["a binary search tree"], 3, 10)
    assert f["n_words"] == 3 and 0 < f["course_breadth"] < 1


# --------------------------------------------------------------------------- P7 judges

pytest.importorskip("pyworld")
from isdub.p7_regional import judge as J  # noqa: E402
from isdub.p7_regional.features import analyse_clip  # noqa: E402
from isdub.p7_regional.synthetic import SYNTH_LANGS, synth_corpus  # noqa: E402


@pytest.fixture(scope="module")
def synth_cps():
    cps, ys = [], []
    for name in list(SYNTH_LANGS)[:2]:
        for c in synth_corpus(SYNTH_LANGS[name], n_clips=10, n_speakers=4, seed=5):
            cps.append(analyse_clip(c.y, c.sr))
            ys.append(name)
    return cps, ys


def test_tokens_and_track(synth_cps):
    cp = synth_cps[0][0]
    toks = J.prosodic_tokens(cp)
    assert toks and toks[-1] == "#E"
    assert all(len(t) == 3 or t.startswith("#") for t in toks)
    tr = J.frame_track(cp)
    assert tr.shape[1] == 4 and np.isfinite(tr).all()


def test_judges_fit_and_beat_chance_on_training_speakers(synth_cps):
    cps, ys = synth_cps
    js = J.fit_judges(cps, ys, which=("tokens", "fpca", "cnn"), cnn={"epochs": 3, "crop": 200})
    for name, jd in js.items():
        v = J.validate(jd, cps, ys)
        assert v.n == len(ys)
        post = jd.posteriors(cps[:2])
        assert abs(sum(post[0].values()) - 1.0) < 1e-5
    assert J.validate(js["tokens"], cps, ys).accuracy >= 0.5


def test_judged_tables_and_holm():
    rows = []
    rng = np.random.default_rng(0)
    for lang in ("a", "b"):
        for _ in range(10):
            base = rng.uniform(0.2, 0.4)
            other = "b" if lang == "a" else "a"
            post = {c: {"j": {lang: base + d, other: 1 - base - d}} for c, d in
                    (("orig", 0.4), ("flat", 0.0), ("resynth", 0.0), ("matched", 0.2), ("generic", 0.05))}
            post[f"to:{other}"] = {"j": {lang: base - 0.1, other: 1 - base + 0.1}}
            rows.append({"lang": lang, "post": post})
    t = J.judged_tables(rows, ["j"])["j"]
    assert t["ALL"]["matched_vs_resynth"]["mean"] == pytest.approx(0.2)
    assert t["ALL"]["matched_vs_resynth"]["p_wilcoxon"] < 0.01
    assert t["a"]["matched_vs_resynth"]["p_holm"] >= t["a"]["matched_vs_resynth"]["p_wilcoxon"]
    assert t["steering"]["mean"] > 0
    assert "judge: j" in J.format_judged({"j": t})


def test_family_confusion():
    v = J.JudgeValidity("x", 0.5, 0.25, 0.5, {}, [[5, 3, 0], [2, 5, 1], [0, 1, 5]], 22)
    f = J.family_confusion(v, ["hi", "bn", "ta"])
    assert f["errors"] == 7 and f["within_family_share"] == pytest.approx(5 / 7)


# --------------------------------------------------------------------------- P4 alignment / monotone units

from isdub.p4_chunking import alignment as AL  # noqa: E402


def test_argmax_and_itermax_links():
    S = np.array([[0.9, 0.1, 0.0], [0.2, 0.8, 0.7], [0.1, 0.75, 0.2]])
    A = AL.argmax_links(S)
    assert A[0, 0] and A[1, 1] and not A[2, 1]
    B = AL.itermax_links(S)
    assert B[0, 0] and B[1, 1] and B.sum() >= A.sum()


def test_monotone_cuts_and_units():
    # SVO -> SOV: "I eat rice" -> "main chawal khata": links 0-0, 1-2, 2-1
    links = {(0, 0), (1, 2), (2, 1)}
    assert AL.monotone_cuts(3, links) == [1]           # after "I" is safe, between verb and object is not
    assert AL.unit_lengths(3, [1]) == [1, 2]
    assert AL.monotone_cuts(3, {(0, 0), (1, 1), (2, 2)}) == [1, 2]
    st = AL.monotone_stats([["I", "eat", "rice"], ["the", "graph", "which", "grows"]],
                           [links, {(0, 0), (1, 1), (2, 3), (3, 2)}])
    assert st.n_sent == 2 and 0 < st.gap_monotone_share < 1
    assert st.n_relativizer == 1 and st.relativizer_monotone_share == 1.0
    f = AL.gap_features(["the", "graph", "which", "grows"], 2)
    assert f["next_relativizer"] == 1.0


# --------------------------------------------------------------------------- P5 grounding

from isdub.p5_onscreen import grounding as G  # noqa: E402


def test_grounding_marks_spoken_lines():
    states = [(0.0, 10.0), (10.0, 20.0)]
    lines = [[("Gradient Descent", (0, 0, 10, 10)), ("Learning rate schedule", (0, 20, 10, 10))],
             [("Backpropagation", (0, 0, 10, 10))]]
    words = [{"text": w, "start": t, "end": t + 0.3} for t, w in
             [(1.0, "so"), (2.0, "gradient"), (2.4, "descent"), (5.0, "is"), (12.0, "nothing"), (13.0, "here")]]
    gs = G.ground(states, lines, words)
    assert gs[0].lines[0].referenced and gs[0].lines[0].ref_time == 2.0
    assert not gs[0].lines[1].referenced and not gs[1].lines[0].referenced
    s = G.grounding_stats(gs)
    assert s["n_lines"] == 3 and abs(s["share_lines_referenced"] - 1 / 3) < 1e-9
    tc = G.term_consistency(gs, {"gradient descent": {"n": 50, "keep_rate": 0.9}, "learning rate": {"n": 40, "keep_rate": 0.2}})
    assert tc["slide_terms"] == 2 and tc["translated_in_audio"] == 1
    rows = G.labelling_rows("lec", gs)
    assert len(rows) == 3 and rows[0]["pred_referenced"] == 1 and rows[0]["human_referenced"] == ""


# --------------------------------------------------------------------------- P6 known-room benchmark

from isdub.p6_ambience import room_benchmark as RB  # noqa: E402


def _room(rt, sr=16000, seed=0):
    rng = np.random.default_rng(seed)
    n = int(1.2 * rt * sr)
    t = np.arange(n) / sr
    ir = rng.standard_normal(n) * np.exp(-6.908 * t / rt) * 0.3
    ir[0] = 1.0
    return ir


def test_rt60_truth_and_waveform_identification():
    sr = 16000
    ir = _room(0.6)
    assert abs(RB.rt60_from_ir(ir, sr) - 0.6) < 0.08
    rng = np.random.default_rng(1)
    dry = rng.standard_normal(sr * 8) * np.repeat(rng.uniform(0, 1, 80) > 0.4, sr // 10)
    wet = RB.render(dry, ir)
    h = RB.informed_ir(dry, wet, sr, ir_s=1.0)
    assert abs(RB.rt60_from_ir(h, sr) - 0.6) < 0.1


def test_envelope_identification_survives_phase_loss():
    sr = 16000
    ir = _room(0.8)
    rng = np.random.default_rng(2)
    dry = (rng.standard_normal(sr * 10) * np.repeat(rng.uniform(0, 1, 50) > 0.5, sr // 5)).astype(np.float32)
    wet = RB.render(dry, ir)
    oracle = RB.envelope_informed(dry, wet, sr)
    clone = RB.envelope_informed(RB.clone_proxy(dry, sr, 0.0, seed=3), wet, sr)
    assert abs(oracle["rt60"] - 0.8) < 0.2
    assert abs(clone["rt60"] - 0.8) < 0.3
    assert RB.clone_proxy(dry, sr, 4.0).shape == dry.shape


def test_simulated_rooms_have_truth():
    rooms = RB.simulated_rirs(16000, n=3, seed=0)
    assert len(rooms) == 3
    for _, ir in rooms:
        assert np.isfinite(RB.rt60_from_ir(ir, 16000)) and np.isfinite(RB.drr_db(ir, 16000))


# --------------------------------------------------------------------------- sounding native: loanword phonology

cmudict = pytest.importorskip("cmudict")
from isdub.p2_codemix import loanword_phonology as LP  # noqa: E402


@pytest.fixture(scope="module")
def cmu():
    return cmudict.dict()


def test_native_spelling_phones():
    assert [p[1] for p in LP.indic_phones("ভেক্টর", "ben")][:2] == ["bh", "e"]
    assert ("V", "ae") in LP.indic_phones("ম্যাট্রিক্স", "ben")           # Bengali ya-phala + aa = /æ/
    assert LP.indic_phones("एल्गोरिदम", "hin")[-1] == ("C", "m")          # Hindi drops the final inherent vowel
    assert LP.indic_phones("ഡേറ്റ", "mal")[2] == ("C", "t_alv")             # Malayalam റ്റ = alveolar t
    assert LP.indic_phones("നെറ്റ്‌വർക്ക്", "mal")[-1] == ("V", "u_half")  # samvruthokaram
    # two-part vowel signs are read whole, in composed and decomposed input alike ("o", not "e")
    import unicodedata
    for w, lang in [("মোড", "ben"), ("மோட்", "tam"), ("മോഡ്", "mal"), ("ಮೋಡ್", "kan")]:
        for form in ("NFC", "NFD"):
            assert LP.indic_phones(unicodedata.normalize(form, w), lang)[1] == ("V", "o"), (w, form)
    assert LP.indic_phones("ড়", "ben")[0] == ("C", "r_flap")               # nukta letter still split
    assert LP.indic_phones("সেত্", "ben")[-1] == LP.indic_phones("সেৎ", "ben")[-1] == ("C", "t_dent")


def test_alignment_and_profile(cmu):
    al = LP.align(LP.english_phones("matrix", cmu), LP.indic_phones("मैट्रिक्स", "hin"))
    assert (("C", "t_alv"), ("C", "t_retro")) in al
    prof = LP.adaptation_profile([("vector", "ভেক্টর"), ("matrix", "ম্যাট্রিক্স"), ("school", "ইস্কুল"), ("data", "ডেটা")], "ben", cmu)
    v = prof["profile_vector"]
    assert v["v_as_bh_b"] == 1.0 and v["retroflex_t_d"] == 1.0 and v["prothesis_rate"] == 1.0
    # an initial inserted vowel in a word that does not start with s+C is not prothesis
    p2 = LP.adaptation_profile([("array", "অ্যারে"), ("school", "স্কুল")], "ben", cmu)
    assert p2["profile_vector"]["prothesis_rate"] == 0.0
    fs = LP.family_separation({"ben": {**prof, "n_pairs_used": 25}, "hin": {**prof, "n_pairs_used": 25},
                               "tam": {**prof, "n_pairs_used": 25}})
    assert len(fs["languages"]) == 3


def test_cnn_judge_pickles(synth_cps):
    import pickle

    cps, ys = synth_cps
    j = J.fit_judges(cps, ys, which=("cnn",), cnn={"epochs": 1, "crop": 120})["cnn"]
    j2 = pickle.loads(pickle.dumps(j))
    a, b = j.posteriors(cps[:3]), j2.posteriors(cps[:3])
    assert all(abs(a[i][k] - b[i][k]) < 1e-5 for i in range(3) for k in a[i])
