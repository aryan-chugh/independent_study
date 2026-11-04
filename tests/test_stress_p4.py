"""Regression tests for the bugs the P4 stress suite found, plus a quick suite run."""
import numpy as np
import pytest

from isdub.core.types import Word
from isdub.p4_chunking import (
    fixed_interval,
    heuristic_boundary_probs,
    lm_dp_chunk,
    segment_dp,
    sentence_greedy,
    silence_greedy,
    threshold_chunk,
)
from isdub.p4_chunking.baseline import _split_long
from isdub.p4_chunking.common import ends_sentence, repair_timestamps
from isdub.p4_chunking.metrics import constraint_violations
from isdub.stress.p4_cases import all_cases, bad_timestamps, long_gaps, time_sentences


def _uniform(n, dur=0.3, gap=0.1, text="word"):
    return [Word(text, round(i * (dur + gap), 3), round(i * (dur + gap) + dur, 3)) for i in range(n)]


def test_repair_timestamps_is_monotonic_and_positive():
    w = repair_timestamps(bad_timestamps().words)
    assert all(b.start >= a.start and b.end >= a.end for a, b in zip(w, w[1:]))
    assert all(x.end > x.start for x in w)


@pytest.mark.parametrize("tok,end", [("Dr.", False), ("i.e.", False), ("e.g.", False), ("Fig.", False),
                                     ("U.S.", False), ("A.", False), ("3.5", False), ("section.”", True),
                                     ("done.", True), ("why?", True)])
def test_ends_sentence_ignores_abbreviations(tok, end):
    assert ends_sentence(tok) is end


@pytest.mark.parametrize("fn", [
    lambda w: sentence_greedy(w), lambda w: fixed_interval(w), lambda w: silence_greedy(w),
    lambda w: threshold_chunk(w, heuristic_boundary_probs(w)), lambda w: lm_dp_chunk(w, heuristic_boundary_probs(w)),
    lambda w: segment_dp(w, [], np.zeros(len(w))),
])
@pytest.mark.parametrize("n", [0, 1, 4])
def test_every_chunker_handles_empty_and_tiny_input(fn, n):
    w = _uniform(n)
    assert fn(w) == ([] if n == 0 else [n - 1])


def test_threshold_chunk_never_exceeds_max_dur_including_tail():
    w = _uniform(400)  # 160 s, flat scores: no confident word anywhere
    b = threshold_chunk(w, np.zeros(len(w)), theta=0.9, min_dur=20, max_dur=45)
    assert constraint_violations(w, b, 20, 45)["too_long"] == 0


def test_cut_before_a_long_gap_instead_of_spanning_it():
    case = long_gaps()
    for fn in (lambda w: silence_greedy(w), lambda w: threshold_chunk(w, heuristic_boundary_probs(w), theta=0.5)):
        assert constraint_violations(repair_timestamps(case.words), fn(case.words), 8, 45)["too_long"] == 0


def test_split_long_is_iterative():
    w = _uniform(6000)  # 40 minutes without punctuation; recursion would blow the stack
    b = _split_long(w, 0, len(w) - 1, 45.0)
    assert b[-1] == len(w) - 1 and constraint_violations(w, b, 0, 45)["too_long"] == 0


def test_short_chunk_before_unbridgeable_gap_is_not_a_violation():
    w, _ = time_sentences(["One two three."])
    w += [Word("after", w[-1].end + 300, w[-1].end + 300.4)]
    assert constraint_violations(w, [2, 3], min_dur=8, max_dur=45)["too_short"] == 0


def test_invalid_bounds_are_detected():
    w = _uniform(10)
    assert constraint_violations(w, [9], 0, 100)["invalid_bounds"] == 0
    assert constraint_violations(w, [5, 3, 9], 0, 100)["invalid_bounds"] == 1
    assert constraint_violations(w, [4, 8], 0, 100)["invalid_bounds"] == 1


def test_case_set_builds():
    names = [c.name for c in all_cases()]
    assert {"runon-90s", "filler-trap", "bad-timestamps", "long-gaps", "empty", "hinglish"} <= set(names)


@pytest.mark.slow
def test_quick_suite_runs_clean(tmp_path):
    pytest.importorskip("spacy")
    import importlib.util
    import os

    spec = importlib.util.spec_from_file_location(
        "stress_p4", os.path.join(os.path.dirname(__file__), "..", "experiments", "stress_p4.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    res = mod.main(["--quick", "--lm", "none", "--out", str(tmp_path), "--log", str(tmp_path / "s.jsonl")])
    assert not [r for r in res if r.error]
    assert all(r.metrics.get("too_long", 0) == 0 and r.metrics.get("invalid_bounds", 0) == 0 for r in res)
    path_a = [r for r in res if r.path == "A/parser+dp"]
    assert path_a and all(r.metrics.get("too_short", 0) == 0 for r in path_a)
