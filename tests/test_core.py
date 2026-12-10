import json

import numpy as np
import pytest

from isdub.core import bench, llm, text
from isdub.core.audio import energy_vad
from isdub.core.types import load_words_json


@pytest.mark.parametrize(
    "word,lang,expected",
    [
        ("कमल", "hi", 2),        # ka-mal: final schwa deleted
        ("कमला", "hi", 3),       # ka-ma-laa
        ("विद्यार्थी", "hi", 3),  # vid-yaar-thii (conjuncts carry no nucleus)
        ("नेटवर्क", "hi", 3),     # ne-Ta-vark -> schwa deletion leaves 3
        ("ప్రశ్న", "te", 2),      # Telugu keeps final vowel: pra-shna
    ],
)
def test_indic_syllables(word, lang, expected):
    assert text.count_syllables(word, lang) == expected


def test_code_mixed_syllables_and_acronyms():
    # "matrix" (2) + "का" (1) + "use" (1) + "GPU" spelled letter by letter (3)
    assert text.count_syllables("matrix का use GPU", "hi") == 7


def test_duration_scales_with_rate():
    s = "यह एक बहुत लंबा वाक्य है जिसमें कई शब्द हैं"
    assert text.estimate_duration(s, "hi", syl_rate=5) == pytest.approx(2 * text.estimate_duration(s, "hi", syl_rate=10))


def test_fit_rate_recovers_rate():
    texts = ["नमस्ते दुनिया", "यह एक परीक्षण है", "gradient descent"]
    durs = [text.count_syllables(t, "hi") / 6.0 for t in texts]
    assert text.fit_rate(texts, durs, "hi") == pytest.approx(6.0)


def test_chrf_identity_and_ordering():
    assert text.chrf("the cat sat", "the cat sat") > 99
    assert text.chrf("the cat sat", "the cat sat on") > text.chrf("dogs bark", "the cat sat on")


def test_script_detection():
    assert text.script_of("matrix") == "latn"
    assert text.script_of("मैट्रिक्स") == "deva"
    assert text.script_of("మాతృక") == "telu"


def test_parse_json_tolerates_fences():
    assert llm.parse_json("```json\n{\"a\": 1}\n```") == {"a": 1}
    assert llm.parse_json("Sure! here: [1, 2]") == [1, 2]
    assert llm.parse_json("nope", default={}) == {}


def test_trial_counts_llm_usage(tmp_path):
    fake = llm.ScriptedLLM(lambda p, s: "नमस्ते")

    def fn():
        return [fake.complete("hello")[0] for _ in range(3)]

    out, res = bench.run_trial("p0", "A", fn, lambda o: {"n": len(o)}, log_path=str(tmp_path / "r.jsonl"))
    assert res.llm_calls == 3 and res.metrics == {"n": 3} and res.error is None
    assert bench.load_results(str(tmp_path / "r.jsonl"))[0].path == "A"
    assert "| A |" in bench.markdown_table([res])


def test_trial_captures_errors():
    _, res = bench.run_trial("p0", "B", lambda: 1 / 0)
    assert res.error.startswith("ZeroDivisionError")


def test_disk_cache_roundtrip(tmp_path):
    calls = []

    class Fake(llm._CachedLLM):
        name = "fake"

        def _call(self, prompt, system, temperature, max_tokens, json_mode, n):
            calls.append(prompt)
            return ["out"], 1, 1

    f = Fake("m", cache=llm.DiskCache(str(tmp_path)))
    assert f.complete("x") == ["out"] and f.complete("x") == ["out"]
    assert calls == ["x"]


def test_energy_vad_finds_tone_bursts():
    sr = 16000
    t = np.arange(sr * 3) / sr
    y = 0.003 * np.random.default_rng(0).standard_normal(len(t))
    for a, b in [(0.5, 1.2), (2.0, 2.6)]:
        m = (t >= a) & (t < b)
        y[m] += 0.3 * np.sin(2 * np.pi * 220 * t[m])
    segs = energy_vad(y.astype(np.float32), sr)
    assert len(segs) == 2
    assert segs[0].start == pytest.approx(0.5, abs=0.05) and segs[1].end == pytest.approx(2.6, abs=0.05)


def test_load_words_json_whisper_format(tmp_path):
    p = tmp_path / "w.json"
    p.write_text(json.dumps({"segments": [{"words": [{"word": " Hello", "start": 0, "end": 0.4,
                                                       "probability": 0.9}]}]}))
    w = load_words_json(str(p))
    assert w[0].text == "Hello" and w[0].prob == 0.9


@pytest.mark.slow
def test_hf_local_llm_tiny_model(tmp_path):
    pytest.importorskip("transformers")
    try:
        m = llm.get_llm("hf:HuggingFaceTB/SmolLM2-135M-Instruct", cache=llm.DiskCache(str(tmp_path)))
        before = llm.USAGE.snapshot()
        out = m.complete("Say hello.", max_tokens=8, n=2, temperature=0.7)
    except OSError as e:  # no network / model not cached
        pytest.skip(f"model unavailable: {e}")
    finally:
        llm.HFLocalLLM.unload_all()
    used = llm.USAGE.snapshot() - before
    assert len(out) == 2 and used.calls == 1 and 0 < used.output_tokens <= 16


@pytest.mark.parametrize("s,expected", [("2024", 5), ("3.14", 4), ("CUDA", 2), ("GPU", 3), ("FFT", 3),
                                        ("NPTEL", 5), ("O(n log n)", 5), ("7", 1), ("1,00,000", 2)])
def test_numbers_acronyms_and_bigo(s, expected):
    assert text.count_syllables(s, "hi") == expected


def test_ffmpeg_writer_pads_odd_sizes(tmp_path):
    from isdub.core.video import FFmpegWriter, probe

    out = str(tmp_path / "odd.mp4")
    with FFmpegWriter(out, 25, 101, 75) as w:
        for _ in range(5):
            w.write(np.full((75, 101, 3), 128, np.uint8))
    info = probe(out)
    assert (info.width, info.height) == (102, 76) and info.n_frames == 5


def test_with_retries_backs_off_on_rate_limits_only():
    sleeps, calls = [], []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise RuntimeError("429 RESOURCE_EXHAUSTED: quota")
        return "ok"

    assert llm.with_retries(flaky, sleep=sleeps.append) == "ok"
    assert sleeps == [2.0, 4.0] and len(calls) == 3

    def bad_key():
        raise ValueError("API key not valid")

    with pytest.raises(ValueError):
        llm.with_retries(bad_key, sleep=sleeps.append)
    assert sleeps == [2.0, 4.0]  # a permanent error is not retried

    def always_down():
        raise RuntimeError("503 Service Unavailable")

    with pytest.raises(RuntimeError):
        llm.with_retries(always_down, attempts=3, sleep=sleeps.append)
    assert len(sleeps) == 4


def test_repetition_ratio_flags_decoding_loops_only():
    from isdub.core.text import repetition_ratio
    from isdub.p1_isochrony.path_c_constrained_mt import candidate_problem

    loop = "तो, " + "हम अपने अंग्रेजी में स्पेशल कर रहे हैं, एस ओ, " * 12
    ok = "तो AI एक सामान्य शब्द है जिसका उपयोग 1956 में किया गया था और अगर आप Wikipedia पर definition देखें"
    assert repetition_ratio(loop) > 0.8
    assert repetition_ratio(ok) == 0.0
    assert repetition_ratio("हाँ हाँ हाँ") == 0.0  # too short to judge
    long_src = "And deep learning is also known as deep representation learning " * 3
    assert candidate_problem(loop[:400], long_src, "hi") == "repetition loop"
    assert candidate_problem(ok, "So AI is a generic term coined in 1956", "hi") == ""


def test_restart_for_gpu_child(monkeypatch):
    """Re-exec only when this process used the GPU, and only once (job 75900: Parler fell back to the CPU)."""
    import sys

    from isdub.core import device

    calls = []
    monkeypatch.setattr(device.os, "execv", lambda exe, argv: calls.append((exe, argv)))
    monkeypatch.delenv(device.FRESH_ENV, raising=False)
    device.restart_for_gpu_child(used_gpu=False)
    assert calls == []
    device.restart_for_gpu_child(used_gpu=True)
    assert calls == [(sys.executable, [sys.executable, *sys.argv])]
    assert device.os.environ[device.FRESH_ENV] == "1"
    device.restart_for_gpu_child(used_gpu=True)  # the fresh run never restarts again
    assert len(calls) == 1
    assert device.cuda_context_open() in (True, False)
