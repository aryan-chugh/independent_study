"""P7 stress suite: make and break regional-prosody measurement, transplant, retrieval and rules.

    python experiments/stress_p7.py [--quick] [--f0 harvest|dio]

Verdicts: **FAIL** = a guarantee the code makes was broken (crash, wrong length, unbounded pitch
change, invalid XML, a protected span altered, a corrupted fingerprint accepted);
**WEAK** = it behaves as designed but the input is beyond what the method can do (0 dB noise,
an octave-error trap, whispered speech has no F0 to reshape).

Writes ``runs/stress_p7.jsonl`` and ``runs/stress_p7/summary.md`` (per-case table + failure analysis).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from isdub.core import bench  # noqa: E402
from isdub.p7_regional import path_b_reference as pb  # noqa: E402
from isdub.p7_regional import path_c_rules as pc  # noqa: E402
from isdub.p7_regional.build import build_set  # noqa: E402
from isdub.p7_regional.features import HOP_S, analyse_clip, extract_f0, resample, to_mono  # noqa: E402
from isdub.p7_regional.fingerprint import (ClipRecord, Fingerprint, build_fingerprint,  # noqa: E402
                                           validate_fingerprint)
from isdub.p7_regional.metrics import NativenessClassifier, preservation, record_from_audio  # noqa: E402
from isdub.p7_regional.path_a_transplant import Limits, transplant  # noqa: E402
from isdub.p7_regional.profile import Profile, ProfileError  # noqa: E402
from isdub.p7_regional.synthetic import SYNTH_LANGS, flat_tts_clip, synth_clip, synth_corpus  # noqa: E402
from isdub.stress.p7_cases import audio_cases, corrupted_fingerprints, extreme_profiles  # noqa: E402

PROBLEM = "p7-stress"
THRESH = {"mfcc_cos": 0.93, "octave_jump_delta": 0.02, "protect_f0_st": 0.6, "protect_shift_s": 0.03,
          "f0_median_err_st": 1.5, "rate_err_pct": 20.0, "f0_trap_std_st": 4.5}


class Suite:
    def __init__(self, args):
        self.out_dir = args.out
        self.log = args.log
        os.makedirs(self.out_dir, exist_ok=True)
        if os.path.exists(self.log):
            os.remove(self.log)
        self.results: list = []
        self.fails: list[str] = []
        self.weak: list[str] = []
        self.rows: list[tuple] = []

    def trial(self, path, variant, fn, ev=None, check=None):
        out, r = bench.run_trial(PROBLEM, path, fn, ev, variant=variant, log_path=self.log, track_memory=False)
        self.results.append(r)
        verdict = "ok"
        if r.error:
            self.fails.append(f"**{path} / {variant}** crashed: `{r.error}`")
            verdict = "FAIL"
        elif check:
            fails, weak = check(out, r.metrics)
            self.fails += [f"**{path} / {variant}**: {m}" for m in fails]
            self.weak += [f"**{path} / {variant}**: {m}" for m in weak]
            verdict = "FAIL" if fails else "WEAK" if weak else "ok"
        self.rows.append((path, variant, verdict))
        return out, r


# --------------------------------------------------------------------------- shared set-up


def base_set(quick: bool):
    """A small synthetic fingerprint set used as the transplant target."""
    n, spk = (12, 4) if quick else (20, 6)
    recs = []
    for name, prof in SYNTH_LANGS.items():
        for i, c in enumerate(synth_corpus(prof, n_clips=n, n_speakers=spk, seed=5)):
            cp = analyse_clip(c.y, c.sr)
            recs.append(ClipRecord.from_prosody(cp, f"{name}-{i}", name, c.speaker))
    meta = {l: {"name": "synthetic", "speaker_proxy": "synthetic ids"} for l in SYNTH_LANGS}
    lib, fps = build_set(recs, list(SYNTH_LANGS), meta, k=6, n_boot=60)
    return recs, lib, fps


# --------------------------------------------------------------------------- checks


def check_features(case):
    def check(out, mt):
        fails, weak = [], []
        if case.expect.get("voiceless"):
            if np.isfinite(mt.get("f0_std_st", np.nan)) and mt.get("n_voiced", 0) > 30:
                weak.append(f"whispered speech still produced {mt['n_voiced']} voiced frames")
            return fails, weak
        if case.base_f0 and np.isfinite(mt.get("f0_median_err_st", np.nan)) and abs(mt["f0_median_err_st"]) > THRESH["f0_median_err_st"]:
            (weak if case.expect.get("hard") or case.expect.get("below_floor") or case.expect.get("f0_trap") else fails).append(
                f"median F0 off by {mt['f0_median_err_st']:+.1f} st (true {case.base_f0:.0f} Hz)")
        if case.art_rate and np.isfinite(mt.get("rate_err_pct", np.nan)) and abs(mt["rate_err_pct"]) > THRESH["rate_err_pct"]:
            weak.append(f"articulation rate off by {mt['rate_err_pct']:+.0f}%")
        if case.expect.get("f0_trap") and np.isfinite(mt.get("f0_std_st", np.nan)) and mt["f0_std_st"] > THRESH["f0_trap_std_st"]:
            weak.append(f"octave errors inflate the pitch spread to {mt['f0_std_st']:.1f} st")
        return fails, weak
    return check


def measure(case):
    cp = analyse_clip(case.y, case.sr)
    f = cp.features()
    st = cp.semitones()
    out = {"n_voiced": int(np.isfinite(st).sum()), "usable": float(cp.quality.get("usable", False)),
           "f0_std_st": f.get("f0_std_st", np.nan), "art_rate": f.get("art_rate", np.nan)}
    if case.base_f0 and np.isfinite(cp.median_f0) and out["n_voiced"] > 20:
        out["f0_median_err_st"] = float(12 * np.log2(cp.median_f0 / case.base_f0))
    if case.art_rate and np.isfinite(f.get("art_rate", np.nan)):
        out["rate_err_pct"] = 100 * (f["art_rate"] - case.art_rate) / case.art_rate
    return out


def f0_inside(y, sr, a, b):
    y16 = resample(to_mono(y), sr, 16000)
    f0 = extract_f0(y16 / (np.max(np.abs(y16)) + 1e-9), 16000, "dio")
    return f0[int(a / HOP_S): int(b / HOP_S)]


def control_for(case, f0_method):
    """Vocoder-only round trip (alpha=0): what the analysis-resynthesis itself costs on this input."""
    res = transplant(case.y, case.sr, Profile.generic(), 0.0, limits=Limits(), f0_method=f0_method)
    if str(res.info.get("status", "")).startswith(("skipped", "failed")) or len(res.y) != len(case.y):
        return {"mfcc": 1.0, "octave": 0.0, "voiced": 1.0}
    p = preservation(np.nan_to_num(to_mono(case.y)), res.y, case.sr)
    return {"mfcc": p["mfcc_cosine"], "octave": p["octave_jump_delta"], "voiced": p["voiced_frame_ratio"]}


def check_transplant(case, aggressive: bool, lim: Limits, control=None):
    control = control or {"mfcc": 1.0, "octave": 0.0, "voiced": 1.0}

    def check(out, mt):
        fails, weak = [], []
        y_out, info = out
        n_in = len(case.y)
        status = str(info.get("status", "ok"))
        if status.startswith("failed"):
            fails.append(f"transplant failed: {status}")
            return fails, weak
        if status.startswith("skipped"):
            if not case.expect.get("skip_ok"):
                weak.append(status)
            return fails, weak
        if y_out.ndim != 1 or not np.isfinite(y_out).all():
            fails.append("output is not finite mono audio")
        if len(y_out) != n_in:
            fails.append(f"duration not neutral: {len(y_out) - n_in:+d} samples")
        if np.max(np.abs(y_out)) > 1.0 + 1e-6:
            fails.append(f"output clips (peak {np.max(np.abs(y_out)):.3f})")
        shift = info.get("pitch_max_abs_shift_st")
        if shift is not None and shift > lim.max_pitch_shift_st + 0.05:
            fails.append(f"pitch change {shift:.2f} st exceeds the {lim.max_pitch_shift_st} st limit")
        if mt.get("mfcc_cosine", 1) < THRESH["mfcc_cos"]:
            # the vocoder round trip alone (alpha=0) may already cost this much on odd voices; only the extra is the transform's
            extra = control["mfcc"] - mt["mfcc_cosine"]
            if aggressive or extra < 0.01:
                weak.append(f"timbre drift: MFCC cosine {mt['mfcc_cosine']:.3f}" + (f" (vocoder alone: {control['mfcc']:.3f})" if extra < 0.01 else ""))
            else:
                fails.append(f"transform adds timbre drift: MFCC cosine {mt['mfcc_cosine']:.3f} vs {control['mfcc']:.3f} for alpha=0")
        if mt.get("voiced_frame_ratio", 1.0) < 0.8:   # the output must still be voiced where the input was
            extra = control.get("voiced", 1.0) - mt["voiced_frame_ratio"]
            (weak if aggressive or extra < 0.05 else fails).append(
                f"voicing lost: {mt['voiced_frame_ratio']:.2f} of the input's voiced frames remain (vocoder alone: {control.get('voiced', 1.0):.2f})")
        if mt.get("octave_jump_delta", 0) > THRESH["octave_jump_delta"]:
            extra = mt["octave_jump_delta"] - control["octave"]
            if aggressive or extra < 0.01 or case.expect.get("hard"):
                weak.append(f"F0 octave jumps after resynthesis (+{mt['octave_jump_delta']:.3f}; vocoder alone +{control['octave']:.3f})")
            else:
                fails.append(f"transform added F0 octave jumps (+{mt['octave_jump_delta']:.3f} vs +{control['octave']:.3f} for alpha=0)")
        if case.protect_spans and case.expect.get("protect") and "protect_f0_diff_st" in mt:
            if mt["protect_f0_diff_st"] > THRESH["protect_f0_st"]:
                fails.append(f"protected span altered: F0 differs by {mt['protect_f0_diff_st']:.2f} st")
        return fails, weak
    return check


def run_transplant(case, profile, alpha, lim, f0_method, final_tone=False, use_templates=False):
    spans = case.protect_spans
    res = transplant(case.y, case.sr, profile, alpha, protect_spans=spans, limits=lim, f0_method=f0_method,
                     final_tone=final_tone, use_templates=use_templates)
    return res.y, res.info


def eval_transplant(case):
    def ev(out):
        y_out, info = out
        mono_in = to_mono(case.y)
        if len(y_out) == len(mono_in) and np.isfinite(y_out).all() and not str(info.get("status", "")).startswith(("skipped", "failed")):
            p = preservation(np.nan_to_num(mono_in), y_out, case.sr)
        else:
            p = {"mfcc_cosine": 1.0, "octave_jump_delta": 0.0}
        m = {k: p[k] for k in ("duration_ratio", "mfcc_cosine", "octave_jump_delta", "voiced_frame_ratio") if k in p}
        m["pitch_max_abs_shift_st"] = info.get("pitch_max_abs_shift_st", 0.0)
        if case.protect_spans and case.expect.get("protect") and len(y_out) == len(mono_in):
            diffs = []
            for a, b in case.protect_spans:
                if np.isfinite(a) and np.isfinite(b) and b > a and a >= 0 and b <= len(mono_in) / case.sr:
                    fa, fb = f0_inside(mono_in, case.sr, a, b), f0_inside(y_out, case.sr, a, b)
                    n = min(len(fa), len(fb))
                    ok = np.isfinite(fa[:n]) & np.isfinite(fb[:n]) & (fa[:n] > 0) & (fb[:n] > 0)
                    if ok.sum() > 5:
                        diffs.append(float(np.median(np.abs(12 * np.log2(fb[:n][ok] / fa[:n][ok])))))
            if diffs:
                m["protect_f0_diff_st"] = max(diffs)
        return m
    return ev


# --------------------------------------------------------------------------- sections


def section_features(s: Suite, cases):
    for c in cases:
        s.trial("features", c.name, lambda c=c: measure(c), lambda o: o, check_features(c))


def section_transplant(s: Suite, cases, prof, f0_method):
    cons, agg = Limits(), Limits.aggressive()
    for c in cases:
        control = control_for(c, f0_method)
        s.trial("A-default", c.name, lambda c=c: run_transplant(c, prof, 0.8, cons, f0_method), eval_transplant(c),
                check_transplant(c, False, cons, control))
    for c in cases:
        if c.name in ("reference", "english-term-protected", "noise-10dB", "sr-44100", "stereo"):
            s.trial("A-aggressive", c.name, lambda c=c: run_transplant(c, prof, 1.0, agg, f0_method, True, True),
                    eval_transplant(c), check_transplant(c, True, agg))


def section_extreme(s: Suite, cases, f0_method):
    ref = next(c for c in cases if c.name == "reference")
    protect = next(c for c in cases if c.name == "english-term-protected")
    for name, p in extreme_profiles().items():
        for tag, case in (("ref", ref), ("terms", protect)):
            s.trial("A-extreme", f"{name}/{tag}", lambda p=p, case=case: run_transplant(case, p, 1.0, Limits(), f0_method, True, False),
                    eval_transplant(case), check_transplant(case, False, Limits(), control_for(case, f0_method)))
    # misuse that must be refused, not silently ignored
    def bad_rate():
        try:
            transplant(ref.y, ref.sr, Profile.generic(), 0.5, rate_mode="match", duration_neutral=True)
        except ValueError:
            return {"refused": 1.0}
        return {"refused": 0.0}
    s.trial("A-misuse", "rate_mode=match with duration_neutral", bad_rate, lambda o: o,
            lambda o, m: ([] if m["refused"] == 1.0 else ["conflicting options were accepted"], []))
    pa = Profile.generic()
    pa.language = "pa"
    s.trial("A-tonal", "punjabi pitch guard", lambda: run_transplant(ref, pa, 1.0, Limits(), f0_method),
            lambda o: {"pitch_off": float("pitch_note" in o[1] and o[1].get("pitch_phrases_modified") is None)},
            lambda o, m: ([] if m["pitch_off"] == 1.0 else ["F0 was reshaped for a tonal language"], []))


def section_fingerprints(s: Suite, fps):
    base = fps["synB"]
    for name, (obj, must_reject) in corrupted_fingerprints(base).items():
        def attempt(obj=obj):
            try:
                fp = Fingerprint.from_json(obj)
                Profile.from_fingerprint(fp)
            except (ProfileError, ValueError) as e:
                return {"rejected": 1.0, "reason": str(e)[:60]}
            return {"rejected": 0.0}
        s.trial("profile", name, attempt, lambda o: {"rejected": o["rejected"]},
                (lambda must: lambda o, m: (([] if m["rejected"] == 1.0 else ["corrupted fingerprint accepted"]) if must else
                                            ([] if m["rejected"] == 0.0 else ["a good fingerprint was rejected"]), []))(must_reject))

    def tiny():
        try:
            build_fingerprint([], None, "xx")
        except ValueError:
            return {"rejected": 1.0}
        return {"rejected": 0.0}
    s.trial("profile", "no-clips-language", tiny, lambda o: o, lambda o, m: ([] if m["rejected"] else ["empty language accepted"], []))


def section_rules(s: Suite, fps):
    rules = pc.build_rules(fps, tts_art_rate=5.5)
    rs = rules["synB"]
    texts = ["<break time='5s'/>", "A & B < C > D", 'quote " and \' marks', "ctrl \x00\x0c\x1b chars", "   ", "",
             "नमस्ते, यह एक परीक्षण है। gradient descent <b>bold</b>", "x" * 20000]
    for dialect in ("google", "azure"):
        for i, t in enumerate(texts):
            def build(t=t, dialect=dialect):
                x = pc.to_ssml([t], rs, dialect, voice='evil" onload="x', english_terms=["A & B", "<tag>", "gradient descent"])
                return {"valid": float(pc.validate_ssml(x)), "n": float(len(x)),
                        "injected_break": float("<break time='5s'/>" in x), "has_raw_lt": float("<b>" in x)}
            s.trial("C-ssml", f"{dialect}/text{i}", build, lambda o: o,
                    lambda o, m: ((["invalid XML"] if m["valid"] != 1.0 else []) + (["markup in the text was not escaped"] if m["injected_break"] or m["has_raw_lt"] else []), []))
    s.trial("C-rules", "no fingerprints", lambda: pc.build_rules({}) if False else _expect_value_error(lambda: pc.build_rules({})),
            lambda o: o, lambda o, m: ([] if m["refused"] else ["empty rule set accepted"], []))

    def nan_fp():
        bad = Fingerprint.from_json(fps["synB"].to_json())
        for f in bad.features.values():
            f["mean"], f["ci95"] = float("nan"), [float("nan")] * 2
        r = pc.build_rules({"x": bad})
        return {"rate_pct": r["x"].rate_pct, "pause_none": float(r["x"].pause_ms is None)}
    s.trial("C-rules", "all-NaN fingerprint", nan_fp, lambda o: o,
            lambda o, m: ([] if m["rate_pct"] == 0.0 and m["pause_none"] == 1.0 else ["NaN fingerprint produced non-neutral rules"], []))


def _expect_value_error(fn):
    try:
        fn()
    except ValueError:
        return {"refused": 1.0}
    return {"refused": 0.0}


class _FlatTTS(pb.ReferenceTTS):
    name = "fake"
    languages = frozenset({"hi", "bn"})

    def synthesize(self, text, ref_audio, ref_text, language):
        self.check_language(language)
        c = flat_tts_clip(seed=3)
        return pb.TTSResult(c.y, c.sr, {})


def section_reference(s: Suite, recs, lib, fps):
    ok_msg = lambda o, m: ([] if m["ok"] == 1.0 else ["unexpected behaviour"], [])  # noqa: E731

    def expect_exc(exc, fn):
        try:
            fn()
        except exc:
            return {"ok": 1.0}
        except Exception as e:  # noqa: BLE001
            return {"ok": 0.0, "got": type(e).__name__}
        return {"ok": 0.0}
    s.trial("B-wrappers", "IndicF5 refuses without opt-in", lambda: expect_exc(pb.MissingBackend, lambda: pb.IndicF5TTS()), lambda o: o, ok_msg)
    s.trial("B-wrappers", "XTTS refuses Telugu", lambda: expect_exc(ValueError, lambda: pb.XTTSTTS.check_language(pb.XTTSTTS.__new__(pb.XTTSTTS), "te")), lambda o: o, ok_msg)
    s.trial("B-wrappers", "XTTS accepts Hindi", lambda: expect_exc(ZeroDivisionError, lambda: (pb.XTTSTTS.check_language(pb.XTTSTTS.__new__(pb.XTTSTTS), "hi"), 1 / 0)), lambda o: o, ok_msg)
    s.trial("B-wrappers", "OpenVoice missing checkpoints", lambda: expect_exc(pb.MissingBackend, lambda: pb.OpenVoiceTimbre("/nonexistent")), lambda o: o, ok_msg)
    s.trial("B-wrappers", "unsupported language refused", lambda: expect_exc(ValueError, lambda: _FlatTTS().synthesize("t", "r.wav", "r", "te")), lambda o: o, ok_msg)

    tts = _FlatTTS()
    ref = flat_tts_clip(seed=3)

    def flatten(y, sr):
        cp = analyse_clip(y, sr)
        flat = transplant(y, sr, Profile(name="f", phrase_span_st=0.3, declination_st_s=0.0, npvi_v=40.0), 1.0, f0_method="dio",
                          limits=Limits.aggressive()).y
        return flat, sr

    gates = {
        "passthrough": (lambda y, sr: (y, sr), True),
        "flattens-pitch": (lambda y, sr: (np.convolve(y, np.ones(1), "same") * 0 + (y * 0.0 + np.mean(y)), sr), False),
        "wrong-length": (lambda y, sr: (np.concatenate([y, y[: len(y) // 4]]), sr), False),
        "raises": (lambda y, sr: (_ for _ in ()).throw(RuntimeError("boom")), None),
        "other-rate": (lambda y, sr: (resample(y, sr, 22050), 22050), True),
    }
    for name, (fn, expect_converted) in gates.items():
        def run(fn=fn):
            r = pb.synthesize_with_reference(tts, "t", "r.wav", "r", "hi", timbre_fn=fn)
            return {"converted": float(r.info.get("timbre") == "converted"), "len": float(len(r.y)), "finite": float(np.isfinite(r.y).all())}
        def chk(o, m, expect=expect_converted):
            fails = []
            if m["finite"] != 1.0:
                fails.append("non-finite audio returned")
            if expect is True and m["converted"] != 1.0:
                fails.append("a prosody-preserving conversion was rejected")
            if expect is False and m["converted"] == 1.0:
                fails.append("a prosody-destroying conversion was accepted")
            if expect is None and m["converted"] == 1.0:
                fails.append("a failed converter was reported as converted")
            return fails, []
        s.trial("B-timbre-gate", name, run, lambda o: o, chk)

    # retrieval
    lang = "synA"
    fp = fps[lang]
    pool = [r for r in recs if r.language == lang]
    s.trial("B-retrieval", "normal", lambda: {"n": float(len(pb.select_references(pool, fp, lib, 4, pb.RefFilters(min_snr_db=0))))},
            lambda o: o, lambda o, m: ([] if m["n"] > 0 else ["no reference selected from a healthy pool"], []))
    s.trial("B-retrieval", "impossible filters", lambda: {"n": float(len(pb.select_references(pool, fp, lib, 4, pb.RefFilters(min_s=60, max_s=90))))},
            lambda o: o, lambda o, m: ([] if m["n"] == 0 else ["clips outside the duration window were selected"], []))
    s.trial("B-retrieval", "wrong gender", lambda: {"n": float(len(pb.select_references(
        [type(r)(**{**r.__dict__, "gender": "female"}) for r in pool], fp, lib, 4, pb.RefFilters(min_snr_db=0, gender="male"))))},
        lambda o: o, lambda o, m: ([] if m["n"] == 0 else ["gender filter ignored"], []))
    s.trial("B-retrieval", "too few speakers", lambda: expect_exc(ValueError, lambda: pb.selection_quality(pool[:6], lib, lang, lambda r, l: fp)),
            lambda o: o, ok_msg)


def section_classifier(s: Suite, recs, lib):
    ok_msg = lambda o, m: ([] if m["ok"] == 1.0 else ["unexpected behaviour"], [])  # noqa: E731

    def expect_exc(fn):
        try:
            fn()
        except ValueError:
            return {"ok": 1.0}
        return {"ok": 0.0}
    one = [r for r in recs if r.language == "synA"]
    s.trial("classifier", "single language", lambda: expect_exc(lambda: NativenessClassifier(lib).fit(one)), lambda o: o, ok_msg)
    s.trial("classifier", "one speaker group", lambda: expect_exc(lambda: NativenessClassifier(lib).cross_validate(
        [type(r)(**{**r.__dict__, "speaker": "same"}) for r in recs])), lambda o: o, ok_msg)

    def silent_record():
        clf = NativenessClassifier(lib).fit(recs)
        r = record_from_audio(np.zeros(16000, np.float32), 16000, "?")
        p = clf.posterior(r)
        return {"sum": float(sum(p.values())), "finite": float(all(np.isfinite(v) for v in p.values()))}
    s.trial("classifier", "posterior of silence", silent_record, lambda o: o,
            lambda o, m: ([] if m["finite"] == 1.0 and abs(m["sum"] - 1) < 1e-6 else ["posterior of a silent clip is not a distribution"], []))


def write_summary(s: Suite, args):
    lines = ["# P7 stress suite", "", f"{len(s.results)} trials; **{len(s.fails)} FAIL**, {len(s.weak)} WEAK.", ""]
    by_path: dict[str, list] = {}
    for path, variant, verdict in s.rows:
        by_path.setdefault(path, []).append((variant, verdict))
    lines += ["## Verdicts by path", "", "| path | cases | ok | WEAK | FAIL |", "|---|---|---|---|---|"]
    for p, rows in by_path.items():
        lines.append(f"| {p} | {len(rows)} | {sum(v == 'ok' for _, v in rows)} | {sum(v == 'WEAK' for _, v in rows)} | {sum(v == 'FAIL' for _, v in rows)} |")
    lines += ["", "## Failure analysis", ""]
    lines += ([f"- FAIL {m}" for m in s.fails] or ["- no FAIL: every guarantee held"])
    lines += [f"- WEAK {m}" for m in s.weak]
    lines += ["", "## All trials", "", bench.markdown_table(s.results, ["duration_ratio", "mfcc_cosine", "octave_jump_delta", "pitch_max_abs_shift_st",
                                                                        "protect_f0_diff_st", "f0_median_err_st", "rate_err_pct", "valid", "converted", "rejected"])]
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--f0", default="dio", choices=["harvest", "dio"], help="F0 tracker inside the transplant (dio is much faster)")
    ap.add_argument("--out", default="runs/stress_p7")
    ap.add_argument("--log", default="runs/stress_p7.jsonl")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    s = Suite(args)
    recs, lib, fps = base_set(args.quick)
    prof = Profile.from_fingerprint(fps["synB"], lib)
    cases = audio_cases(args.quick)
    section_features(s, cases)
    section_transplant(s, cases, prof, args.f0)
    section_extreme(s, cases, args.f0)
    section_fingerprints(s, fps)
    section_rules(s, fps)
    section_reference(s, recs, lib, fps)
    section_classifier(s, recs, lib)
    write_summary(s, args)
    print(f"{len(s.results)} trials, {len(s.fails)} FAIL, {len(s.weak)} WEAK in {time.perf_counter() - t0:.0f}s -> {args.out}/summary.md")
    for m in s.fails:
        print("FAIL", m)
    return 1 if s.fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
