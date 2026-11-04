"""P3 stress suite: run every prosody path over adversarial cases with known truth.

    python experiments/stress_p3.py [--quick] [--llm hf:Qwen/Qwen3-8B@4bit]

Paths exercised (bench ``path`` column):

* ``A-analysis``   emphasis detection + F0 tracking per tracker (pyin / yin / fastyin)
* ``A-align``      cross-lingual emphasis alignment per strategy
* ``A-sentences``  translation/source sentence-count mismatch (strict + aligned)
* ``A-ssml`` / ``B-ssml``  SSML validity and text preservation under XML hazards
* ``B-tagger``     LLM style tagger under malformed replies (scripted) or a real LLM
* ``B-fusion``     acoustic + semantic fusion on the speech cases
* ``C-reference``  cloning-reference selection on half-clean / half-noisy audio
* ``eval-dub`` / ``eval-contour``  sanity of the dub metrics themselves

Writes ``runs/stress_p3.jsonl`` and ``runs/stress_p3/summary.md`` (per-case tables and a
failure analysis listing every crash or result below its stated threshold).
"""
from __future__ import annotations

import argparse
import os
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np  # noqa: E402

from isdub.core import bench  # noqa: E402
from isdub.core.llm import ScriptedLLM, get_llm  # noqa: E402
from isdub.core.types import Word  # noqa: E402
from isdub.p3_prosody.analysis import (  # noqa: E402
    SpeakerBaseline,
    extract_prosody,
    group_sentences,
    sentence_prosody,
    word_prosody,
)
from isdub.p3_prosody.metrics import dtw_contour, emphasis_recall, evaluate_dub, selection_scores  # noqa: E402
from isdub.p3_prosody.path_a_ssml import (  # noqa: E402
    LLMAligner,
    SSMLConfig,
    align_emphasis,
    align_sentences,
    build_ssml,
    render_sentence,
    validate_ssml,
    wrap_speak,
)
from isdub.p3_prosody.path_b_semantic import (  # noqa: E402
    SemanticProsodyTagger,
    SentenceStyle,
    fuse,
    render_ssml,
    rule_style,
)
from isdub.p3_prosody.path_c_cloning import available_backends, select_reference  # noqa: E402
from isdub.stress import p3_cases as C  # noqa: E402

PROBLEM = "p3-stress"

# Thresholds a path must meet on a case; anything below is listed in the failure analysis.
THRESH = {
    "emph_f1": 0.7, "mono_fp_rate": 0.05, "gpe": 0.10, "vde": 0.30, "align_acc": 0.8,
    "tagger_acc_recoverable": 0.9, "dub_recall_expressive": 0.8, "dub_recall_flat_max": 0.3,
    "contour_identical": 0.95, "contour_unrelated_max": 0.35, "contour_warped_dtw": 0.8, "flat_range_max": 0.3,
}
RECOVERABLE_TAGGER = {"well-formed", "code-fenced", "bare-list", "index-keyed", "label-case-space",
                      "string-emphasis", "float-string-index", "bad-intensity"}


class Suite:
    def __init__(self, args):
        self.args = args
        self.out_dir = os.path.join(args.out, "stress_p3")
        self.log = os.path.join(args.out, "stress_p3.jsonl")
        os.makedirs(self.out_dir, exist_ok=True)
        if os.path.exists(self.log):
            os.remove(self.log)
        self.results: list[bench.TrialResult] = []
        self.failures: list[str] = []

    def trial(self, path, variant, fn, ev, check=None, params=None):
        out, r = bench.run_trial(PROBLEM, path, fn, ev, variant=variant, params=params or {}, log_path=self.log,
                                 track_memory=False)
        self.results.append(r)
        if r.error:
            self.failures.append(f"**{path} / {variant}** crashed: `{r.error}`")
        elif check:
            for msg in check(r.metrics):
                self.failures.append(f"**{path} / {variant}**: {msg}")
        return out, r


def _f0_scores(track, rend, sr):
    f0t, vt = rend.truth_on_grid(sr, track.hop_s, len(track.times))
    est = track.f0_hz
    ev = np.isfinite(est)
    both = ev & vt
    gpe = float(np.mean(np.abs(est[both] / f0t[both] - 1) > 0.2)) if both.any() else float("nan")
    return {"gpe": gpe, "vde": float(np.mean(ev != vt))}


def run_speech(s: Suite, cases, methods):
    for c in cases:
        y, sr, words = c.inputs["y"], c.inputs["sr"], c.inputs["words"]
        gold = set(c.truth["gold"])
        for m in methods:
            def fn(y=y, sr=sr, m=m, words=words):
                tr = extract_prosody(y, sr, method=m)
                return tr, word_prosody(tr, words)

            def ev(o, c=c, gold=gold, sr=sr):
                tr, wp = o
                pred = {w.index for w in wp if w.emphasised}
                out = {**selection_scores(pred, gold), "n_pred": len(pred), "n_gold": len(gold),
                       "fp_rate": len(pred - gold) / max(len(wp), 1), **_f0_scores(tr, c.truth["rendition"], sr)}
                return out

            def check(mt, gold=gold, name=c.name, m=m):
                msgs = []
                if gold and mt["f1"] < THRESH["emph_f1"]:
                    msgs.append(f"emphasis F1 {mt['f1']:.2f} < {THRESH['emph_f1']} (P {mt['precision']:.2f}, "
                                f"R {mt['recall']:.2f})")
                if not gold and mt["fp_rate"] > THRESH["mono_fp_rate"]:
                    msgs.append(f"invented emphasis on a monotone speaker: FP rate {mt['fp_rate']:.2f}")
                if np.isfinite(mt["gpe"]) and mt["gpe"] > THRESH["gpe"]:
                    msgs.append(f"F0 gross pitch error {mt['gpe']:.2f} > {THRESH['gpe']}")
                if mt["vde"] > THRESH["vde"]:
                    msgs.append(f"voicing decision error {mt['vde']:.2f} > {THRESH['vde']}")
                return msgs

            s.trial("A-analysis", f"{c.name}|{m}", fn, ev, check, {"method": m, "tags": list(c.tags)})


def run_fusion(s: Suite, cases):
    """Fusion should keep correct semantic labels and fix wrong rule labels using acoustics."""
    gold_styles = [x.style for x in C.STRESS_SENTENCES]
    for c in [c for c in cases if c.name in ("clean", "monotone", "expressive", "white-5dB")]:
        def fn(c=c):
            tr = extract_prosody(c.inputs["y"], c.inputs["sr"], method="fastyin")
            sents = sentence_prosody(tr, word_prosody(tr, c.inputs["words"]))
            base = SpeakerBaseline.from_sentences(sents, tr)
            perfect = [fuse(a, SentenceStyle(g, 0.6, [], "gold"), base) for a, g in zip(sents, gold_styles)]
            rules = [fuse(a, rule_style(x.text), base) for a, x in zip(sents, C.STRESS_SENTENCES)]
            return perfect, rules, [rule_style(x.text) for x in C.STRESS_SENTENCES]

        def ev(o):
            perfect, rules, raw = o
            acc = lambda sts: float(np.mean([a.style == g for a, g in zip(sts, gold_styles)]))  # noqa: E731
            return {"acc_gold_labels_fused": acc(perfect), "acc_rules_raw": acc(raw), "acc_rules_fused": acc(rules)}

        def check(mt):
            return ([f"fusion corrupted perfect labels: accuracy {mt['acc_gold_labels_fused']:.2f}"]
                    if mt["acc_gold_labels_fused"] < 0.9 else [])

        s.trial("B-fusion", c.name, fn, ev, check)


def run_dub(s: Suite, cases):
    for c in cases:
        def fn(c=c):
            tr = extract_prosody(c.inputs["y"], c.inputs["sr"], method="fastyin")
            return word_prosody(tr, c.inputs["words"])

        def ev(wp, c=c):
            return {"dub_emph_recall": emphasis_recall(wp, c.truth["expected"])}

        def check(mt, c=c):
            r = mt["dub_emph_recall"]
            if c.truth["should_be_prominent"] and r < THRESH["dub_recall_expressive"]:
                return [f"stress lost under time-scaling: recall {r:.2f}"]
            if not c.truth["should_be_prominent"] and r > THRESH["dub_recall_flat_max"]:
                return [f"metric credits a flat dub with emphasis: recall {r:.2f}"]
            return []

        s.trial("eval-dub", c.name, fn, ev, check)


def run_contour(s: Suite, cases):
    for c in cases:
        def fn(c=c):
            a = extract_prosody(c.inputs["src"], c.inputs["sr"], method="fastyin")
            b = extract_prosody(c.inputs["dub"], c.inputs["sr"], method="fastyin")
            return evaluate_dub(a, b, c.inputs["pairs"])

        def check(mt, c=c):
            e = c.truth["expect"]
            if e == "high" and mt["f0_corr"] < THRESH["contour_identical"]:
                return [f"identical signals correlate only {mt['f0_corr']:.2f}"]
            if e == "low" and mt["f0_corr_dtw"] > THRESH["contour_unrelated_max"]:
                return [f"mirrored contour looks similar after DTW: r {mt['f0_corr_dtw']:.2f}"]
            if e == "no-excess" and mt["f0_corr_dtw_excess"] > THRESH["contour_unrelated_max"]:
                return [f"different sentences credited as tracking the source: excess {mt['f0_corr_dtw_excess']:.2f}"]
            if e == "high-dtw" and (mt["f0_corr_dtw"] < THRESH["contour_warped_dtw"]
                                    or mt["f0_corr_dtw_excess"] < 0.15):
                return [f"time-warped copy not recognised: DTW r {mt['f0_corr_dtw']:.2f}, "
                        f"excess {mt['f0_corr_dtw_excess']:.2f}"]
            if e == "flat" and mt["range_ratio"] > THRESH["flat_range_max"]:
                return [f"flat dub range ratio {mt['range_ratio']:.2f}"]
            return []

        s.trial("eval-contour", c.name, fn, lambda m: m, check)


def run_align(s: Suite, cases, llm=None):
    def scripted_gold(gold_by_word):
        import json

        return ScriptedLLM(lambda p, _s: json.dumps(gold_by_word))

    for c in cases:
        src, emph, tgt, gold = c.inputs["src_tokens"], c.inputs["emph"], c.inputs["target"], c.truth["gold"]
        word_gold = {src[i]: j for i, j in gold.items()}
        strategies = {
            "position-only": dict(),
            "lexicon": dict(lexicon=C.STRESS_LEXICON),
            "llm-correct": dict(aligner=LLMAligner(scripted_gold(word_gold))),
            "llm-string-index": dict(aligner=LLMAligner(scripted_gold({k: str(v) for k, v in word_gold.items()}))),
            "llm-prose": dict(aligner=LLMAligner(ScriptedLLM(lambda p, _s: "The word maps to token two."))),
            "llm-out-of-range": dict(aligner=LLMAligner(scripted_gold({k: 999 for k in word_gold}))),
        }
        if llm is not None:
            strategies["llm-real"] = dict(aligner=LLMAligner(llm))
        for name, kw in strategies.items():
            def fn(src=src, emph=emph, tgt=tgt, kw=kw):
                return align_emphasis(src, [(i, "moderate") for i in emph], tgt, **kw)

            def ev(marks, src=src, gold=gold, tgt=tgt):
                got = {m.src_word: m.tgt_index for m in marks}
                toks = tgt.split()
                # A stressed word kept in Latin script in the translation must always be found exactly.
                retained = {i for i, j in gold.items() if j < len(toks) and toks[j].isascii()}
                hit = {i for i, j in gold.items() if got.get(src[i]) == j}
                return {"align_acc": len(hit) / len(gold),
                        "acc_retained": len(hit & retained) / len(retained) if retained else float("nan"),
                        "n_retained": len(retained), "n_marks": len(marks)}

            def check(mt, name=name):
                msgs = []
                if mt["n_retained"] and mt["acc_retained"] < 1.0:
                    msgs.append(f"retained English term not found: {mt['acc_retained']:.2f}")
                if name in ("lexicon", "llm-correct", "llm-string-index", "llm-real") and \
                        mt["align_acc"] < THRESH["align_acc"]:
                    msgs.append(f"alignment accuracy {mt['align_acc']:.2f}")
                return msgs

            s.trial("A-align", f"{c.name}|{name}", fn, ev, check, {"tags": list(c.tags)})


def run_sentences(s: Suite, cases):
    for c in cases:
        src, tr, gold = c.inputs["src"], c.inputs["translations"], c.truth["pairs"]

        def strict(src=src, tr=tr):
            fake = [_fake_sentence(x) for x in src]
            try:
                build_ssml(fake, tr, _BASE)
            except ValueError as e:
                return str(e)
            return None

        s.trial("A-sentences", f"{c.name}|strict", strict, lambda msg: {"raised": msg is not None},
                lambda mt: [] if mt["raised"] else ["count mismatch silently accepted (misaligned SSML)"])

        def aligned(src=src, tr=tr):
            return align_sentences(src, tr)

        def ev(groups, gold=gold):
            return {"pair_acc": float(np.mean([g == t for g, t in zip(groups, gold)])) if len(groups) == len(gold)
                    else 0.0}

        s.trial("A-sentences", f"{c.name}|aligned", aligned, ev,
                lambda mt: [] if mt["pair_acc"] == 1.0 else [f"sentence alignment accuracy {mt['pair_acc']:.2f}"])


_BASE = SpeakerBaseline(4.5, -20.0, 4.0, 120.0)


def _fake_sentence(text: str):
    from isdub.p3_prosody.analysis import SentenceProsody, WordProsody

    words = [WordProsody(Word(t, k * 0.3, k * 0.3 + 0.25), k, 0.0, 0.0, -20.0) for k, t in enumerate(text.split())]
    if words:
        words[min(1, len(words) - 1)].emphasised = True
        words[min(1, len(words) - 1)].emphasis = 2.0
    return SentenceProsody(0.0, 1.0, text, words, rate_syl_s=4.5, energy_db=-20.0, pitch_range_st=4.0, pause_after=0.3)


def _text_of(ssml: str) -> str:
    return " ".join("".join(ET.fromstring(ssml).itertext()).split())


def _clean_expected(t: str) -> str:
    """Defined behaviour: XML-forbidden control characters become spaces, nothing else changes."""
    keep = "".join(ch if ch in "\t\n\r" or ord(ch) >= 0x20 else " " for ch in t)
    return " ".join(keep.split())


def run_ssml(s: Suite, cases):
    for c in cases:
        t = c.inputs["text"]
        sent = _fake_sentence("This is the test sentence here.")
        for dialect in ("google", "azure"):
            for mode in ("tag", "prosody"):
                cfg = SSMLConfig(dialect=dialect, emphasis_mode=mode, voice='hi-IN-"Madhur"&<Neural>')

                def a(sent=sent, t=t, cfg=cfg):
                    return build_ssml([sent], [t], _BASE, cfg).ssml

                def ev(x, t=t):
                    ok = validate_ssml(x)
                    out = {"valid": ok, "text_preserved": ok and _text_of(x) == _clean_expected(t)}
                    if ok:
                        out["n_break"] = sum(1 for e in ET.fromstring(x).iter() if e.tag.endswith("break"))
                    return out

                def check(mt):
                    if not mt["valid"]:
                        return ["SSML is not well-formed XML"]
                    if not mt["text_preserved"]:
                        return ["text changed or markup from the translation was interpreted"]
                    if mt.get("n_break", 0) > 1:
                        return ["a literal <break/> in the translation became a real pause"]
                    return []

                s.trial("A-ssml", f"{c.name}|{dialect}|{mode}", a, ev, check)

        def b(t=t):
            return render_ssml(["This is the test sentence here."], [t], [SentenceStyle("emphatic", 0.8, ["test"])])

        s.trial("B-ssml", c.name, b, lambda x, t=t: {"valid": validate_ssml(x),
                                                    "text_preserved": validate_ssml(x) and _text_of(x) == _clean_expected(t)},
                lambda mt: [] if mt["valid"] and mt["text_preserved"] else ["Path B SSML broken or text altered"])


def run_tagger(s: Suite, cases, llm=None):
    for c in cases:
        reply = c.inputs["reply"]
        if isinstance(reply, Exception):
            def responder(p, _s, e=reply):
                raise e
        else:
            def responder(p, _s, r=reply):
                return r
        tagger = SemanticProsodyTagger(ScriptedLLM(responder), batch_size=len(c.inputs["sentences"]))
        name = c.name.removeprefix("tagger-")

        def ev(styles, gold=c.truth["gold"]):
            return {"style_acc": float(np.mean([a.style == g for a, g in zip(styles, gold)])),
                    "n_llm": sum(1 for a in styles if a.source == "llm"), "n_rules": sum(1 for a in styles if a.source == "rules"),
                    "n_items": len(styles),
                    "intensity_finite": all(np.isfinite(a.intensity) and 0 <= a.intensity <= 1 for a in styles),
                    "emph_words_ok": all(isinstance(w, str) and len(w) > 1 for a in styles for w in a.emphasis_words)}

        def check(mt, name=name, n=len(c.inputs["sentences"])):
            msgs = []
            if mt["n_items"] != n:
                msgs.append(f"returned {mt['n_items']} styles for {n} sentences")
            if not mt["intensity_finite"]:
                msgs.append("non-finite or out-of-range intensity leaked through")
            if not mt["emph_words_ok"]:
                msgs.append("emphasis words are characters / non-strings")
            if name in RECOVERABLE_TAGGER and mt["style_acc"] < THRESH["tagger_acc_recoverable"]:
                msgs.append(f"recoverable reply parsed badly: accuracy {mt['style_acc']:.2f}")
            return msgs

        s.trial("B-tagger", name, lambda t=tagger, c=c: t.classify(c.inputs["sentences"]), ev, check)
    if llm is not None:
        sents = [x.text for x in C.STRESS_SENTENCES]
        gold = [x.style for x in C.STRESS_SENTENCES]
        s.trial("B-tagger", "real-llm", lambda: SemanticProsodyTagger(llm).classify(sents),
                lambda st: {"style_acc": float(np.mean([a.style == g for a, g in zip(st, gold)])),
                            "n_llm": sum(1 for a in st if a.source == "llm")})
    s.trial("B-tagger", "rules-baseline", lambda: [rule_style(x.text) for x in C.STRESS_SENTENCES],
            lambda st: {"style_acc": float(np.mean([a.style == x.style for a, x in zip(st, C.STRESS_SENTENCES)]))})


def run_reference(s: Suite, sr: int):
    """Half the file clean, half under 5 dB babble: the reference must come from the clean half."""
    rend = C.render_source(sr=sr, seed=31, emph_st=3.0, emph_gain=1.6, level_jitter_db=1.5)
    rend2 = C.render_source(sr=sr, seed=32, emph_st=3.0, emph_gain=1.6, level_jitter_db=1.5)
    y = np.concatenate([rend.y, rend2.y])
    noisy_first = np.concatenate([C.add_at_snr(rend.y, C.babble(len(rend.y), sr, 5), 5, rend.voiced_true), rend2.y])
    noisy_second = np.concatenate([rend.y, C.add_at_snr(rend2.y, C.babble(len(rend2.y), sr, 6), 5, rend2.voiced_true)])
    half = len(rend.y) / sr
    for name, sig, clean_span in [("noisy-first-half", noisy_first, (half, len(y) / sr)),
                                  ("noisy-second-half", noisy_second, (0.0, half))]:
        def ev(ch, clean_span=clean_span):
            inside = max(0.0, min(ch.end, clean_span[1]) - max(ch.start, clean_span[0])) / ch.duration
            return {"clean_overlap": inside, "start": ch.start, "end": ch.end, "snr_proxy_db": ch.snr_db}

        s.trial("C-reference", name, lambda sig=sig: select_reference(sig, sr), ev,
                lambda mt: [] if mt["clean_overlap"] >= 0.9 else
                [f"reference window is {1 - mt['clean_overlap']:.0%} inside the noisy half"])
    s.trial("C-cloning", "xtts-v2/indic-parler", lambda: available_backends(), lambda b: {k: v for k, v in b.items()},
            lambda mt: [] if any(mt.values()) else ["no cloning backend installed here (needs ADA GPU run)"])


def write_summary(s: Suite) -> str:
    lines = ["# P3 stress suite\n", f"{len(s.results)} trials, {len(s.failures)} failures.\n"]
    by_path: dict[str, list[bench.TrialResult]] = {}
    for r in s.results:
        by_path.setdefault(r.path, []).append(r)
    for path, rows in by_path.items():
        lines.append(f"\n## {path}\n\n{bench.markdown_table(rows)}\n")
    lines.append("\n## Failure analysis\n")
    lines.append("Thresholds: " + ", ".join(f"{k}={v}" for k, v in THRESH.items()) + "\n")
    lines += [f"- {f}" for f in s.failures] or ["- none"]
    path = os.path.join(s.out_dir, "summary.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="fewer SNRs / trackers (CI size)")
    ap.add_argument("--llm", help="real LLM for the tagger and aligner, e.g. hf:Qwen/Qwen3-8B@4bit")
    ap.add_argument("--methods", default=None, help="F0 trackers (default: fastyin,yin,pyin; quick: fastyin,yin)")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args(argv)
    sr = 16000
    methods = (args.methods.split(",") if args.methods else
               (["fastyin", "yin"] if args.quick else ["fastyin", "yin", "pyin"]))
    if "pyin" in methods:  # pay librosa's numba JIT outside the timed trials
        extract_prosody(0.1 * np.sin(np.arange(sr) * 0.05).astype(np.float32), sr, method="pyin")
    if "yin" in methods:
        extract_prosody(0.1 * np.sin(np.arange(sr) * 0.05).astype(np.float32), sr, method="yin")
    llm = get_llm(args.llm) if args.llm else None
    s = Suite(args)
    speech = C.speech_cases(sr, args.quick)
    run_speech(s, speech, methods)
    run_fusion(s, speech)
    run_dub(s, C.dub_cases(sr, args.quick))
    run_contour(s, C.contour_cases(sr))
    run_align(s, C.align_cases(), llm)
    run_sentences(s, C.sentence_mismatch_cases())
    run_ssml(s, C.ssml_cases())
    run_tagger(s, C.tagger_cases(), llm)
    run_reference(s, sr)
    path = write_summary(s)
    print(f"{len(s.results)} trials, {len(s.failures)} failures -> {path}")
    for f in s.failures:
        print(" -", f)


if __name__ == "__main__":
    main()
