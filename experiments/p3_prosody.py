"""P3 benchmark: prosody & pedagogical emphasis transfer.

Synthetic (no data, no API keys):
    python experiments/p3_prosody.py --synthetic

Real lecture:
    python experiments/p3_prosody.py --audio lecture.wav --words words.json \
        --translations hi.txt --llm gemini:gemini-2.5-flash \
        [--tts-audio dub.wav --tts-words dub_words.json] [--clone]

``words.json`` holds punctuated word timestamps (faster-whisper format is fine);
``hi.txt`` has one translation per source sentence, in order.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np  # noqa: E402

from isdub.core import bench  # noqa: E402
from isdub.core.audio import load_audio, save_audio  # noqa: E402
from isdub.core.llm import ScriptedLLM, get_llm  # noqa: E402
from isdub.core.types import load_words_json  # noqa: E402
from isdub.p3_prosody import (  # noqa: E402
    LLMAligner,
    SemanticProsodyTagger,
    SSMLConfig,
    analyse,
    available_backends,
    build_ssml,
    evaluate_dub,
    extract_prosody,
    fuse,
    render_description,
    render_ssml,
    render_tags,
    rule_style,
    select_reference,
    selection_scores,
    word_prosody,
)
from isdub.p3_prosody.analysis import clean_token, group_sentences  # noqa: E402
from isdub.p3_prosody.path_b_semantic import styles_to_json  # noqa: E402
from isdub.p3_prosody.synthetic import CANNED_STYLES, LEXICON, make_synthetic  # noqa: E402

PROBLEM = "p3"


def _write(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _alignment_accuracy(plans, gold_tgt: list[list[int]] | None) -> float | None:
    if gold_tgt is None:
        return None
    hit = total = 0
    for plan, gold in zip(plans, gold_tgt):
        got = {m.tgt_index for m in plan.marks}
        hit += len(got & set(gold))
        total += len(gold)
    return hit / total if total else None


def run(args: argparse.Namespace) -> list[bench.TrialResult]:
    out_dir = os.path.join(args.out, PROBLEM)
    log = os.path.join(args.out, f"{PROBLEM}.jsonl")
    results: list[bench.TrialResult] = []
    gold_words = gold_tgt = gold_styles = None
    dubs: dict[str, tuple[np.ndarray, list, list | None]] = {}

    if args.synthetic:
        syn = make_synthetic(seed=args.seed)
        y, sr, words = syn.source.y, syn.sr, syn.source.words
        translations = syn.translations
        gold_words = set(syn.source.emph_global)
        gold_tgt = [s.tgt_emph for s in syn.sentences]
        gold_styles = [s.style for s in syn.sentences]
        llm = ScriptedLLM(lambda p, s: json.dumps(CANNED_STYLES) if "delivery style" in p
                          else json.dumps({"extremely": 2, "decreases": 8}))
        dubs = {"flat-tts": (syn.flat.y, syn.flat.words, syn.flat.emph_global),
                "expressive-tts": (syn.expressive.y, syn.expressive.words, syn.expressive.emph_global)}
        save_audio(os.path.join(out_dir, "synthetic_source.wav"), y, sr)
        lexicon = LEXICON
    else:
        y, sr = load_audio(args.audio, sr=16000)
        words = load_words_json(args.words)
        with open(args.translations, encoding="utf-8") as f:
            translations = [ln.strip() for ln in f if ln.strip()]
        llm = get_llm(args.llm) if args.llm else None
        lexicon = json.load(open(args.lexicon, encoding="utf-8")) if args.lexicon else None
        for k, path in enumerate(args.tts_audio or []):
            dw = load_words_json(args.tts_words[k]) if args.tts_words and k < len(args.tts_words) else None
            dubs[os.path.basename(path)] = (load_audio(path, sr=16000)[0], dw, None)
    n_sent = len(group_sentences(words))
    if len(translations) != n_sent:
        raise SystemExit(f"{n_sent} source sentences but {len(translations)} translations")

    if args.f0 in ("pyin", "yin"):
        # Pay librosa's one-off numba JIT warm-up outside the timed trial.
        extract_prosody(np.zeros(sr // 2, np.float32) + 1e-3, sr, method=args.f0)

    # Shared acoustic analysis (also a trial: it is Path A's main cost).
    (track, sents, base), r = bench.run_trial(
        PROBLEM, "A", lambda: analyse(y, sr, words, method=args.f0), variant=f"analysis[{args.f0}]",
        evaluate=lambda o: {
            "n_sentences": len(o[1]),
            "audio_s": len(y) / sr,
            **({f"emph_sel_{k}": v for k, v in selection_scores(
                {w.index for s in o[1] for w in s.emphasised}, gold_words).items()} if gold_words else {}),
        },
        log_path=log)
    results.append(r)
    src_sentences = [s.text for s in sents]

    # ---- Path A: acoustic -> SSML, three alignment strategies
    variants = [("ssml[retained+position]", {}), ("ssml[+lexicon]", {"lexicon": lexicon})]
    if llm is not None:
        variants.append(("ssml[+llm-aligner]", {"aligner": LLMAligner(llm)}))
    for name, kw in variants:
        if "lexicon" in kw and not kw["lexicon"]:
            continue
        cfg = SSMLConfig(dialect=args.dialect)
        res, r = bench.run_trial(
            PROBLEM, "A", lambda kw=kw, cfg=cfg: build_ssml(sents, translations, base, cfg, **kw), variant=name,
            evaluate=lambda o: {"ssml_valid": o.valid, "n_marks": sum(len(p.marks) for p in o.plans),
                                **({"align_acc": _alignment_accuracy(o.plans, gold_tgt)} if gold_tgt else {})},
            log_path=log)
        results.append(r)
        if res is not None:
            _write(os.path.join(out_dir, f"pathA_{name.split('[')[1].rstrip(']').replace('+', '')}.ssml"), res.ssml)

    # ---- Path B: semantic labels
    def eval_styles(styles):
        m: dict = {"n": len(styles)}
        if gold_styles:
            m["style_acc"] = float(np.mean([s.style == g for s, g in zip(styles, gold_styles)]))
        if gold_words:
            gold_tok = {clean_token(words[i].text) for i in gold_words}
            got = {clean_token(t) for s in styles for w in s.emphasis_words for t in w.split()}
            m["emph_word_recall"] = len(got & gold_tok) / len(gold_tok)
            m["emph_word_precision"] = len(got & gold_tok) / len(got) if got else 0.0
        return m

    b_variants = [("rules", lambda: [rule_style(s) for s in src_sentences])]
    if llm is not None:
        tagger = SemanticProsodyTagger(llm, batch_size=args.batch)
        b_variants.append(("llm", lambda: tagger.classify(src_sentences)))
        b_variants.append(("fusion", lambda: [fuse(a, s, base) for a, s in zip(sents, tagger.classify(src_sentences))]))
    for name, fn in b_variants:
        styles, r = bench.run_trial(PROBLEM, "B", fn, eval_styles, variant=name, log_path=log)
        results.append(r)
        if styles:
            _write(os.path.join(out_dir, f"pathB_{name}_styles.json"), styles_to_json(styles))
            _write(os.path.join(out_dir, f"pathB_{name}_tags.txt"),
                   "\n".join(render_tags(t, s) for t, s in zip(translations, styles)))
            _write(os.path.join(out_dir, f"pathB_{name}_parler.txt"),
                   "\n".join(render_description(s) for s in styles))
            _write(os.path.join(out_dir, f"pathB_{name}.ssml"),
                   render_ssml(src_sentences, translations, styles, SSMLConfig(dialect=args.dialect)))

    # ---- Path C: reference selection (+ cloning when installed and asked for)
    ref, r = bench.run_trial(
        PROBLEM, "C", lambda: select_reference(y, sr, track=track, min_s=args.ref_min, max_s=args.ref_max),
        lambda o: {"ref_start": o.start, "ref_dur": o.duration, "ref_pitch_std_st": o.pitch_std_st,
                   "ref_voiced_frac": o.voiced_frac},
        variant="reference-selection", log_path=log)
    results.append(r)
    ref_path = os.path.join(out_dir, "reference.wav")
    if ref is not None:
        save_audio(ref_path, y[int(ref.start * sr): int(ref.end * sr)], sr)
    backends = available_backends()
    if args.clone:
        if not backends["xtts"]:
            print("[p3] Path C cloning skipped: XTTS not installed (pip install coqui-tts)")
        else:
            from isdub.p3_prosody.path_c_cloning import XTTSCloner

            def clone():
                c = XTTSCloner()
                paths = []
                for k, t in enumerate(translations):
                    paths.append(c.synthesize(t, ref_path, os.path.join(out_dir, f"xtts_{k:03d}.wav")))
                return paths

            paths, r = bench.run_trial(PROBLEM, "C", clone, lambda o: {"n_files": len(o)}, variant="xtts-v2",
                                       log_path=log, track_memory=False)
            results.append(r)
            if paths:
                parts = [load_audio(p, sr=16000)[0] for p in paths]
                dubs["xtts-v2"] = (np.concatenate(parts), None, None)

    # ---- Evaluate dubbed audio (synthetic flat vs expressive, or user/XTTS dubs)
    for name, (dy, dwords, demph) in dubs.items():
        def ev(_o, dy=dy, dwords=dwords, demph=demph):
            dtrack = extract_prosody(dy, sr, method=args.f0)
            pairs = None
            dwp = None
            if dwords:
                dwp = word_prosody(dtrack, dwords)
                dgroups = group_sentences(dwords)
                if len(dgroups) == len(sents):
                    pairs = [((s.start, s.end), (dwords[g[0]].start, dwords[g[-1]].end)) for s, g in zip(sents, dgroups)]
            return evaluate_dub(track, dtrack, pairs, dub_words=dwp, expected_emphasis=demph)

        _, r = bench.run_trial(PROBLEM, "eval", lambda: None, ev, variant=name, log_path=log)
        results.append(r)
    return results


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true", help="generate inputs; no data or API keys needed")
    ap.add_argument("--audio", help="source lecture audio/video")
    ap.add_argument("--words", help="punctuated word timestamps JSON")
    ap.add_argument("--translations", help="one translation per source sentence")
    ap.add_argument("--lexicon", help="optional JSON {english_word: [target variants]}")
    ap.add_argument("--llm", help="LLM spec for Path B and the aligner, e.g. gemini:gemini-2.5-flash")
    ap.add_argument("--tts-audio", nargs="*", help="dubbed audio file(s) to evaluate")
    ap.add_argument("--tts-words", nargs="*", help="word timestamps for each --tts-audio (optional)")
    ap.add_argument("--clone", action="store_true", help="run XTTS-v2 cloning (Path C) if installed")
    ap.add_argument("--f0", default="pyin", choices=["pyin", "yin", "fastyin"])
    ap.add_argument("--dialect", default="google", choices=["google", "azure"])
    ap.add_argument("--batch", type=int, default=8, help="sentences per LLM call (Path B)")
    ap.add_argument("--ref-min", type=float, default=6.0)
    ap.add_argument("--ref-max", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs")
    args = ap.parse_args(argv)
    if args.synthetic:
        args.ref_min, args.ref_max = min(args.ref_min, 3.0), min(args.ref_max, 4.0)
    elif not (args.audio and args.words and args.translations):
        ap.error("give --synthetic or all of --audio, --words, --translations")
    results = run(args)
    print(bench.markdown_table(results))


if __name__ == "__main__":
    main()
