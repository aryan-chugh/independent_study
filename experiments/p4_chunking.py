"""P4 chunking benchmark: production sentence-greedy vs naive cuts vs Path A (parser+DP) vs Path B (causal LM).

Synthetic smoke run (bundled 7-minute lecture with simulated timing and ASR punctuation noise):
    python experiments/p4_chunking.py --synthetic
    python experiments/p4_chunking.py --synthetic --seeds 0 1 2 --lm HuggingFaceTB/SmolLM2-135M

Real lecture (faster-whisper word timestamps; gold = the ASR's own punctuation unless --gold-words is given):
    python experiments/p4_chunking.py --words lecture_words.json --audio lecture.wav \
        --gold-words corrected_words.json --llm gemini:gemini-2.5-flash

``--llm`` adds a downstream check: chunks are translated and compared (chrF) with
sentence-by-sentence translation, i.e. how much translation quality the cuts cost.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from isdub.core import bench  # noqa: E402
from isdub.core.text import chrf  # noqa: E402
from isdub.core.types import load_words_json  # noqa: E402
from isdub.p4_chunking import (  # noqa: E402
    CausalBoundaryLM,
    fuse_with_pauses,
    HybridConfig,
    fixed_interval,
    heuristic_boundary_probs,
    hybrid_chunk,
    lm_dp_chunk,
    sentence_greedy,
    silence_greedy,
    syntax_features,
    threshold_chunk,
    to_segments,
)
from isdub.p4_chunking import metrics as M  # noqa: E402
from isdub.p4_chunking.common import load_spacy, sentence_ends  # noqa: E402
from isdub.p4_chunking.path_a_hybrid import confirm_pauses_with_vad  # noqa: E402
from isdub.p4_chunking.path_b_causal import detected_ends  # noqa: E402
from isdub.p4_chunking.synthetic import synthesize  # noqa: E402


def main(argv: list[str] | None = None) -> list[bench.TrialResult]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0], help="synthetic lectures to generate")
    ap.add_argument("--words", help="word-timestamp JSON (faster-whisper / whisper-timestamped / flat list)")
    ap.add_argument("--gold-words", help="same words with corrected punctuation, for gold sentence ends")
    ap.add_argument("--audio", help="audio for VAD-confirmed pauses in Path A")
    ap.add_argument("--lm", default="distilgpt2", help="causal LM for Path B ('none' to skip)")
    ap.add_argument("--sat", default="sat-3l-sm",
                    help="Segment-any-Text model for Path C, e.g. sat-12l-sm ('none' to skip)")
    ap.add_argument("--theta", type=float, default=0.15, help="Path B threshold decoder")
    ap.add_argument("--target", type=float, default=30.0)
    ap.add_argument("--min-dur", type=float, default=8.0)
    ap.add_argument("--max-dur", type=float, default=45.0)
    ap.add_argument("--llm", help="LLM for downstream translation check, e.g. gemini:gemini-2.5-flash")
    ap.add_argument("--out", default="runs/p4")
    ap.add_argument("--log", default="runs/p4.jsonl")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)

    lectures = []
    if args.synthetic or not args.words:
        for seed in args.seeds:
            lec = synthesize(seed=seed)
            lectures.append((f"synthetic-seed{seed}", lec.asr_words, lec.gold_words, lec.gold_ends))
    else:
        asr = load_words_json(args.words)
        gold = load_words_json(args.gold_words) if args.gold_words else asr
        if len(gold) != len(asr):
            raise SystemExit("--gold-words must contain the same words as --words")
        lectures.append((os.path.basename(args.words), asr, gold, sentence_ends(gold)))

    load_spacy()("warm up")
    lm = None
    if args.lm != "none":
        try:
            t0 = time.perf_counter()
            lm = CausalBoundaryLM(args.lm)
            print(f"loaded {args.lm} in {time.perf_counter() - t0:.1f} s")
        except Exception as e:  # noqa: BLE001 - offline / missing deps: run the fallback only
            print(f"[p4] could not load {args.lm} ({type(e).__name__}: {e}); Path B runs with the heuristic only")
    sat = None
    if args.sat != "none":
        try:
            from isdub.p4_chunking import SaTBoundary

            t0 = time.perf_counter()
            sat = SaTBoundary(args.sat, device="cuda" if _cuda() else "cpu")
            print(f"loaded {args.sat} in {time.perf_counter() - t0:.1f} s")
        except Exception as e:  # noqa: BLE001
            print(f"[p4] could not load SaT {args.sat} ({type(e).__name__}: {e}); Path C skipped")
    translator = None
    if args.llm:
        from isdub.core.llm import LLMTranslator, get_llm

        translator = LLMTranslator(get_llm(args.llm))

    cfg_kw = dict(target=args.target, min_dur=args.min_dur, max_dur=args.max_dur)
    results: list[bench.TrialResult] = []
    for name, words, gold_words, gold_ends in lectures:
        gold_cross = syntax_features(gold_words).crossing
        pauses = None
        if args.audio:
            from isdub.core.audio import load_audio, vad

            y, sr = load_audio(args.audio, sr=16000)
            pauses = confirm_pauses_with_vad(words, vad(y, sr))
        sent_refs: dict[int, str] = {}

        def run(path: str, variant: str, fn, params: dict | None = None, det: tuple[str, float] | None = None):
            def evaluate(out):
                bounds, info = out
                m = M.evaluate(words, bounds, gold_ends, gold_cross, target=args.target)
                m.update({k: v for k, v in info.items() if isinstance(v, (int, float))})
                if det and det[0] in info_store:
                    m.update(M.detection_prf(detected_ends(info_store[det[0]], det[1]), gold_ends))
                if translator is not None:
                    m["downstream_chrf"] = round(downstream(words, gold_words, gold_ends, bounds, translator,
                                                            sent_refs), 2)
                return m

            out, r = bench.run_trial("p4", path, fn, evaluate, variant=variant,
                                     params={"lecture": name, **(params or {})}, log_path=args.log)
            results.append(r)
            if out is not None:
                segs = [s.to_dict() | {"words": []} for s in to_segments(words, out[0])]
                fname = f"{name}_{path}_{variant}.json".replace("/", "_")
                with open(os.path.join(args.out, fname), "w", encoding="utf-8") as f:
                    json.dump(segs, f, ensure_ascii=False, indent=1)

        info_store: dict[str, object] = {}

        run("baseline", "sentence-greedy", lambda: (sentence_greedy(words, args.target, args.max_dur), {}))
        run("baseline", "fixed-30s", lambda: (fixed_interval(words, args.target), {}))
        run("baseline", "silence-greedy", lambda: (silence_greedy(words, args.target), {}))

        for variant, cfg in [("parser+dp", HybridConfig(**cfg_kw)),
                             ("parser+dp-strict", HybridConfig(strict=True, **cfg_kw)),
                             ("parser+dp-nopunct", HybridConfig(strip_punct=True, **cfg_kw))]:
            run("A", variant + ("+vad" if pauses is not None else ""),
                lambda cfg=cfg: hybrid_chunk(words, cfg, pauses=pauses), cfg.__dict__)

        def heur():
            p = heuristic_boundary_probs(words)
            info_store["heur"] = p
            return p

        run("B", "heuristic-threshold",
            lambda: (threshold_chunk(words, heur(), theta=0.5, min_dur=20.0, max_dur=args.max_dur), {}),
            {"theta": 0.5}, det=("heur", 0.5))
        run("B", "heuristic+dp", lambda: (lm_dp_chunk(words, heur(), **cfg_kw), {}), det=("heur", 0.5))
        if lm is not None:
            def lm_probs():
                p = lm.boundary_probs([w.text for w in words])
                info_store["lm"] = p
                return p

            run("B", f"{args.lm}-threshold",
                lambda: (threshold_chunk(words, lm_probs(), theta=args.theta, min_dur=20.0, max_dur=args.max_dur), {}),
                {"theta": args.theta, "lm": args.lm}, det=("lm", args.theta))
            run("B", f"{args.lm}+dp", lambda: (lm_dp_chunk(words, lm_probs(), **cfg_kw), {}),
                {"lm": args.lm}, det=("lm", args.theta))

            def fused():
                p = fuse_with_pauses(lm_probs(), words)
                info_store["fused"] = p
                return p

            run("B", f"{args.lm}xpause+dp", lambda: (lm_dp_chunk(words, fused(), **cfg_kw), {}),
                {"lm": args.lm, "fusion": "logit + 3*pause"}, det=("fused", 0.5))

        if sat is not None:
            # Two inputs: the ASR's own punctuation, and the same words stripped (punctuation-free ASR).
            for strip in (True, False):
                tag = "nopunct" if strip else "punct"

                def sat_probs(strip=strip, tag=tag):
                    sat.strip_punct = strip
                    p = sat.boundary_probs([w.text for w in words])
                    info_store[f"sat-{tag}"] = p
                    return p

                run("C", f"{args.sat}-{tag}+dp", lambda f=sat_probs: (lm_dp_chunk(words, f(), **cfg_kw), {}),
                    {"sat": args.sat, "input": tag}, det=(f"sat-{tag}", 0.5))

                def sat_fused(f=sat_probs, tag=tag):
                    p = fuse_with_pauses(f(), words)
                    info_store[f"satx-{tag}"] = p
                    return p

                run("C", f"{args.sat}-{tag}xpause+dp", lambda f=sat_fused: (lm_dp_chunk(words, f(), **cfg_kw), {}),
                    {"sat": args.sat, "input": tag, "fusion": "logit + 3*pause"}, det=(f"satx-{tag}", 0.5))

    print(bench.markdown_table(results, ["clean_cut_rate", "mid_clause_split_rate", "dur_mean", "dur_std",
                                         "pct_in_band", "det_f1", "downstream_chrf"]))
    return results


def _cuda() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


def downstream(words, gold_words, gold_ends, bounds, translator, cache: dict[int, str]) -> float:
    """chrF of chunk-wise translation against sentence-wise translation of the same lecture."""
    sents, s = [], 0
    for e in gold_ends:
        sents.append(" ".join(w.text for w in gold_words[s : e + 1]))
        s = e + 1
    for i, sent in enumerate(sents):
        if i not in cache:
            cache[i] = translator.translate(sent)
    ref = " ".join(cache[i] for i in range(len(sents)))
    hyp = " ".join(translator.translate(seg.text) for seg in to_segments(words, bounds))
    return chrf(hyp, ref)


if __name__ == "__main__":
    main()
