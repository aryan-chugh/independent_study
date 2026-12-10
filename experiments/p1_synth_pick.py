"""P1 upgrade: duration-aware translation checked with the real TTS voice (synthesise and pick).

For every dubbed line of a prepared lecture (``segments.json`` from prepare_lecture.py):

1. **Candidates** - the existing translation plus short / normal / long budgeted variants and
   temperature samples from the LLM (cached in ``candidates.json``, so a rerun skips the LLM).
2. **Voice duration model** - fitted on the lines this voice has already spoken (the existing dub);
   its leave-one-out error is reported next to the generic syllable estimate.
3. **Shortlist** - the top ``--top`` candidates per line by fitted duration and chrF to the original.
4. **Synthesis** - every shortlisted candidate, the syllable-model pick, and the original line read at
   "slightly fast pace" are synthesised with Indic Parler-TTS in one batch (``tts_parler.py``).
5. **Pick** by measured duration and chrF.

Every variant is scored on *measured* durations, never predicted ones:

    unconstrained   the existing dub
    fast-desc       the existing line, Parler description asks for a slightly fast pace
    nbest-syllable  n-best reranked by the syllable estimate (the old Path C)
    nbest-fitted    n-best reranked by the fitted voice model (no synthesis in the loop)
    synth-pick      best measured candidate among the shortlist (TTS in the loop)

Metrics: share of lines within +-10% of the source span, mean |ratio - 1|, chrF to the original
translation, and the elasticity ladder's residual that the video still has to absorb.

    python experiments/p1_synth_pick.py --lecture /path/to/data/structural --llm hf:Qwen/Qwen3-8B@4bit \
        --out runs/p1_synth --log runs/p1_synth.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))

from isdub.core import bench  # noqa: E402
from isdub.core.text import chrf, estimate_duration  # noqa: E402
from isdub.p1_isochrony.duration_model import VoiceDurationModel, loo_report  # noqa: E402
from isdub.p1_isochrony.ladder import pauses_from_clip_words, run_ladder  # noqa: E402


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def fit_metrics(durs, targets, texts, refs, starts, ends, total, pauses=None, tol=0.10) -> dict:
    r = np.asarray(durs) / np.maximum(np.asarray(targets), 0.1)
    err = np.abs(r - 1)
    lad = run_ladder(starts, ends, durs, pauses, total_s=total).summary()
    return {"pct_within_10": round(100 * float(np.mean(err <= tol)), 1),
            "dur_err_mean": round(float(np.mean(err)), 4),
            "ratio_median": round(float(np.median(r)), 3),
            "pct_overflow": round(100 * float(np.mean(r > 1.0)), 1),
            "chrf_vs_orig": round(float(np.mean([chrf(t, o) for t, o in zip(texts, refs)])), 2),
            "ladder_video_s": lad["video_s"], "ladder_video_pct_runtime": lad["video_pct_runtime"],
            "ladder_pct_lines_need_video": lad["pct_lines_need_video"], "ladder_max_speed": lad["max_speed"]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lecture", required=True, help="prepared lecture dir (segments.json, dub_flat_*)")
    ap.add_argument("--llm", help="LLM spec for candidate generation (omit to reuse candidates.json)")
    ap.add_argument("--tgt", default="hi")
    ap.add_argument("--top", type=int, default=3, help="candidates per line sent to the TTS")
    ap.add_argument("--samples", type=int, default=2, help="temperature samples per line")
    ap.add_argument("--lam", type=float, default=0.5, help="weight of (1 - chrF/100) in the score")
    ap.add_argument("--max-lines", type=int, default=0)
    ap.add_argument("--out", default="runs/p1_synth")
    ap.add_argument("--log", default="runs/p1_synth.jsonl")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    L = args.lecture
    segs = load(os.path.join(L, "segments.json"))
    if args.max_lines:
        segs = segs[: args.max_lines]
    n = len(segs)
    src = [s["text"] for s in segs]
    orig = [s["translation"] for s in segs]
    starts = [s["start"] for s in segs]
    ends = [s["end"] for s in segs]
    targets = [s["meta"].get("target_s") or (s["end"] - s["start"]) for s in segs]
    dub0 = [s["meta"]["dubbed_duration"] for s in segs]
    total = ends[-1] + 1.0
    clips = load(os.path.join(L, "dub_flat_clips.json"))[:n]
    pauses0 = [pauses_from_clip_words(c["words"]) for c in clips]

    # 1. candidates (LLM), cached
    cpath = os.path.join(args.out, "candidates.json")
    cands = load(cpath) if os.path.exists(cpath) else {}
    if len(cands) < n:
        if not args.llm:
            raise SystemExit("candidates.json is incomplete; pass --llm")
        from isdub.core.llm import get_llm
        from isdub.p1_isochrony import DurationConstrainedTranslator

        mt = DurationConstrainedTranslator(get_llm(args.llm), tgt=args.tgt, n_samples=args.samples)
        for i in range(n):
            if str(i) in cands:
                continue
            pool, _ = mt.candidate_pool(src[i], targets[i], orig[i])
            cands[str(i)] = pool or [orig[i]]
            if i % 10 == 9:
                save(cpath, cands)
                print(f"[p1s] candidates {i + 1}/{n}", flush=True)
        save(cpath, cands)
        del mt
    _free_gpu()  # Parler runs next on the same 11 GB card
    from isdub.core.device import restart_for_gpu_child

    restart_for_gpu_child()  # candidates are on disk; the fresh run reaches Parler with no CUDA context

    # 2. voice duration model on the existing dub
    loo = loo_report(orig, dub0, args.tgt)
    model = VoiceDurationModel.fit(orig, dub0, args.tgt)
    print(f"[p1s] duration model LOO: {loo}  coef={np.round(model.coef, 4).tolist()}")

    def score(text, dur, i):
        return abs(dur / max(targets[i], 0.1) - 1) + args.lam * (1 - chrf(text, orig[i]) / 100)

    pick_syl, pick_fit, shortlist = [], [], []
    for i in range(n):
        pool = cands[str(i)]
        pick_syl.append(min(pool, key=lambda t: score(t, estimate_duration(t, args.tgt), i)))
        ranked = sorted(pool, key=lambda t: score(t, model(t), i))
        pick_fit.append(ranked[0])
        shortlist.append(ranked[: args.top])

    # 3. synthesise everything that needs measuring, in one Parler batch
    jobs_file = os.path.join(L, "dub_flat_jobs.json")
    if os.path.exists(jobs_file):
        desc = load(jobs_file)[0]["description"]  # exactly the voice of the existing dub
    else:
        from isdub.p3_prosody.path_b_semantic import SentenceStyle, SpeakerProfile, render_description

        desc = render_description(SentenceStyle("neutral", 0.1), SpeakerProfile(gender="male", name="Rohit"))
    fast_desc = desc.replace("moderate pace", "slightly fast pace")
    if fast_desc == desc:
        print("[p1s] warning: no 'moderate pace' in the description; fast-desc equals the original voice")
    clip_dir = os.path.join(args.out, "clips")
    os.makedirs(clip_dir, exist_ok=True)

    def path_for(text, d):
        h = hashlib.sha1((d + "\x00" + text).encode("utf-8")).hexdigest()[:16]
        return os.path.join(clip_dir, f"{h}.wav")

    jobs = {}
    for i in range(n):
        for t in set(shortlist[i]) | {pick_syl[i]}:
            jobs[path_for(t, desc)] = {"text": t, "description": desc, "out": path_for(t, desc)}
        jobs[path_for(orig[i], fast_desc)] = {"text": orig[i], "description": fast_desc, "out": path_for(orig[i], fast_desc)}
    todo = [j for j in jobs.values() if not os.path.exists(j["out"])]
    print(f"[p1s] {len(jobs)} clips, {len(todo)} to synthesise", flush=True)
    if todo:
        tts_py = os.environ.get("ISDUB_TTS_PY")
        if not tts_py:
            raise SystemExit("ISDUB_TTS_PY is not set: Parler venv missing, cannot measure durations")
        jp = os.path.join(args.out, "tts_jobs.json")
        save(jp, todo)
        subprocess.run([tts_py, os.path.join(HERE, "ada", "tts_parler.py"), jp], check=True)
        sys.path.insert(0, os.path.join(HERE, "ada"))
        from prepare_lecture import trim_silence  # same trimming as the production dub

        from isdub.core.audio import load_audio, save_audio
        for j in todo:
            y, sr = load_audio(j["out"], sr=None)
            save_audio(j["out"], trim_silence(y, sr), sr)
    import soundfile as sf

    def measured(text, d=desc):
        return float(sf.info(path_for(text, d)).duration)

    # 4. pick by measured duration
    pick_tts = [min(shortlist[i], key=lambda t: score(t, measured(t), i)) for i in range(n)]

    variants = {
        "unconstrained": (orig, dub0, pauses0),
        "fast-desc": (orig, [measured(orig[i], fast_desc) for i in range(n)], None),
        "nbest-syllable": (pick_syl, [measured(t) for t in pick_syl], None),
        "nbest-fitted": (pick_fit, [measured(t) for t in pick_fit], None),
        "synth-pick": (pick_tts, [measured(t) for t in pick_tts], None),
    }
    results = []
    for name, (texts, durs, pz) in variants.items():
        _, r = bench.run_trial("p1", "C-tts", lambda: None,
                               lambda _o, texts=texts, durs=durs, pz=pz: {
                                   **fit_metrics(durs, targets, texts, orig, starts, ends, total, pz), **loo},
                               variant=name, params={"lecture": os.path.basename(L.rstrip("/")), "top": args.top,
                                                     "lam": args.lam}, log_path=args.log)
        results.append(r)
    save(os.path.join(args.out, "picks.json"),
         [{"src": src[i], "orig": orig[i], "synth_pick": pick_tts[i], "target_s": targets[i],
           "orig_s": dub0[i], "pick_s": measured(pick_tts[i])} for i in range(n)])
    print(bench.markdown_table(results, ["pct_within_10", "dur_err_mean", "ratio_median", "pct_overflow",
                                         "chrf_vs_orig", "ladder_video_s", "ladder_video_pct_runtime"]))
    return results


def _free_gpu():
    import gc

    try:
        from isdub.core.llm import HFLocalLLM

        HFLocalLLM.unload_all()
    except (ImportError, AttributeError):
        pass
    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except ImportError:
        pass


if __name__ == "__main__":
    main()
