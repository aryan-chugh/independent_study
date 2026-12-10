"""P3 upgrade: word-level emphasis transfer, realised with Indic Parler-TTS sub-utterances.

On a prepared lecture (audio.wav, words.json, translations.txt, dub_flat/ from prepare_lecture.py):

1. Detect emphasised words in the lecturer's English (F0 peak, loudness, lengthening, pause: ``analyse``).
2. Project them onto the Hindi words (position/lexicon aligner, or the LLM aligner with ``--llm``).
3. Split each Hindi sentence at the emphasised words; synthesise every chunk twice:
   ``split-emph`` (emphasised chunks get a high-pitch, emphatic, slower description) and
   ``split-flat`` (all chunks neutral: the control for splitting artefacts).
4. Measure on the dub audio, against the projected targets, for split-emph, split-flat and the
   existing whole-sentence flat dub (``whole-flat``):
   * emphasis recall / precision: dub words whose fused emphasis z-score is >= 0.5
     (same detector as on the source; word timings inside a chunk are syllable-proportional)
   * chunk contrast: emphasised chunk minus the rest, in F0 (st, 90th pct), energy (dB) and time per syllable.
5. Write ``listening/`` with the three versions of up to ``--listen`` sentences and a manifest for an
   A/B test (which version stresses the highlighted word?), since automatic scores are only proxies.

    python experiments/p3_emphasis.py --lecture /path/to/data/structural --out runs/p3_emph --log runs/p3_emph.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
sys.path.insert(0, os.path.join(HERE, "ada"))

from isdub.core import bench  # noqa: E402
from isdub.core.audio import load_audio, save_audio  # noqa: E402
from isdub.core.types import load_words_json  # noqa: E402
from isdub.p3_prosody.analysis import analyse, extract_prosody, word_prosody  # noqa: E402
from isdub.p3_prosody.emphasis_tts import approx_words, assemble, chunk_contrast, descriptions, split_for_emphasis  # noqa: E402
from isdub.p3_prosody.metrics import emphasis_recall  # noqa: E402
from isdub.p3_prosody.path_a_ssml import build_ssml, clean_target  # noqa: E402
from isdub.p3_prosody.path_b_semantic import SpeakerProfile  # noqa: E402

SR = 16000


def trim(y, sr):
    from prepare_lecture import trim_silence  # same trimming as the production dub

    return trim_silence(y, sr)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lecture", required=True)
    ap.add_argument("--llm", help="LLM spec for the emphasis aligner (default: position/lexicon aligner)")
    ap.add_argument("--max-sentences", type=int, default=40)
    ap.add_argument("--listen", type=int, default=12, help="sentences exported for a listening test")
    ap.add_argument("--f0", default="pyin", help="F0 method for the dub analysis: pyin | yin | fastyin")
    ap.add_argument("--speaker", default="Rohit")
    ap.add_argument("--gender", default="male")
    ap.add_argument("--out", default="runs/p3_emph")
    ap.add_argument("--log", default="runs/p3_emph.jsonl")
    args = ap.parse_args(argv)
    L = args.lecture
    os.makedirs(args.out, exist_ok=True)

    y, sr = load_audio(os.path.join(L, "audio.wav"), sr=SR)
    words = load_words_json(os.path.join(L, "words.json"))
    with open(os.path.join(L, "translations.txt"), encoding="utf-8") as f:
        trans = [ln.strip() for ln in f if ln.strip()]
    _, sents, base = analyse(y, sr, words)
    if len(sents) != len(trans):
        raise SystemExit(f"{len(sents)} analysed sentences but {len(trans)} translations")
    aligner = None
    if args.llm:
        from isdub.core.llm import get_llm
        from isdub.p3_prosody.path_a_ssml import LLMAligner

        aligner = LLMAligner(get_llm(args.llm))
    plans = build_ssml(sents, trans, base, aligner=aligner).plans
    pick = [k for k, p in enumerate(plans) if p.marks and 4 <= len(clean_target(trans[k]).split()) <= 30]
    pick = pick[: args.max_sentences]
    print(f"[p3e] {sum(bool(p.marks) for p in plans)}/{len(plans)} sentences have projected emphasis; using {len(pick)}")
    if not pick:
        raise SystemExit("no sentence with projected emphasis")

    base_desc, emph_desc = descriptions(SpeakerProfile(gender=args.gender, name=args.speaker or None))
    clip_dir = os.path.join(args.out, "clips")
    plan = {}
    jobs = []
    for k in pick:
        targets = sorted({m.tgt_index for m in plans[k].marks})
        chunks = split_for_emphasis(trans[k], set(targets))
        plan[k] = (targets, chunks)
        for var in ("flat", "emph"):
            for ci, ch in enumerate(chunks):
                out = os.path.join(clip_dir, var, f"{k:04d}_{ci:02d}.wav")
                desc = emph_desc if var == "emph" and ch.emphasised else base_desc
                if not os.path.exists(out):
                    jobs.append({"text": ch.text, "description": desc, "out": out})
    print(f"[p3e] {len(jobs)} chunks to synthesise", flush=True)
    if jobs:
        tts_py = os.environ.get("ISDUB_TTS_PY")
        if not tts_py:
            raise SystemExit("ISDUB_TTS_PY is not set: Parler venv missing")
        from isdub.core.device import cuda_context_open

        if cuda_context_open():  # exclusive-process GPUs: the child would fall back to the CPU (job 75900)
            print("[p3e] warning: this process holds the GPU (LLM aligner); Parler will run on the CPU", flush=True)
        jp = os.path.join(args.out, "tts_jobs.json")
        with open(jp, "w", encoding="utf-8") as f:
            json.dump(jobs, f, ensure_ascii=False)
        subprocess.run([tts_py, os.path.join(HERE, "ada", "tts_parler.py"), jp], check=True)

    def sentence_audio(var, k):
        targets, chunks = plan[k]
        if var == "whole-flat":
            a = trim(load_audio(os.path.join(L, "dub_flat", f"{k:04d}.wav"), sr=SR)[0], SR)
            syl = np.array([max(1, len(c.text)) for c in chunks], float)  # chunk share by characters
            edges = np.concatenate([[0], np.cumsum(syl) / syl.sum()]) * len(a) / SR
            return a, list(zip(edges[:-1], edges[1:]))
        clips = [trim(load_audio(os.path.join(clip_dir, var.split("-")[1], f"{k:04d}_{ci:02d}.wav"), sr=SR)[0], SR)
                 for ci in range(len(chunks))]
        return assemble(clips, SR)

    rows = {}
    for var in ("whole-flat", "split-flat", "split-emph"):
        per = []
        for k in pick:
            targets, chunks = plan[k]
            try:
                audio, spans = sentence_audio(var, k)
            except FileNotFoundError:
                continue
            tr = extract_prosody(audio, SR, method=args.f0)
            toks = clean_target(trans[k]).split()
            wp = word_prosody(tr, approx_words(chunks, spans, toks))
            flagged = {w.index for w in wp if w.emphasis >= 0.5}
            per.append({"k": k, "recall": emphasis_recall(wp, targets, 0.5),
                        "precision": len(flagged & set(targets)) / len(flagged) if flagged else float("nan"),
                        "dur_s": len(audio) / SR, **chunk_contrast(tr, chunks, spans)})
            if pick.index(k) < args.listen:
                ld = os.path.join(args.out, "listening")
                os.makedirs(ld, exist_ok=True)
                save_audio(os.path.join(ld, f"{k:04d}_{var}.wav"), audio, SR)
        rows[var] = per

    def agg(per, key):
        v = np.array([p[key] for p in per if key in p and np.isfinite(p[key])], float)
        return round(float(v.mean()), 4) if v.size else float("nan")

    results = []
    for var, per in rows.items():
        _, r = bench.run_trial("p3", "emphasis", lambda: per, lambda p: {
            "n": len(p), **{k: agg(p, k) for k in ("recall", "precision", "f0_contrast_st", "energy_contrast_db",
                                                    "syl_time_ratio", "dur_s")}},
            variant=var, params={"lecture": os.path.basename(L.rstrip("/")), "aligner": "llm" if args.llm else "position"},
            log_path=args.log)
        results.append(r)

    manifest = []
    for k in pick[: args.listen]:
        targets, chunks = plan[k]
        toks = clean_target(trans[k]).split()
        manifest.append({"id": k, "english": sents[k].text, "hindi": trans[k],
                         "emphasised_en": [w.text for w in sents[k].emphasised],
                         "emphasised_hi": [toks[i] for i in targets],
                         "files": {v: f"{k:04d}_{v}.wav" for v in rows}})
    with open(os.path.join(args.out, "listening", "manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"question": "Which version stresses the highlighted Hindi word most naturally? Rate each 1-5 "
                               "for naturalness. Versions are shown in random order.", "items": manifest},
                  f, ensure_ascii=False, indent=1)
    print(bench.markdown_table(results, ["n", "recall", "precision", "f0_contrast_st", "energy_contrast_db",
                                         "syl_time_ratio", "dur_s"]))
    return results


if __name__ == "__main__":
    main()
