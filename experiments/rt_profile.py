"""Could the pipeline dub a lecture live? Per-stage speed on one CPU node.

    python experiments/rt_profile.py --video cut.mp4 --video-offset 190 --sentences sentences.json \
        --lecture-audio audio.wav --out runs/rt_profile

Each stage of the demo pipeline is timed on the same 40-second Structural Analysis window (sentences 36-42) the
demo uses. Speed is reported as the real-time factor (RTF): processing seconds per second of lecture. A stage
with RTF below 1 keeps up with the lecture on its own; stages that run one after another add up.

Stages: speech recognition (faster-whisper small / medium / large-v3, int8 on CPU), translation (NLLB-200 600M),
the voice (MMS-TTS Hindi), the P1 timing plan (one LP; also on a lecture-length problem), the P6 room estimate,
and the P5 slide rewrite (OCR, erasing, shaped rendering) per slide change.

Declared before the run: H: with a small or medium ASR model, the summed RTF of all stages is below 1 on one CPU
node, so a dub could run live with a delay of a few sentences; large-v3 alone may not keep up.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SR = 16000


def timed(fn, *a, **k):
    t = time.perf_counter()
    out = fn(*a, **k)
    return out, time.perf_counter() - t


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--video-offset", type=float, default=190.0)
    ap.add_argument("--sentences", required=True)
    ap.add_argument("--lecture-audio", required=True)
    ap.add_argument("--first", type=int, default=36)
    ap.add_argument("--last", type=int, default=42)
    ap.add_argument("--asr", default="small,medium,large-v3")
    ap.add_argument("--fonts", default=os.path.expanduser("~/isdub_data/fonts"))
    ap.add_argument("--out", default="runs/rt_profile")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    import soundfile as sf

    import demo_dub as D

    S = json.load(open(args.sentences, encoding="utf-8"))
    win = S[args.first: args.last + 1]
    W0, W1 = win[0]["start"] - 0.25, win[-1]["end"] + 0.6
    span = W1 - W0
    lec, lsr = sf.read(args.lecture_audio, dtype="float32")
    if lec.ndim > 1:
        lec = lec.mean(1)
    if lsr != SR:
        import librosa
        lec = librosa.resample(lec, orig_sr=lsr, target_sr=SR)
    clip = lec[int(W0 * SR): int(W1 * SR)]
    rep = {"window_s": round(span, 2), "cpu_threads": os.environ.get("OMP_NUM_THREADS"), "stages": {}}

    def add(name, secs, note="", load_s=None):
        rep["stages"][name] = {"seconds": round(secs, 2), "rtf": round(secs / span, 3), "note": note,
                               **({"model_load_s": round(load_s, 1)} if load_s is not None else {})}
        print(f"[rt] {name}: {secs:.2f} s for {span:.1f} s of lecture (RTF {secs / span:.3f}) {note}", flush=True)

    # ---- ASR
    for size in [s for s in args.asr.split(",") if s]:
        try:
            from faster_whisper import WhisperModel
            m, tl = timed(WhisperModel, size, device="cpu", compute_type="int8")
            segs, ts = timed(lambda: list(m.transcribe(clip, language="en", beam_size=1)[0]))
            add(f"asr_{size}", ts, f"{len(segs)} segments", tl)
        except Exception as e:  # noqa: BLE001
            rep["stages"][f"asr_{size}"] = {"error": repr(e)[:200]}
            print(f"[rt] asr_{size} unavailable: {e!r}"[:200], flush=True)

    # ---- MT
    en = [s["text"] for s in win]
    nl, tl = timed(D.NLLB)
    hi, ts = timed(lambda: [nl.translate(t) for t in en])
    add("mt_nllb600m", ts, f"{len(en)} sentences, one at a time", tl)

    # ---- TTS
    (clips, tsr), ts = timed(D.mms_tts, hi)
    add("tts_mms_hin", ts, f"{sum(len(c) for c in clips) / tsr:.1f} s of speech made")
    clips = [D.trim(c, tsr) for c in clips]

    # ---- P1 timing plan (window, and a lecture-length problem)
    import cv2

    from isdub.p1_isochrony import anchors as A
    frames, vfps = D.read_frames(args.video, W0 - args.video_offset, W1 - args.video_offset)
    (state, starts), t_states = timed(D.slide_states, frames)
    bounds = [s_ / vfps for s_ in starts] + [len(frames) / vfps]
    states = list(zip(bounds[:-1], bounds[1:]))
    small = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (160, 90)).astype(np.int16) for f in frames]
    motion = np.array([0.0] + [float(np.abs(b - a_).mean()) for a_, b in zip(small, small[1:])], np.float32)
    dubs = [len(c) / tsr for c in clips]
    r_st, r_en = [s["start"] - W0 for s in win], [s["end"] - W0 for s in win]
    (sol, prob), ts = timed(A.plan_referential, r_st, r_en, dubs, states, motion, vfps, span)
    add("p1_plan_window", ts + t_states, f"{sol.status}; slide detection {t_states:.2f} s")
    # lecture-length LP: all sentences, Hindi lengths 1.3x English (the median ratio we measured)
    allst = [s["start"] for s in S]
    allen = [s["end"] for s in S]
    tot = max(allen) + 1
    fake_states = [(t, min(t + 15.0, tot)) for t in np.arange(0, tot, 15.0)]
    (sol2, prob2), ts2 = timed(A.plan_referential, allst, allen, [1.3 * (e - s) for s, e in zip(allst, allen)],
                               fake_states, np.zeros(int(tot * 25)), 25.0, tot)
    rep["stages"]["p1_plan_full_lecture"] = {"seconds": round(ts2, 2), "lecture_s": round(tot, 1), "lines": len(S),
                                             "status": sol2.status}
    print(f"[rt] p1 plan for a {tot:.0f} s lecture with {len(S)} lines: {ts2:.2f} s ({sol2.status})", flush=True)

    # ---- P6 room
    from isdub.p6_ambience.path_b_room_tone import room_tone_ambience
    track = np.concatenate([np.asarray(c, np.float32) for c in clips])
    if tsr != SR:
        import librosa
        track = librosa.resample(track, orig_sr=tsr, target_sr=SR)
    _, ts = timed(room_tone_ambience, lec[int(max(0, W0 - 60) * SR): int(W1 * SR)], SR, track, match=True, seed=0)
    add("p6_room_match", ts, "estimate from the preceding minute + apply")

    # ---- P5 slide rewrite, per slide state
    import easyocr
    reader, tl = timed(easyocr.Reader, ["en"], gpu=False, verbose=False)
    slide_tr = D.nllb_constrained([x.capitalize() if x.isupper() else x for x in D.SLIDE], {})[0]
    t5 = 0.0
    for k in range(len(starts)):
        idx = [j for j in range(len(frames)) if state[j] == k]
        _, tk = timed(D.localise_still, frames[idx[len(idx) // 2]], reader, slide_tr,
                      os.path.join(args.fonts, "NotoSansDevanagari-Regular.ttf"))
        t5 += tk
    add("p5_slide_rewrite", t5, f"{len(starts)} slide states", tl)

    # ---- totals
    core = ["mt_nllb600m", "tts_mms_hin", "p1_plan_window", "p6_room_match", "p5_slide_rewrite"]
    base = sum(rep["stages"][k]["rtf"] for k in core if "rtf" in rep["stages"].get(k, {}))
    rep["rtf_without_asr"] = round(base, 3)
    rep["rtf_total"] = {k: round(base + v["rtf"], 3) for k, v in rep["stages"].items() if k.startswith("asr_") and "rtf" in v}
    rep["H_live_with_small_or_medium"] = any(v < 1 for k, v in rep["rtf_total"].items() if k in ("asr_small", "asr_medium"))
    json.dump(rep, open(os.path.join(args.out, "report.json"), "w", encoding="utf-8"), indent=1)
    md = ["# Real-time profile (one CPU node)", "", f"Window: {span:.1f} s of lecture; threads {rep['cpu_threads']}", "",
          "| stage | seconds | RTF | note |", "|---|---|---|---|"]
    for k, v in rep["stages"].items():
        if "rtf" in v:
            md.append(f"| {k} | {v['seconds']} | {v['rtf']} | {v['note']} |")
    md += ["", f"RTF of everything except ASR: {base:.3f}", f"Total RTF by ASR model: {rep['rtf_total']}",
           f"Full-lecture P1 plan: {rep['stages']['p1_plan_full_lecture']}"]
    open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
