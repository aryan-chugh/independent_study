"""P5 research question: how much of each slide does the lecturer talk about, and when?

    python experiments/p5_grounding.py --lecture structural=DATA/structural --styles experiments/ada/lectures_styles.txt \
        --lexicon lexicon.json --out runs/p5_grounding

For every lecture (the two dubbed ones plus the P1 style lectures, so slide-heavy and handwriting styles are both
covered):

1. visual states (slides / writing states) from the keyframe detector; OCR (EasyOCR, English) of each state's keyframe;
2. grounding of every slide line in the ASR words spoken while it is visible (:mod:`isdub.p5_onscreen.grounding`);
3. reported: share of slide lines ever referred to, the lag from slide onset to first reference, the share of speech
   that is about what is on screen, and, with ``--lexicon`` (P2 keep rates), the share of slide terms whose audio
   rendering is translated (where an untouched English slide would disagree with the dub);
4. a labelling kit: ``label_<lecture>.csv`` (one row per slide line, predicted vs blank human columns) and the keyframes
   as JPEG, so grounding precision/recall can be measured by hand.

The threshold sweep (``--overlaps``) shows how much the headline number depends on the matching rule.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from isdub.core import bench  # noqa: E402
from isdub.p5_onscreen import grounding as G  # noqa: E402

RESULTS: list = []


def trial(args, path, fn, ev=None, variant="default", params=None):
    out, r = bench.run_trial("p5", path, fn, ev, variant=variant, params=params or {}, log_path=args.log)
    RESULTS.append(r)
    return out


def ocr_states(video: str, reader, kit_dir: str | None, name: str):
    import cv2

    from isdub.core.video import iter_frames
    from isdub.p5_onscreen.keyframes import detect_slides

    tr = detect_slides(video)
    states, lines = [], []
    want = {iv.keyframe: k for k, iv in enumerate(tr.intervals)}
    frames = {}
    for i, f in iter_frames(video):
        if i in want:
            frames[i] = f
        if len(frames) == len(want):
            break
    for k, iv in enumerate(tr.intervals):
        states.append((iv.start / tr.fps, iv.end / tr.fps))
        f = frames.get(iv.keyframe)
        if f is None:
            lines.append([])
            continue
        boxes = reader(f)
        lines.append([(b.text, (b.x, b.y, b.w, b.h)) for b in boxes if b.text.strip()])
        if kit_dir:
            os.makedirs(kit_dir, exist_ok=True)
            small = cv2.resize(f, (min(960, f.shape[1]), int(f.shape[0] * min(960, f.shape[1]) / f.shape[1])))
            cv2.imwrite(os.path.join(kit_dir, f"{name}_state{k:03d}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 70])
    return states, lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lecture", action="append", default=[], help="name=dir with video.mp4 and words.json")
    ap.add_argument("--styles", help="name|source|minutes file (downloaded and transcribed on CPU)")
    ap.add_argument("--styles-root", default="runs/p5_grounding/lectures")
    ap.add_argument("--asr", default="medium.en")
    ap.add_argument("--lexicon", help="P2 lexicon JSON (term -> {n|decided, keep_rate}) for the consistency check")
    ap.add_argument("--overlaps", type=float, nargs="*", default=[0.34, 0.5, 0.75])
    ap.add_argument("--detector", default="easyocr", help="easyocr (reads text) | tesseract | opencv (boxes only, for tests)")
    ap.add_argument("--out", default="runs/p5_grounding")
    ap.add_argument("--log", default="runs/p5_grounding.jsonl")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.perf_counter()
    from p1_anchors import load_words, prepare_extra

    from isdub.p5_onscreen.detect import EasyOCRDetector, get_detector

    reader = EasyOCRDetector(langs=("en",), gpu=False) if args.detector == "easyocr" else get_detector(args.detector)
    lect = dict(x.split("=", 1) for x in args.lecture)
    if args.styles:
        with open(args.styles, encoding="utf-8") as f:
            for ln in f:
                if ln.strip() and not ln.startswith("#"):
                    name, source, minutes = ln.strip().split("|")
                    d = prepare_extra(name, source, float(minutes), args.styles_root, args.asr)
                    if d:
                        lect[name] = d
    lexicon = {}
    if args.lexicon and os.path.exists(args.lexicon):
        with open(args.lexicon, encoding="utf-8") as f:
            lexicon = json.load(f)
    report = {}
    kit = os.path.join(args.out, "label_kit")
    all_rows = []
    for name, d in lect.items():
        t1 = time.perf_counter()
        words = load_words(os.path.join(d, "words.json"))
        states, lines = ocr_states(os.path.join(d, "video.mp4"), reader, kit, name)
        res = {}
        for ov in args.overlaps:
            gs = G.ground(states, lines, words, min_overlap=ov)
            res[f"overlap>={ov:g}"] = G.grounding_stats(gs)
        gs = G.ground(states, lines, words, min_overlap=0.5)
        if lexicon:
            res["term_consistency"] = G.term_consistency(gs, lexicon)
        rows = G.labelling_rows(name, gs)
        all_rows += rows
        report[name] = res
        main_s = res["overlap>=0.5"]
        trial(args, "grounding", lambda s=main_s: s, lambda s: {k: s[k] for k in ("share_lines_referenced", "median_ref_lag_s",
                                                                                   "share_speech_on_slide", "n_lines")},
              name, {"n_states": len(states)})
        print(f"[p5g] {name}: {len(states)} states, {main_s['n_lines']} lines, referenced {main_s['share_lines_referenced']:.2f} "
              f"in {time.perf_counter() - t1:.0f}s", flush=True)
    os.makedirs(kit, exist_ok=True)
    if all_rows:
        with open(os.path.join(kit, "labels.csv"), "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0]))
            w.writeheader()
            w.writerows(all_rows)
    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1, default=float)
    print(bench.markdown_table(RESULTS))
    print(f"[p5g] done in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
