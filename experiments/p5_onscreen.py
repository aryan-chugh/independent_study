"""P5 on-screen text benchmark: inpaint-and-replace vs boxed overlays vs coursebook.

Synthetic smoke run (no data, no keys; oracle OCR on top of the OpenCV detector):
    python experiments/p5_onscreen.py --synthetic

Real lecture:
    python experiments/p5_onscreen.py --video lecture.mp4 --detector easyocr \
        --translator sarvam --inpaint telea,lama --burn-in
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from isdub.core import bench  # noqa: E402
from isdub.core.llm import get_translator  # noqa: E402
from isdub.core.video import read_frame  # noqa: E402
from isdub.p5_onscreen import (  # noqa: E402
    CachedTranslate,
    OpenCVTextDetector,
    build_coursebook,
    build_overlays,
    burn_in,
    change_recall,
    detect_slides,
    get_detector,
    localize_video,
    occlusion_ratio,
    write_ass,
    write_json,
)
from isdub.p5_onscreen.metrics import detection_scores, residual_text_ratio, seam_score  # noqa: E402
from isdub.p5_onscreen.synthetic import scripted_translator, synthetic_slides_video  # noqa: E402


def main(argv: list[str] | None = None) -> list[bench.TrialResult]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--video")
    ap.add_argument("--detector", default="auto", help="auto | easyocr | tesseract | opencv")
    ap.add_argument("--translator", default="sarvam", help="sarvam or an LLM spec (gemini:..., openai:...)")
    ap.add_argument("--tgt", default="hi")
    ap.add_argument("--inpaint", default="telea", help="comma list of telea,ns,lama")
    ap.add_argument("--burn-in", action="store_true", help="also hard-sub the Path B overlay")
    ap.add_argument("--no-pdf", action="store_true")
    ap.add_argument("--readback", action="store_true",
                    help="OCR the rendered Hindi back (EasyOCR hi+en) and report CER against what was drawn")
    ap.add_argument("--out", default="runs/p5")
    ap.add_argument("--log", default="runs/p5.jsonl")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)

    synth = None
    if args.synthetic:
        synth = synthetic_slides_video(args.out)
        video = synth.video
        detector = OpenCVTextDetector()
        translator = scripted_translator()
        box_text = synth.oracle
    else:
        if not args.video:
            ap.error("--video is required unless --synthetic")
        video = args.video
        detector = get_detector(args.detector)
        translator = get_translator(args.translator)
        box_text = None
        if not detector.recognises:
            print(f"warning: detector {detector.name!r} has no OCR; Paths A-C will find boxes but no text")
    translate = CachedTranslate(lambda t: translator.translate(t, src="en", tgt=args.tgt))
    reader = None
    if args.readback:  # target-script OCR that reads the rendered Hindi back
        try:
            from isdub.p5_onscreen.detect import EasyOCRDetector

            reader = detector if getattr(detector, "name", "") == "easyocr" else EasyOCRDetector((args.tgt, "en"))
        except Exception as e:  # noqa: BLE001
            print(f"[p5] read-back OCR unavailable ({type(e).__name__}: {e}); skipping read-back")
    results: list[bench.TrialResult] = []

    def trial(path, fn, ev, variant="default", params=None):
        out, r = bench.run_trial("p5", path, fn, ev, variant=variant, params=params or {}, log_path=args.log)
        results.append(r)
        return out

    def eval_track(tr):
        m = {"n_intervals": len(tr.intervals), "n_unique": tr.n_unique,
             "dedup_ratio": 1 - tr.n_unique / max(len(tr.intervals), 1)}
        if synth:
            rec, prec = change_recall(tr.change_frames, synth.change_frames, tol=int(synth.fps * 0.4))
            m.update(change_recall=rec, change_precision=prec)
            key = read_frame(video, tr.intervals[0].keyframe)
            m.update(detection_scores(detector(key), synth.gt_boxes[synth.slide_at(tr.intervals[0].keyframe)]))
        return m

    track = trial("shared", lambda: detect_slides(video), eval_track, "slide-segmentation")

    for be in [b for b in args.inpaint.split(",") if b]:
        out_a = os.path.join(args.out, f"path_a_{be}.mp4")

        def eval_a(res):
            slides = list(res["slides"].values())
            m = {
                "residual_text": sum(residual_text_ratio(s.cleaned, s.boxes, detector) for s in slides) / len(slides),
                "seam": sum(seam_score(s.cleaned, s.mask) for s in slides) / len(slides),
                "keyframe_s": res["keyframe_s"], "ms_per_frame": res["ms_per_frame"],
            }
            if reader is not None:
                from isdub.p5_onscreen.metrics import readback
                from isdub.p5_onscreen.render import find_font

                m.update(readback(slides, reader, find_font(args.tgt)))
            return m

        trial("A", lambda be=be, out_a=out_a: localize_video(video, out_a, detector, translate, track=track,
                                                             inpaint_backend=be, box_text=box_text), eval_a, be)

    def run_b():
        res = build_overlays(video, detector, translate, track=track, box_text=box_text)
        write_ass(res, os.path.join(args.out, "path_b_overlay.ass"))
        write_json(res, os.path.join(args.out, "path_b_overlay.json"))
        return res

    res_b = trial("B", run_b, lambda r: {"coverage": len({id(o.box) for o in r["overlays"]}) / max(r["n_detected"], 1),
                                         "occlusion": occlusion_ratio(r), "n_overlays": len(r["overlays"])},
                  "ass-overlay")
    if args.burn_in and res_b:
        trial("B", lambda: burn_in(video, os.path.join(args.out, "path_b_overlay.ass"),
                                   os.path.join(args.out, "path_b_burned.mp4"), res_b["font_path"]),
              lambda s: {"burn_s": s}, "burn-in")

    trial("C", lambda: build_coursebook(video, os.path.join(args.out, "coursebook"), detector, translate,
                                        track=track, box_text=box_text, pdf=not args.no_pdf),
          lambda r: {"n_pages": len(r["pages"]), "pdf": bool(r.get("pdf")), "pdf_shaped": bool(r.get("pdf_shaped")),
                     "lines": sum(len(p.lines) for p in r["pages"])}, "html+pdf")

    print(bench.markdown_table(results))
    return results


if __name__ == "__main__":
    main()
