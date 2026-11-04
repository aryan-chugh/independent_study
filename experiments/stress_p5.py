"""P5 stress suite: every on-screen-text path over adversarial slide videos with ground truth.

    python experiments/stress_p5.py                 # full size, all available detectors/inpainters
    python experiments/stress_p5.py --quick         # CI-size
    python experiments/stress_p5.py --detectors opencv --inpaint telea

Writes runs/stress_p5.jsonl and runs/stress_p5/summary.md. Verdicts: FAIL = a
bug or broken guarantee (erasing Hindi already on the slide, pasting over a
hand, showing a line before it appears, text spilling out of its box, merging
two different slides); WEAK = the path works as designed but the case beats it
(missed detections, untranslated build steps, residual text).

The ``opencv`` detector finds boxes but cannot read; it is paired with oracle
OCR (ground-truth text attached by IoU) so its runs isolate detection, erasure
and rendering. ``easyocr`` runs use its own recognised text end to end.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from isdub.core import bench  # noqa: E402
from isdub.core.text import script_of  # noqa: E402
from isdub.core.video import iter_frames, read_frame  # noqa: E402
from isdub.p5_onscreen import (  # noqa: E402
    OpenCVTextDetector,
    build_coursebook,
    build_overlays,
    burn_in,
    change_recall,
    detect_slides,
    localize_video,
    write_ass,
)
from isdub.p5_onscreen.detect import EasyOCRDetector, iou  # noqa: E402
from isdub.p5_onscreen.metrics import detection_scores, residual_text_ratio, seam_score  # noqa: E402
from isdub.stress.p5_cases import all_cases, english_boxes, native_boxes, pseudo_hindi, translator_for  # noqa: E402

PROBLEM = "p5-stress"


def mae_in(a: np.ndarray, b: np.ndarray, m: np.ndarray) -> float:
    if not m.any():
        return 0.0
    return float(np.mean(np.abs(a.astype(np.int16) - b.astype(np.int16))[m]))


def box_mask(shape, b, pad=0) -> np.ndarray:
    m = np.zeros(shape[:2], bool)
    m[max(0, b.y - pad): b.y + b.h + pad, max(0, b.x - pad): b.x + b.w + pad] = True
    return m


def spill_fraction(slide, pad_frac: float = 0.4) -> float:
    """Share of newly drawn pixels that land outside their (padded) line boxes."""
    drawn = np.any(slide.rendered != slide.cleaned, axis=-1)
    if not drawn.any():
        return 0.0
    allowed = np.zeros(drawn.shape, bool)
    for b, r in zip(slide.boxes, slide.replaced):
        if r:
            allowed |= box_mask(drawn.shape, b, int(pad_frac * b.h) + 4)
    return float(np.count_nonzero(drawn & ~allowed)) / float(np.count_nonzero(drawn))


def main(argv: list[str] | None = None) -> list[bench.TrialResult]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--detectors", default="opencv,easyocr")
    ap.add_argument("--inpaint", default="telea,ns,lama")
    ap.add_argument("--cases", help="comma list of case names")
    ap.add_argument("--out", default="runs/stress_p5")
    ap.add_argument("--log", default="runs/stress_p5.jsonl")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    if os.path.exists(args.log):
        os.remove(args.log)

    skipped: dict[str, str] = {}
    detectors = {}
    for name in args.detectors.split(","):
        if name == "opencv":
            detectors["opencv"] = OpenCVTextDetector()
        elif name == "easyocr":
            try:
                detectors["easyocr"] = EasyOCRDetector()
            except ImportError as e:
                skipped["easyocr"] = str(e)
    inpainters = []
    for be in args.inpaint.split(","):
        if be == "lama" and importlib.util.find_spec("simple_lama_inpainting") is None:
            skipped["lama"] = "simple-lama-inpainting not installed"
            continue
        inpainters.append(be)
    probe_det = OpenCVTextDetector()

    cases = all_cases(os.path.join(args.out, "clips"), quick=args.quick)
    if args.cases:
        keep = set(args.cases.split(","))
        cases = [c for c in cases if c.name in keep]
    results: list[bench.TrialResult] = []
    verdicts: list[tuple[str, str, str, str, str]] = []

    def trial(path, case, variant, fn, ev, params=None):
        out, r = bench.run_trial(PROBLEM, path, fn, ev, variant=f"{case}:{variant}", params=params or {},
                                 log_path=args.log, track_memory=False)
        results.append(r)
        if r.error:
            verdicts.append((case, path, variant, "FAIL", f"crashed: {r.error[:160]}"))
        return out, r

    def judge(case, path, variant, fail, why_fail, weak=False, why_weak=""):
        if fail:
            verdicts.append((case, path, variant, "FAIL", why_fail))
        elif weak:
            verdicts.append((case, path, variant, "WEAK", why_weak))

    for c in cases:
        tol = max(2, int(0.2 * c.fps))

        # ---- shared: slide segmentation + de-duplication
        def ev_track(tr, c=c):
            rec, prec = change_recall(tr.change_frames, c.change_frames, tol)
            return {"n_intervals": len(tr.intervals), "n_unique": tr.n_unique, "truth_unique": c.n_unique,
                    "truth_intervals": len(c.order), "change_recall": rec, "change_precision": prec}

        track, r = trial("shared", c.name, "segmentation", lambda c=c: detect_slides(c.video), ev_track)
        if r.error:
            continue
        m = r.metrics
        if "builds" in c.truth:
            steps = [f for f in c.truth["builds"][0] if f > 0]
            rec, _ = change_recall(track.change_frames, steps, tol)
            judge(c.name, "shared", "build-steps", False, "", rec < 1,
                  f"build steps not split into their own intervals (recall {rec:.2f}): later lines miss translation")
            m = {**m, "change_precision": 1.0, "n_unique": m["truth_unique"]}
        judge(c.name, "shared", "segmentation", m["change_recall"] < 1,
              f"missed slide changes (recall {m['change_recall']:.2f})", m["change_precision"] < 1,
              f"spurious slide changes (precision {m['change_precision']:.2f})")
        judge(c.name, "shared", "dedup", m["n_unique"] < m["truth_unique"],
              f"merged different slides ({m['n_unique']} unique vs {m['truth_unique']})",
              m["n_unique"] > m["truth_unique"], f"revisit not merged ({m['n_unique']} vs {m['truth_unique']})")

        # ---- detection on a frame where each slide is fully visible
        for dname, det in detectors.items():
            def run_det(det=det, c=c):
                return {s: det(read_frame(c.video, f)) for s, f in c.probe_frames.items()}

            def ev_det(pred, c=c):
                gt = [b for s in pred for b in c.gt_boxes[s]]
                pr = [b for s in pred for b in pred[s]]
                m5 = detection_scores(pr, gt, 0.5)
                m3 = detection_scores(pr, gt, 0.3)
                return {**m5, "det_f1_iou30": m3["det_f1"], "det_recall_iou30": m3["det_recall"],
                        "n_pred": len(pr), "n_gt": len(gt)}

            _, r = trial("detect", c.name, dname, run_det, ev_det)
            if not r.error:
                judge(c.name, "detect", dname, False, "", r.metrics["det_recall_iou30"] < 0.8,
                      f"recall@IoU.3 {r.metrics['det_recall_iou30']:.2f}, precision "
                      f"{r.metrics['det_precision']:.2f} ({r.metrics['n_pred']} boxes vs {r.metrics['n_gt']})")

        # ---- Path A: per inpainter (opencv + oracle), plus real OCR end to end
        runs_a = [(f"opencv+oracle:{be}", probe_det if "opencv" not in detectors else detectors["opencv"], True, be)
                  for be in inpainters]
        if "easyocr" in detectors:
            runs_a.append(("easyocr:telea", detectors["easyocr"], False, "telea"))
        if "hand_occlusion" == c.name:
            runs_a.append(("opencv+oracle:telea-no-occlusion-guard", probe_det, True, "telea"))
        for variant, det, oracle, be in runs_a:
            tr_fn = translator_for(c)
            out_a = os.path.join(args.out, f"{c.name}_A_{variant.replace(':', '_').replace('+', '_')}.mp4")

            def run_a(det=det, oracle=oracle, be=be, out_a=out_a, tr_fn=tr_fn, variant=variant, c=c):
                return localize_video(c.video, out_a, det, tr_fn, track=track, inpaint_backend=be,
                                      box_text=c.oracle if oracle else None,
                                      occlusion_aware="no-occlusion-guard" not in variant)

            def ev_a(res, c=c, out_a=out_a, tr_fn=tr_fn):
                slides = list(res["slides"].values())
                rep = [s for s in slides if any(s.replaced)]
                m = {
                    "residual_text": (np.mean([residual_text_ratio(s.cleaned, [b for b, r in zip(s.boxes, s.replaced)
                                                                               if r], probe_det) for s in rep])
                                      if rep else 0.0),
                    "seam": float(np.mean([seam_score(s.cleaned, s.mask) for s in rep])) if rep else 1.0,
                    "n_replaced": sum(sum(s.replaced) for s in slides),
                    "n_overflow": sum(sum(s.overflow) for s in slides),
                    "spill": max((spill_fraction(s) for s in rep), default=0.0),
                    "native_mt_calls": sum(script_of(t) not in ("latn", "other") for t in tr_fn.calls),
                    "mt_calls": len(tr_fn.calls),
                    "ms_per_frame": res["ms_per_frame"],
                }
                # English boxes that look unchanged in the output (not replaced) on the probe frames.
                outs = {i: f for i, f in iter_frames(out_a)}
                ins = {i: f for i, f in iter_frames(c.video)}
                untouched = total = 0
                native_mae = []
                for s, fidx in c.probe_frames.items():
                    o, x = outs.get(fidx), ins.get(fidx)
                    if o is None or x is None:
                        continue
                    o = o[: x.shape[0], : x.shape[1]]
                    for b in english_boxes(c, s):
                        if pseudo_hindi(b.text) == b.text:
                            continue  # translation keeps the English (code-mixed title): untouched is right
                        total += 1
                        untouched += mae_in(o, x, box_mask(x.shape, b)) < 3
                    for b in native_boxes(c, s):
                        native_mae.append(mae_in(o, x, box_mask(x.shape, b)))
                m["english_untouched"] = untouched / total if total else 0.0
                m["native_change_mae"] = max(native_mae, default=0.0)
                if "hand_masks" in c.truth:
                    text_area = np.zeros(ins[0].shape[:2], bool)
                    for b in c.gt_boxes[0]:
                        text_area |= box_mask(text_area.shape, b, 6)
                    errs = [mae_in(outs[i][: ins[i].shape[0], : ins[i].shape[1]], ins[i], hm & text_area)
                            for i, hm in enumerate(c.truth["hand_masks"]) if i in outs and (hm & text_area).any()]
                    m["hand_overwrite_mae"] = max(errs, default=0.0)
                if "builds" in c.truth:
                    spoil = untr = 0
                    appear = c.truth["builds"][0]
                    for k, b in enumerate(c.gt_boxes[0]):
                        if pseudo_hindi(b.text) == b.text:
                            continue
                        bm = box_mask(ins[0].shape, b)
                        for i in range(len(ins)):
                            if i not in outs:
                                continue
                            d = mae_in(outs[i][: ins[i].shape[0], : ins[i].shape[1]], ins[i], bm)
                            if i < appear[k] - 1:
                                spoil += d > 6
                            elif i > appear[k] + 1:
                                untr += d < 3
                    m["build_spoiler_frames"] = spoil
                    m["build_untranslated_frames"] = untr
                return m

            _, r = trial("A", c.name, variant, run_a, ev_a, {"inpaint": be})
            if r.error:
                continue
            m = r.metrics
            judge(c.name, "A", variant, m["native_change_mae"] > 3,
                  f"Hindi already on the slide was altered (MAE {m['native_change_mae']:.1f})")
            judge(c.name, "A", variant, m["native_mt_calls"] > 0, f"{m['native_mt_calls']} Hindi lines sent to MT")
            judge(c.name, "A", variant, m["spill"] > 0.02, f"{100 * m['spill']:.1f}% of drawn text outside its box",
                  m["n_overflow"] > 0, f"{m['n_overflow']} translations did not fit at the minimum size")
            judge(c.name, "A", variant, False, "", m["residual_text"] > 0.15,
                  f"English still detected after erasure ({100 * m['residual_text']:.0f}% of box area)")
            judge(c.name, "A", variant, False, "", m["english_untouched"] > 0.2,
                  f"{100 * m['english_untouched']:.0f}% of English lines left as they were")
            if "hand_overwrite_mae" in m:
                guarded = "no-occlusion-guard" not in variant
                judge(c.name, "A", variant, guarded and m["hand_overwrite_mae"] > 8,
                      f"pasted over the hand (MAE {m['hand_overwrite_mae']:.1f})",
                      not guarded and m["hand_overwrite_mae"] > 8,
                      f"without the guard the patch covers the hand (MAE {m['hand_overwrite_mae']:.1f})")
            if "build_spoiler_frames" in m:
                judge(c.name, "A", variant, m["build_spoiler_frames"] > 0,
                      f"{m['build_spoiler_frames']} frames show a line before it appears",
                      m["build_untranslated_frames"] > 0,
                      f"{m['build_untranslated_frames']} line-frames still English after the line appears")

        # ---- Path B: positioned overlays (oracle and real OCR)
        runs_b = [("opencv+oracle", probe_det, True)] + ([("easyocr", detectors["easyocr"], False)]
                                                           if "easyocr" in detectors else [])
        for variant, det, oracle in runs_b:
            tr_fn = translator_for(c)
            ass_path = os.path.join(args.out, f"{c.name}_B_{variant.replace('+', '_')}.ass")

            def run_b(det=det, oracle=oracle, tr_fn=tr_fn, ass_path=ass_path, c=c):
                res = build_overlays(c.video, det, tr_fn, track=track, box_text=c.oracle if oracle else None)
                write_ass(res, ass_path)
                return res

            def ev_b(res, c=c, tr_fn=tr_fn):
                ov = res["overlays"]
                eng = [b for s in set(c.order) for b in english_boxes(c, s) if pseudo_hindi(b.text) != b.text]
                nat = [b for s in set(c.order) for b in native_boxes(c, s)]
                cov = sum(any(iou(o.box, g) >= 0.3 for o in ov) for g in eng) / len(eng) if eng else 1.0
                return {"coverage": cov, "native_overlays": sum(any(iou(o.box, g) >= 0.3 for o in ov) for g in nat),
                        "n_overlays": len(ov), "n_overflow": sum(o.overflow for o in ov),
                        "native_mt_calls": sum(script_of(t) not in ("latn", "other") for t in tr_fn.calls)}

            _, r = trial("B", c.name, variant, run_b, ev_b)
            if r.error:
                continue
            m = r.metrics
            judge(c.name, "B", variant, m["native_overlays"] > 0, f"{m['native_overlays']} overlays cover Hindi text",
                  m["coverage"] < 0.8, f"only {100 * m['coverage']:.0f}% of English lines get an overlay")
            judge(c.name, "B", variant, m["native_mt_calls"] > 0, f"{m['native_mt_calls']} Hindi lines sent to MT",
                  m["n_overflow"] > 0, f"{m['n_overflow']} overlays overflow their box")
            if c.name.startswith("odd_") and variant == "opencv+oracle":
                _, rb = trial("B", c.name, "burn-in", lambda ass_path=ass_path, c=c: burn_in(
                    c.video, ass_path, os.path.join(args.out, f"{c.name}_B_burned.mp4")), lambda s: {"burn_s": s})

        # ---- Path C: coursebook
        tr_fn = translator_for(c)

        def run_c(tr_fn=tr_fn, c=c):
            return build_coursebook(c.video, os.path.join(args.out, f"{c.name}_C"), probe_det, tr_fn,
                                    track=track, box_text=c.oracle)

        def ev_c(res, c=c):
            carried = all(t == s for p in res["pages"] for s, t in zip(p.lines, p.translations)
                          if script_of(s) not in ("latn", "other"))
            return {"n_pages": len(res["pages"]), "truth_unique": c.n_unique, "pdf": bool(res.get("pdf")),
                    "pdf_shaped": bool(res.get("pdf_shaped")), "native_carried": carried,
                    "lines": sum(len(p.lines) for p in res["pages"])}

        _, r = trial("C", c.name, "html+pdf", run_c, ev_c)
        if not r.error:
            m = r.metrics
            judge(c.name, "C", "html+pdf", not m["native_carried"], "Hindi lines were re-translated",
                  m["n_pages"] != m["truth_unique"], f"{m['n_pages']} pages for {m['truth_unique']} unique slides")

    write_summary(args.out, results, verdicts, skipped)
    print(f"{sum(v[3] == 'FAIL' for v in verdicts)} FAIL, {sum(v[3] == 'WEAK' for v in verdicts)} WEAK "
          f"-> {os.path.join(args.out, 'summary.md')}")
    return results


def write_summary(out_dir, results, verdicts, skipped) -> None:
    cols = {
        "shared": ["n_intervals", "truth_intervals", "n_unique", "truth_unique", "change_recall", "change_precision"],
        "detect": ["det_recall", "det_precision", "det_f1", "det_recall_iou30", "det_f1_iou30", "n_pred", "n_gt"],
        "A": ["n_replaced", "residual_text", "seam", "english_untouched", "spill", "n_overflow", "native_change_mae",
              "native_mt_calls", "hand_overwrite_mae", "build_spoiler_frames", "build_untranslated_frames",
              "ms_per_frame"],
        "B": ["coverage", "native_overlays", "n_overlays", "n_overflow", "native_mt_calls", "burn_s"],
        "C": ["n_pages", "truth_unique", "native_carried", "pdf", "pdf_shaped", "lines"],
    }
    by_path: dict[str, list] = {}
    for r in results:
        by_path.setdefault(r.path, []).append(r)
    lines = ["# P5 stress results\n",
             "Verdicts: **FAIL** = bug / broken guarantee; **WEAK** = the path works as designed but the case "
             "beats it. `opencv+oracle` = OpenCV boxes with ground-truth text; `easyocr` = real OCR.\n"]
    if skipped:
        lines.append("Skipped: " + "; ".join(f"`{k}` ({v})" for k, v in skipped.items()) + "\n")
    lines.append("## Failure analysis\n")
    if not verdicts:
        lines.append("No failures.\n")
    else:
        lines.append("| case | path | variant | verdict | reason |\n|---|---|---|---|---|")
        for v in sorted(verdicts, key=lambda v: (v[3] != "FAIL", v[1], v[0])):
            lines.append("| " + " | ".join(v) + " |")
    for path, rows in by_path.items():
        lines.append(f"\n## {path}\n")
        lines.append(bench.markdown_table(rows, cols.get(path)))
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
