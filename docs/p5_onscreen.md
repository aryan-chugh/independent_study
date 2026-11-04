# P5 — On-screen text localisation

**Problem.** Hindi audio over dense English slides splits attention for students who read English slowly.
Fonts, overlapping graphics and occlusion make this hard to solve reliably.

**Code:** `isdub/p5_onscreen/` · **Benchmark:** `experiments/p5_onscreen.py` · **Tests:** `tests/test_p5_onscreen.py`

## Shared stages

* **Detection / OCR (`detect.py`).** `easyocr` (CRAFT + CRNN), `tesseract` (LSTM), and a built-in `opencv`
  detector with no recognition: morphological gradient → Otsu → horizontal closing → connected components,
  filtered by height, aspect and fill. `auto` uses the first one available. Word boxes are merged into line
  boxes.
* **Slide segmentation (`keyframes.py`).** This is the key speed-up: slides are static, so each slide is
  analysed **once**. A cut is a high fraction of 128-px thumbnail pixels changing by more than 20 grey levels,
  against an adaptive `median + 8·MAD` threshold. A moving pointer or lecturer stays below it. Revisits are
  merged with a 256-bit dHash prefilter plus a pixel-change check, because a 64-bit dHash alone confuses
  same-template text slides. Subtle changes below the 1 % floor (one word edited, near-identical titles)
  count only if they *persist*: steady on both sides and text-shaped (wider than tall), which rejects a
  pointer pausing or a hand passing. A revisit is merged only if no non-moving pixels differ, so slides
  that differ by one word stay separate. Intervals as short as 0.4 s are kept. The keyframe is the most
  stable sample in each interval.
* **Text rendering (`render.py`, `ass.py`).** Devanagari needs shaping. Pillow shapes only with libraqm,
  which Windows wheels lack, and ffmpeg `drawtext` was tested and does **not** reorder matras. Text is
  therefore drawn with **libass** through ffmpeg (HarfBuzz shaping) in RGB, so pixels outside the glyphs stay
  bit-exact. Pillow+raqm is used when available. Layout (`fit_text_layout`) wraps a long translation onto up to
  three lines when that buys a clearly larger font, sizes by **HarfBuzz-shaped** widths (`uharfbuzz`) and
  the measured Devanagari *ink* height (≈1.3 em with matras), and centres the ink on the original box
  (`line_tops`); `overflow` is reported when even 8 px does not fit. The font is set with `ISDUB_FONT`, otherwise Nirmala, Mangal, Noto Sans Devanagari or
  `fc-match :lang=hi`.

## Paths as implemented

| Path | Module | Mechanism |
|---|---|---|
| A — inpaint and replace | `path_a_inpaint.py` | Glyph mask from 2-means colour clustering inside each box (the background cluster dominates the box border), dilated by 3 px. Inpainting with OpenCV Telea or NS, or **LaMa** (`simple-lama-inpainting`, optional). The translation is rendered in the estimated text colour at the largest size that fits. The localised keyframe is composited onto every frame of the interval, covering the box regions and any spilled glyph pixels, **except where the live frame differs from the keyframe** (a hand, a pointer, a build line not shown yet), which keeps the live pixels. Boxes with no translation, a translation equal to the source, or text already in Devanagari are neither erased nor sent to MT. |
| B — boxed overlay | `path_b_overlay.py` | No pixels are modified. Outputs an `.ass` track with an opaque drawing-mode rectangle sized to the **source** line (so a shorter translation still hides the English) and the translated text on top, plus a JSON track for a web player. `burn_in()` hard-subs it with ffmpeg as an option. |
| C — coursebook | `path_c_coursebook.py` | One page per unique slide, with timestamps of every appearance, the keyframe image, original lines and translations. Writes HTML (no dependencies, browser shaping) and a PDF with fpdf2, shaped when `uharfbuzz` is installed (`pdf_shaped` is reported). |

## Metrics

* **Shared:** `change_recall` / `change_precision` (slide cuts, ±0.4 s), `dedup_ratio`, and `det_recall` /
  `det_precision` / `det_f1` (IoU ≥ 0.5 against ground-truth boxes).
* **A:** `residual_text` (fraction of the original text-box area the detector still flags after erasure;
  lower is better), `seam` (gradient energy on the mask boundary ÷ the band just outside; ≈1 means invisible),
  `keyframe_s`, `ms_per_frame`.
* **B:** `coverage` (overlaid ÷ detected boxes), `occlusion` (mean fraction of the frame covered while
  overlays show), `burn_s`.
* **C:** `n_pages`, `lines`, `pdf`, `pdf_shaped`.

## Run

```bash
python experiments/p5_onscreen.py --synthetic --burn-in
python experiments/p5_onscreen.py --video lec.mp4 --detector easyocr --translator sarvam --inpaint telea,lama --burn-in
```

The synthetic mode draws slides A, B, A (the revisit tests de-duplication) with a moving pointer and sensor
noise. It uses the OpenCV detector with **oracle OCR**: ground-truth text is attached by IoU, because the
built-in detector cannot read.

## Synthetic smoke run (plumbing check)

Slide cuts: recall and precision 1.0, with the revisit merged (2 unique slides from 3 intervals). Detection
F1 1.0. **A** (Telea): residual text 0.0, seam 1.8, ~20 ms per output frame including keyframe work. **B**:
coverage 1.0, occlusion 6.6 % of the frame, burn-in 0.6–0.8 s for 7 s of video. **C**: 2 pages, HTML plus a
shaped PDF.

## Expected trade-offs

* **A** looks best on clean slide templates and is the most fragile. Textured backgrounds and text over
  figures defeat detection. A lecturer passing over the box keeps their pixels (occlusion-aware composite),
  but the occluded part of the line shows the English for those frames.
* **B** is the robust, cheap default. It is reversible and toggleable, and its only cost is occlusion of
  whatever sits under the boxes.
* **C** never touches the video and gives students a revisable artefact. It does not help in the moment.
* Real-data priorities: EasyOCR vs Tesseract on NPTEL slides (`det_f1` on a small hand-labelled set),
  Telea vs LaMa on `residual_text` and `seam`, and handwriting on the board, which every OCR here handles
  badly.

## Limitations

* The OpenCV detector finds boxes but cannot read them. Real runs need `easyocr` or `tesseract`.
* Multi-line paragraphs are translated line by line. Next: group lines into blocks before MT so sentences
  are not split.
* Equations and code are translated like prose. Next: skip boxes classified as math or code.
* In Path A the text colour is a single cluster mean, so gradients and outlined fonts are not reproduced.
* EasyOCR now loads `en` + `hi`, so Hindi already on a slide is read as Devanagari and left alone.
* Stress results and what breaks each path: [`stress_p5.md`](stress_p5.md).
