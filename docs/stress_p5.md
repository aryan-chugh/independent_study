# P5 stress suite: making and breaking on-screen text localisation

`experiments/stress_p5.py` renders 19 adversarial slide videos (`isdub/stress/p5_cases.py`) with exact
ground truth, runs every path over them and writes `runs/stress_p5/summary.md` with a failure analysis.
Every text line is drawn on its own, and its ground-truth box is the bounding box of the pixels it
changed, so boxes are exact for any renderer: Hershey text, Pillow (math symbols), libass (shaped
Devanagari) and rotated layers.

```bash
python experiments/stress_p5.py --quick                   # ~15 min on a laptop CPU with EasyOCR
python experiments/stress_p5.py                           # 854x480, all detectors/inpainters available
python experiments/stress_p5.py --detectors opencv --inpaint telea --cases near_duplicate,hand_occlusion
```

There are two kinds of verdict:

* **FAIL** is a bug or a broken guarantee: Hindi already on the slide altered or sent to MT, the patch
  painted over a hand, a line shown before it appears, text spilling out of its box, two different slides
  merged, or a crash.
* **WEAK** means the path works as designed but the case beats it.

`opencv+oracle` runs use OpenCV boxes with ground-truth text attached, which isolates detection, erasure
and rendering. `easyocr` runs use real OCR end to end.

## Cases

| Group | Cases |
|---|---|
| Contrast / background | `low_contrast` (text 30 grey levels above its background), `gradient_bg`, `photo_bg` (white text over a photo), `dark_mode` |
| Geometry | `rotated_8deg`, `rotated_20deg`, `tiny_text` (~9 px), `huge_title`, `multi_column`, `aspect_4x3`, `aspect_16x9`, `odd_853x479` |
| Content | `math_symbols` (x², ∑, →, ∀ε), `bilingual_devanagari` (a Hindi line already on the slide), `long_translation` (Hindi 3× the English) |
| Time | `hand_occlusion` (a hand sweeps across the text), `animated_build` (lines appear one by one), `fast_changes` (0.6 s slides with near-identical titles), `near_duplicate` (A, A′ with one word changed, A) |

## Bugs found and fixed

| Bug | Fix |
|---|---|
| Path A erased every detected box, including boxes with no translation (detection-only backend, failed MT), so slide text vanished. | Only boxes with a new, different translation are masked (`needs_replacement`). |
| Hindi already on a slide was sent to MT and repainted. The English-only EasyOCR reader also turned Devanagari into Latin gibberish, which was then "translated". | Native-script lines are skipped in A, B and C (`is_target_script`, counted by code point because Indic vowel signs are not `isalpha()`). EasyOCR now loads `en` and `hi`. |
| A static patch overwrote a hand or pointer moving over the text (MAE 76 inside the hand). | `composite()` pastes only where the live frame matches the keyframe. MAE inside the hand is now 4.5–6. |
| A long translation shrank to 8 px and still overflowed, and Devanagari glyphs hung up to 13 px below short English boxes (6 % of the drawn text spilled out). | `fit_text_layout` wraps onto up to 3 lines and sizes by measured Devanagari ink (≈1.3 em). `line_tops` centres the ink on the box. Spill is now 0 % and overflow is reported. |
| A slide that differs by one word was merged with its neighbour, and its translation was reused. | Revisits are merged only if the non-moving pixels match (`static_difference`). |
| Sub-second slides and near-identical titles (Eigenvalues → Eigenvectors) were missed, because changes below the 1 % floor were ignored. | A low-threshold band is accepted when the change persists: steady on both sides and text-shaped. A moving hand (it raises the adaptive threshold) or a pausing pointer (round blobs) is rejected. The minimum interval is 0.4 s. |
| The coursebook crashed on long Windows paths, because `cv2.imwrite` returns False silently. | Keyframes are encoded in memory and written with Python. |
| Odd frame sizes crashed every writer (libx264 with yuv420p) and the burn-in. | `EvenFFmpegWriter` edge-pads by 1 px, and the burn-in pads in its filter graph. The fix belongs in `isdub.core.video.FFmpegWriter`. |

## Results (`--quick`, 640x360, CPU)

There are **0 FAIL** and **22 WEAK** verdicts. Detection F1 at IoU 0.5 is 1.0 on 15 of 19 cases for both
detectors. The exceptions:

| Case | OpenCV | EasyOCR (en+hi) | Consequence |
|---|---|---|---|
| `photo_bg` | 0.00 | 0.67 | A/B leave half the lines in English. Morphological gradients drown in photo texture. |
| `rotated_8deg` | 1.00 | 0.22 (splits into 12 word boxes) | EasyOCR's word boxes miss the axis-aligned line ground truth. B covers 0 % of lines. |
| `rotated_20deg` | 0.00 | 0.80 | OpenCV needs horizontal lines (horizontal closing kernel). |
| `tiny_text` (~9 px) | 1.00 | 0.00 | EasyOCR's CRAFT drops text below ~10 px. OpenCV finds it, but Hindi does not fit at 8 px (overflow is flagged). |
| `math_symbols` | 1.00 | 0.80 | EasyOCR loses one line of symbols. |

What else holds:

* **Path A.** On every case where detection works:
  * the English is fully erased (`residual_text` 0) with seam 0.7–1.3 (≈1 means no visible edge);
  * Hindi already on the slide is untouched (MAE 2.4, which is compression noise);
  * no build line appears early (0 spoiler frames, 0 untranslated frames);
  * no text spills out of its box.

  Without the occlusion guard the patch covers the hand (MAE 76), which is the reason for the guard.
* **Path B.** Coverage is 100 % wherever detection works, and no overlay covers Hindi text.
* **Path C.** Page count equals the number of unique slides everywhere except `animated_build`: each
  build step becomes a page (3 pages for 1 slide). Next step: merge an interval into the next when its
  content is a subset of it.
* **Segmentation.** Change recall and precision are 1.0 on every case. Build steps are split into their
  own intervals on purpose, so each step is localised from a keyframe that shows exactly the lines on
  screen.

## Where each path breaks

* **Detection is the ceiling for A and B.** Text over photos, rotation, and text below about 10 px each
  defeat at least one detector. Run both, or a scene-text detector such as DBNet or PaddleOCR, on real
  NPTEL slides before choosing.
* **A** cannot recreate text it cannot read. Occluded parts of a line show the English while the hand is
  there.
* **B** is limited only by detection. It never damages pixels, so it remains the safe default.
* **C** over-produces pages for animated builds.
* **Not covered:** LaMa (`simple-lama-inpainting` not installed here, but it is in the ADA environment) and
  Tesseract (no binary). Run `--inpaint telea,ns,lama` on ADA.
