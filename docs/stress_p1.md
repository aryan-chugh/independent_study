# P1 stress suite: making and breaking isochrony

`experiments/stress_p1.py` runs every P1 path over adversarial cases with ground truth
(`isdub/stress/p1_cases.py`) and writes `runs/stress_p1/summary.md` with a failure analysis.

```bash
python experiments/stress_p1.py --quick                       # 480x270 clips
python experiments/stress_p1.py                               # 640x360, 1080p case at full size
python experiments/stress_p1.py --backends dis,linear --skip-mt
ISDUB_RIFE_WEIGHTS=/path/flownet.pkl python experiments/stress_p1.py   # skip the RIFE download
```

There are two kinds of verdict:

* **FAIL** is a bug or a broken guarantee: the output frame count differs from the plan, frames are
  blended across a hard cut, garbage MT output is accepted, or the run crashes.
* **WEAK** means the path works as designed but the case is beyond it (no still frames to hold, too much
  overflow, very large motion).

## Cases

* **Video** (each clip encoded yuv444p so odd sizes exist):
  * `static_slide` (holds should be free);
  * `high_motion` (a whole-frame pan, no still frame anywhere);
  * `overflow_80`, `overflow_100`, and `dub_shorter` (−30 %);
  * `cut_inside_slowed` (a slide cut inside a segment that must be slowed);
  * `zero_pauses` (the dub has no pauses);
  * `short_back_to_back` (eight 0.3 s lines with no gaps);
  * `fps_24/30/50/60`, `hd_1080p`, `odd_size_641x361`, `non64_size_700x394`.
* **Interpolator leave-one-out:** drop frame k, rebuild it from k−1 and k+1. The sequences are
  `large_motion_24px` (48 px between the two given frames), `small_motion_2px`, `occlusion_bar`,
  `text_scroll_6px`, `zoom_2pct` and `noisy_motion_8px`. For `ffmpeg-mci` every odd frame is dropped and
  minterpolate doubles the rate.
* **Path C:** nine scripted LLMs that each misbehave one way:
  * empty reply;
  * copies the English;
  * echoes the prompt;
  * 8× runaway output;
  * a chatty first line;
  * a `Hindi: "..."` label;
  * a trailing English note;
  * untranslated on the first try;
  * always 2× too long.
* **Duration estimator:** 18 hand-counted words: nukta, chandrabindu, Telugu and Odia conjuncts, acronyms,
  numbers, a URL and complexity notation.

## Bugs found and fixed

| Bug | Fix |
|---|---|
| **DIS wrote black pixels** where both flows failed the forward-backward test (fast textureless motion, occlusion). `exp(-e/σ)` underflowed on both sides. Black covered a third of the frame (19 350 of 57 600 px) and LOO was 7.9 dB, worse than plain blending. | Weight floor, so unreliable pixels fall back to a time-weighted blend. Occlusion LOO went from 7.9 dB to 20.2 dB (quick) / 23.6 dB (full size). |
| Interpolators **blended across hard cuts** inside a slowed span, morphing two unrelated slides. | `is_hard_cut` (thumbnail change fraction or histogram correlation). An in-between frame on a cut repeats the nearer frame. 0 blended frames with the guard on all four backends; without it every backend blends 1 frame across the cut (linear, DIS and RIFE alike). |
| **Path A lost frames**: two segments holding the same boundary frame overwrote each other in a dict. Hold spacing was only enforced inside a segment, and per-segment rounding drifted. | `HoldSchedule.extra_frames()` sums the holds, spacing is global, and rounding is carried across segments. |
| **Path B and ffmpeg-mci were not frame-exact.** Per-span rounding drifted, minterpolate's own count was off by 1-2 frames per span (`mci_frame_fix` 2-14 frames per clip, 14 on the eight-span `short_back_to_back`), and a span clipped to empty silently dropped its residual. | `slowed_spans()` carries rounding (and empty-span residual) forward. MCI spans are trimmed or padded to the planned length. `frame_error` is 0 on all 93 Path A/B trials (24, 25, 30, 50, 60 fps, 1080p, odd sizes), and none crashed. |
| **Odd frame sizes crashed every writer** (libx264 with yuv420p needs even dimensions). | `EvenFFmpegWriter` edge-pads 1 px, and MCI intermediates use yuv444p. The fix belongs in `isdub.core.video.FFmpegWriter`. |
| `max_cost` was **normalised per clip**, so it refused holds on a *static* slide and allowed them on a pan. | Replaced by an absolute `max_motion` in grey levels: noise ≈ 0.1, a pointer ≈ 0.5, a pan ≈ 2. On `high_motion` it refuses every hold and reports the time as unabsorbed. |
| **Path C accepted garbage**: empty replies, untranslated English, prompt echoes, runaway output, preambles, and notes, because only the first line was kept. | `_clean` strips preambles, labels and notes and keeps the native-script line. `candidate_problem` rejects unusable candidates, and they never win. Results with no usable candidate are `valid=False`, and `duration_fit` charges them as a total miss. |
| The validity check rejected real code-mixed lines ("… parameters को update करता है"), because `isalpha()` skips Devanagari vowel signs. | Script share is counted by code point, with a lower bar (≥ 2 native code points and ≥ 8 %). |

## Results (full size, 93 trials, CPU)

The `--quick` run uses smaller sequences (320x180) and scores 3-6 dB lower; there DIS only matches linear on
large motion (21.8 vs 22.3 dB). Large displacements are where DIS's search range is the limit, so treat
the quick table as a smoke test and quote the full-size numbers.

`runs/stress_p1/summary.md` has every row. 4 FAIL and 36 WEAK; the only FAILs are in
`isdub.core.text.count_syllables`, which lies outside P1:

| Input | Counted | Spoken | Cause |
|---|---|---|---|
| "2024" | 8 | 5 | 2 per digit |
| "3.14" | 6 | 4 | 2 per digit |
| "CUDA" | 4 | 2 | every all-caps token is spelled out |
| "O(n log n)" | 4 | 5 | notation under-counted |

Every Indic case is counted correctly: nukta, chandrabindu, Telugu, and Odia's retained final vowel.

### Interpolators, leave-one-out PSNR (dB, 480x270, CPU)

| Sequence | linear | DIS | RIFE v4.26 (torch) | ffmpeg-mci |
|---|---|---|---|---|
| large motion (48 px between the given frames) | 24.2 | 27.7 | **33.3** | 29.5 |
| small motion (2 px) | 34.7 | 38.1 | **43.2** | 39.1 |
| occlusion bar | 17.8 | 23.6 | **29.0** | 25.6 |
| text scroll 6 px | 20.2 | **41.5** | 40.3 | 31.4 |
| zoom 2 %/frame | 21.1 | **38.2** | 37.0 | 24.3 |
| noisy motion 8 px | 27.7 | 28.1 | **32.5** | 30.8 |
| ms per synthesised frame | 5 | 54 | 500 | n/a |

* **RIFE** wins on object motion and occlusion (+5 to +6 dB over DIS) at about 10x DIS's cost on a CPU.
  On a CUDA node it should be far cheaper; that still needs measuring.
* **DIS** wins slightly on global motion (scrolling slides, zoom), where dense flow is exact, and it is a
  clear improvement over a cross-fade everywhere (+3 to +17 dB).
* **Linear** never wins. **ffmpeg-mci** is in the middle on object motion, and weakest on zoom.
* **Occlusion stays hard** for every backend (best 29 dB), and noise costs all of them 6-10 dB.
* At 1080p a synthesised frame costs ~0.6 s with DIS and ~5 s with RIFE on this CPU.

A content-adaptive choice is the natural next step: DIS for global motion, RIFE for objects.

### Holds

* **Static slide:** disruption 0.009, close to free.
* **High motion:** without a cap the holds land on frames at 1.0x the clip's mean motion. With
  `max_motion=1.0` every hold is refused and the 0.2 s is reported unabsorbed for slow motion or the
  audio side.
* **Capacity** (0.3 s cap per hold, 0.4 s spacing): holds absorb 1.8 s of the 1.87 s at 100 % overflow
  (0.08 s left), and only 0.32 of 0.64 s on eight back-to-back 0.3 s lines. These are design limits
  (WEAK), not bugs.

### Path C

* **Garbage replies:** empty, echo, prompt-echo and runaway replies are rejected by all three strategies
  (`pct_valid` 0, charged as error 1.0).
* **Recoverable replies:** preamble, label, trailing note and refuse-then-ok replies are recovered
  (`pct_valid` 100, duration error 0.12-0.21).
* **Always 2x too long:** the model stays valid but cannot fit, with duration error 2.2 on every strategy.
  The constraint is only as good as the model's compliance.

## Not covered here

* **`rife` (ncnn):** needs Vulkan, which neither this laptop nor ADA has. `rife-torch` covers RIFE.
* **Real-TTS durations:** run Path C with `duration_fn` on ADA.
* **The `unconstrained` row in `experiments/p1_isochrony.py`:** it still reports validity as
  always-true (`_as_result`). That file is outside this suite.
