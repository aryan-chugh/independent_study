# P1 — Visual-acoustic desynchronisation (isochrony)

**Problem.** A Hindi rendering of dense English technical speech is often 15–30 % longer, with a long tail
beyond that. Time-stretching the voice past ~1.15× sounds wrong; pausing the video at random breaks the
lecturer's writing flow.

**Code:** `isdub/p1_isochrony/` · **Benchmark:** `experiments/p1_isochrony.py` · **Tests:** `tests/test_p1_isochrony.py`

## Shared timing plan (`timing.py`)

Every path starts from the same budget, matching the BTP pipeline:

1. audio speed change within **0.92×–1.15×** (WSOLA does the actual stretch elsewhere);
2. the silence before the next source segment (`--gap-first` swaps 1 and 2);
3. the **residual**, which is what the video side (A/B) has to absorb, or what C must avoid creating.

Pause positions inside each dubbed line come from `meta.pauses`, from TTS word timestamps
(`pause_fractions_from_words`), or from punctuation weighted by syllable count (`pause_fractions`).

## Paths as implemented

| Path | Module | Mechanism |
|---|---|---|
| Baseline | `timing.uniform_stretch_report` | Force-fit by audio stretch only; reports required factor and % of segments above the 1.15× comfort cap. |
| A — micro-holds | `path_a_microhold.py` | Motion energy = mean abs luminance difference of 160-px grey thumbnails (~1 ms/frame), smoothed. Candidates: every frame of the segment; frames near a dubbed pause cost `motion`, others `3 × motion`. Greedy fill, cheapest first, ≤300 ms per hold, ≥400 ms apart. Without the spacing rule this is an exact fractional knapsack, so the result is optimal. Renders by repeating frames, and the frame map is kept for evaluation. Rounding is carried across segments (frame-exact total); holds on a shared boundary frame add up; `max_motion` (absolute, grey levels) refuses busy frames and reports the time as unabsorbed. |
| B — slow motion | `path_b_interpolate.py` | Segment slowed by `(dur + residual)/dur`; frames synthesised at fractional source times. Backends: `linear` (cross-fade), `dis` (OpenCV DIS flow, bidirectional backward warp with the Super SloMo flow approximation, forward-backward-consistency occlusion weights; flow computed once per pair, downscaled to 640 px), `rife-torch` (RIFE v4.26 in PyTorch, CUDA or CPU, `rife_torch.py`), `rife` (`rife-ncnn-vulkan` binary, optional), `ffmpeg-mci` (`minterpolate`, per slowed span, trimmed/padded to the planned length). A hard-cut guard (`is_hard_cut`) repeats the nearer frame instead of blending across a scene cut. Output is frame-exact and accepts odd frame sizes. |
| C — constrained MT | `path_c_constrained_mt.py` | Duration = syllables / per-language rate (or a real-TTS `duration_fn`). `prompt`: syllable budget in the prompt. `nbest-rerank`: short/normal/long verbosity prompts plus T=0.8 samples, ranked by `abs(dur/target − 1) + λ(1 − chrF/100)` against the unconstrained translation. `iterative`: measure, then ask for an X % shorter/longer rewrite, up to k rounds, keep the best. Replies are cleaned (preambles, labels, notes) and validated (`candidate_problem`: empty, untranslated, prompt echo, runaway); unusable ones never win, and a result with none usable is `valid=False` and charged as a total miss by `duration_fit`. |

## Metrics

* **A:** `total_hold_s`, `n_holds`, `max_hold_s`, `disruption` (Σ motion × hold seconds), `pct_at_pause`,
  `motion_at_holds_rel` (motion at holds ÷ mean motion), `unabsorbed_s`.
* **B:** leave-one-out interpolation (drop frame *k*, rebuild from *k±1*, compare): `loo_psnr`, `loo_ssim`,
  `loo_ms_per_frame`. Only triplets with visible motion are scored, and cuts are excluded.
* **A and B outputs:** temporal smoothness of the rendered video: `diff_mean/std`, `spike_ratio` (holds show
  up as a freeze followed by a jump), `frozen_frac`.
* **C:** `dur_err_mean` (mean |pred/target − 1|), `pct_within_tol` (±10 %), `chrf_vs_ref`, `rounds_mean`, and
  LLM calls and tokens from the bench harness. The `unconstrained` row is the reference, so its chrF is 100 by
  construction.

## Measured operating point (research result, used by the demo)

The research study (`experiments/p1_anchors.py`, jobs 76999 / 77608) asked whether a lecture dub needs
line-level isochrony at all. One LP over the lecture (`anchors.py`) places lines and video holds; conditions
differ only in their windows. Result on 8 lectures: keeping each line inside the *visual state* (slide) it
belongs to needs less held video than line-by-line sync in every lecture (structural 10.95% -> 6.98% of
runtime), and with speed-up spent first (at most 1.10x) structural falls to 2.63%.

That condition is now one function, `anchors.plan_referential` (constants `MAX_RATE = 1.10`, `TAU = 0.5`,
`SPEED_FIRST_RATE_COST = 0.05`), called by the study script and by `experiments/demo_dub.py`;
`anchors.plan_isochrony` is the line-by-line baseline on the same LP. The ladder uses the same `MAX_RATE`.
`plan_timing` (above) keeps the BTP production band 0.92-1.15x; it is the baseline the study replaces.
On the demo window (structural, 205-245 s, job 87271) the shared plan needs 0.99 s of holds (2.5%) against 3.12 s for
line-by-line on the same LP and 4.5 s for the per-line greedy rule the demo used before.

## Run

```bash
python experiments/p1_isochrony.py --synthetic
python experiments/p1_isochrony.py --video lec.mp4 --segments dub.json --llm gemini:gemini-2.5-flash --backends dis,linear,ffmpeg-mci
python -m isdub.core.report runs/p1.jsonl --metrics total_hold_s,disruption,loo_psnr,dur_err_mean,pct_within_tol
```

`dub.json` is a list of `Segment` dicts: `start`, `end`, `text` (English), `translation`,
`meta.dubbed_duration`, and optionally `meta.pauses` and `meta.target_s`.

## Synthetic smoke run (plumbing check only; the scripted LLM is a lookup table)

The slow-motion paths need a residual to absorb, so the synthetic overflows are 35–45 %: all three segments
exceed the 1.15× cap, leaving 0.77 s of residual. **A** absorbed all of it in 3 holds (max 0.28 s, zero
disruption, because the holds landed in the clip's static spans). **B** leave-one-out: DIS **49.9 dB / SSIM
0.9996**, linear blend 36.8 dB / 0.994. DIS costs ~75–150 ms per synthesised 640×360 frame on CPU, linear
~10–30 ms. **C** duration error: unconstrained 0.89 → prompt 0.11 → n-best 0.06 (12 calls) → iterative 0.12
(7 calls).

## Expected trade-offs and what to measure on real lectures

* A is near-free and works when the lecturer is static; it fails on continuous writing. Track
  `motion_at_holds_rel` and run a small MOS-style A/B listening and viewing test.
* B with DIS is CPU-viable for slides and talking heads; strokes on a blackboard and large occlusions are
  where RIFE-class models should win. Run LOO on real footage before trusting either.
* C moves the cost to the LLM. n-best has the best fit and costs about 4× more calls than `prompt`;
  `iterative` is adaptive. Calibrate the syllable rate per voice with `isdub.core.text.fit_rate` on real TTS
  output, or pass `duration_fn` to synthesise each candidate.
* The paths compose: C shrinks the residual, A absorbs what falls on pauses, and B handles the rest.

## Limitations and next steps

* The motion cost does not see *what* moves. A hold during handwriting is worse than one during a pointer
  move. Next: weight the cost by a writing or hand detector, or by optical-flow magnitude in a board ROI.
* `rife` (ncnn) runs one process per frame and needs Vulkan; use `rife-torch` on CUDA clusters.
* The duration estimator (`isdub.core.text.count_syllables`) over-counts digits (2 per digit: "2024" → 8
  vs 5 spoken), spells every all-caps token ("CUDA" → 4 vs 2) and under-counts notation like "O(n log n)".
  Normalise numbers/acronyms to their spoken form before estimating, or pass a real-TTS `duration_fn`.
* Stress results and what breaks each path: [`stress_p1.md`](stress_p1.md).
* C fidelity uses chrF against the unconstrained output. Next: COMET-Kiwi or back-translation for a
  reference-free score, plus real TTS durations.
