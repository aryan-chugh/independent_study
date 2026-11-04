# P4: Sub-optimal syntactic chunking

**Problem.** A 50-minute lecture has to be cut into chunks of about 30 s before translation. Cutting at fixed intervals or at arbitrary silences splits clauses, and an MT system that is given half a sentence translates it badly. Production today chooses the run of whole sentences whose duration is closest to 30 s, using the full stop as a proxy for a complete thought. The full stop, however, comes from the ASR, and Whisper both drops full stops and invents them at hesitations.

**Input.** Word timestamps (faster-whisper, whisper-timestamped, or a flat JSON list; see `isdub.core.types.load_words_json`), plus optional audio for VAD.

## Paths as implemented

All decoders that are not greedy share one solver. `dp.segment_dp` is a globally optimal segmentation by dynamic programming. It minimises the following sum over chunks and cuts:

```
Σ_chunks  w_dur·((dur − 30)/30)² + chunk_cost  +  Σ_cuts boundary_cost
```

This is subject to `8 s ≤ dur ≤ 45 s`, and the tail chunk may be shorter. The inner loop is vectorised: O(cuts × window) takes about 1 ms per lecture-minute. If the constraints are infeasible, they relax automatically: first all word gaps become candidates, then the maximum duration is lifted.

- **Baselines** (`baseline.py`):
  - `sentence_greedy`, the production heuristic. It is faithful to the BTP description, including splitting an over-long chunk at its longest inter-word pause.
  - `fixed_interval` and `silence_greedy` (longest pause in a 20–40 s window), as naive references.
- **Path A: NLP-acoustic hybrid** (`path_a_hybrid.py`).
  - Candidate cuts are pauses of at least 0.25 s. `confirm_pauses_with_vad` can re-measure them against the VAD silence map instead of ASR word ends, which drift.
  - A single spaCy dependency parse of the whole transcript gives, for every gap, the **number of dependency arcs crossing it**, computed with a difference array in O(n). Zero crossings means the left side is grammatically closed.
  - Two further linguistic checks:
    - A **closed-class veto:** an English clause cannot end after a determiner, preposition, conjunction or possessive. Fillers are skipped over, so `the um |` still dangles. This is what defeats spurious ASR full stops at hesitations.
    - A **fragment penalty** for chunks with no subject–verb clause.
  - `strict=True` refuses crossing or dangling cuts outright unless nothing else is feasible.
- **Path B: causal predictive chunking** (`path_b_causal.py`).
  - A tiny causal LM (distilgpt2 by default; SmolLM2-135M as a drop-in) reads the **unpunctuated, lowercased** stream.
  - After each word it scores `P(next token ∈ {".", "?", "!", "\n"} | prefix)`.
  - Because the model is causal, one forward pass per sliding window (256 tokens, stride 128) gives exactly the streaming scores.
  - Decoders:
    - `threshold_chunk`: streaming. Cut at the first score > θ once the chunk is at least 20 s long; force a cut at 45 s.
    - `lm_dp_chunk` ("B+DP"): `−log p` as the boundary cost in the Path A objective.
    - `fuse_with_pauses`: adds the pause as logit-space evidence, because the LM cannot see timing.
  - `heuristic_boundary_probs` is a model-free fallback built from pause length, discourse-marker cues and closed-class words. It keeps the path running when no HF model is available.

## Metrics (`metrics.py`)

- **clean_cut_rate:** cuts within ±1 word of a true sentence end. Recall is meaningless, because only about every 5th sentence end should become a cut.
- **mid_clause_split_rate:** cuts that cut a dependency arc in the parse of the *gold-punctuated* text.
- Chunk duration mean, std, and share in [20, 40] s.
- **det_P/R/F1:** for the score-based detectors, how well they find every sentence end.
- `--llm` adds **downstream_chrf**: chunk-wise translation scored against sentence-wise translation, i.e. the translation cost of the cuts.

## Synthetic benchmark

`synthetic.py` builds a ~8-minute structural-analysis lecture: 63 sentences, about 1000 words, with syllable-timed words. It is designed to trap the naive methods:

- hesitation pauses of 0.7–1.6 s inside sentences, half of them with `um`, `uh` or `so`
- 15% fast sentence transitions
- noisy ASR punctuation: 15% of full stops dropped, and a full stop inserted at 40% of hesitations

Gold sentence ends come from the clean text.

Mean of 3 seeds (`--seeds 0 1 2`), CPU only:

| path | variant | latency s | clean cuts ↑ | mid-clause splits ↓ | dur mean | dur std | in 20–40 s |
|---|---|---|---|---|---|---|---|
| baseline | fixed 30 s | 0.00 | 0.34 | 0.89 | 28.6 | 5.1 | 0.96 |
| baseline | silence greedy | 0.02 | 0.40 | 0.60 | 28.9 | 7.4 | 0.94 |
| baseline | **production sentence-greedy** | 0.01 | 0.89 | 0.13 | 29.3 | 3.6 | 0.98 |
| A | parser + DP | 0.89 | **0.95** | **0.05** | 30.5 | 4.0 | **1.00** |
| A | parser + DP, punctuation stripped | 0.83 | 0.91 | 0.14 | 37.3 | 5.9 | 0.55 |
| B | heuristic + DP (no model) | 0.35 | 0.94 | 0.06 | 35.1 | 5.5 | 0.80 |
| B | distilgpt2 threshold | 9.2 | 0.56 | 0.48 | 29.0 | 9.4 | 0.83 |
| B | distilgpt2 + DP | 9.0 | 0.84 | 0.16 | 34.5 | 6.5 | 0.73 |
| B | distilgpt2 × pause + DP | 8.7 | **1.00** | **0.00** | 34.4 | 6.1 | 0.75 |

Readings:

1. Path A cuts mid-clause splits by about 3× compared with production, while keeping chunks on target. Most of the gain comes from the closed-class veto: before it was added, spurious ASR full stops at hesitations pulled Path A below the baseline on seed 0 (clean 0.64).
2. With the threshold decoder, distilgpt2 on unpunctuated lowercase text is a weak sentence-end detector (F1 ≈ 0.3). Global DP decoding and late fusion with pauses turn the same scores into the best cut placement in the table.
3. Every Path B variant drifts toward longer chunks (34–35 s). It is the remaining knob (`w_dur`) to tune against downstream translation quality.
4. Model latency was measured on a 4-core laptop with other jobs running. distilgpt2 load is a one-off ~45 s, plus the HF download on first use.

## Running

```bash
python experiments/p4_chunking.py --synthetic --seeds 0 1 2
python experiments/p4_chunking.py --synthetic --lm HuggingFaceTB/SmolLM2-135M
python experiments/p4_chunking.py --words lecture_words.json --audio lecture.wav \
       --gold-words corrected_words.json --llm gemini:gemini-2.5-flash
```

On real data without `--gold-words`, the gold ends are the ASR's own full stops. That favours the production baseline, so correct the punctuation of a few lectures by hand for a fair gold set.

## Limitations and next steps

- The synthetic timing model is simple. Validate on real NPTEL faster-whisper output with hand-corrected punctuation.
- Downstream chrF (chunked vs sentence-wise MT) is the metric that actually matters. Run it with a real LLM before choosing weights.
- Try a punctuation-restoration model (e.g. a small token classifier) as a third Path B scorer. Then a DP over all three scores, parser crossing, LM completion and pause, is a natural final system.

## Stress testing

`experiments/stress_p4.py` runs every path over 13 adversarial transcripts: no punctuation, a 90 s run-on, filler traps, broken timestamps, abbreviations, multi-minute gaps, empty input, other targets and Hinglish. See [stress_p4.md](stress_p4.md) for the results and the bugs it fixed.

All chunkers now repair timestamps on entry and handle empty input. They never emit a chunk longer than `max_dur`, except a single word longer than that limit. Path A parser+DP and the LM×pause DP have the fewest failures: no hard-constraint violations, and clean cuts of 0.96–0.97 on average.
