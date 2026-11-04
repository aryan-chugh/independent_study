# P4 stress suite: breaking the chunkers

`experiments/stress_p4.py` runs every P4 path over the 13 adversarial transcripts in
`isdub/stress/p4_cases.py`. The paths are the three baselines, three Path A variants,
and Path B with the heuristic and with a causal LM (distilgpt2 by default).
It writes `runs/stress_p4.jsonl` and `runs/stress_p4/summary.md`.

```bash
python experiments/stress_p4.py                                   # distilgpt2 if cached
python experiments/stress_p4.py --quick --lm none
python experiments/stress_p4.py --lm HuggingFaceTB/SmolLM2-360M    # on ADA
```

## Cases

| case | attack |
|---|---|
| control | the default synthetic lecture, with ASR punctuation noise |
| no-punctuation | ASR returns no punctuation at all |
| runon-90s | one 87 s sentence of 13 clauses; must respect `max_dur` and cut at clause ends |
| short-sentences | 140 sentences of 1–3 words |
| filler-trap | 30 mid-clause hesitations padded to > 2 s, longer than most sentence pauses |
| bad-timestamps | about 18 % of words overlapping, zero-length or out of order |
| abbreviations | Dr., i.e., e.g., Fig. 2, Eq. 3, U.S., 3.5, closing quotes, ellipsis |
| long-gaps | 2.5 and 4 minute silences (the lecturer writing on the board) |
| tiny / empty | 4 words / no words |
| target-15s / target-45s | other chunk targets (min = target/3, max = 1.5 × target) |
| hinglish | unpunctuated romanised Hindi–English code-switching |

Gold sentence ends come from how each case was built, never from punctuation
heuristics. Metrics:
* `clean_cut_rate` and `mid_clause_split_rate`, the latter on the parse of the gold-punctuated text.
* Duration statistics.
* `cut_f1` against the oracle: the best chunking that uses only true sentence ends. This is reported but not thresholded, because many cut sets are equally good.
* Hard-constraint audits: `too_long`, `too_short` and `invalid_bounds`. The last chunk is exempt, and so is a short chunk that is forced because the next word would break `max_dur`.

## Results (offline, distilgpt2)

Mean over 13 cases; violations are summed:

| path | clean cuts | mid-clause splits | violations | latency |
|---|---|---|---|---|
| A parser + DP | **0.96** | **0.05** | 0 | 0.40 s |
| B distilgpt2 × pause + DP | **0.97** | **0.05** | 0 | 0.11 s (+ LM pass) |
| B heuristic threshold | 0.94 | 0.08 | 0 | 0.03 s |
| B heuristic + DP | 0.93 | 0.08 | 0 | 0.17 s |
| A parser + DP, no punctuation | 0.90 | 0.13 | 0 | 0.38 s |
| A parser + DP, strict | 0.89 | 0.13 | 0 | 0.41 s |
| production sentence-greedy | 0.88 | 0.15 | 2 too short | 0.02 s |
| B distilgpt2 + DP | 0.85 | 0.16 | 0 | 0.10 s |
| B distilgpt2 threshold | 0.68 | 0.38 | 0 | 4.3 s (LM pass) |
| silence-greedy (reference) | 0.62 | 0.45 | 0 | 0.01 s |
| fixed 30 s (reference) | 0.50 | 0.74 | 3 too short | 0.01 s |

## What broke, and what was fixed

These were real bugs, fixed in `isdub/p4_chunking` and covered by `tests/test_stress_p4.py`:

1. **Out-of-order timestamps** broke the DP's sorted-time binary search, and overlapping or zero-length words produced negative durations. `repair_timestamps` now runs at every chunker's entry point. It makes times monotonic and leaves the text and indices unchanged.
2. **Empty transcripts** crashed `fixed_interval` (`words[0]`), and `sentence_greedy` returned the impossible boundary list `[-1]`.
3. **`threshold_chunk` could exceed `max_dur`** in three ways:
   - the final chunk was never checked;
   - when no word reached `min_dur` before an overflow, it cut *after* the gap;
   - after a forced cut it skipped the words between the cut and the overflow point.
4. **`silence_greedy` and long gaps:** when no word fell in the `[min, max]` window it stopped cutting, leaving one oversized chunk for the rest of the lecture. Every window also scanned to the end of the transcript, which is O(n²).
5. **`_split_long` (production baseline)** recursed once per split and recomputed pauses over the whole lecture each time. On a 40-minute unpunctuated transcript it would hit Python's recursion limit. It is now iterative.
6. **Abbreviations as sentence ends:** "Dr.", "i.e.", "e.g.", "Fig.", initials and "U.S." counted as sentence ends. That polluted the gold derived from real transcripts as well as the baseline's cuts.
7. **Metrics:** empty input crashed `duration_stats`. Boundary validity and hard constraints were never audited, and `constraint_violations` now covers both.

## Remaining weaknesses (genuine, not fixed)

* **The production baseline** trusts ASR punctuation. With none, it falls back to longest-pause splits: 0.25 clean cuts and one chunk below `min_dur`. The same happens on unpunctuated Hinglish.
* **distilgpt2 with a threshold** is the weakest learned option. Its sentence-end probability on unpunctuated text is noisy, and the filler trap and Hinglish break it (clean cuts 0.20 on Hinglish). Fusing the LM with pause evidence and decoding with the DP fixes most of this (0.97).
* **The strict and no-punctuation Path A variants** lose ground on unpunctuated or code-switched input: the English parser is out of domain for romanised Hindi.
* **Hinglish** has no good boundary signal for any English-trained component. A multilingual LM, e.g. Qwen2.5-0.5B or SmolLM2, should be tried on ADA.
