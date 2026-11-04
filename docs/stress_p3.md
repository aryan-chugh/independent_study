# P3 stress suite: making and breaking the prosody paths

```bash
python experiments/stress_p3.py            # 232 trials, all three F0 trackers (~4 min CPU)
python experiments/stress_p3.py --quick    # CI size
python experiments/stress_p3.py --llm hf:Qwen/Qwen3-8B@4bit   # adds real-LLM tagger and aligner rows (ADA)
```

The case generators are in `isdub/stress/p3_cases.py`, and every case carries ground truth. Output goes to `runs/stress_p3.jsonl` and `runs/stress_p3/summary.md`, which ends with a failure analysis listing every crash or below-threshold result.

**Ground rule:** the synthetic stress used by the unit tests (+5 semitones, +6 dB, no loudness jitter) is too easy to tell methods apart. Every degraded case therefore starts from a *realistic* profile: +3 st, +4 dB, ×1.2 lengthening and ±1.5 dB natural word-to-word loudness variation, over 10 sentences and 71 words.

## Cases

| Kind | Cases |
|---|---|
| Speech | clean, unit-test profile, monotone (±1.5 / ±3 dB jitter; truth: no stress), expressive, subtle (+1.5 st, +2.3 dB), white noise at 20/10/5/0 dB, 5-talker babble at 10/5/0 dB, music bed at 10/5 dB, 70 Hz voice, 350 Hz voice, 300 Hz voice peaking at about 450 Hz (above the 400 Hz ceiling), missing fundamental (octave trap), timestamps jittered by ±50 / ±150 ms, 15 % of words deleted |
| Dub | expressive dub at 0.8×/1.0×/1.25× speed, flat dub |
| Align | 10 code-mixed lines, plus 5 fully Hindi lines with no shared terms. Strategies: position-only, lexicon, scripted-correct LLM, LLM returning `"2"` strings, LLM returning prose, LLM returning out-of-range indices |
| Sentences | translator merged two sentences; translator split one |
| SSML | `<`, `&`, a literal `<break time="10s"/>`, `</speak>`, quotes, `\x00 \x0c \x1b`, CDATA/comments, entities, emoji/math; a voice name containing `"&<` |
| Tagger | 15 LLM replies: well-formed, fenced, bare list, index-keyed dict, prose, truncated, missing half, out-of-range `i`, unknown labels, `" EMPHATIC "`, string `emphasis_words`, intensities `"high"`/`None`/`"NaN"`/`7`/`1e9`/`"inf"`, `"1.0"` indices, non-dict items, an exception (CUDA out of memory) |
| Contour | identical, non-uniformly warped copy (0.75× then 1.4×), different sentences in the same style, mirrored contour, flat |
| Reference | half the file clean and half under 5 dB babble, noisy half first or second |

## What broke and what was fixed

| Path | Bug found | Fix |
|---|---|---|
| A SSML | Azure SSML invalid whenever the voice name had a quote, `&` or `<`, because `escape()` does not escape quotes in attributes | `quoteattr` for every attribute |
| A/B SSML | One control character (`\x0c`, `\x00`, `\x1b` from PDF/OCR text) made the whole document unparseable | XML-forbidden code points map to spaces everywhere a target is tokenised, so alignment indices stay consistent |
| A align | LLM aligner dropped `{"gradient": "2"}`, which made alignment accuracy 0 on all pure-Hindi lines | `_as_index` accepts `3`, `"3"`, `3.0`, `"3.0"` and rejects booleans and junk; source words are matched case- and punctuation-insensitively |
| A align | An empty lexicon variant matched every token | Empty variants ignored |
| A sentences | A merged or split translation could only raise | New `align_sentences` (Gale & Church 1993 DP over 1-1, 2-1 and 1-2 beads); both cases recovered exactly. `build_ssml` still refuses a count mismatch rather than misaligning silently |
| B tagger | A bare JSON list crashed it (`'list' object has no attribute 'get'`) | `_items` accepts `{"items": [...]}`, a bare list or an index-keyed dict, and skips non-dict items |
| B tagger | An LLM exception (OOM, timeout) crashed the whole lecture | Per-batch `try`: that batch falls back to rules and `tagger.failures` counts it |
| B tagger | `" EMPHATIC "` became neutral (accuracy 0.0), `"1.0"` indices were dropped, a string `emphasis_words` was iterated character by character, and `"NaN"` intensity leaked as NaN | Labels are stripped and lower-cased, with a synonym map (excited → enthusiastic and others) and the rule style for anything still unknown; `float(str(i))` indices; strings wrapped into lists; non-finite intensities become 0.5 and finite ones are clipped |
| C reference | Picked a window 100 % inside the noisy half. The "SNR" was voiced energy over a *file-wide* floor, so speech buried in babble looked louder and therefore "cleaner" | SNR is measured against each window's own pause floor; pitch spread uses an interquantile range, since octave errors in noise inflate a plain std. Both orderings now land 100 % in the clean half |
| Metrics | Unconstrained DTW gave *unrelated* contours r = 0.91 and a flat dub r = 0.49, because one sample could map onto long runs of the other | Symmetric P=1 step pattern (slope ½–2), with an unconstrained fallback beyond 2×, plus a null-baseline `f0_corr_dtw_excess` (score against mismatched sentences) |

Contour metrics after the fix:

| Case | DTW r | Excess | Range ratio |
|---|---|---|---|
| identical | 1.00 | +0.50 | 1.00 |
| warped copy | 0.99 | +0.49 | 1.01 |
| other sentences, same style | 0.47 | −0.14 | 1.02 |
| mirrored contour | 0.05 | −0.49 | 0.99 |
| flat dub | 0.00 | 0.00 | 0.00 |

## Results that stand, after the fixes

| Tracker | Mean emphasis F1 (non-monotone cases) | Mean GPE | Mean VDE | Time for 25 s of audio |
|---|---|---|---|---|
| fastyin (NumPy YIN) | 0.953 | 0.017 | 0.143 | 0.66 s |
| librosa yin | 0.942 | 0.027 | 0.160 | 0.37 s |
| pYIN | 0.950 | **0.004** | 0.168 | 2.61 s |

**Emphasis and F0 analysis**
- **Monotone speakers:** no stress is invented. The false-positive rate is 0 to 1.4 %, with one word in 71 under ±3 dB jitter with pYIN.
- **Easy cases:** time-scaling the dub by 0.8× to 1.25× keeps dub emphasis recall at 1.0; the flat dub scores 0.08.
- **Unaffected by:** jittered or missing timestamps, music at 10 dB, 70 Hz and 350 Hz voices, and the missing-fundamental trap.
- **Genuine failures** (in `summary.md`, not fixed):
  - **Subtle stress (+1.5 st, +2.3 dB):** F1 is 0.47 for every tracker (P 0.80, R 0.33). This is a feature-and-threshold limit, not a tracker problem. Next step: fit the fusion weights and threshold on annotated NPTEL speech.
  - **0 dB SNR:**
    - All trackers' voicing breaks down (VDE 0.60 to 0.71).
    - librosa `yin` reaches GPE 0.29 and F1 0.63 in 0 dB babble.
    - librosa `yin` has no periodicity-based voicing decision of its own, so in noise its energy gate marks every pause voiced; it sits at VDE 0.26 from 10 dB down. Prefer pYIN, or fastyin when speed matters.
    - Denoising first, for example with the Demucs vocals stem, is the next experiment.
  - **High voice peaking at about 450 Hz:** GPE stays at 0.04 to 0.06 and F1 at 1.0, so the fixed 400 Hz ceiling needs no adaptive range yet.

**Alignment, sentences and fusion**
- **Alignment accuracy**
  - Lexicon and correct LLM: 1.00 on both code-mixed and pure-Hindi lines.
  - Position-only: 0.75 on code-mixed lines and 0.00 on pure Hindi. SOV reordering makes position useless once no term is retained.
  - LLM replies that are prose or out of range fall back to position.
  - Retained English terms are found 100 % of the time with every strategy.
- **Fusion** keeps perfect semantic labels at 1.0 on clean, monotone, expressive and 5 dB speech. It does *not* repair rule labels (0.7 → 0.7): it can only upgrade neutral or explanatory sentences.
- **Unknown labels:** an LLM answering "Excited" for everything now maps to enthusiastic, giving accuracy 0.1 against 0.7 for rules. That is a deliberate trust-the-LLM choice, recorded here as a trade-off.

**Path C cloning**
- XTTS-v2 and Indic Parler-TTS are not installed on the laptop, so this is listed as "needs ADA GPU run".
- Only reference selection was stress-tested.
