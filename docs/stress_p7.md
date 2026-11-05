# P7 stress suite: making and breaking regional tonality

`python experiments/stress_p7.py [--quick] [--f0 harvest|dio]` runs 123 trials over adversarial
inputs with known ground truth and writes `runs/stress_p7/summary.md`. A **FAIL** means a guarantee
the code makes was broken; **WEAK** means the code behaves as designed on an input beyond what the
method can do. The last full-size run (Harvest F0 inside the transplant) gave **0 FAIL, 4 WEAK**; after the final analysis changes (rows 10-12) the `--quick` suite gives **0 FAIL, 7 WEAK** (the extra WEAK rows are 0 dB noise, now attempted and reported honestly instead of being skipped silently).

| path | cases | ok | WEAK | FAIL | what is exercised |
|---|---|---|---|---|---|
| features | 26 | 25 | 1 | 0 | F0 median / rate recovery under noise, rate, register, octave traps |
| A-default | 26 | 23 | 3 | 0 | duration, pitch limit, timbre, octave jumps, voicing, protected spans |
| A-aggressive | 5 | 5 | 0 | 0 | the large envelope (`Limits.aggressive()` + final tones + templates) |
| A-extreme | 16 | 16 | 0 | 0 | 8 absurd target profiles x {plain clip, clip with an English term} at alpha = 1 |
| A-misuse / A-tonal | 2 | 2 | 0 | 0 | conflicting options refused; no F0 reshaping for tonal languages |
| profile | 13 | 13 | 0 | 0 | 12 corrupted fingerprints + a language with no clips |
| C-ssml / C-rules | 18 | 18 | 0 | 0 | markup injection, control characters, 20 000-character text, NaN fingerprint |
| B-wrappers / timbre gate / retrieval | 14 | 14 | 0 | 0 | missing engines, XTTS and Telugu, converter that flattens / stretches / crashes |
| classifier | 3 | 3 | 0 | 0 | single language, one speaker group, posterior of silence |

## Inputs

Whispered and breathy speech; creaky 70 Hz and 55 Hz voices (below the 60 Hz F0 floor); a 380 Hz voice;
an octave-error trap (strong 2nd harmonic, weak fundamental); 10 dB and 0 dB noise; clipping; 8, 22.05 and
44.1 kHz audio; stereo; 2 s of silence; a DC-only signal; NaN samples; 0.25 s and 0.5 s clips; a 0.2-20 s
duration sweep; an English term protected inside a sentence, the whole clip protected, and inverted / NaN /
out-of-range protected spans.

## Bugs the suite found (and the fixes)

| # | Symptom | Cause | Fix |
|---|---|---|---|
| 1 | A constant (DC-only) input came back as noise (MFCC cosine -0.91) | The transform ran on audio with no speech | `status: skipped: no voiced speech to reshape`, original returned unchanged |
| 2 | A timbre converter that flattened everything to a constant was **accepted** | The gate compared F0 span and rate only when both were measurable; "not measurable" passed | Gate rejects when pitch or rhythm stops being measurable after conversion |
| 3 | "Pitch change <= 2.5 st" broken: shifts of 5.2 st | Harvest produced frames 14-19 st above the median (tracker outliers); the absolute-range clamp then pulled them back by more than the per-frame limit | The delta is re-clipped to the per-frame limit after the range clamp; the octave corrector's tolerance was also widened |
| 4 | At 8 kHz only 17-53 of 305 voiced frames survived the vocoder round trip | WORLD's D4C aperiodicity estimator degenerates below ~16 kHz | Audio is processed at >= 16 kHz internally and returned at the original rate (335 / 305 voiced frames afterwards) |
| 5 | Octave jumps were baked into the resynthesised audio | The raw F0 track was resynthesised as is | The same octave corrector used for analysis is applied before resynthesis |
| 6 | English terms moved in time after retiming | Duration renormalisation was global, so earlier retiming shifted later protected spans | Renormalisation is done per section between protected spans, so a protected span starts at the same sample as before |
| 7 | Declination estimates were confounded by the boundary tone | The slope fit included the phrase-final ramp | The last 300 ms are excluded from the declination fit |
| 8 | A malformed fingerprint JSON raised a bare `TypeError` | `Fingerprint(**d)` | A clear `ValueError("fingerprint JSON is malformed ...")` |
| 9 | The IndicTTS sample came from one speaker | Shards are ordered by speaker and the loader stopped inside the first; the `gender` column is also unreliable (Bengali says "male" everywhere) | Equal draw per shard; speaker taken from the utterance id (`...bengalifemale_...`) or the 0/1 code |
| 10 | Every saved fingerprint set was refused on load ("built with template library X, got Y") | The library id was hashed at 3 decimals but the JSON stores 4 | Centroids are rounded to the stored precision at construction; regression test added |
| 11 | A 70 Hz voice read as unvoiced after a downward tilt | The transform pushed F0 below the 60 Hz tracker floor | Transformed F0 stays inside 66-400 Hz unless the frame was already outside |
| 12 | Compressed speech with no pauses was classed as non-speech; noise could count as speech | `floor + 10 dB` exceeded every frame when there was no silence; no periodicity check | The speech threshold is capped 12 dB below the loud-speech level; a clip is usable only with >= 30 voiced frames and median F0-lag autocorrelation >= 0.4 (noise scores about 0, speech 0.7-0.98) |

Two further items were test-side, not library bugs: the synthetic generator's F0 ground truth was the
*starting* pitch rather than the median (it made a 1 s clip look 2.7 st off), and the voiced-share metric
was inflated by vocoder noise in gaps (replaced by a voiced-frame-count ratio).

## What remains weak (and is reported, not hidden)

| Case | Result | Reading |
|---|---|---|
| Octave-error trap (6x 2nd harmonic) | measured median F0 is **+11.3 st** off; articulation rate and spread are also distorted | Fingerprints from audio with this property would be wrong. Real read speech rarely looks like this, but low-quality telephone audio might |
| 380 Hz voice | MFCC cosine 0.915 after the transform (0.923 with alpha = 0) | The cost is the vocoder at very high F0, not the transform |
| 0 dB noise and 0.2 s clips | transform skipped: no voiced speech found | Correct refusal, not a transform |
| 55 Hz voice (below the 60 Hz floor) and whispered speech | no voiced frames to reshape, returned unchanged | By design |

Also visible in the full results table: at 10 dB noise the syllable-nucleus detector returns NaN for the
articulation rate (rate is not measurable there), and extreme-profile runs at alpha = 1 stay within every
limit (duration exact, pitch shift <= 2.5 st, MFCC cosine >= 0.99 for normal voices).

## Not covered here

* Real TTS output (no TTS engine is installed on the development laptop); P7 Path B's model calls need a GPU node.
* Intelligibility measured by ASR on stressed audio (see `docs/p7_regional.md`: CER is measured on real
  read speech for Hindi, Bengali and Telugu only, because Whisper has no Odia model).
* Listener judgements: nothing here says the output sounds more native to anyone.
