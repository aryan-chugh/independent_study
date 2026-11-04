# P3: Prosody and pedagogical emphasis loss

**Problem.** Standard TTS reads the dubbed lecture in a flat voice, so the professor's stress on key concepts, the rising "do you see why?" and the slow-down on a warning all disappear. The IS document rates feasibility as **low**, because source and target audio differ in length and word order. The goal here is therefore modest: cheap, measurable transfer of *where* and *how strongly* the lecturer emphasised, not a copy of their contour.

Code: `isdub/p3_prosody/` · benchmark: `experiments/p3_prosody.py` · tests: `tests/test_p3_prosody.py`

## Shared analysis (`analysis.py`)

| level | features |
|---|---|
| frame (10 ms) | F0 via pYIN (`--f0 pyin`, accurate) or a vectorised NumPy YIN (`fastyin`, about 50x real time, no numba JIT), plus RMS energy |
| word | 90th-percentile F0 in semitones relative to the speaker's median, mean energy, per-syllable lengthening, preceding pause |
| emphasis | z-scores fused as 0.4·pitch + 0.3·energy + 0.2·lengthening + 0.1·pause, then re-standardised. A word counts as emphasised when the score is ≥ 1σ, it is in the top 25 %, and it is not a function word |
| sentence | pitch level and range (p90 − p10), syllable rate, final slope (> 4 st/s means rising), pause after |

All pitch is expressed relative to the speaker, so a TTS voice in a different register is not penalised.

## Path A: acoustic-driven SSML (`path_a_ssml.py`)

- **Sentence level:** `<prosody rate pitch volume>` is computed from the sentence's deviation from the speaker baseline, multiplied by transfer gains (rate 1.0, pitch 0.7, volume 0.5) and clamped to ±15 %, ±3 st and ±4 dB. Azure output also gets `range` and a final-rise `contour`.
- **Word level:** `<emphasis level="strong|moderate">` is used by default. A local `<prosody pitch volume>` bump is available for engines that ignore `<emphasis>`.
- **Breaks:** `<break>` lengths come from the lecturer's real pauses, clamped to 150 to 1200 ms.
- **Cross-lingual alignment** tries three strategies in order:
  1. *Retained term:* code-mixed output keeps "gradient" in Latin script, so an exact match is found.
  2. *Lexicon or LLM aligner:* one call per sentence, numbered target tokens, JSON answer.
  3. *Relative position:* snaps to the nearest content word. It is weak but never fails.

The output is escaped and checked with `xml.etree`.

## Path B: semantic prosody injection (`path_b_semantic.py`)

- **Classifier:** an LLM labels each sentence with a style (`neutral, explanatory, emphatic, enthusiastic, questioning, cautionary, summarising`), an intensity in [0, 1] and up to 3 stressed words.
  - It runs batched, by default 8 sentences per call, so a 50-minute lecture (about 400 sentences) costs about 50 calls.
  - Labels are validated: an unknown style becomes `neutral`, and stressed words that do not occur in the sentence are dropped as hallucinations.
  - A regex rule tagger is the zero-cost baseline and fills any sentence the LLM drops.
- **Renderers:**
  - bracket audio tags (`[very emphatic] …`, ElevenLabs-v3 style);
  - natural-language voice descriptions for description-conditioned TTS (ai4bharat **Indic Parler-TTS**);
  - SSML style presets, scaled by intensity.
- **`fuse()`** is a deterministic hybrid. Semantics decide the *kind* of sentence; acoustic arousal (pitch range and loudness relative to the speaker) decides *how strongly*. A measured final rise turns a neutral label into `questioning`. Stressed words that both sources agree on are ranked first.

## Path C: latent-space voice cloning (`path_c_cloning.py`)

- `XTTSCloner` wraps XTTS-v2 (`pip install coqui-tts`, which supports `hi`) and `IndicParlerTTS` wraps Indic Parler-TTS. Both are lazy and optional; the benchmark runs them with `--clone`.
- `select_reference()` is always available and cheap, at about 15 ms per minute of audio. It picks the 6 to 10 s window that maximises expressiveness (F0 semitone std), continuity (voiced fraction) and cleanliness (voiced level above the file's noise floor), and penalises pauses and clipping.
  - This targets the BTP finding that cloning copied the muffled microphone: a clean reference matters more than the model.

## Metrics (`metrics.py`)

| metric | meaning |
|---|---|
| `f0_corr` | Pearson r of per-sentence time-normalised F0 contours (semitones) |
| `f0_corr_dtw`, `f0_dtw_dist` | r along the path, and mean step cost, after banded, slope-constrained DTW (symmetric P=1, local slope ½–2) of z-normalised contours (allows local re-timing) |
| `f0_corr_dtw_excess` | `f0_corr_dtw` minus the same score against *mismatched* sentences. Any two declining contours correlate after warping, so only the excess says the dub follows *this* sentence (identical ≈ +0.5, different sentences ≈ −0.1) |
| `range_ratio` | dub ÷ source semitone std: how much expressiveness is retained (flat TTS ≈ 0) |
| `dub_flatness_st` | dub semitone std |
| `energy_corr` | time-normalised energy-contour correlation |
| `dub_emph_recall` | share of target words that should be stressed and are prominent in the dub (needs dub word timings) |

Contours that move less than 0.1 st are treated as flat, so z-normalisation cannot turn noise into a "shape".

## Run

```bash
python experiments/p3_prosody.py --synthetic
python experiments/p3_prosody.py --audio lec.wav --words words.json --translations hi.txt \
    --llm gemini:gemini-2.5-flash --tts-audio dub.wav --tts-words dub_words.json [--clone]
```

Synthetic speech (`synthetic.py`) has known stressed words, a question rise and declination. It provides three renditions: source, flat TTS and expressive TTS. In the synthetic run:

- emphasis detection reaches F1 = 1.0;
- alignment accuracy is 0.75 with retained-term plus position, and 1.0 with a lexicon or the LLM aligner;
- style accuracy is 1.0 for the LLM tagger and 0.5 for rules;
- DTW F0 correlation is 0.65 for the expressive dub against 0 for the flat one, and range ratio is 1.25 against 0.03.

The adversarial suite (`experiments/stress_p3.py`, see [stress_p3.md](stress_p3.md)) found and fixed:
- invalid SSML from quotes in voice names and from control characters;
- crashes in the style tagger;
- string indices from the LLM aligner being dropped;
- cloning-reference selection preferring noisy audio;
- DTW correlation inflated on unrelated contours.

It also added `align_sentences` (Gale & Church) for translations that merge or split sentences.

## Expected trade-offs and limitations

- **Path A:** zero API cost, deterministic and runs in milliseconds after analysis. It is only as good as the alignment; position fallback is often wrong for SOV reordering, as the synthetic "extremely" → "ज़रूरी" case shows. Engines also differ in which SSML they honour.
- **Path B:** captures *intent* (warnings, questions) that acoustics alone miss, at about 1 call per 8 sentences, but non-deterministic. Fusion makes it robust to labels that disagree with the actual delivery.
- **Path C:** no markup is needed and speaker identity comes along with the voice, but it needs a GPU for real-time use, and controlling *where* emphasis lands is impossible.
- **Open issues:**
  - Hindi word timings for the dub (needed for `dub_emph_recall`) require forced alignment of the TTS output.
  - The emphasis weights were set by hand; fitting them on a small annotated NPTEL set is the obvious next step.
  - A listening test (MUSHRA or a CMOS "which sounds more engaged?") should validate the metrics.

**References:**
- Mauch & Dixon 2014 (pYIN)
- de Cheveigné & Kawahara 2002 (YIN)
- W3C SSML 1.1
- Lyth & King 2024 (Parler-TTS natural-language descriptions); ai4bharat Indic Parler-TTS
- Casanova et al. 2024 (XTTS)
