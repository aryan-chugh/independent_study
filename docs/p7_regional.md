# P7: Regional tonality without deep training

**Problem.** A dub in Bengali, Odia or Telugu can be word-perfect and still sound like one prosody
laid over every language: the same phrase melody, the same rhythm. P7 asks how much of a language
community's *prosodic character* (pitch span, phrase-final movement, speaking rate, rhythm,
pausing) can be carried into synthetic speech with signal processing, retrieval and rules, and no
model training, and how to measure whether it moved.

Everything below is a **hypothesis kit with measurement**, not an established recipe. The survey
(`docs/SOTA_P7_REGIONAL.md`) found no published, verified per-language table of rhythm metrics
for Hindi, Telugu or Odia, almost no Odia or Telugu intonation studies, and no study validating
"regional prosody transfer" for dubbing. So every profile number here is *measured by this code on open
corpora*, labelled with its corpus and uncertainty, and nothing is hard-coded about how any community
speaks.

## What is measured, what is assumed

| Item | Status |
|---|---|
| Fingerprints (pitch span, declination, phrase-final movement, nucleus rate, rhythm proxies, pauses, contour-template usage) | **Measured** on FLEURS (and IndicTTS as a second corpus) with this repo's extractor; CI by bootstrap over (proxy) speakers; saved in `isdub/p7_regional/data/fingerprints/` |
| Rhythm values (`npvi_v`, `percent_v`, `varco_v`) | **Proxies**: intervals are *sonorant-voiced stretches*, not labelled vowels. Comparable across languages only because the same extractor is used on all of them; not comparable with phonetics-literature values |
| Articulation rate | Syllable-nucleus peaks; on read speech it reads about 30% below the 5-6 syllables/s usually quoted, so use it for comparison, not as an absolute |
| Speakers in FLEURS | **Not given by the corpus** (only a gender code). Proxy speakers come from clustering F0 and MFCC means; CIs over them are indicative |
| That a transformed clip "sounds more native" | **Not established.** Only a listening test can say so (protocol at the end) |
| Folk claims about how a community speaks | **Not used.** Where the survey cites a phonetics description (e.g. Khan's South-Asia intonation sample), it is background for choosing what to measure, never a parameter |

## Pipeline

```
native corpora --analyse_clip--> ClipRecord --build_fingerprint--> Fingerprint (JSON, CI, percentiles)
                                                            |
            Path A  Profile --> transplant(TTS wav)   (WORLD: pitch span/declination, rhythm, duration-neutral)
            Path B  select_references --> IndicF5 / Parler (+ timbre last, gated)
            Path C  build_rules --> SSML (Google/Azure) + Indic Parler-TTS description
                                                            |
            metrics: distance to fingerprint (per dimension) / prosody-only nativeness posterior / preservation
```

### Measurement (`features.py`)
WORLD DIO + StoneMask F0 with octave correction, 5 ms grid, semitones re the clip median (speaker register
removed). Phrases are speech runs separated by pauses >= 150 ms. Per clip: `f0_std_st`, `f0_range_st`,
`phrase_span_st` (p95 - p5 inside phrases), `f0_dynamism_st` (mean frame-to-frame change),
`declination_st_s` (linear drift, last 300 ms excluded so the boundary tone cannot masquerade as drift),
`final_delta_st` and the rise / fall / level class of each phrase end (+-1 st rule), `art_rate` and
`speech_rate` from energy-envelope nuclei, `pause_rate` / `pause_mean_s`, `final_lengthening`, and the rhythm
proxies `percent_v`, `delta_c_ms`, `varco_v`, `npvi_v`, `npvi_syl`. Phrase contours are resampled to 20 points,
mean-removed, and assigned to one of `k = 8` shared templates (k-means over all languages pooled).

### Fingerprints (`fingerprint.py`, `corpus.py`, `build.py`)
Per language: mean, bootstrap 95% CI (resampling *speakers*, or clips when fewer than 8 speakers), clip-level
standard deviation, and p10 / p50 / p90 of every feature; final-tone shares with CIs; template histogram;
F0 distribution quantiles; corpus, split, speaker proxy and clip counts. `validate_fingerprint` rejects NaN
features, impossible values, malformed histograms and unsupported schemas; `Profile.from_fingerprint` refuses
to build a target from a failing fingerprint.

### Path A: profile transplant (`path_a_transplant.py`)
WORLD analysis-resynthesis. Defaults follow the survey's guidance:

* **Pitch** (on by default): per phrase, scale the excursions around the phrase trend toward the profile's
  span (change <= 2 st) and tilt the trend toward its declination (<= 2 st); change of any frame <= 2.5 st.
  Absolute F0 *level* is never touched (speaker-dominated, per Maxwell et al.). Languages with lexical tone
  (`pa`) get no pitch reshaping at all.
* **Opt-in only**: phrase-final movement toward a boundary-tone class drawn from the profile's shares
  (`final_tone=True`) and contour templates (`use_templates=True`); the literature on both is contested, so
  they are in the ablation ladder but not the default.
* **Rhythm**: sonorant-voiced intervals are stretched or compressed in the log domain toward the profile's
  nPVI, within +-15% per interval, then renormalised so **total duration is exactly unchanged**
  (`duration_neutral=True`; P1's isochrony budgets depend on it). The renormalisation is per section between
  protected spans.
* **`protect_spans`**: English terms (word timestamps) are excluded with 50 ms cross-fades and keep their
  start time to the sample.
* `alpha` in [0, 1] scales everything; `alpha=0` is the vocoder round trip, the control for the cost of the
  vocoder itself. `Limits.aggressive()` is the earlier large envelope, kept for ablations.

### Path B: native-reference prompting (`path_b_reference.py`)
Retrieval picks typical native clips (4-10 s, SNR, voiced share, optional gender, at most 2 per proxy speaker)
by distance to the language fingerprint. `selection_quality` tests whether the picks sit closer to *held-out
speakers'* fingerprint than random picks (no TTS needed). Lazy wrappers: `IndicF5TTS` (needs
`trust_remote_code=True` explicitly, gated model), `F5TTS` (non-Indic base, CC-BY-NC), `XTTSTTS` (**Hindi only**
among the targets; non-commercial licence), `ParlerDescriptionTTS` (description control via P3's wrapper),
`OpenVoiceTimbre`. `synthesize_with_reference` runs **timbre conversion last** and keeps the unconverted audio
if the conversion shrinks the F0 span below 85%, changes the rate by more than 10%, changes the duration by more
than 3%, makes pitch or rhythm unmeasurable, or crashes. None of the model calls was run on the development
laptop; they need a GPU node.

### Path C: rule pack (`path_c_rules.py`)
`build_rules` turns fingerprints into per-language `RuleSet`s: SSML rate change (the measured rate against the
dubbing TTS's own rate, clamped to +-15%), the measured mean pause (150-600 ms), a pitch drift from the measured
declination (+-3 st, Azure `contour` only), and Parler *descriptors* ("slightly fast", "expressive") that are
given only when the language's bootstrap CI excludes the median of the comparison group; otherwise the
descriptor stays "moderate". The descriptors are relative to the languages supplied, so adding or removing a
language can change them. SSML reuses P3's escaping (`quoteattr`, control-character removal, XML validation);
English terms are wrapped in `<lang xml:lang="en-IN">` outside the prosody wrapper.

## Metrics (`metrics.py`, `evaluate.py`)

1. **Distance to a fingerprint, reported per dimension** (never only as one number): `scalar` (mean |z| over the
   core features, z from the clip-level spread), `f0_w1` (Wasserstein-1 of the F0 distribution in st),
   `template_js` (contour-template usage), `final_l1` (boundary-tone shares), plus a `total` for ranking.
2. **Prosodic nativeness**: a regularised logistic regression on the core fingerprint features and template
   histogram, cross-validated with all clips of a (proxy) speaker held out together, with a permutation test
   (labels permuted between speakers), pairwise AUCs and the confusion matrix. `separability()` reports which
   language pairs prosody alone cannot separate; where it cannot, the nativeness posterior for that pair
   means nothing.
3. **Preservation**: duration ratio and sample delta, F0 octave-jump rate and its change, voiced-frame ratio,
   MFCC cosine (timbre drift), clipping, and **ASR character error rate** with faster-whisper (Hindi, Bengali,
   Telugu; Whisper has no Odia model, so Odia has no CER).

## Results (measured 2026-11-05; read the caveats under each table)

### Corpora that worked

| Corpus | Access | Used for | Notes |
|---|---|---|---|
| `google/fleurs` validation (CC-BY-4.0) | `refs/convert/parquet`, ~130-330 MB per language into the Hugging Face cache | Fingerprints, classifier, retrieval, Path A clips | 200 usable clips per language (hi, bn, te, or). **No speaker ids**: 7-9 proxy speakers per language from clustering. Some recordings contain no voiced speech (rejected as unusable) |
| `SPRINGLab/IndicTTS_*` (IITM studio read speech) | 100-row row groups over HTTP range requests | Cross-corpus check | 120 clips per language, 2 speakers each (1 for Odia in this sample). Its `gender` column is unreliable, so speakers come from the utterance id |
| Not usable | | | Common Voice is no longer on the Hub; `openslr/openslr` is script-based; IndicVoices(-R), Kathbath, Shrutilipi, Vaani are gated (auto-approved with a Hugging Face login) and would add district labels and extempore speech: the natural next corpus |

### Fingerprints (FLEURS, mean [95% bootstrap CI over proxy speakers]; `isdub/p7_regional/data/fingerprints/fleurs_bn-or-te-hi.json`)

| Feature | Bengali | Odia | Telugu | Hindi |
|---|---|---|---|---|
| clips / proxy speakers | 200 / 8 | 200 / 8 | 200 / 9 | 200 / 7 (CI over clips) |
| articulation rate, nuclei/s (proxy, reads low) | 4.06 [3.71, 4.30] | 3.07 [1.45, 4.47] | 3.99 [3.80, 4.17] | 3.56 [3.37, 3.72] |
| nPVI of sonorant-voiced intervals (proxy) | 71.8 [68.9, 74.3] | 65.1 [57.4, 73.1] | 82.1 [77.5, 86.9] | 75.1 [72.4, 78.0] |
| phrase pitch span p95-p5, st | 7.08 [6.51, 7.65] | 7.39 [4.71, 10.74] | 5.58 [5.11, 6.24] | 7.61 [7.12, 8.18] |
| pitch dynamism, st/frame | 0.30 [0.29, 0.31] | 0.48 [0.36, 0.67] | 0.34 [0.31, 0.39] | 0.40 [0.38, 0.43] |
| declination, st/s | -0.36 [-0.48, -0.13] | -1.67 [-2.18, -1.39] | -0.68 [-0.83, -0.55] | -1.05 [-1.41, -0.69] |
| phrase-final movement, st | -2.49 [-2.86, -1.97] | -0.83 [-1.15, -0.08] | +0.19 [-0.25, +0.61] | -0.49 [-0.78, -0.15] |
| phrase ends rise / fall / level | 0.11 / 0.69 / 0.19 | 0.26 / 0.39 / 0.35 | 0.26 / 0.17 / 0.57 | 0.24 / 0.35 / 0.41 |

How to read this. Differences whose intervals do not overlap are measured differences *in this corpus*:
Telugu has the narrowest pitch span and the highest rhythm-proxy value; Bengali phrases end falling far more
often than Telugu ones; Odia declines fastest. Intervals for Odia are wide (few FLEURS Odia speakers, one
recording condition dominating). The articulation rate reads 30% or more below the 5-6 syllables/s usually
quoted, so it is a within-extractor comparison only. These are **properties of FLEURS read speech under this
extractor**, not claims about how a community speaks.

### Does prosody alone identify the language here? (grouped cross-validation, whole proxy speakers held out)

Accuracy **0.48** against 0.25 chance (macro-F1 0.46, 32 speaker groups, permutation p = 0.01): there is signal,
but it is modest and uneven. Recall: Bengali 0.71, Telugu 0.73, Hindi 0.27, Odia 0.23. Pairwise AUC: bn-te 0.95,
or-te 0.83, bn-hi 0.79, bn-or 0.78, hi-te 0.72, **hi-or 0.40 (below chance)**. The suite's `separability()`
therefore reports that **prosody alone does not separate Hindi from Odia** in this data, so a "nativeness"
posterior between those two means nothing.
Train on FLEURS and test on IndicTTS: accuracy **0.31** (480 clips; Bengali 0.58, Hindi 0.53, Odia 0.14, Telugu
0.02), barely above chance and mostly Bengali/Hindi. The FLEURS result is partly corpus and speaker-group
structure, so treat it as an upper bound.

### Path B retrieval (no TTS involved)

Choosing the 5 reference clips closest to the fingerprint and judging them against held-out speakers' fingerprint
beats random picks of the same size in 85% (Bengali), 88% (Odia), 97% (Telugu) and 80% (Hindi) of draws; the
paired distance gap is positive with a CI excluding 0 for all four (Telugu: +0.083 [0.071, 0.095]). This shows
that retrieval selects *typical* clips. It does not show that a TTS fed those clips sounds more native (the model
calls need a GPU node, and listeners).

### Path C rule pack (derived from the fingerprints, relative to these four languages)

| | SSML rate vs the median language | mean pause | pitch drift over 3 s | Parler descriptors (only where CIs support them) |
|---|---|---|---|---|
| Bengali | +3.0% | 465 ms | -1.1 st | moderate pace, slightly monotone |
| Odia | -0.9% | 600 ms (clamped) | -3.0 st (clamped) | moderate pace, moderately expressive |
| Telugu | +0.9% | 420 ms | -2.0 st | moderate pace, slightly monotone |
| Hindi | -7.8% | 561 ms | -3.0 st (clamped) | slightly slow, moderately expressive |

Most descriptors are "moderate": with four languages and these intervals few differences are supported, which is
the intended behaviour. All SSML in the stress suite validates as XML, including with injected markup.

### Path A on real speech (first complete run: Harvest tracker, earlier feature version; `runs/p7/summary_run1_harvest.md`)

Real FLEURS clips *not* used for the fingerprints were flattened (pitch excursions squeezed, rhythm equalised,
same words, voice and duration) so the original prosody is the ground truth, then moved toward the language's own
fingerprint. Clips without voiced speech were not evaluable (3 of 6 Bengali, 1 of 6 Odia, 3 of 6 Hindi), so n is
3-6. Mean distance to the fingerprint (lower is closer; the CIs in the summary file overlap heavily at this n):

| language (n) | flat baseline | vocoder only (alpha 0) | generic ramp | span+decl | rhythm | **default** | +final+templates | aggressive | real speech |
|---|---|---|---|---|---|---|---|---|---|
| Bengali (3) | 0.374 | 0.385 | **0.326** | 0.370 | 0.332 | 0.328 | 0.387 | 0.331 | 0.327 |
| Odia (5) | 0.457 | 0.429 | 0.411 | 0.420 | 0.406 | 0.405 | 0.414 | **0.389** | 0.458 |
| Telugu (6) | 0.420 | 0.430 | 0.397 | **0.338** | 0.399 | 0.359 | 0.376 | 0.375 | 0.386 |
| Hindi (3) | 0.421 | 0.421 | 0.433 | **0.354** | 0.383 | 0.375 | 0.357 | 0.361 | 0.515 |

* Duration ratio is exactly 1.000 and MFCC cosine >= 0.998 in every row (timbre intact).
* The default transform moves clips toward the target (Bengali 0.374 -> 0.328, Telugu 0.420 -> 0.359, Hindi
  0.421 -> 0.375, Odia 0.457 -> 0.405), but **a language-agnostic generic ramp does about as well in Bengali and
  Odia**, so these runs do not show that the *language-specific* profile is what helps. The matched-vs-mismatched
  specificity test (`specificity_test`, `--specificity-only`) exists to answer that. It is validated on synthetic
  data (matched beats mismatched for the distinctive profile: +0.126 [0.097, 0.146]) but has **not yet been run on
  the real corpora**.
* The opt-in final-tone and template edits do not help on real speech (Bengali and Odia get worse or stay flat),
  which supports leaving them off by default.
* ASR CER (faster-whisper small, CPU; Hindi, Bengali, Telugu; Whisper has no Odia model): Hindi baseline 0.26,
  default 0.27, aggressive 0.24 (real speech 0.20, n = 3). For Bengali and Telugu even *real* speech scores
  0.94-0.96, so this model cannot transcribe them and CER says nothing about intelligibility there. Only Hindi is
  informative, and n is tiny.

### Status of the final run

A second full run (DIO tracker inside the transplant so it matches the fingerprints, usable-clip filtering, CER on
fewer variants) produced the fingerprints, classifier, retrieval and rule results above. Its Path A tables are
written to `runs/p7/summary.md` when it finishes; if that file is missing or older than `runs/p7/real2.log`, treat
the first-run table above as the reference.


## Running it

```bash
# laptop, no downloads, ground truth known
python experiments/p7_regional.py --synthetic [--quick]
python experiments/stress_p7.py [--quick]
python -m pytest tests/test_p7_regional.py tests/test_stress_p7.py -q

# real data: ~1 GB of FLEURS validation parquet into the Hugging Face cache (CC-BY-4.0), nothing in the repo
python experiments/p7_regional.py --langs bn,or,te,hi --n-clips 200 --n-eval 6 --indictts --cer
```

Extra dependencies (not in `pyproject.toml`; install into the venv): `pyworld`, `praat-parselmouth`,
`pyarrow`, `jiwer`, `faster-whisper` (for CER), plus `scikit-learn` (already present). On a GPU node nothing in
Path A or the measurements needs the GPU. Path B needs, per engine: `transformers` + access to
`ai4bharat/IndicF5` (gated; accept the terms and save a Hugging Face token) with `trust_remote_code=True`;
`parler_tts` for Indic Parler-TTS (also gated); the OpenVoice package and checkpoints for timbre conversion.
Voice cloning of real lecturers needs their consent; IndicF5's card forbids cloning without permission.

## Limitations

* **Read speech, not lectures.** FLEURS reads Wikipedia sentences; IndicTTS is studio-read. NPTEL lecture
  delivery (planned but extempore, technical terms) has no verified Indic corpus. Re-measure on a small
  hand-checked lecture sample before trusting any profile.
* **Language is not dialect.** These are language-level profiles. Within-language regional profiles need
  district-labelled corpora (Vaani, IndicVoices / IndicVoices-R: gated, auto-approved). A district label is a
  place of recording, not a verified dialect, and no Odia or Telugu dialect-level prosody description was
  found in the literature.
* **Confounds.** In FLEURS each language has its own speakers, recording set-ups and read texts, so "language"
  is confounded with all three. The classifier results therefore *upper-bound* what prosody alone carries; the
  cross-corpus test (train FLEURS, test IndicTTS) is the check against channel and speaker-group leakage.
* **Tracker mismatch.** Fingerprints use DIO + StoneMask; the transplant resynthesises from the smoother
  Harvest track. At `alpha=0` the DIO-measured span of the output can therefore shrink slightly (the control
  row in the results shows by how much). Compare variants against that control, not against the original.
* **Stereotyping.** Moving a clip toward a measured *average* can produce a caricature or erase a speaker's
  own style. Keep `alpha` small, keep the unmodified audio as a fallback, and let native listeners decide.
* **Rhythm edits can touch length contrasts.** The retiming stretches sonorant-voiced stretches by up to 15%
  without knowing which are long vowels or geminates; a forced aligner would be needed to protect those (the
  survey flags this for Eastern Indo-Aryan languages).
* **Hindi schwa deletion** is a text/phoneme-level TTS error; prosody tricks do not fix it.

## Listening-test protocol (the only evidence that counts)

1. **Listeners**: 12-20 native speakers per language from the target region (screen by mother tongue and
   state/district), headphone check, short pilot to estimate variance. Report per listener region.
2. **Stimuli**: about 20 sentence-length segments per language from real translated NPTEL text, including
   technical terms and code-mixed items. Conditions: C0 plain TTS; C1 = C0 + generic ramp; C2 = Path A default
   toward the language profile; C3 = Path B retrieved reference (IndicF5); C4 = C2 + timbre conversion; an
   over-modified anchor (aggressive limits); a natural recording.
3. **Tasks**: (a) XAB or AB "which sounds more like a native speaker from your region"; (b) naturalness MOS or
   MUSHRA-style rating; (c) intelligibility: type a short dictation or answer a one-line question about a
   technical term; (d) optional free-text "what sounded off".
4. **Controls**: randomised order and sides, attention checks, <= 40 minutes per listener.
5. **Analysis**: mixed-effects logistic regression for preferences, cumulative-link models for ratings, random
   effects for listener and item, CIs per language. **Accept a condition only if intelligibility is not worse
   than C0.** Then check whether the objective distances here predict preference; if they do not, discard them
   as proxies.
