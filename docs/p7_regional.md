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

### Path A on real speech (final run: DIO tracker inside the transplant, usable-clip filter, n=6 clips per language, n=3 for Hindi)

Clips are real FLEURS recordings with their pitch flattened (`baseline`), then transformed toward the target language's fingerprint. `dist_total` is the distance to that
fingerprint (lower = closer); `native` is the same measure for the unmodified recordings, so it is the floor. Intervals are 95% bootstrap CIs over clips. `duration_ratio` is exactly 1.000 in every
row and `mfcc_cosine` stays at 0.999 or higher, so the transform neither changes timing nor drifts timbre.

| language (n) | baseline | generic falling ramp | A:span+decl | A:default | A:aggressive | native floor |
|---|---|---|---|---|---|---|
| Bengali (6) | 0.459 [0.388, 0.533] | 0.371 [0.333, 0.413] | 0.352 [0.293, 0.429] | 0.377 [0.342, 0.431] | 0.351 [0.291, 0.410] | 0.331 [0.282, 0.380] |
| Odia (6) | 0.583 [0.491, 0.679] | 0.523 [0.441, 0.605] | 0.518 [0.466, 0.557] | 0.491 [0.426, 0.552] | 0.489 [0.433, 0.540] | 0.495 [0.429, 0.573] |
| Telugu (6) | 0.418 [0.329, 0.533] | 0.463 [0.371, 0.535] | 0.392 [0.300, 0.509] | 0.401 [0.312, 0.515] | 0.432 [0.338, 0.527] | 0.365 [0.271, 0.465] |
| Hindi (3) | 0.496 [0.369, 0.598] | 0.436 [0.367, 0.511] | 0.417 [0.240, 0.569] | 0.437 [0.288, 0.569] | 0.462 [0.367, 0.541] | 0.482 [0.394, 0.587] |

What this does and does not show:
- The transplant moves flattened speech toward each language's fingerprint (Bengali 0.459 to about 0.35-0.38, Odia 0.583 to about 0.49, close to the native floor), with timing and timbre untouched.
- **Language-specificity is not demonstrated.** For Bengali, Odia and Hindi the generic ramp is statistically indistinguishable from the language-specific profiles (all intervals overlap at n=6 and n=3).
- **Telugu is the one hint of specificity:** the generic falling ramp is worse than doing nothing (0.463 vs 0.418) and its target-language posterior collapses to 0.106, while the Telugu profile stays near the baseline. That fits the measured fact that Telugu phrase ends fall only 17% of the time, but n=6 cannot settle it.
- CER can only be scored for Hindi; Whisper cannot transcribe Bengali or Telugu even on real speech (CER about 0.95), and has no Odia model, so intelligibility for those languages needs native listeners.
- Next step: more clips per language, a matched-versus-mismatched profile test on real data, and the native-listener protocol in this document.

Full tables for every variant (including posterior, final-tone and template distances):

### Path A: flattened real bn clips (n=6) toward the bn fingerprint

| variant | n | fail | dist_total | dist_scalar | dist_f0_w1 | dist_template_js | dist_final_l1 | target_posterior | duration_ratio | octave_jump_delta | mfcc_cosine | cer |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 6 | 0 | 0.459 [0.388, 0.533] | 1.146 [0.894, 1.414] | 0.732 [0.587, 0.899] | 0.601 [0.527, 0.676] | 0.417 [0.251, 0.611] | 0.450 [0.194, 0.703] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 1.270 [0.990, 1.660] |
| resynth(alpha=0) | 6 | 0 | 0.430 [0.388, 0.471] | 1.100 [0.922, 1.255] | 0.741 [0.554, 0.912] | 0.565 [0.496, 0.620] | 0.358 [0.239, 0.445] | 0.512 [0.239, 0.782] | 1.000 [1.000, 1.000] | 0.001 [-0.001, 0.002] | 0.999 [0.998, 0.999] | 1.131 [0.936, 1.499] |
| generic-ramp | 6 | 0 | 0.371 [0.333, 0.413] | 0.976 [0.798, 1.183] | 0.393 [0.274, 0.504] | 0.556 [0.529, 0.576] | 0.308 [0.224, 0.364] | 0.604 [0.375, 0.840] | 1.000 [1.000, 1.000] | 0.001 [-0.000, 0.002] | 0.999 [0.998, 0.999] |  |
| A:span+decl | 6 | 0 | 0.352 [0.293, 0.429] | 0.965 [0.773, 1.138] | 0.513 [0.355, 0.675] | 0.456 [0.368, 0.529] | 0.298 [0.190, 0.437] | 0.531 [0.281, 0.753] | 1.000 [1.000, 1.000] | 0.001 [-0.001, 0.004] | 0.999 [0.998, 0.999] |  |
| A:rhythm | 6 | 0 | 0.414 [0.375, 0.460] | 0.964 [0.828, 1.067] | 0.698 [0.522, 0.879] | 0.605 [0.558, 0.655] | 0.335 [0.223, 0.432] | 0.463 [0.220, 0.713] | 1.000 [1.000, 1.000] | 0.001 [-0.001, 0.003] | 0.999 [0.998, 0.999] |  |
| A:default | 6 | 0 | 0.377 [0.342, 0.431] | 0.821 [0.686, 0.952] | 0.498 [0.365, 0.641] | 0.617 [0.542, 0.691] | 0.315 [0.223, 0.398] | 0.435 [0.201, 0.674] | 1.000 [1.000, 1.000] | 0.003 [0.000, 0.005] | 0.999 [0.998, 0.999] | 1.235 [0.945, 1.533] |
| A:+final+templates | 6 | 0 | 0.368 [0.329, 0.416] | 0.955 [0.849, 1.044] | 0.580 [0.468, 0.748] | 0.501 [0.448, 0.559] | 0.300 [0.212, 0.389] | 0.482 [0.308, 0.686] | 1.000 [1.000, 1.000] | 0.001 [-0.000, 0.003] | 0.999 [0.998, 0.999] |  |
| A:aggressive | 6 | 0 | 0.351 [0.291, 0.410] | 0.934 [0.736, 1.183] | 0.571 [0.430, 0.721] | 0.515 [0.434, 0.596] | 0.231 [0.167, 0.306] | 0.604 [0.381, 0.786] | 1.000 [1.000, 1.000] | 0.001 [-0.001, 0.003] | 0.999 [0.998, 0.999] |  |
| native (unmodified real speech) | 6 | 0 | 0.331 [0.282, 0.380] | 0.659 [0.524, 0.798] | 0.377 [0.271, 0.478] | 0.630 [0.540, 0.719] | 0.237 [0.181, 0.294] | 0.763 [0.509, 0.930] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 1.130 [0.919, 1.506] |

### Path A: flattened real or clips (n=6) toward the or fingerprint

| variant | n | fail | dist_total | dist_scalar | dist_f0_w1 | dist_template_js | dist_final_l1 | target_posterior | duration_ratio | octave_jump_delta | mfcc_cosine | cer |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 6 | 0 | 0.583 [0.491, 0.679] | 0.803 [0.653, 0.934] | 1.797 [1.312, 2.366] | 0.735 [0.614, 0.856] | 0.597 [0.482, 0.681] | 0.604 [0.438, 0.791] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | nan |
| resynth(alpha=0) | 6 | 0 | 0.512 [0.421, 0.595] | 0.697 [0.590, 0.817] | 1.709 [1.397, 2.091] | 0.615 [0.535, 0.686] | 0.476 [0.214, 0.671] | 0.656 [0.438, 0.846] | 1.000 [1.000, 1.000] | 0.004 [-0.004, 0.014] | 0.999 [0.999, 0.999] | nan |
| generic-ramp | 6 | 0 | 0.523 [0.441, 0.605] | 0.758 [0.648, 0.874] | 1.274 [0.756, 1.853] | 0.691 [0.586, 0.792] | 0.596 [0.462, 0.695] | 0.483 [0.309, 0.688] | 1.000 [1.000, 1.000] | 0.000 [-0.004, 0.004] | 0.999 [0.999, 1.000] |  |
| A:span+decl | 6 | 0 | 0.518 [0.466, 0.557] | 0.783 [0.700, 0.878] | 1.185 [0.741, 1.639] | 0.731 [0.625, 0.824] | 0.576 [0.407, 0.696] | 0.591 [0.366, 0.789] | 1.000 [1.000, 1.000] | -0.004 [-0.008, 0.001] | 0.999 [0.999, 1.000] |  |
| A:rhythm | 6 | 0 | 0.522 [0.409, 0.614] | 0.768 [0.645, 0.863] | 1.632 [1.189, 2.102] | 0.622 [0.497, 0.722] | 0.539 [0.396, 0.667] | 0.627 [0.488, 0.742] | 1.000 [1.000, 1.000] | 0.002 [-0.006, 0.010] | 0.999 [0.999, 0.999] |  |
| A:default | 6 | 0 | 0.491 [0.426, 0.552] | 0.691 [0.593, 0.818] | 1.201 [0.700, 1.785] | 0.727 [0.580, 0.860] | 0.490 [0.366, 0.639] | 0.564 [0.470, 0.649] | 1.000 [1.000, 1.000] | -0.002 [-0.007, 0.003] | 0.999 [0.999, 0.999] | nan |
| A:+final+templates | 6 | 0 | 0.523 [0.425, 0.613] | 0.742 [0.614, 0.860] | 1.434 [0.868, 2.130] | 0.737 [0.595, 0.885] | 0.504 [0.375, 0.647] | 0.556 [0.406, 0.697] | 1.000 [1.000, 1.000] | 0.001 [-0.004, 0.004] | 0.999 [0.999, 0.999] |  |
| A:aggressive | 6 | 0 | 0.489 [0.433, 0.540] | 0.695 [0.576, 0.822] | 1.002 [0.455, 1.581] | 0.722 [0.614, 0.858] | 0.553 [0.407, 0.674] | 0.572 [0.420, 0.727] | 1.000 [1.000, 1.000] | 0.000 [-0.003, 0.003] | 0.999 [0.999, 0.999] |  |
| native (unmodified real speech) | 6 | 0 | 0.495 [0.429, 0.573] | 0.735 [0.481, 0.994] | 1.053 [0.581, 1.579] | 0.710 [0.603, 0.887] | 0.511 [0.320, 0.607] | 0.589 [0.368, 0.737] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | nan |

### Path A: flattened real te clips (n=6) toward the te fingerprint

| variant | n | fail | dist_total | dist_scalar | dist_f0_w1 | dist_template_js | dist_final_l1 | target_posterior | duration_ratio | octave_jump_delta | mfcc_cosine | cer |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 6 | 0 | 0.418 [0.329, 0.533] | 1.044 [0.840, 1.197] | 0.579 [0.495, 0.679] | 0.477 [0.333, 0.706] | 0.480 [0.310, 0.663] | 0.489 [0.256, 0.644] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 0.929 [0.888, 0.972] |
| resynth(alpha=0) | 6 | 0 | 0.438 [0.358, 0.560] | 1.034 [0.787, 1.246] | 0.590 [0.468, 0.736] | 0.558 [0.398, 0.735] | 0.480 [0.310, 0.663] | 0.391 [0.154, 0.595] | 1.000 [1.000, 1.000] | 0.001 [-0.000, 0.003] | 0.999 [0.999, 0.999] | 0.884 [0.838, 0.929] |
| generic-ramp | 6 | 0 | 0.463 [0.371, 0.535] | 0.918 [0.746, 1.036] | 0.237 [0.181, 0.280] | 0.617 [0.460, 0.770] | 0.699 [0.530, 0.825] | 0.106 [0.044, 0.164] | 1.000 [1.000, 1.000] | 0.000 [-0.001, 0.001] | 0.999 [0.999, 1.000] |  |
| A:span+decl | 6 | 0 | 0.392 [0.300, 0.509] | 0.874 [0.632, 1.069] | 0.314 [0.208, 0.427] | 0.500 [0.364, 0.694] | 0.527 [0.326, 0.739] | 0.402 [0.155, 0.620] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.999 [0.999, 1.000] |  |
| A:rhythm | 6 | 0 | 0.427 [0.349, 0.548] | 1.013 [0.852, 1.227] | 0.593 [0.468, 0.739] | 0.522 [0.387, 0.705] | 0.480 [0.310, 0.663] | 0.451 [0.209, 0.634] | 1.000 [1.000, 1.000] | 0.001 [0.000, 0.002] | 0.999 [0.999, 1.000] |  |
| A:default | 6 | 0 | 0.401 [0.312, 0.515] | 0.910 [0.790, 1.084] | 0.325 [0.209, 0.459] | 0.531 [0.351, 0.736] | 0.511 [0.306, 0.717] | 0.351 [0.153, 0.577] | 1.000 [1.000, 1.000] | 0.000 [-0.000, 0.001] | 0.999 [0.999, 1.000] | 1.156 [0.856, 1.697] |
| A:+final+templates | 6 | 0 | 0.446 [0.376, 0.530] | 0.943 [0.824, 1.050] | 0.430 [0.326, 0.523] | 0.629 [0.481, 0.789] | 0.539 [0.362, 0.717] | 0.318 [0.141, 0.494] | 1.000 [1.000, 1.000] | 0.000 [-0.000, 0.001] | 0.999 [0.999, 1.000] |  |
| A:aggressive | 6 | 0 | 0.432 [0.338, 0.527] | 0.952 [0.896, 1.032] | 0.390 [0.301, 0.497] | 0.604 [0.460, 0.766] | 0.519 [0.300, 0.739] | 0.287 [0.117, 0.494] | 1.000 [1.000, 1.000] | 0.000 [-0.001, 0.001] | 0.999 [0.999, 1.000] |  |
| native (unmodified real speech) | 6 | 0 | 0.365 [0.271, 0.465] | 0.728 [0.617, 0.838] | 0.228 [0.164, 0.278] | 0.544 [0.399, 0.731] | 0.476 [0.241, 0.697] | 0.572 [0.331, 0.751] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 0.918 [0.871, 0.974] |

### Path A: flattened real hi clips (n=3) toward the hi fingerprint

| variant | n | fail | dist_total | dist_scalar | dist_f0_w1 | dist_template_js | dist_final_l1 | target_posterior | duration_ratio | octave_jump_delta | mfcc_cosine | cer |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 3 | 0 | 0.496 [0.369, 0.598] | 0.962 [0.685, 1.499] | 1.052 [0.502, 1.338] | 0.714 [0.713, 0.715] | 0.419 [0.252, 0.585] | 0.169 [0.020, 0.260] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 0.258 [0.237, 0.289] |
| resynth(alpha=0) | 3 | 0 | 0.492 [0.328, 0.649] | 1.101 [0.554, 2.084] | 0.853 [0.520, 1.272] | 0.714 [0.713, 0.715] | 0.340 [0.094, 0.585] | 0.186 [0.065, 0.268] | 1.000 [1.000, 1.000] | 0.005 [-0.003, 0.017] | 0.998 [0.997, 0.999] | 0.303 [0.211, 0.471] |
| generic-ramp | 3 | 0 | 0.436 [0.367, 0.511] | 0.936 [0.537, 1.620] | 0.467 [0.328, 0.634] | 0.714 [0.713, 0.715] | 0.453 [0.320, 0.585] | 0.193 [0.131, 0.280] | 1.000 [1.000, 1.000] | 0.001 [0.000, 0.003] | 0.998 [0.997, 0.999] |  |
| A:span+decl | 3 | 0 | 0.417 [0.240, 0.569] | 0.990 [0.422, 1.999] | 0.409 [0.235, 0.574] | 0.646 [0.577, 0.715] | 0.340 [0.094, 0.585] | 0.210 [0.006, 0.351] | 1.000 [1.000, 1.000] | -0.000 [-0.003, 0.002] | 0.998 [0.997, 0.999] |  |
| A:rhythm | 3 | 0 | 0.510 [0.359, 0.649] | 1.097 [0.581, 2.084] | 0.880 [0.537, 1.337] | 0.732 [0.713, 0.751] | 0.419 [0.252, 0.585] | 0.231 [0.065, 0.314] | 1.000 [1.000, 1.000] | 0.006 [-0.000, 0.017] | 0.998 [0.997, 0.999] |  |
| A:default | 3 | 0 | 0.437 [0.288, 0.569] | 1.036 [0.529, 1.999] | 0.443 [0.240, 0.669] | 0.714 [0.713, 0.715] | 0.340 [0.094, 0.585] | 0.165 [0.006, 0.247] | 1.000 [1.000, 1.000] | -0.001 [-0.003, 0.000] | 0.998 [0.997, 1.000] | 0.416 [0.325, 0.529] |
| A:+final+templates | 3 | 0 | 0.453 [0.295, 0.580] | 0.914 [0.538, 1.644] | 0.750 [0.474, 1.017] | 0.735 [0.645, 0.825] | 0.340 [0.094, 0.585] | 0.231 [0.059, 0.436] | 1.000 [1.000, 1.000] | -0.000 [-0.002, 0.001] | 0.998 [0.997, 1.000] |  |
| A:aggressive | 3 | 0 | 0.462 [0.367, 0.541] | 0.914 [0.535, 1.629] | 0.714 [0.646, 0.803] | 0.733 [0.642, 0.825] | 0.453 [0.320, 0.585] | 0.224 [0.007, 0.387] | 1.000 [1.000, 1.000] | 0.014 [-0.002, 0.042] | 0.998 [0.997, 1.000] |  |
| native (unmodified real speech) | 3 | 0 | 0.482 [0.394, 0.587] | 0.800 [0.516, 0.986] | 1.176 [0.557, 2.088] | 0.801 [0.777, 0.825] | 0.506 [0.428, 0.585] | 0.358 [0.053, 0.584] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 0.199 [0.145, 0.294] |

| path | variant | latency s | LLM calls | tokens in/out | n_clips | n_speakers | bn_art_rate | or_art_rate | te_art_rate | hi_art_rate | accuracy | chance | macro_f1 | n_groups | perm_p | beat_fraction | gap | gap_lo | n_rulesets | baseline|dist_total | resynth(alpha=0)|dist_total | generic-ramp|dist_total | A:span+decl|dist_total | A:rhythm|dist_total | A:default|dist_total | A:+final+templates|dist_total | A:aggressive|dist_total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fingerprint | load fleurs/bn | 73.834 | 0 | 0/0 | 200 | 8 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| fingerprint | load fleurs/or | 34.886 | 0 | 0/0 | 200 | 8 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| fingerprint | load fleurs/te | 39.604 | 0 | 0/0 | 200 | 9 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| fingerprint | load fleurs/hi | 34.844 | 0 | 0/0 | 200 | 7 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| fingerprint | build | 3.859 | 0 | 0/0 |  |  | 4.064 | 3.075 | 3.988 | 3.556 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| nativeness | grouped CV (FLEURS) | 33.964 | 0 | 0/0 |  |  |  |  |  |  | 0.4813 | 0.25 | 0.4633 | 32 | 0.009901 |  |  |  |  |  |  |  |  |  |  |  |  |
| fingerprint | load indictts/bn | 68.217 | 0 | 0/0 | 120 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| fingerprint | load indictts/or | 47.630 | 0 | 0/0 | 120 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| fingerprint | load indictts/te | 61.791 | 0 | 0/0 | 120 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| fingerprint | load indictts/hi | 55.948 | 0 | 0/0 | 120 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| B | retrieval bn | 1.736 | 0 | 0/0 |  |  |  |  |  |  |  |  |  |  |  | 0.85 | 0.05783 | 0.02387 |  |  |  |  |  |  |  |  |  |
| B | retrieval or | 1.668 | 0 | 0/0 |  |  |  |  |  |  |  |  |  |  |  | 0.8825 | 0.05833 | 0.05021 |  |  |  |  |  |  |  |  |  |
| B | retrieval te | 1.824 | 0 | 0/0 |  |  |  |  |  |  |  |  |  |  |  | 0.97 | 0.08252 | 0.0708 |  |  |  |  |  |  |  |  |  |
| B | retrieval hi | 1.816 | 0 | 0/0 |  |  |  |  |  |  |  |  |  |  |  | 0.7975 | 0.06169 | 0.03609 |  |  |  |  |  |  |  |  |  |
| C | rule pack | 0.005 | 0 | 0/0 |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 4 |  |  |  |  |  |  |  |  |
| A | flattened real bn -> bn | 1041.512 | 0 | 0/0 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0.4588 | 0.4298 | 0.3709 | 0.3519 | 0.4135 | 0.3772 | 0.3679 | 0.351 |
| A | flattened real or -> or | 48.198 | 0 | 0/0 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0.5831 | 0.512 | 0.5225 | 0.5184 | 0.5225 | 0.4907 | 0.5227 | 0.4891 |
| A | flattened real te -> te | 913.778 | 0 | 0/0 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0.418 | 0.438 | 0.4634 | 0.3921 | 0.4265 | 0.4013 | 0.4456 | 0.4323 |
| A | flattened real hi -> hi | 136.773 | 0 | 0/0 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0.4962 | 0.4924 | 0.4355 | 0.417 | 0.5104 | 0.4369 | 0.4527 | 0.4616 |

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
