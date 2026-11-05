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

<!--RESULTS-->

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
