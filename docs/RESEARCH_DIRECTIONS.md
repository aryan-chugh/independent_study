# Research directions: from benchmarking to contributions (P1-P7)

Written 2026-11-13. So far each problem has compared existing methods (the survey's paths) on our lectures. That is
careful engineering, but it does not answer a question the literature has not already asked. This document gives
each problem one **research question** whose answer is open, as far as a first literature search shows. It gives a
method that tests the question and a result that could come out either way. Every direction starts from something
this project has already measured. The current benchmarks become the baselines.

Novelty claims below rest on a first search only. Each section lists the nearest prior work found, and each claim
must be checked properly before it goes into a report.

## Three principles

1. **Restate the constraint in terms of what the learner needs.** Lecture dubbing is not film dubbing. Lips are
   rarely visible, the slides carry meaning, and the audience is learning. Once the constraint is put this way,
   P1, P4 and P5 change shape.
2. **Verify in the medium.** Choose between candidates by measuring them in the real output: seconds of synthesised
   speech, pixels of rendered text, the room-convolved signal. Do not choose by a proxy. Synth-pick (P1) is the
   first example. Render-pick (P5) and informed room identification (P6) follow the same pattern.
3. **Judge independently.** The evaluation metric must not be the objective that was optimised. Our P7 result has
   exactly this weakness: the language fingerprint is both the target and the yardstick. The P7 and P6 directions
   remove it.

## Summary

| # | Research question | Key idea | Builds on (our result) | Compute | Size |
|---|---|---|---|---|---|
| P1 | Which audio-visual alignments does a learner actually need? | **Referential synchrony**: hard sync only at anchors (slide changes, a spoken term appearing on screen, deictic words near pointer motion), free drift between them, solved as one lecture-wide alignment | Ladder still spends 6.8-7.7% of runtime on video changes (job 75009) | CPU | M |
| P2 | Is keeping a term in English a property of the term or of the course? | **Borrowing propensity model** with course effects, learned from NPTEL human translators; script choice (Devanagari transliteration) as a second finding | Mined lexicon: 1,887 terms, precision 0.90 (job 75192) | CPU | M |
| P3 | When should spoken emphasis become a word? | **Focus transfer across modalities**: realise English prosodic stress with Hindi focus particles (ही, भी, तो) or word order where human translators would, with prosody elsewhere | Style prompts do not carry emphasis (F0 corr -0.05) | GPU + listeners | M-L |
| P4 | How finely can an English lecture be synchronised in each Indian language? | **Monotone synchronisation units** from word alignments of NPTEL in 8 languages, giving a per-language profile of how hard each language is to dub and a boundary classifier for safe resync points | SaT boundaries already near the ceiling on the old metric (job 75157) | GPU (align) + CPU | M |
| P5 | Should the dub translate the whole slide, or what the lecturer is talking about? | **Speech-grounded localisation** (Mayer's signalling principle): translate referenced regions when they are spoken, keep slide terms consistent with the audio, and fit text to the box by render-pick | Read-back CER and slide gating exist | CPU (+OCR) | M |
| P6 | Is room matching for a dub really a blind problem? | **Transcript-informed room identification**: re-synthesise what the lecturer said, dry, and estimate the room by system identification; measure how much of the room a zero-shot cloner already copies | LTASS EQ + tail-ratio matching on synthetic rooms | GPU (cloning TTS) | M-L |
| P7 | Does the transplanted prosody sound like the language to a judge that never saw the target profile? | **Prosody-only language identifier** as an independent judge; functional PCA of F0 contours as the transplant representation | Matched > mismatched on its own fingerprint, p = 0.009 (job 75192) | CPU | S-M |

The problems connect: P4's safe resync points become P1's soft anchors, P5's slide analysis supplies P1's anchors,
P2's keep decisions drive P5's slide terms, and P2's retained English terms help P6 (see P6). One timeline model can
carry all of them.

## Generalisation and reliability (update, 2026-11-13)

A result from two lectures, one language or one corpus can be a narrow pattern. Each study therefore has to pass the
same checks before its claim goes into the report. The P1, P2 and P7 studies were built to these rules from the
start (jobs 76883-76885).

**Scope axes: every claim is tested on more than one of each.**

| # | Languages | Data / corpora | Other axis | Status |
|---|---|---|---|---|
| P1 | (language-independent) | 2 lectures with real Parler dubs + 7 NPTEL lectures of other visual styles (slides, tablet writing, blackboard, talking head), dub durations drawn 30 times from the real dubs' length-binned ratios | lecture style, measured from the video (number and length of visual states), not assumed | built, job 76885 |
| P2 | all 8 Shiksha target languages (Hindi, Bengali, Marathi, Gujarati, Tamil, Telugu, Kannada, Malayalam) | Shiksha, about 400k pairs per language, with course ids | term, language, course and course × language (translator proxy), separated by a crossed random-effects model | built, job 76884 |
| P3 | the 8 Shiksha languages for the focus-device corpus study (Hindi ही/भी, Tamil =ē/=um, …) | Shiksha (text) + our lectures (speech) | more than one TTS voice | corpus study built, job 76920; generation needs the GPU |
| P4 | 8 languages, Indo-Aryan vs Dravidian | Shiksha (in-domain); a general-domain register control later | the cut classifier is transferred from Hindi to the other 7 languages | alignment study built, job 76920; MT quality of cuts needs the GPU |
| P5 | slides in English | the 2 dubbed lectures + the 7 style lectures | slide-heavy vs handwriting; three matching thresholds | grounding + labelling kit built, job 76921; render-pick needs the GPU |
| P6 | (language-independent) | measured RIRs (OpenSLR SLR28) **and** simulated shoeboxes | clone fidelity swept as a proxy (0-6 dB magnitude error, random phase) | known-room benchmark built, job 76922; real cloning needs the GPU |
| P7 | 9 languages: hi, bn, mr, gu, or (Indo-Aryan) and ta, te, kn, ml (Dravidian) | FLEURS (train / validation / test roles kept apart) + IndicTTS as an unseen second corpus | 3 judges with different representations; the old fingerprint measure on the same clips | built, job 76883 |

**Reliability rules.**

1. **Hypotheses are fixed before the results.** They are fixed in this document, with the test and the
   direction (one-sided where the hypothesis has a direction).
2. **Split discipline.** The data that trains a model, the data that defines a target and the data that evaluates
   never overlap. P7 examples: judges on FLEURS train, fingerprints on validation, evaluation on test. P2: a term
   model is cross-validated by term, and transfer is tested on terms unseen in Hindi.
3. **Negative controls in every comparison.** Examples: P7's vocoder-only resynthesis and transplants toward
   another language; P1's isochrony condition solved by the same optimiser; P2's old miner on the same gold set.
4. **Multiple comparisons.** Holm correction over languages. Effects are reported as sizes with bootstrap CIs, not
   only p-values.
5. **Validity before use.** A judge must first beat chance on natural speech from unseen speakers, and on a second
   corpus. A miner reports its labelling coverage per language, so a language where it is unreliable is visible
   rather than averaged away.
6. **Human calibration.** Every automatic judge is checked against a small human test (the bundled listening
   session) before it supports a perceptual claim.
7. **Failures are results.** If the independent judge does not confirm P7, or anchors save no video time in a
   lecture style, that goes into the report as it is.

---

## P1: Referential synchrony instead of isochrony

**Question.** Film dubbing fits every line into its source slot because the audience watches lips. In NPTEL
lectures the face is small or absent. What has to stay synchronised is *reference*. When the voice says "this term",
"here" or "on the next slide", the slide or the pen must be there. Between such moments the dub can drift. If that
is true, line-level isochrony over-constrains the problem, and most of the video freezing and slow-down we do is
unnecessary.

**Method.**
1. Detect anchors:
   - slide transitions (P5 keyframes);
   - the first moment a spoken term is visible in the current slide's OCR text, or is being written (OCR plus motion energy);
   - deictic expressions ("this", "here", "as you can see") that coincide with pointer motion (P1 Path A motion energy).
2. Solve one monotone alignment over the whole lecture by dynamic programming. Anchors are hard constraints within a
   tolerance τ. Everything else is soft, with cost = speech-rate deviation + pause compression + motion-weighted
   video holds (the existing Path A cost). The current ladder is the special case where every line boundary is an anchor.
3. Report anchor error (ms), video share of runtime and maximum speed-up. Compare with the ladder and with
   line-level synth-pick.

**Hypotheses.**
- H1a: at equal anchor error, anchor-constrained alignment needs much less video change than line isochrony. The
  prediction is under 2% of runtime, against 6.8-7.7% now.
- H1b (perception): learners do not notice drift up to some τ between anchors. τ is measured, not assumed: 3 drift
  levels × 2 anchor types in a short rating test. The lip-sync thresholds (ITU-R BT.1359: detectable at about
  +45 / -125 ms) are the wrong reference when no lips are visible.

**Nearest prior work.**
- Matoušek & Vít (ICASSP 2012) use video cut detection to time subtitles for dubbing.
- Slide-transition detectors exist ([SliTraNet](https://arxiv.org/abs/2202.03540)).
- The Indian lecture-dubbing pipeline ([arXiv 2211.01338](https://arxiv.org/abs/2211.01338)) does not mention synchronising on slides.
- No dubbing work that synchronises on referential anchors was found.

**Already have:** keyframes and OCR (P5), motion energy and hold costs (P1 Path A), the ladder and DP code, two
dubbed lectures. A first number for H1a needs **no new synthesis**: the solver can run on the existing dub
durations.

**Generalised design (job 76885).**
- All conditions are one linear program (HiGHS, so the optimum is global) and differ only in their windows:
  - isochrony slots;
  - visual states;
  - states + deictic words;
  - states + deictic words with a drift bound (3 s, 1.5 s).
- Holds cost runtime plus how visible the freeze is (motion energy).
- A small drift cost picks the least-drift optimum.
- Cross-violations are measured both ways: the anchors that the isochrony solution breaks, and the slots that the
  anchor solution leaves.
- Beyond the two real dubs, seven lectures of other visual styles test whether the saving depends on style. A
  talking-head lecture with one visual state should save the most video time and drift the most, so the drift
  bound is reported alongside.

**Risk.** Anchors may be sparse, so drift accumulates. The fallback is to add P4's safe resync points as soft
anchors; with every line boundary as an anchor, the method reduces to the ladder. Deictic detection is noisy, so its
precision should be measured on hand labels for the two lectures (about 30 minutes of labelling).

## P2: What makes a technical term resist translation?

**Finding so far.** NPTEL's human translators keep most technical terms in English but **write them in Devanagari**
("algorithm" 199 times out of 200). Some terms are translated: "equation" is kept only 24% of the time.

**Question.** Is the keep decision a property of the term, predictable from its features? Or is it a property of the
course and translator? If it belongs to the term, a model generalises to unseen terms. If it belongs to the course,
no universal glossary exists, and a dub has to adapt per course. That matters for every system that ships one fixed
glossary.

**Method.**
1. Re-mine Shiksha keeping `course_id`, to get counts per (term, course).
2. Fit a mixed-effects logistic regression: keep ~ term features + (1 | term) + (1 | course). Term features:
   - English Zipf frequency;
   - domain specificity (IDF across courses);
   - length in syllables;
   - multiword or not;
   - acronym or name;
   - strength of the native competitor: corpus frequency of the Hindi equivalent against that of the transliteration (Hindi Wikipedia);
   - morphological integration: whether Hindi inflects the borrowed form (अल्गोरिदमों).
3. Decompose the variance (intra-class correlation): how much of the decision belongs to the term and how much to the course.
4. Predict held-out terms and report the Spearman correlation with the mined keep rate. Then feed the predicted
   propensity into the soft-glossary MT (P2 `soft`) and score it on the gold set.
5. Script choice: the pipeline keeps terms in Latin script, while human translators use Devanagari. Test whether
   Devanagari transliteration of kept terms improves how the TTS pronounces them (ASR read-back of the term).

**Nearest prior work.** [Patro et al., EMNLP 2017](https://aclanthology.org/D17-1240/) rank how likely a word is to
be borrowed, using social-media signals for language identification (Spearman 0.62 with human judgements). This
direction differs in four ways: professional educational translation, technical register, explicit course effects,
and use inside MT.

A 2026 NPTEL translation study ([arXiv 2602.08698](https://arxiv.org/abs/2602.08698)) covers Bangla, Malayalam and
Telugu MT evaluation, not keep-or-translate decisions, and has since been withdrawn by its authors.

**Policy against practice.** The government's terminology commission (CSTT) says international terms should be kept
close to English and transliterated ([CSTT principles](https://cstt.education.gov.in/principles-evolving-terminology)).
The mined keep rates show where NPTEL's human translators follow or depart from that policy, term by term. That is
a finding no glossary can give.

**Generalised design (job 76884).**
- The miner reads all nine ISCII-layout scripts by code-point folding (verified on 25 hand-picked forms, including
  agglutinated Tamil and Malayalam chillus).
- Renderings are discovered by corpus association, which also finds the native competitor word.
- Each occurrence carries a course id.

This turns "is keeping a term a property of the term?" into measurable quantities:
- Spearman correlation of keep rates between language pairs;
- split-half agreement across disjoint course sets;
- the share of terms some courses keep and others translate;
- variance shares from `keep ~ (1|term) + (1|language) + (1|course) + (1|term:language) + (1|course:language)`.

**H2:** the term component dominates the course and translator components, and keep rates correlate across
languages. If the course × language component is large instead, a dub needs per-course adaptation.

**Risk.** The transliteration matcher's recall is 0.51, partly because short words fail. Fix short words first, and
report results on the subset where matching is reliable.

## P3: When should spoken emphasis become a word?

**Finding so far.** Utterance-level style prompts do not carry emphasis. The expressive dub follows the lecturer's
pitch *less* than the flat one does.

**Question.** Hindi marks focus with words as well as pitch:
- the particles ही ("only, exactly", which is exclusive), भी ("also, even") and तो (topic or contrast);
- word order: the position just before the verb is commonly described as the default focus position.

These devices carry meaning. ही asserts exclusivity, which plain English stress often does not. When an English
lecturer stresses a word, would a Hindi speaker use a particle, word order or only pitch? Can a dub do the same
without changing what is claimed?

**Method.**
1. Corpus study on Shiksha. Take English sentences with textual focus devices ("only", "even", "it is X that",
   "exactly", "the key point is") and measure how the Hindi renders them (particle, order, nothing). This gives an
   attested mapping instead of rules from intuition.
2. Lecture study. The emphasis detector marks stressed words in the lecturer's audio. An LLM labels the type of
   emphasis from the surrounding discourse: contrastive, new information or intensity.
3. Generate three conditions:
   - prosodic only (the current sub-utterance emphasis);
   - lexical (particle or order chosen by emphasis type, with ही allowed only for exclusive contrast);
   - both.
4. Evaluate:
   - Hindi listeners pick the emphasised word (identification accuracy);
   - meaning preservation, judged by a bilingual rater, or by an LLM judge validated on a sample;
   - naturalness rating;
   - false-exclusivity rate (ही where the English did not claim "only").

**Hypothesis.** "Both" beats "prosodic only" on identification at equal meaning preservation. Unconstrained lexical
marking over-marks.

**Generalisation.** Focus clitics are a South Asian areal feature, not a Hindi quirk:
- Hindi ही (exclusive) and भी (additive);
- Tamil =ē (a focus-sensitive scalar operator, [Ramamurthy, FASAL](https://ojs.ub.uni-konstanz.de/jsal/index.php/fasal/article/view/353))
  and =um ("also, even"; Schiffman's grammar);
- comparable particles in Bengali and Telugu, to be verified on the corpus rather than assumed.

The corpus study therefore runs over all eight Shiksha languages. Step one: how does each language render English
"only", "even" and "also"? Step two: does it use the clitic or word order, and does that differ between Indo-Aryan
and Dravidian? One emphasis policy per language family, learned from data, generalises further than one hand-written
rule for Hindi.

**Nearest prior work.**
- [StressTransfer (2025)](https://arxiv.org/abs/2510.13194): LLM emphasis tags in the target text, realised by TTS.
- [Do et al., Interspeech 2015](https://www.isca-archive.org/interspeech_2015/do15_interspeech.html): emphasis translated with CRFs.
- Anumanchipalli et al. 2012: intonation transfer.

All of them keep emphasis prosodic. None found realises source prosody as target-language focus morphology.

**Cost and risk.** Needs the GPU (LLM and Parler) and about 15 Hindi listeners for 20 items. If Parler's emphasis
stays weak, the lexical channel may carry most of the effect. That is still a result.

## P4: How finely can an English lecture be synchronised in each Indian language?

**Finding so far.** Without punctuation, Segment-any-Text gives clean boundaries; on the original metric P4 is near
its ceiling. The open question is a different one. A chunk is also the unit of synchronisation (P1). A cut inside a
reordered span cannot be a resync point, because the target words on each side of the cut come from both sides of
it in English.

**Typological prediction.** All eight Shiksha target languages are verb-final, but they differ in how relative
clauses are built:
- Indo-Aryan languages (Hindi, Bengali, Marathi, Gujarati) have finite relative clauses with जो that can follow the noun;
- Dravidian languages (Tamil, Telugu, Kannada, Malayalam) put participial relative clauses before the noun, so "the
  algorithm that sorts the list" comes out fully inverted.

So H4a: Dravidian targets have longer minimal monotone units than Indo-Aryan ones.

**Method.**
1. Word-align NPTEL pairs for all 8 languages (SimAlign or awesome-align on a multilingual encoder; one GPU job).
2. For each English sentence, find the cut points no alignment link crosses. Report the distribution of minimal
   monotone unit length per language: a profile of how hard each language is to dub, for lecture English.
3. Train a boundary classifier on English text and pause features to predict monotone cuts; the labels come from the
   alignments. Feed its probability into the P4 DP and the P1 solver as safe resync points.
4. Compare cuts at predicted monotone points with SaT and pause cuts at the same granularity. Measure chrF/COMET of
   independently translated units against whole-sentence translation, and P1 drift.

**Hypotheses.** H4a as above. H4b: at equal granularity, monotone cuts lose less translation quality than SaT or
pause cuts.

**Nearest prior work.** Meaning units for simultaneous translation:
[Zhang et al., EMNLP 2020](https://preview.aclanthology.org/setup/2020.emnlp-main.178) and
[ACL 2022](https://aclanthology.org/2022.acl-long.542). This direction differs in four ways: offline dubbing, units
as synchronisation points, eight Indian languages from in-domain lecture data, and a typological comparison.

**Risk.** Alignment is noisier for agglutinative Dravidian words. Align at subword level, and check alignment error
on a small hand-checked sample.

**Built (job 76920).**
- A SimAlign-style aligner (mBERT layer 8, IterMax), 3,000 random pairs per language.
- Alignment quality is checked without a gold set: English technical words whose transliteration the P2
  cross-script matcher finds in the target sentence give *anchor pairs*, and the aligner's recall on them is
  reported per language.
- Per language: the share of monotone word gaps, the mean and longest minimal unit, and the monotone rates before
  relative pronouns and after commas, aggregated by family.
- A monotone-cut classifier on English-only features, cross-validated by sentence and **transferred from Hindi to
  the other seven languages**. If it transfers, one cut model serves every target language.
- The same alignments feed the P3 corpus study. Per language it reports what "only, even, also, just, …" align to
  and which word endings are over-represented on the aligned words, so focus clitics emerge from data with their lift.

## P5: Translate what the lecturer is talking about, when they talk about it

**Theory.** Mayer's multimedia-learning principles:
- **signalling**: highlighting the element being spoken about helps learning;
- **redundancy**: full on-screen text that repeats the narration can hurt.

A fully translated slide under Hindi narration risks both split attention and redundancy.

**Question.** Instead of translating every slide fully, should the dub localise only the regions the lecturer refers
to, at the moment they are referred to? Should it keep slide terms consistent with the audio?

**Method.**
1. Speech-slide grounding: match ASR words to the OCR lines of the current slide (fuzzy lexical match plus
   multilingual embeddings), giving each region the times it is discussed.
2. Compare three rendering policies:
   - full replacement (current);
   - grounded overlay (translate only referenced lines, shown and highlighted while spoken);
   - glossed overlay (keep the English and add a small Hindi gloss to referenced lines).
3. Cross-modal term consistency: the slide follows the same keep/translate decision as the audio (P2). Metric: the
   share of terms whose audio and slide forms agree.
4. Render-pick: generate k candidate translations per box, render them, and pick by overflow and OCR read-back. This
   is the spatial counterpart of synth-pick.

**Evaluation.**
- Grounding precision and recall on hand labels for the two lectures;
- the term-consistency rate;
- read-back CER;
- the learner quiz in the Sprint 3 study.

**Built (job 76921).** For each visual state, EasyOCR reads the keyframe and each slide line is grounded in the
words spoken while the slide is visible (content-word overlap, at three thresholds to show sensitivity). Per
lecture it reports:
- the share of slide lines ever referred to;
- the median lag from slide onset to first reference;
- the share of speech that is about what is on screen;
- the share of slide terms whose audio rendering is translated (taken from the mined P2 keep rates). For these,
  an untouched English slide would disagree with the dub.

It also writes a labelling kit (`label_kit/labels.csv` plus keyframe JPEGs) so grounding precision and recall can
be measured by hand. That takes about 30 minutes per lecture.

**Nearest prior work.** Slide-speech alignment for lecture indexing, and scene-text image translation. Neither uses
grounding to decide *what and when* to localise in a dub, nor ties slide terms to the audio's terminology.

## P6: Is room matching for a dub really a blind problem?

**Finding so far.** LTASS EQ and tail-ratio reverb matching work on synthetic rooms (timbre 5.5 → 3.5 dB, tail gap
3.45 → 0.52 dB). Blind RT60 is noisy on real lectures. Same-room embeddings
([arXiv 2302.11205](https://arxiv.org/abs/2302.11205)) and environment matching (FiNS;
[EchoMark 2025](https://arxiv.org/abs/2511.06458)) already exist, so a learned matcher alone would not be new.

**Idea.** The dub is not a blind setting. We know exactly what the lecturer said, and a voice-cloning TTS can say it
again, dry, in roughly the lecturer's voice. Time-aligning that resynthesis with the real recording turns blind room
estimation into **system identification with a known excitation**:
- the room's magnitude response comes from a cross-spectral (H1) estimate;
- the reverberation comes from the envelope difference;
- both are averaged over the whole lecture, so cloning errors average out.

The code-mixed English terms (P2) are the cleanest anchors: the same word, spoken by the same voice.

**Two questions.**
1. How much more accurate is transcript-informed estimation than blind estimation (Path B), on rooms whose impulse
   responses are known?
2. Does a zero-shot cloner prompted with in-room audio already copy part of the room into the dub? If it does, the
   matching chain should add only the remainder. Nobody appears to measure this leakage for dubbing.

**Experiment.**
- Build lectures with ground truth: clean FLEURS or IndicTTS speech convolved with real measured impulse responses
  from OpenSLR SLR28.
- Measure RT60, DRR and EQ error for blind estimation against informed estimation.
- Then run the real lectures through a same-room A/B test.

**A constraint found while building it.** A cloned re-synthesis is never sample-coherent with the original: its
phase differs everywhere. Waveform deconvolution (an H1 estimator) therefore works only with the true source,
which makes it an *upper bound*. The method a clone can actually support has to be **phase-free**. Band power
envelopes add almost linearly for incoherent signals, so the recording's envelope is fitted as a direct term plus
an exponentially decaying late term of the source envelope, which gives RT60 and DRR (direct-to-reverberant
ratio) per band. Before any GPU time is spent on cloning, the benchmark (job 76922) feeds this estimator
phase-randomised "clone proxies" with 0, 2, 4 and 6 dB of magnitude error. The result says how good a clone must
be for informed estimation to beat blind estimation.

A first local run on 4 synthetic rooms suggests the bar is high:
- a perfect-magnitude proxy holds up;
- at 4 dB of error the RT60 estimate breaks down.

The real numbers come from 40 measured and 40 simulated rooms. Matching is scored against the **oracle in-room
dub** (the dub convolved with the true room), using a frame-wise log-spectral distance that registers reverberant
smearing over time.

**Cost and risk.** This needs the cloning backbone (IndicF5 or F5), which is a Sprint 2 item. The clone's timbre
error biases the EQ estimate; measure the clone's spectral bias on dry references and subtract it. If informed
estimation does not beat blind estimation, the leakage measurement still stands as a result on its own.

## P7: An independent judge for "sounds like the language"

**Finding so far.** Transplanting the matched language's profile moves clips toward that profile more than a
mismatched profile does (pooled p = 0.009, 41 clips). The weakness: the same fingerprint defines both the target and
the score.

**Method.**
1. **Judge.** A prosody-only language identifier trained on FLEURS with speakers split between training and test.
   - It uses only F0, energy and duration features: pseudo-syllable rhythm and intonation statistics in the style of
     Rouas et al., plus FPCA scores.
   - Validate it on natural held-out speakers, and check that it is not identifying gender or speaker instead of language.
2. **Representation.** Run functional PCA on phrase-level F0 contours per language. It gives interpretable modes
   (declination, final rise, peak alignment). A transplant then means replacing the clip's language-specific FPCA
   scores while keeping the speaker's register.
3. **Test.** Does transplanting to language L raise the judge's posterior for L more than these controls?
   - a mismatched transplant;
   - the generic falling ramp;
   - a shuffled control.

   Fix the test in advance: one-sided Wilcoxon, at least 40 clips per language (scan beyond the first 400).
4. **Calibration.** A small native-listener test checks whether the judge's posterior tracks nativeness ratings.

**Hypothesis.** On the independent judge, a matched transplant beats both generic and mismatched ones. If it fails,
the earlier result was an artefact of circular scoring. That would also be worth reporting.

**Generalised design (job 76883).**
- Nine languages from two families.
- Three judges: prosodic-token n-grams, phrase-contour FPCA, and a dilated 1-D CNN over F0, voicing and energy
  tracks. None sees timbre, and F0 is relative to the clip's median.
- A cross-corpus validity check on IndicTTS.
- A *steering* test: does transplanting toward Y raise P(Y)?
- The old fingerprint measure computed on the same clips, so the circular and independent measures can be compared
  directly.

**H7c:** judge errors stay within the language family more often than chance predicts. This is consistent with
Reddy et al.'s 2013 observation that languages within a family are hard to tell apart, and it would show the
judges hear real typological prosody.

**Nearest prior work.**
- Prosodic language identification: Rouas et al. 2003-2007, for example 67% rhythm-only accuracy on the seven-language
  MULTEXT corpus ([Eurospeech 2005](https://www.labri.fr/perso/rouas/Papers/IntConf/Eurospeech2005.pdf)).
- For Indian languages: Mary & Yegnanarayana (phonotactic and prosodic features, 2005; prosodic feature extraction,
  Speech Communication 2008), and [Reddy, Maity & Rao 2013](https://link.springer.com/article/10.1007/s10772-013-9193-5)
  (spectral and prosodic features, IITKGP-MLILSC).
- FPCA of intonation: Gubian, Torreira & Boves 2015; [Turco & Gubian 2012](https://pure.mpg.de/pubman/item/item_1381614_11/component/file_1672215/Turco_2012.pdf).

Not found: an FPCA-based prosody transplant for Indian languages, evaluated by an independent prosodic judge.

---

## Sounding native: a Bengali dub that sounds like a Bengali teacher (extends P7)

The question splits nativeness into four controllable levers. Each is measured by a judge that does not
optimise it. Full notes are in `docs/RESEARCH_NOTES.txt`, section 7.

1. **Voice casting.** The language's own Indic Parler-TTS speaker vs another language's. The model card's native
   speaker scores range from about 70% (Tamil, pretrained) to about 90% (Odia, Telugu), so the voice alone
   cannot be assumed native.
2. **Prosody.** A transplant toward a *teacher* fingerprint (new: real native-language lectures) vs a
   *read-speech* fingerprint (FLEURS).
3. **English terms.** Spelled as each language's NPTEL translators spell them, which records the local
   adaptation (Bengali ভেক্টর with bh-, retroflex ট for English t, prothetic i- in ইস্কুল), vs Latin script.
   Prior bilingual TTS maps English to one shared Indian phone set, whereas this gives per-language profiles.
4. **Teaching register.** Rate, pausing, pitch-level variation and classroom discourse markers per language.

| Part | What | Status |
|---|---|---|
| 1 | Native lecture register in 9 languages (YouTube lectures, Whisper language check): register shift vs read speech (lecture-cluster bootstrap), cross-register judges, teacher fingerprints, discourse markers | CPU job 76942 |
| 2 | Loanword adaptation profiles in 8 languages from the P2 renderings (CMUdict vs native-script phones, aligned) and a pronunciation lexicon per language | built; runs once P2 (76884) is done |
| 3 | Factorial GPU experiment: voice × term spelling × prosody per language, scored by Whisper language ID, the P7 judges and term survival, plus a MUSHRA-style listening kit | built; GPU, behind radar |

## Recommended order (one GPU, shared with the radar jobs)

CPU first, so the work runs alongside whatever holds the GPU:

1. **P7 judge** (S-M): repairs our weakest claim quickly, using FLEURS features we already extract.
2. **P2 propensity and course effects** (M): fix the short-word matcher first.
3. **P1 anchors** (M): count anchors in both lectures and run the solver on the existing dub durations, for a first
   H1a number with no new synthesis.

GPU, queued behind radar with `--dependency`:

4. **P4** word alignment for 8 languages (one job).
5. **P3** corpus study on CPU, then generation on GPU.
6. **P5** grounding (CPU and OCR).
7. **P6** informed room identification, once the cloning backbone runs.

Human checks go into one session, so participants are recruited once:
- P1 drift tolerance;
- P3 emphasis identification;
- P6 same room;
- P7 nativeness.

I can build the test kits; recruiting participants is yours.

### GPU follow-ups (one job, queued behind the radar jobs once the CPU results are in)

Each GPU step uses a CPU result as its input, so the GPU time is spent only where the CPU study says it matters:

- **P3:** the LLM realises focus with the particles and clitics the corpus study found per language. Parler renders
  the three conditions (prosodic / lexical / both), and the listening kit follows.
- **P4:** translate units cut at predicted monotone points against SaT/pause cuts at the same granularity, and
  compare chrF/COMET against whole-sentence translation (H4b).
- **P5:** render-pick for the referenced lines only, with OCR read-back.
- **P6:** a real cloned re-synthesis (IndicF5/F5) of the lecturer, scored on the same known-room benchmark. Run it
  only if the clone-proxy sweep shows a fidelity window where informed estimation beats blind.

## What changes in the write-up

Each problem section becomes: question → hypothesis → method → result (whichever way it goes) → what it means for
dubbing. The current path comparisons (`docs/p*_*.md`, `RESULTS_real_lecture.md`) become the baselines and the
evidence that motivated each question.
