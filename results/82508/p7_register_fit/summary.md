# P7 v3: TTS prosody fitted to the native-teacher register

Confirmatory languages (Holm within this set): -; exploratory (seen in v2): hi.

## Primary: teacher-vs-TTS detectors

Detector = classifier trained on TEST-lecture windows (teachers the fit never saw) vs flat TTS windows of DET passages
(never edited or tested), 5-fold CV grouped by lecture. Scored on TEST passages. P(teacher) up = harder to tell from a
real teacher. p: one-sided Wilcoxon over passages, Holm over languages within the set.

| lang | set | detector | AUC | P(teacher) flat -> half -> teacher (readfit, randdir) | teacher > flat | teacher > randdir | teacher > readfit | half > flat | pitch only | timing only |
|---|---|---|---|---|---|---|---|---|---|---|
| hi | expl | summary | 0.731 | 0.33 -> 0.52 -> 0.80 (0.62, 0.49) | +1.83 (p=1.5e-08) | +1.19 (p=1e-05) | +0.82 (p=3.5e-05) | +0.69 (p=3.1e-05) | +0.84 (p=3.3e-08) | +0.79 (p=1.3e-06) |
| hi | expl | fpca | 0.655 | 0.30 -> 0.46 -> 0.68 (0.49, 0.45) | +2.21 (p=5.1e-08) | +1.17 (p=0.0015) | +0.94 (p=0.001) | +0.98 (p=0.00063) | +0.91 (p=1.4e-05) | +1.28 (p=3.5e-05) |
| hi | expl | tokens | 0.213 | 0.59 -> 0.61 -> 0.63 (0.61, 0.59) | +nan (p=0.00011) | +nan (p=4.9e-05) | +nan (p=0.032) | +nan (p=0.06) | +nan (p=8e-05) | +nan (p=0.091) |

## Typicality without a classifier (mean distance to the 10 nearest TEST windows, 18 standardised features)

| lang | set | to lecture: flat / teacher / randdir / readfit | teacher nearer lecture than flat | than randdir | than readfit | to read: flat / teacher / readfit | readfit nearer read than flat |
|---|---|---|---|---|---|---|---|
| hi | expl | 3.51 / 3.70 / 4.20 / 3.43 | +0.241 (p=0.9) | -0.264 (p=0.058) | +0.380 (p=0.99) | 4.28 / 4.34 / 3.37 | -0.883 (p=6.5e-09) |

## Secondary (v2 measure): lecture-vs-read judges

These reward any move along the lecture-read axis, including overshoot beyond real teachers; v2 showed flat MMS-TTS
already exceeds teachers in pitch spread, so they are kept for comparison only.


All clips are 8 s windows cut inside running speech. Judges: TEST lectures vs TEST read windows, 5-fold CV grouped by
lecture. Edits are fitted on DEV lectures/passages by feature-median distance (no judge). Gap closed = mean logit
change / (lecture - read CV logit). p: one-sided Wilcoxon over test passages, Holm over languages.

| lang | judge | AUC | P(lecture) flat whole-utt -> flat window -> half -> teacher (readfit, randdir) | teacher vs flat | half vs flat | teacher vs randdir | readfit vs flat (less) | pitch only | timing only |
|---|---|---|---|---|---|---|---|---|---|
| hi | summary | 0.893 | 0.94 -> 0.91 -> 0.85 -> 0.82 (0.61, 0.88) | -0.19 (p=1) | -0.12 (p=1) | -0.23 (p=1) | -0.52 (p=4.7e-10) | -0.17 (p=1) | -0.02 (p=0.66) |
| hi | fpca | 0.759 | 0.29 -> 0.60 -> 0.52 -> 0.51 (0.40, 0.67) | -0.34 (p=1) | -0.31 (p=0.98) | -0.66 (p=1) | -0.69 (p=5.2e-06) | -0.58 (p=1) | +0.37 (p=0.00023) |
| hi | tokens | 0.515 | 0.6 -> 0.56 -> 0.54 -> 0.54 (0.53, 0.53) | -17.94 (p=0.88) | -18.26 (p=0.92) | +6.90 (p=0.22) | -20.77 (p=0.068) | -13.38 (p=0.8) | -5.91 (p=0.86) |

Fitted edits, distance to held-out lecture medians, quality:

- hi: teacher {"k": 0.8, "phr": 1.5, "decl": 0.0, "fin": 8.0, "tempo": 1.0, "flen": 1.3, "dpause": 0.6}; readfit {"k": 0.7, "phr": 0.0, "decl": 1.2, "fin": 4.0, "tempo": 1.0, "flen": 1.75, "dpause": -0.12}; distance to test lectures flat 0.25 -> teacher 0.16 (diff +0.07 [-0.08, +0.22]); MOS teacher - flat +0.10 [+0.04, +0.17]; half - flat +0.02 [-0.03, +0.07]

Register effects with framing-matched read windows (Cohen's d lecture - read [95% CI], lecture-cluster bootstrap):

- hi: f0_range_st +0.63 [+0.26, +1.05]; f0_std_st +0.51 [+0.17, +0.94]; phrase_level_std_st +0.65 [+0.30, +1.04]; pause_rate -0.33 [-0.55, -0.11]; pause_mean_s +0.73 [+0.51, +1.01]; art_rate +1.33 [+0.79, +2.04]
