# P7 v3: TTS prosody fitted to the native-teacher register

Confirmatory languages (Holm within this set): mr, gu, ta, te, kn, ml; exploratory (seen in v2): hi, bn.

## Primary: teacher-vs-TTS detectors

Detector = classifier trained on TEST-lecture windows (teachers the fit never saw) vs flat TTS windows of DET passages
(never edited or tested), 5-fold CV grouped by lecture. Scored on TEST passages. P(teacher) up = harder to tell from a
real teacher. p: one-sided Wilcoxon over passages, Holm over languages within the set.

| lang | set | detector | AUC | P(teacher) flat -> half -> teacher (readfit, randdir) | teacher > flat | teacher > randdir | teacher > readfit | half > flat | pitch only | timing only |
|---|---|---|---|---|---|---|---|---|---|---|
| mr | conf | summary | 0.919 | 0.12 -> 0.27 -> 0.55 (0.19, 0.29) | +0.59 (p=1.6e-12) | +0.33 (p=3.9e-06) | +0.48 (p=2.4e-12) | +0.23 (p=6.7e-10) | +0.44 (p=1.6e-12) | +0.12 (p=0.0014) |
| mr | conf | fpca | 0.762 | 0.24 -> 0.31 -> 0.46 (0.32, 0.39) | +0.65 (p=6.1e-10) | +0.22 (p=0.083) | +0.39 (p=6.7e-06) | +0.22 (p=0.0012) | +0.37 (p=2e-08) | +0.17 (p=0.037) |
| mr | conf | tokens | 0.383 | 0.52 -> 0.55 -> 0.55 (0.55, 0.53) | +nan (p=0.0011) | +nan (p=0.012) | +nan (p=1) | +nan (p=0.0042) | +nan (p=0.2) | +nan (p=0.026) |
| gu | conf | summary | 0.823 | 0.19 -> 0.40 -> 0.70 (0.41, 0.64) | +1.36 (p=2.7e-12) | +0.19 (p=0.019) | +0.84 (p=5.9e-12) | +0.50 (p=5.5e-09) | +1.15 (p=2.7e-12) | +0.29 (p=3.9e-06) |
| gu | conf | fpca | 0.938 | 0.13 -> 0.25 -> 0.33 (0.29, 0.28) | +0.36 (p=3.2e-06) | +0.13 (p=0.11) | -0.00 (p=1) | +0.22 (p=0.00012) | +0.29 (p=7.3e-07) | +0.11 (p=0.077) |
| gu | conf | tokens | 0.559 | 0.48 -> 0.48 -> 0.49 (0.49, 0.49) | +1.23 (p=0.0057) | +0.42 (p=0.5) | +0.36 (p=1) | +0.54 (p=0.44) | +0.97 (p=0.068) | +0.37 (p=0.15) |
| ta | conf | summary | 0.905 | 0.13 -> 0.13 -> 0.15 (0.19, 0.22) | -0.05 (p=1) | -0.18 (p=1) | -0.24 (p=1) | -0.10 (p=1) | +0.02 (p=0.71) | -0.03 (p=0.73) |
| ta | conf | fpca | 0.550 | 0.37 -> 0.28 -> 0.25 (0.67, 0.42) | -2.36 (p=1) | -2.49 (p=1) | -5.80 (p=1) | -1.30 (p=1) | -1.95 (p=1) | -0.25 (p=0.96) |
| ta | conf | tokens | 0.380 | 0.52 -> 0.52 -> 0.55 (0.56, 0.56) | +nan (p=0.0039) | +nan (p=0.73) | +nan (p=1) | +nan (p=0.64) | +nan (p=0.026) | +nan (p=0.15) |
| te | conf | summary | 0.961 | 0.13 -> 0.40 -> 0.72 (0.89, 0.25) | +0.96 (p=1.6e-12) | +0.82 (p=2e-11) | -0.27 (p=1) | +0.53 (p=1.9e-12) | +0.49 (p=1.6e-12) | +0.54 (p=1.6e-12) |
| te | conf | fpca | 0.835 | 0.29 -> 0.35 -> 0.51 (0.64, 0.31) | +0.42 (p=2.8e-09) | +0.44 (p=4.4e-07) | -0.19 (p=1) | +0.14 (p=0.0018) | +0.32 (p=4.2e-11) | +0.05 (p=0.88) |
| te | conf | tokens | 0.461 | 0.49 -> 0.53 -> 0.55 (0.56, 0.52) | +nan (p=5.3e-07) | +nan (p=0.00071) | +nan (p=1) | +nan (p=0.00022) | +nan (p=5e-06) | +nan (p=0.012) |
| kn | conf | summary | 0.638 | 0.24 -> 0.19 -> 0.21 (0.09, 0.31) | -0.24 (p=1) | -0.68 (p=1) | +1.30 (p=4.7e-11) | -0.46 (p=1) | -0.51 (p=1) | +0.21 (p=0.17) |
| kn | conf | fpca | 0.618 | 0.42 -> 0.42 -> 0.44 (0.36, 0.51) | +0.14 (p=0.38) | -0.48 (p=1) | +0.54 (p=0.00083) | -0.01 (p=1) | -0.16 (p=1) | +0.04 (p=0.88) |
| kn | conf | tokens | 0.300 | 0.52 -> 0.53 -> 0.54 (0.55, 0.54) | +nan (p=0.0072) | +nan (p=0.72) | +nan (p=1) | +nan (p=0.34) | +nan (p=0.068) | +nan (p=0.028) |
| ml | conf | summary | 0.641 | 0.18 -> 0.33 -> 0.49 (0.82, 0.26) | +2.29 (p=3.9e-12) | +1.80 (p=7e-08) | -2.04 (p=1) | +1.30 (p=6.2e-11) | +0.87 (p=2.2e-09) | +1.79 (p=1.4e-10) |
| ml | conf | fpca | 0.614 | 0.41 -> 0.49 -> 0.47 (0.58, 0.44) | +0.53 (p=0.25) | +0.37 (p=0.34) | -1.11 (p=1) | +0.86 (p=0.0023) | +0.36 (p=0.17) | +0.22 (p=0.88) |
| ml | conf | tokens | 0.100 | 0.50 -> 0.50 -> 0.51 (0.54, 0.50) | +nan (p=0.049) | +nan (p=0.64) | +nan (p=1) | +nan (p=0.64) | +nan (p=0.016) | +nan (p=0.086) |
| hi | expl | summary | 0.688 | 0.22 -> 0.36 -> 0.59 (0.51, 0.44) | +1.70 (p=6.2e-13) | +0.70 (p=9.2e-06) | +0.48 (p=0.00016) | +0.72 (p=9.3e-09) | +0.33 (p=7e-09) | +1.38 (p=1.1e-12) |
| hi | expl | fpca | 0.732 | 0.31 -> 0.37 -> 0.51 (0.53, 0.42) | +0.76 (p=3.4e-08) | +0.37 (p=0.0019) | -0.10 (p=0.87) | +0.21 (p=0.0055) | +0.25 (p=1.9e-06) | +0.40 (p=0.00011) |
| hi | expl | tokens | 0.522 | 0.48 -> 0.50 -> 0.52 (0.53, 0.50) | +6.03 (p=8.9e-05) | +3.59 (p=0.015) | -1.37 (p=1) | +2.63 (p=0.031) | +4.26 (p=0.00011) | +1.32 (p=0.2) |
| bn | expl | summary | 0.858 | 0.20 -> 0.29 -> 0.45 (0.29, 0.38) | +0.46 (p=2e-09) | +0.15 (p=0.031) | +0.29 (p=4.2e-10) | +0.19 (p=9.2e-06) | +0.02 (p=0.15) | +0.47 (p=2.8e-10) |
| bn | expl | fpca | 0.865 | 0.26 -> 0.33 -> 0.47 (0.32, 0.39) | +0.48 (p=1.9e-08) | +0.19 (p=0.0046) | +0.34 (p=1e-08) | +0.20 (p=0.00021) | +0.14 (p=0.00084) | +0.35 (p=6.4e-08) |
| bn | expl | tokens | 0.619 | 0.47 -> 0.48 -> 0.49 (0.50, 0.46) | +0.52 (p=0.021) | +0.68 (p=0.0084) | -0.08 (p=1) | +0.19 (p=0.19) | +0.61 (p=0.0025) | +0.23 (p=0.2) |

## Typicality without a classifier (mean distance to the 10 nearest TEST windows, 18 standardised features)

| lang | set | to lecture: flat / teacher / randdir / readfit | teacher nearer lecture than flat | than randdir | than readfit | to read: flat / teacher / readfit | readfit nearer read than flat |
|---|---|---|---|---|---|---|---|
| mr | conf | 3.95 / 3.81 / 3.92 / 3.92 | -0.090 (p=0.22) | -0.105 (p=0.25) | -0.073 (p=0.28) | 3.35 / 3.55 / 3.37 | +0.001 (p=0.6) |
| gu | conf | 3.81 / 3.91 / 4.03 / 3.69 | +0.185 (p=1) | -0.139 (p=0.055) | +0.272 (p=1) | 3.50 / 4.80 / 3.18 | -0.381 (p=5.4e-05) |
| ta | conf | 3.62 / 4.48 / 3.99 / 3.51 | +0.985 (p=1) | +0.338 (p=1) | +1.136 (p=1) | 3.85 / 5.07 / 3.28 | -0.542 (p=2.6e-08) |
| te | conf | 4.29 / 3.47 / 4.67 / 3.53 | -0.730 (p=3.3e-08) | -1.304 (p=2.8e-09) | +0.070 (p=1) | 5.13 / 4.13 / 4.11 | -1.086 (p=9.6e-12) |
| kn | conf | 3.39 / 3.75 / 3.58 / 3.63 | +0.319 (p=1) | +0.170 (p=1) | +0.054 (p=1) | 3.29 / 3.51 / 3.00 | -0.243 (p=3.5e-05) |
| ml | conf | 3.98 / 4.02 / 4.09 / 3.57 | +0.031 (p=1) | -0.019 (p=0.9) | +0.449 (p=1) | 4.23 / 4.19 / 3.53 | -0.849 (p=3.5e-11) |
| hi | expl | 3.49 / 3.58 / 3.85 / 3.56 | +0.013 (p=0.84) | -0.398 (p=0.00015) | +0.072 (p=1) | 4.42 / 4.19 / 3.28 | -1.109 (p=5.9e-13) |
| bn | expl | 3.42 / 3.48 / 3.63 / 3.40 | +0.104 (p=0.96) | -0.133 (p=0.1) | +0.106 (p=1) | 3.32 / 3.10 / 2.69 | -0.766 (p=4.6e-11) |

## Secondary (v2 measure): lecture-vs-read judges

These reward any move along the lecture-read axis, including overshoot beyond real teachers; v2 showed flat MMS-TTS
already exceeds teachers in pitch spread, so they are kept for comparison only.


All clips are 8 s windows cut inside running speech. Judges: TEST lectures vs TEST read windows, 5-fold CV grouped by
lecture. Edits are fitted on DEV lectures/passages by feature-median distance (no judge). Gap closed = mean logit
change / (lecture - read CV logit). p: one-sided Wilcoxon over test passages, Holm over languages.

| lang | judge | AUC | P(lecture) flat whole-utt -> flat window -> half -> teacher (readfit, randdir) | teacher vs flat | half vs flat | teacher vs randdir | readfit vs flat (less) | pitch only | timing only |
|---|---|---|---|---|---|---|---|---|---|
| mr | summary | 0.611 | 0.33 -> 0.30 -> 0.37 -> 0.50 (0.22, 0.39) | +1.48 (p=1.6e-11) | +0.52 (p=2.6e-06) | +0.84 (p=0.0022) | -0.73 (p=1.1e-05) | +1.49 (p=3.9e-12) | -0.10 (p=1) |
| mr | fpca | 0.680 | 0.23 -> 0.41 -> 0.44 -> 0.49 (0.43, 0.49) | +0.53 (p=0.0043) | +0.24 (p=0.16) | -0.01 (p=1) | +0.13 (p=0.73) | +0.29 (p=0.01) | +0.17 (p=0.32) |
| mr | tokens | 0.377 | 0.51 -> 0.52 -> 0.53 -> 0.53 (0.53, 0.51) | +nan (p=0.45) | +nan (p=0.31) | +nan (p=0.088) | +nan (p=1) | +nan (p=1) | +nan (p=0.32) |
| gu | summary | 0.704 | 0.45 -> 0.44 -> 0.62 -> 0.80 (0.49, 0.76) | +1.39 (p=1.5e-11) | +0.53 (p=1.1e-08) | +0.28 (p=0.00066) | +0.12 (p=0.97) | +1.26 (p=3.1e-12) | +0.22 (p=0.00023) |
| gu | fpca | 0.762 | 0.27 -> 0.27 -> 0.36 -> 0.43 (0.27, 0.37) | +0.45 (p=0.00021) | +0.21 (p=0.12) | +0.19 (p=0.25) | +0.00 (p=0.56) | +0.55 (p=2.1e-07) | +0.06 (p=1) |
| gu | tokens | 0.420 | 0.5 -> 0.50 -> 0.52 -> 0.52 (0.49, 0.48) | +nan (p=0.15) | +nan (p=0.24) | +nan (p=0.00084) | +nan (p=0.17) | +nan (p=0.042) | +nan (p=1) |
| ta | summary | 0.708 | 0.51 -> 0.47 -> 0.44 -> 0.54 (0.13, 0.43) | +0.19 (p=0.052) | -0.07 (p=1) | +0.27 (p=0.046) | -0.99 (p=2.3e-12) | +0.71 (p=2e-11) | -0.51 (p=1) |
| ta | fpca | 0.703 | 0.95 -> 0.65 -> 0.62 -> 0.66 (0.49, 0.62) | +0.34 (p=0.49) | -0.12 (p=1) | +0.37 (p=0.27) | -1.00 (p=6.9e-06) | -0.02 (p=1) | +0.22 (p=0.32) |
| ta | tokens | 0.500 | 0.54 -> 0.53 -> 0.52 -> 0.51 (0.48, 0.52) | +nan (p=1) | +nan (p=1) | +nan (p=1) | +nan (p=8.4e-07) | +nan (p=1) | +nan (p=1) |
| te | summary | 0.721 | 0.97 -> 0.95 -> 0.90 -> 0.80 (0.76, 0.91) | -1.22 (p=1) | -0.62 (p=1) | -0.99 (p=1) | -1.43 (p=1.6e-12) | -0.54 (p=1) | -0.78 (p=1) |
| te | fpca | 0.520 | 0.49 -> 0.69 -> 0.65 -> 0.60 (0.58, 0.69) | +nan (p=1) | +nan (p=1) | +nan (p=1) | +nan (p=6.7e-10) | +nan (p=1) | +nan (p=1) |
| te | tokens | 0.664 | 0.63 -> 0.59 -> 0.59 -> 0.58 (0.59, 0.59) | -0.18 (p=1) | +0.12 (p=0.84) | -0.35 (p=1) | +0.03 (p=1) | -0.32 (p=1) | +0.12 (p=0.71) |
| kn | summary | 0.833 | 0.75 -> 0.70 -> 0.68 -> 0.67 (0.37, 0.75) | -0.06 (p=1) | -0.03 (p=1) | -0.23 (p=1) | -0.55 (p=1.6e-12) | -0.23 (p=1) | +0.20 (p=9.1e-08) |
| kn | fpca | 0.844 | 0.01 -> 0.59 -> 0.53 -> 0.49 (0.32, 0.66) | -0.20 (p=1) | -0.11 (p=1) | -0.33 (p=1) | -0.47 (p=5.8e-12) | -0.19 (p=1) | -0.03 (p=1) |
| kn | tokens | 0.735 | 0.54 -> 0.56 -> 0.55 -> 0.53 (0.50, 0.54) | -0.39 (p=1) | -0.15 (p=1) | -0.18 (p=1) | -0.64 (p=8e-07) | -0.33 (p=1) | -0.09 (p=1) |
| ml | summary | 0.794 | 0.79 -> 0.67 -> 0.65 -> 0.63 (0.33, 0.70) | -0.09 (p=1) | -0.04 (p=1) | -0.17 (p=1) | -0.66 (p=1.6e-12) | -0.01 (p=1) | -0.01 (p=1) |
| ml | fpca | 0.681 | 0.86 -> 0.64 -> 0.63 -> 0.60 (0.48, 0.64) | -0.39 (p=1) | -0.22 (p=1) | -0.29 (p=1) | -1.17 (p=2.2e-08) | +0.05 (p=1) | -0.57 (p=1) |
| ml | tokens | 0.461 | 0.63 -> 0.57 -> 0.57 -> 0.56 (0.54, 0.57) | +nan (p=1) | +nan (p=1) | +nan (p=1) | +nan (p=0.0012) | +nan (p=1) | +nan (p=1) |
| hi | summary | 0.893 | 0.94 -> 0.92 -> 0.91 -> 0.91 (0.35, 0.92) | -0.02 (p=1) | -0.01 (p=1) | -0.12 (p=1) | -0.87 (p=5.2e-13) | -0.21 (p=1) | +0.19 (p=1.5e-10) |
| hi | fpca | 0.759 | 0.27 -> 0.65 -> 0.54 -> 0.51 (0.46, 0.66) | -0.50 (p=1) | -0.41 (p=1) | -0.61 (p=1) | -0.69 (p=5.5e-11) | -0.55 (p=1) | +0.11 (p=0.022) |
| hi | tokens | 0.515 | 0.57 -> 0.57 -> 0.55 -> 0.54 (0.54, 0.56) | -22.26 (p=1) | -17.90 (p=1) | -14.23 (p=1) | -25.12 (p=0.0044) | -13.79 (p=1) | -0.92 (p=0.64) |
| bn | summary | 0.806 | 0.71 -> 0.56 -> 0.46 -> 0.43 (0.25, 0.64) | -0.26 (p=1) | -0.21 (p=1) | -0.50 (p=1) | -0.61 (p=5.2e-13) | -0.41 (p=1) | +0.11 (p=0.0064) |
| bn | fpca | 0.762 | 0.02 -> 0.47 -> 0.41 -> 0.44 (0.29, 0.56) | -0.10 (p=1) | -0.18 (p=1) | -0.36 (p=1) | -0.55 (p=2.4e-10) | -0.32 (p=1) | +0.16 (p=0.0029) |
| bn | tokens | 0.686 | 0.46 -> 0.51 -> 0.51 -> 0.49 (0.48, 0.50) | -0.30 (p=1) | -0.05 (p=1) | -0.09 (p=1) | -0.50 (p=0.0012) | -0.35 (p=1) | +0.08 (p=0.64) |

Fitted edits, distance to held-out lecture medians, quality:

- mr: teacher {"k": 1.15, "phr": 0.0, "decl": -1.2, "fin": 8.0, "tempo": 1.07, "flen": 1.0, "dpause": 0.3}; readfit {"k": 1.0, "phr": 1.0, "decl": -0.6, "fin": 6.0, "tempo": 1.15, "flen": 1.15, "dpause": 0.0}; distance to test lectures flat 0.47 -> teacher 0.18 (diff +0.26 [+0.16, +0.34]); MOS teacher - flat -0.00 [-0.01, +0.00]; half - flat -0.00 [-0.01, -0.00]
- gu: teacher {"k": 1.3, "phr": 3.0, "decl": 1.2, "fin": 0.0, "tempo": 1.15, "flen": 0.8, "dpause": 0.15}; readfit {"k": 0.8, "phr": 1.0, "decl": 1.2, "fin": 0.0, "tempo": 1.15, "flen": 0.9, "dpause": 0.0}; distance to test lectures flat 0.44 -> teacher 0.40 (diff +0.06 [-0.11, +0.23]); MOS teacher - flat -0.00 [-0.01, +0.01]; half - flat +0.01 [+0.00, +0.01]
- ta: teacher {"k": 1.5, "phr": 1.0, "decl": 0.6, "fin": 8.0, "tempo": 1.15, "flen": 1.3, "dpause": 0.0}; readfit {"k": 0.7, "phr": 0.5, "decl": 0.0, "fin": 8.0, "tempo": 1.07, "flen": 1.3, "dpause": -0.25}; distance to test lectures flat 0.37 -> teacher 0.65 (diff -0.32 [-0.51, -0.17]); MOS teacher - flat +0.01 [-0.05, +0.06]; half - flat +0.03 [-0.00, +0.07]
- te: teacher {"k": 0.8, "phr": 1.0, "decl": 0.0, "fin": 8.0, "tempo": 1.25, "flen": 1.0, "dpause": -0.25}; readfit {"k": 0.7, "phr": 0.5, "decl": 0.0, "fin": 2.0, "tempo": 1.25, "flen": 1.3, "dpause": 0.0}; distance to test lectures flat 0.89 -> teacher 0.23 (diff +0.63 [+0.46, +0.80]); MOS teacher - flat -0.21 [-0.27, -0.15]; half - flat -0.11 [-0.15, -0.07]
- kn: teacher {"k": 0.9, "phr": 0.5, "decl": 0.0, "fin": 6.0, "tempo": 0.94, "flen": 1.5, "dpause": 0.6}; readfit {"k": 0.7, "phr": 0.5, "decl": 0.0, "fin": 6.0, "tempo": 1.0, "flen": 1.0, "dpause": 0.0}; distance to test lectures flat 0.25 -> teacher 0.40 (diff -0.16 [-0.23, -0.10]); MOS teacher - flat -0.05 [-0.10, -0.01]; half - flat -0.08 [-0.12, -0.03]
- ml: teacher {"k": 0.9, "phr": 1.0, "decl": 0.0, "fin": -4.0, "tempo": 1.15, "flen": 1.75, "dpause": 0.0}; readfit {"k": 0.7, "phr": 0.5, "decl": 0.0, "fin": 4.0, "tempo": 1.07, "flen": 1.0, "dpause": 0.0}; distance to test lectures flat 0.28 -> teacher 0.29 (diff +0.01 [-0.09, +0.12]); MOS teacher - flat -0.04 [-0.09, +0.01]; half - flat +0.02 [+0.00, +0.05]
- hi: teacher {"k": 0.8, "phr": 1.0, "decl": 0.0, "fin": 4.0, "tempo": 0.94, "flen": 1.15, "dpause": 0.6}; readfit {"k": 0.7, "phr": 0.5, "decl": 0.6, "fin": 2.0, "tempo": 1.25, "flen": 1.15, "dpause": -0.12}; distance to test lectures flat 0.39 -> teacher 0.16 (diff +0.19 [+0.08, +0.29]); MOS teacher - flat +0.08 [+0.06, +0.11]; half - flat +0.05 [+0.03, +0.08]
- bn: teacher {"k": 0.8, "phr": 0.5, "decl": 0.0, "fin": 8.0, "tempo": 1.25, "flen": 1.15, "dpause": 0.15}; readfit {"k": 0.7, "phr": 0.5, "decl": 0.0, "fin": 6.0, "tempo": 1.15, "flen": 1.15, "dpause": -0.12}; distance to test lectures flat 0.42 -> teacher 0.29 (diff +0.13 [+0.06, +0.21]); MOS teacher - flat -0.32 [-0.38, -0.25]; half - flat -0.14 [-0.19, -0.09]

Register effects with framing-matched read windows (Cohen's d lecture - read [95% CI], lecture-cluster bootstrap):

- mr: f0_range_st +0.74 [+0.45, +1.05]; f0_std_st +0.67 [+0.39, +0.98]; phrase_level_std_st +0.94 [+0.68, +1.30]; pause_rate +0.05 [-0.28, +0.35]; pause_mean_s +0.42 [+0.11, +0.70]; art_rate +0.39 [-0.18, +0.97]
- gu: f0_range_st +1.30 [+0.81, +1.91]; f0_std_st +1.12 [+0.69, +1.65]; phrase_level_std_st +1.63 [+1.33, +1.93]; pause_rate +0.58 [+0.25, +0.93]; pause_mean_s +0.80 [+0.39, +1.16]; art_rate +0.37 [-0.11, +0.93]
- ta: f0_range_st +0.99 [+0.40, +1.77]; f0_std_st +0.82 [+0.26, +1.53]; phrase_level_std_st +1.03 [+0.63, +1.41]; pause_rate +0.38 [+0.08, +0.69]; pause_mean_s +0.29 [-0.06, +0.61]; art_rate +0.48 [+0.06, +0.95]
- te: f0_range_st +0.50 [+0.24, +0.76]; f0_std_st +0.32 [+0.08, +0.58]; phrase_level_std_st +0.39 [+0.16, +0.65]; pause_rate -0.11 [-0.33, +0.13]; pause_mean_s +0.08 [-0.21, +0.25]; art_rate +1.06 [+0.77, +1.43]
- kn: f0_range_st +1.34 [+0.85, +2.12]; f0_std_st +1.23 [+0.73, +1.97]; phrase_level_std_st +1.00 [+0.68, +1.34]; pause_rate +0.02 [-0.36, +0.43]; pause_mean_s +0.35 [+0.08, +0.57]; art_rate +0.04 [-0.53, +0.64]
- ml: f0_range_st +0.93 [+0.59, +1.34]; f0_std_st +0.80 [+0.44, +1.24]; phrase_level_std_st +0.95 [+0.68, +1.28]; pause_rate -0.01 [-0.28, +0.25]; pause_mean_s +0.36 [-0.13, +0.78]; art_rate +0.50 [+0.01, +1.07]
- hi: f0_range_st +0.63 [+0.26, +1.05]; f0_std_st +0.51 [+0.17, +0.94]; phrase_level_std_st +0.65 [+0.30, +1.04]; pause_rate -0.33 [-0.55, -0.11]; pause_mean_s +0.73 [+0.51, +1.01]; art_rate +1.33 [+0.79, +2.04]
- bn: f0_range_st +1.26 [+0.89, +1.72]; f0_std_st +1.08 [+0.64, +1.59]; phrase_level_std_st +1.09 [+0.69, +1.52]; pause_rate -0.07 [-0.27, +0.14]; pause_mean_s +0.50 [+0.18, +0.89]; art_rate -0.18 [-0.76, +0.34]
