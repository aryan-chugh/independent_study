# P7 failure analysis (from 82603)

| lang | fit gain DEV | fit gain TEST | headroom | detector AUC | teacher-readfit | tempo | MOS full / half / random | half > flat (p) | half quality OK |
|---|---|---|---|---|---|---|---|---|---|
| mr | +0.33 | +0.29 | 0.47 | 0.92 | +2.17 | 1.07 | -0.00 / -0.00 / -0.00 | +1.05 (6.7e-10) | True |
| gu | +0.31 | +0.04 | 0.44 | 0.82 | +2.51 | 1.15 | -0.00 / +0.01 / -0.00 | +1.48 (5.5e-09) | True |
| ta | +0.19 | -0.28 | 0.37 | 0.91 | -0.94 | 1.15 | +0.01 / +0.03 / -0.01 | -0.40 (1.0e+00) | True |
| te | +0.34 | +0.67 | 0.89 | 0.96 | -1.63 | 1.25 | -0.21 / -0.11 / -0.15 | +3.23 (1.9e-12) | True |
| kn | +0.11 | -0.14 | 0.25 | 0.64 | +1.21 | 0.94 | -0.06 / -0.08 / -0.04 | -0.42 (1.0e+00) | True |
| ml | +0.25 | -0.01 | 0.28 | 0.64 | -2.19 | 1.15 | -0.04 / +0.02 / +0.01 | +1.40 (6.2e-11) | True |
| hi | +0.43 | +0.23 | 0.39 | 0.69 | +0.69 | 0.94 | +0.08 / +0.05 / +0.02 | +1.04 (9.3e-09) | True |
| bn | +0.57 | +0.14 | 0.42 | 0.86 | +1.09 | 1.25 | -0.32 / -0.14 / -0.12 | +0.69 (9.2e-06) | True |

Readings:
- Null languages (ta, kn) are the only ones whose fitted edit moves *away* from held-out teachers although it improves on the fitting lectures: the edit overfits 6 lectures per language.
- Kannada also has the least headroom (flat TTS already closest to teachers) and the weakest valid detector.
- The quality failures (te, bn) are the two edits that slow speech by 25% (tempo 1.25); even the random edit costs these two voices quality, so the voices are fragile under WORLD resynthesis.
- Non-specific gains (te, ml): the read-fitted control scores higher than the teacher edit; te starts farthest from teachers (headroom 0.89), so any move off flat TTS looks less like TTS to the detector.
- The half-strength edit is quality non-inferior in 8/8 languages and still raises P(teacher) in 6/8 (not ta, kn), including te and bn: a safe operating point.
