# P2 follow-up: keeping terms through NLLB

| lang | n | survival plain / sentinel / bracket / inline | placeholder lost (sentinel, bracket) | chrF++ plain / sentinel / inline | inline - plain chrF [CI] | ref keeps |
|---|---|---|---|---|---|---|
| hin | 200 | 0.51 / 0.99 / 0.97 / 0.78 | 0.01, 0.03 | 55.3 / 55.9 / 57.2 | +1.91 [+0.86, +3.03] | 0.65 |
| ben | 200 | 0.55 / 0.97 / 0.95 / 0.84 | 0.04, 0.05 | 46.4 / 48.0 / 47.2 | +0.77 [-0.49, +1.92] | 0.69 |
| mar | 200 | 0.43 / 0.94 / 0.85 / 0.64 | 0.06, 0.15 | 43.9 / 44.0 / 44.4 | +0.51 [-0.65, +1.72] | 0.58 |
| guj | 200 | 0.49 / 0.96 / 0.93 / 0.80 | 0.05, 0.07 | 52.7 / 53.2 / 54.1 | +1.42 [+0.12, +2.65] | 0.60 |
| tam | 200 | 0.24 / 0.96 / 0.97 / 0.73 | 0.04, 0.03 | 49.2 / 46.7 / 49.0 | -0.24 [-1.46, +0.99] | 0.39 |
| tel | 200 | 0.39 / 0.99 / 1.00 / 0.81 | 0.02, 0.00 | 51.8 / 54.1 / 54.8 | +3.00 [+1.49, +4.59] | 0.64 |
| kan | 200 | 0.56 / 0.98 / 0.93 / 0.88 | 0.03, 0.07 | 57.9 / 54.0 / 57.8 | -0.14 [-1.34, +0.95] | 0.68 |
| mal | 200 | 0.29 / 0.95 / 0.88 / 0.59 | 0.06, 0.12 | 44.8 / 37.5 / 45.4 | +0.65 [-0.79, +2.03] | 0.39 |

Hypotheses: {"H1_sentinel_survival_below_0.9": {"hin": false, "ben": false, "mar": false, "guj": false, "tam": false, "tel": false, "kan": false, "mal": false}, "H2_inline_survival_ge_0.95_and_above_sentinel": {"hin": false, "ben": false, "mar": false, "guj": false, "tam": false, "tel": false, "kan": false, "mal": false}, "H3_inline_chrf_noninferior_margin_1": {"hin": true, "ben": true, "mar": true, "guj": true, "tam": false, "tel": true, "kan": false, "mal": true}}
