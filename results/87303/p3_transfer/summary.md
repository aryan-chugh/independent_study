# P3: word-level emphasis transfer

Source sentences with one clear emphasis: 250; detector validity (mean z, content vs function words): 0.07 vs -0.07

Primary transfer: +6 st, +6 dB, x1.4 duration; sentences starting at or after 600 s

| lang | family | n | chance | top-1 flat | top-1 transfer | Holm p | misplaced moves detector | MOS flat -> transfer [95% CI of diff] |
|---|---|---|---|---|---|---|---|---|
| hin | indo-aryan | 194 | 0.07 | 0.09 | 0.23 | 3.5e-06 | 0.21 | 4.40 -> 4.38 [-0.04, +0.00] |
| tel | dravidian | 155 | 0.12 | 0.11 | 0.28 | 1.2e-05 | 0.31 | 3.95 -> 3.86 [-0.14, -0.05] |

Dose-response (top-1 on the intended word; MOS) per emphasis strength:

- hin: flat 0.09; primary 0.23 / MOS 4.38; strong 0.16 / MOS 4.39; xxstrong 0.37 / MOS 4.39
- tel: flat 0.11; primary 0.28 / MOS 3.86; strong 0.20 / MOS 3.87; xxstrong 0.44 / MOS 3.89
