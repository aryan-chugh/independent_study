# P3: word-level emphasis transfer

Source sentences with one clear emphasis: 250; detector validity (mean z, content vs function words): 0.07 vs -0.07

Primary transfer: +4.5 st, +4.5 dB, x1.3 duration; sentences starting at or after 600 s

| lang | family | n | chance | top-1 flat | top-1 transfer | Holm p | misplaced moves detector | MOS flat -> transfer [95% CI of diff] |
|---|---|---|---|---|---|---|---|---|
| hin | indo-aryan | 194 | 0.07 | 0.09 | 0.16 | 0.0026 | 0.12 | 4.40 -> 4.39 [-0.03, +0.01] |
| ben | indo-aryan | 169 | 0.10 | 0.08 | 0.37 | 2.3e-13 | 0.37 | 4.21 -> 4.20 [-0.03, +0.01] |
| mar | indo-aryan | 176 | 0.10 | 0.12 | 0.65 | 2e-24 | 0.64 | 4.07 -> 4.04 [-0.06, +0.00] |
| guj | indo-aryan | 157 | 0.09 | 0.06 | 0.33 | 7.7e-12 | 0.27 | 4.57 -> 4.55 [-0.04, -0.01] |
| tam | dravidian | 174 | 0.11 | 0.09 | 0.47 | 2.9e-17 | 0.50 | 3.65 -> 3.63 [-0.05, -0.00] |
| tel | dravidian | 155 | 0.12 | 0.11 | 0.20 | 0.0063 | 0.19 | 3.95 -> 3.87 [-0.13, -0.05] |
| kan | dravidian | 178 | 0.12 | 0.05 | 0.30 | 1.4e-12 | 0.42 | 4.25 -> 4.24 [-0.04, +0.01] |
| mal | dravidian | 157 | 0.13 | 0.10 | 0.44 | 6.9e-14 | 0.43 | 4.46 -> 4.45 [-0.02, +0.00] |

Dose-response (top-1 on the intended word; MOS) per emphasis strength:

- hin: flat 0.09; primary 0.16 / MOS 4.39; medium 0.10 / MOS 4.40; mild 0.08 / MOS 4.39
- ben: flat 0.08; primary 0.37 / MOS 4.20; medium 0.20 / MOS 4.21; mild 0.16 / MOS 4.21
- mar: flat 0.12; primary 0.65 / MOS 4.04; medium 0.41 / MOS 4.06; mild 0.27 / MOS 4.06
- guj: flat 0.06; primary 0.33 / MOS 4.55; medium 0.20 / MOS 4.56; mild 0.13 / MOS 4.56
- tam: flat 0.09; primary 0.47 / MOS 3.63; medium 0.33 / MOS 3.60; mild 0.21 / MOS 3.64
- tel: flat 0.11; primary 0.20 / MOS 3.87; medium 0.12 / MOS 3.89; mild 0.05 / MOS 3.91
- kan: flat 0.05; primary 0.30 / MOS 4.24; medium 0.20 / MOS 4.24; mild 0.14 / MOS 4.25
- mal: flat 0.10; primary 0.44 / MOS 4.45; medium 0.31 / MOS 4.46; mild 0.20 / MOS 4.47
