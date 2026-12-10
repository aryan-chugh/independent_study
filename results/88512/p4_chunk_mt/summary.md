# P4: translating in chunks

MT facebook/nllb-200-distilled-600M; about one cut per 8 words; chrF++ vs the human reference.

| lang | family | n | full | predicted | even | random | oracle | predicted - even | predicted - random |
|---|---|---|---|---|---|---|---|---|---|
| hinF | flores-hindi | 300 | 53.6 | 51.3 | 49.0 | 49.2 | 51.5 | +2.45 [+1.68, +3.25] Holm p=7.1e-09 | +2.16 Holm p=8.1e-07 |
| ory | new | 300 | 43.4 | 40.8 | 39.4 | 39.3 | 39.5 | +1.41 [+0.60, +2.20] Holm p=0.00055 | +1.51 Holm p=0.0005 |
| asm | new | 300 | 34.2 | 34.1 | 33.3 | 33.4 | 33.6 | +0.80 [+0.12, +1.51] Holm p=0.0053 | +0.78 Holm p=0.002 |
| pan | new | 300 | 45.6 | 43.6 | 41.1 | 41.4 | 43.4 | +2.50 [+1.52, +3.45] Holm p=1.1e-06 | +2.17 Holm p=5.4e-06 |
| urd | new | 300 | 46.4 | 44.3 | 42.4 | 42.4 | 44.7 | +2.13 [+1.30, +2.99] Holm p=1.9e-07 | +2.13 Holm p=3.9e-07 |
| npi | new | 300 | 49.0 | 46.8 | 45.0 | 44.6 | 47.5 | +2.20 [+1.25, +3.12] Holm p=3.8e-05 | +2.33 Holm p=3.8e-05 |
| mai | new | 300 | 42.1 | 41.5 | 39.7 | 39.4 | 40.9 | +1.71 [+1.05, +2.40] Holm p=5.9e-06 | +2.10 Holm p=2.4e-08 |

Chunking cost (full - method, corpus chrF++ points), pooled:

```
{
 "ALL": {
  "predicted": 1.695087557858445,
  "even": 3.4997103185466694,
  "random": 3.5056292654138344,
  "oracle": 1.9032830495852326
 },
 "new": {
  "predicted": 1.5987696633365935,
  "even": 3.3097192932820505,
  "random": 3.3600465207010672,
  "oracle": 1.8669569072250134
 }
}
```
