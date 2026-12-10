# P6: does the dub sound like it was recorded in the lecture's room?

Judge validity on held-out MIT rooms and held-out voices (pairs always have different speakers):

- channel: AUC 0.959; mean P(same) same-room 0.81 vs different 0.08
- mfcc: AUC 0.922; mean P(same) same-room 0.67 vs different 0.09

## Held-out MIT rooms (n=135)

| judge | condition | P(same room) | judged same | vs dry (p) | gap closed |
|---|---|---|---|---|---|
| channel | dry | 0.000 | 0.00 |  | 0.00 |
| channel | noise | 0.357 | 0.36 | +0.357 (p=3.8e-24) | 0.46 |
| channel | pathB | 0.481 | 0.48 | +0.481 (p=4.2e-24) | 0.62 |
| channel | pathB-match | 0.557 | 0.57 | +0.557 (p=4.3e-24) | 0.72 |
| channel | wrong-room | 0.105 | 0.07 | +0.105 (p=6.3e-23) | 0.14 |
| channel | oracle | 0.772 | 0.79 | +0.772 (p=3.4e-24) | 1.00 |
| channel | pathB_vs_wrong-room | +0.376 [+0.310, +0.441] | | p=2.2e-17 | |
| channel | pathB-match_vs_pathB | +0.076 [+0.026, +0.125] | | p=0.001 | |
| mfcc | dry | 0.000 | 0.00 |  | 0.00 |
| mfcc | noise | 0.303 | 0.28 | +0.303 (p=3.4e-24) | 0.47 |
| mfcc | pathB | 0.327 | 0.33 | +0.326 (p=3.4e-24) | 0.50 |
| mfcc | pathB-match | 0.577 | 0.64 | +0.577 (p=6.8e-24) | 0.89 |
| mfcc | wrong-room | 0.064 | 0.05 | +0.064 (p=6.7e-22) | 0.10 |
| mfcc | oracle | 0.649 | 0.66 | +0.649 (p=3.4e-24) | 1.00 |
| mfcc | pathB_vs_wrong-room | +0.263 [+0.202, +0.323] | | p=1.3e-13 | |
| mfcc | pathB-match_vs_pathB | +0.250 [+0.206, +0.298] | | p=2.3e-15 | |

## Real NPTEL lectures (7 lectures x 4 dub voices)

| judge | condition | P(same room) | judged same | vs dry (p) | gap closed |
|---|---|---|---|---|---|
| channel | dry | 0.001 | 0.00 |  |  |
| channel | noise | 0.092 | 0.00 | +0.091 (p=1.3e-05) |  |
| channel | pathB | 0.122 | 0.04 | +0.121 (p=1.2e-07) |  |
| channel | pathB-match | 0.206 | 0.14 | +0.205 (p=7.5e-09) |  |
| channel | wrong-room | 0.032 | 0.04 | +0.031 (p=4.1e-05) |  |
| channel | same-lecture-ref (same speaker) | 0.433 | nan |  |  |
| channel | dry+chain | 0.004 | nan | +0.003 (p=0.58) |  |
| channel | pathB-match+chain | 0.211 | nan |  |  |
| channel | other-lecture-ref | 0.001 | nan |  |  |
| channel | pathB_vs_wrong-room | +0.090 [+0.024, +0.173] | | p=0.00053 | |
| channel | pathB-match_vs_pathB | +0.083 [-0.006, +0.180] | | p=0.066 | |
| mfcc | dry | 0.005 | 0.00 |  |  |
| mfcc | noise | 0.009 | 0.00 | +0.004 (p=0.22) |  |
| mfcc | pathB | 0.006 | 0.00 | +0.001 (p=0.17) |  |
| mfcc | pathB-match | 0.049 | 0.00 | +0.045 (p=0.0013) |  |
| mfcc | wrong-room | 0.012 | 0.00 | +0.007 (p=0.25) |  |
| mfcc | same-lecture-ref (same speaker) | 0.312 | nan |  |  |
| mfcc | dry+chain | 0.004 | nan | -0.000 (p=0.59) |  |
| mfcc | pathB-match+chain | 0.049 | nan |  |  |
| mfcc | other-lecture-ref | 0.026 | nan |  |  |
| mfcc | pathB_vs_wrong-room | -0.006 [-0.026, +0.007] | | p=0.67 | |
| mfcc | pathB-match_vs_pathB | +0.043 [+0.016, +0.078] | | p=0.0065 | |

Blind RT60 MAE on test rooms: 0.22 s
