# P6 stress suite: making and breaking the ambience paths

```bash
python experiments/stress_p6.py            # 62 trials (78 with --demucs)
python experiments/stress_p6.py --quick
python experiments/stress_p6.py --demucs   # adds HT-Demucs (~20-45 s per 10-16 s case on CPU)
```

Case generators are in `isdub/stress/p6_cases.py`. Each case keeps the true ambience, the true speech regions and the true RT60. Inputs reach the library as they would arrive (stereo arrays, mismatched rates, DC, clipping): the paths have to cope, not the runner. Output goes to `runs/stress_p6.jsonl` and `runs/stress_p6/summary.md`, with a failure analysis. Baseline rows (the raw original under the dub) are reported for scale and are not checked.

## Cases

The cases are:
- reference;
- wall-to-wall speech (pauses of 20 to 60 ms);
- HVAC hum (50 Hz and 7 harmonics, 12 dB above the room tone);
- reverberant rooms (RT60 1.2 s and 2.0 s, 16 s long);
- a dry studio (RT60 0.1 s);
- a clipped source (×6 gain);
- music instead of room tone;
- a stereo `(n, 2)` source;
- source and dub at different rates: 8k/16k, 44.1k/16k, 48k/44.1k and 16k/48k;
- a 2.5 s clip;
- a dub twice as long as the source;
- a +0.05 DC offset.

There is also a blind RT60 sweep over 0.2, 0.3, 0.5, 0.8, 1.2, 1.6 and 2.0 s with two seeds each.

## What broke and what was fixed

| Path | Bug found | Fix |
|---|---|---|
| A gated and B | Stereo input crashed both (a broadcasting error, and an STFT `noverlap` error) | `common.to_mono` accepts `(n, ch)` and `(ch, n)` and is applied at every entry point, including Demucs |
| A gated | A 2.5 s clip crashed `granular_texture` when the pool was shorter than a grain | Grain length is capped by the pool; empty or tiny pools are handled |
| A gated and B | Wall-to-wall speech: the in-fill and noise PSD came from the quietest 10 % of frames, which are inter-syllable dips full of voice and reverb. Bed shape LSD was 8.1 / 7.9 dB | Minimum-statistics floor (Martin 2001: 5th percentile of the 5-frame-smoothed periodogram), level-calibrated by applying the same statistic to noise of that shape. Shape LSD is now 4.9 dB and envelope leakage −0.13 |
| B | Dry studio: no free decay was found, so it fell back to 0.5 s and put a hall reverb on a dry recording | New `offset_t20_rt60` (3 × the median 20 dB fall time after each offset). The VAD end lags the real offset by about 0.13 s, longer than a dry room's whole decay, so the offset is re-located as the last frame within 6 dB of the local peak. A room measured below 0.15 s gets no reverb; `rt60_used` and `rt60_source` are reported |
| A and B | A DC offset was copied into the gated bed, and into Path B's noise PSD at 0 Hz | `dc_block` (20 Hz high-pass) on the source and on every bed |
| A, B and mix | Source and dub at different sample rates were not supported (one `sr` for both) | `room_tone_ambience(..., dub_sr=)` and `mix_under(..., bed_sr=)` resample, and the output is at the dub's rate. All four rate pairs keep the mix exactly the dub's length |
| A Demucs | No way to tell a failed separation from a good one | `info["vocals_fraction"]` (vocals-stem share of the signal) |

## Results after the fixes

- **Gated (A) and room tone (B) pass every case except music-as-ambience.**
  - Shape LSD is 0.8 to 5.6 dB.
  - Leakage is −1.3 to +1.4 dB, with envelope correlation ≤ 0.12.
  - The mix SNR stays within 2.8 dB of the lecture's own balance.
  - There is no clipping, DC or length error.
- **Blind RT60** is within 0.17 s on every reverberant case and across the whole sweep. 12 of 14 sweep points are within 0.08 s; the two outliers are 0.8 s → 0.95 (one usable decay) and 2.0 s → 2.13.
  - Long rooms yield few free decays (three at 2.0 s), so a short lecture excerpt makes the estimate noisy.
- **Genuine failures** (not fixed):
  - **Music instead of room tone:** shape LSD is 24 to 26 dB for both A and B. VAD and minimum statistics assume stationary noise, so tonal, non-stationary music is out of scope for both. Separation is the right tool.
  - **Demucs on synthetic voices is inconclusive:**
    - HT-Demucs puts 0.1 % to about 50 % of the synthetic harmonic "lecturer" in its vocals stem, so it does not hear it as a voice. The +12 to +26 dB "leakage" then describes the test signal, not Demucs.
    - The suite marks these runs *inconclusive*.
    - The one case where it recognised about half the voice (44.1 kHz source) still left +18 dB of voice in the bed.
    - Demucs must be judged on the real NPTEL lecture run on ADA, where it also runs on GPU; on CPU it is 100 to 400 times slower than gated.
