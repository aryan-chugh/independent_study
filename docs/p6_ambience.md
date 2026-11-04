# P6: Continuous audio flow and background-noise disruption

**Problem.** A clean TTS dub sounds "dead" next to a live classroom recording, which breaks immersion. The IS document marks P6 **solved (documentation phase)**. Two compact reference implementations exist here so that claim can be backed by numbers.

Code: `isdub/p6_ambience/` · benchmark: `experiments/p6_ambience.py` · tests: `tests/test_p6_ambience.py`

## Path A: ambient stem extraction (`path_a_stems.py`)

- **`demucs`** (optional, `--demucs`): HT-Demucs; every stem except `vocals` becomes the bed.
  - This is the best separation available, but it runs at about 1x real time on CPU and can leave faint vocal residue, which sounds like a ghost lecturer under the dub.
- **`gated`** (default, no deep learning):
  - Voice activity detection marks speech, padded by 50 ms before and a 300 ms reverb tail after.
  - Outside speech, the real recording is kept.
  - Inside speech, the recording is replaced by a granular re-synthesis of the non-speech audio: random 0.4 s grains, sine windows at 50 % overlap so uncorrelated grains sum to unit power.
  - A 50 ms equal-power gate crossfades between the two.
  - It cannot leak voice by construction and runs at about 100x real time.

## Path B: generative room tone and matched reverb (`path_b_room_tone.py`)

1. **Noise floor:** median STFT power over non-speech frames (the median ignores chalk squeaks). The bed is FFT-shaped white noise with slow 0.1 to 0.5 Hz level drift, set to the measured RMS.
2. **Blind RT60:**
   - Take a 500 to 4000 Hz band envelope, smoothed in the power domain over about 50 ms.
   - Find steady falls of at least 15 dB after speech offsets.
   - Fit a line from −3 dB down to 5 dB above the noise floor, requiring at least 10 dB of range and R² ≥ 0.95.
   - Take the median over the fitted decays.
3. **Reverb:** a synthetic noise impulse response with that RT60. Bands decay at ×1.25 (lows), ×1.0 (mids) and ×0.7 (highs), with an 8 ms pre-delay. It is convolved with the dry dub and mixed in at −8 dB wet.

## Mixing (`common.py`)

`mix_under` loops or trims the bed with equal-power crossfades and sets its level relative to the dub's *active* speech level. By default that level is the lecture's own speech-to-ambience ratio (`source_snr_db`). It then ducks the bed by 3 dB under dubbed speech using an attack/release envelope follower.

## Metrics (`metrics.py`)

| metric | meaning | good |
|---|---|---|
| `lsd_db` / `lsd_shape_db` | log-spectral distance between the bed and the true or measured ambience (60 Hz to 8 kHz), absolute and level-normalised | < 4 dB |
| `leak_db` | bed power inside source-speech regions ÷ outside | ≈ 0 dB |
| `leak_env_corr` | correlation of bed and source envelopes during speech | ≈ 0 |
| `mix_snr_db` | dub active level ÷ bed level | ≈ the lecture's own SNR |
| `rt60_err` | blind RT60 error, synthetic only | < 0.1 s |

## Run

```bash
python experiments/p6_ambience.py --synthetic [--rt60 0.6]
python experiments/p6_ambience.py --audio lecture.wav --dub dub_dry.wav [--demucs]
```

The synthetic classroom (`synthetic.py`) is harmonic speech bursts convolved with a known-RT60 impulse response, plus pink room noise, 50 Hz hum and a chalk squeak. Results at 16 kHz, 10 s, RT60 = 0.6 s:

| variant | lsd_db | leak_db | rt60 |
|---|---|---|---|
| raw original under the dub (baseline) | 11.8 | +20.2 | – |
| A gated | 3.0 | −0.2 | – |
| B room tone + reverb | 3.0 | 0.0 | 0.605 s (error 0.005 s) |

Over 0.3, 0.6 and 1.0 s rooms the blind RT60 lands within 20 %, with typical error under 10 %.

## Trade-offs and limitations

- **Gated (Path A)** keeps real events such as coughs and chalk, but it can only repeat what it heard in pauses.
  - With less than 1 s of pauses (wall-to-wall speech), the in-fill is noise shaped by a minimum-statistics floor estimate. This replaced the quietest 10 % of frames, which still carried the voice.
- **Demucs (Path A)** is the highest fidelity option, but it is slow on CPU and needs checking for vocal residue with `leak_db`.
  - `info["vocals_fraction"]` reports whether it heard a voice at all. It assigns the synthetic test voice entirely to "other", so its synthetic numbers are inconclusive.
- **Path B** gives a perfectly stationary bed with no events. It sounds clean but generic.
  - RT60 comes from free decays.
  - Below about 0.2 s, where no 100 ms decay run exists, it comes from offset T20s instead.
  - Only when neither is available does it fall back to 0.5 s.
  - A room measured below 0.15 s gets no reverb.
- **Input handling:** every path accepts stereo `(n, ch)` or `(ch, n)`, removes DC, and handles source and dub at different sample rates (`dub_sr`, `bed_sr`).
  - See [stress_p6.md](stress_p6.md) for the adversarial suite.
- **Combination:** the natural production choice is Path A gated plus Path B reverb on the dry dub, using real room tone with matched reverberation.

**References:**
- Rouard, Massa & Défossez 2023 (HT-Demucs)
- Schroeder 1965 (backward integration)
- Ratnam et al. 2003 (blind RT60 from free decays)
- ITU-T P.56 (active speech level)
