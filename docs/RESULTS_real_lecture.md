# Real-lecture results (ADA job 58335)

Two NPTEL lectures, first 8 minutes each, English to Hindi, run on one RTX 2080 Ti (gnode059) in 13 h 30 min.
Models: Qwen3-8B (4-bit) for translation, style tags, debate and extraction, Qwen2.5-3B (4-bit) as the debate student,
faster-whisper large-v3 for ASR, MMS-TTS (flat Hindi voice) for dubs. Latency excludes evaluation.
Gaps in this run, fixed afterwards and being rerun: `rife-torch` crashed (half/float mismatch); the stress suites were
skipped (job-script bug). Indic Parler-TTS was unavailable, so there are no expressive dubs.


## structural


### P1 Isochrony

| path | variant | latency s | LLM calls | tokens in/out | mean_stretch | max_stretch | pct_over_cap | n_segments | residual_total_s | total_hold_s | n_holds | max_hold_s | disruption | pct_at_pause | motion_at_holds_rel | unabsorbed_s | diff_mean | diff_std | spike_ratio | frozen_frac | frames_out | frames_planned | frames_synth | cut_holds | cuts_in_slowed_spans | ms_per_synth_frame | render_s | loo_n | loo_psnr | loo_ssim | loo_ms_per_frame | mci_frame_fix | dur_err_mean | pct_within_tol | ratio_mean | pct_valid | rounds_mean | chrf_vs_ref |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | uniform-stretch | 0.000 | 0 | 0/0 | 1.307 | 3.948 | 53.26 | 92 | 81.33 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| A | motion-gated | 43.224 | 0 | 0/0 |  |  |  |  |  | 21 | 76 | 0.32 | 6.479 | 21.05 | 0.6375 | 60.32 | 0.4545 | 2.591 | 453.8 | 0.6052 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| B | dis | 169.856 | 0 | 0/0 |  |  |  |  |  |  |  |  |  |  |  |  | 0.4485 | 2.563 | 388.6 | 0.5981 | 12735 | 12735 | 2838 | 4 | 4 | 51.24 | 169.8 | 20 | 43.58 | 0.9915 | 37.23 |  |  |  |  |  |  |  |
| B | linear | 34.818 | 0 | 0/0 |  |  |  |  |  |  |  |  |  |  |  |  | 0.4457 | 2.562 | 390.4 | 0.5978 | 12735 | 12735 | 2838 | 4 | 4 | 3.696 | 34.8 | 20 | 39.89 | 0.9765 | 1.361 |  |  |  |  |  |  |  |
| B | rife-torch (error: RuntimeError: expected scalar type Half but found Float) | 9.335 | 0 | 0/0 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| B | ffmpeg-mci | 277.621 | 0 | 0/0 |  |  |  |  |  |  |  |  |  |  |  |  | 0.4543 | 2.566 | 405.6 | 0.5864 | 12735 | 12735 | 735 |  |  | nan | 277.6 |  |  |  |  | 87 |  |  |  |  |  |  |
| C | unconstrained | 845.818 | 89 | 6287/5430 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0.3805 | 17.39 | 1.196 | 100 | 1 | 100 |
| C | prompt | 749.758 | 91 | 8951/4915 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0.3078 | 18.48 | 1.03 | 100 | 1 | 65.6 |
| C | nbest-rerank | 2371.246 | 273 | 28673/25082 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0.2385 | 30.43 | 1.062 | 100 | 1 | 85.64 |
| C | iterative | 1099.396 | 117 | 19638/7670 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0.1626 | 45.65 | 1.011 | 100 | 2.402 | 58.17 |


### P2 Code-mixing (lecture sentences, no gold)

| path | variant | latency s | LLM calls | tokens in/out | cmi | latin_token_share | duration_ratio | empty_outputs | flags | sentinel_failures | mean_keep_terms | deterministic | mean_rounds | consensus_rate | first_round_approval | unparseable_critiques | stalled | tier2_terms | tier2_failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | mt-codemixed | 716.649 | 88 | 6055/5368 | 2.36 | 0.047 | 1.203 | 0 | 0 | 0 | 0 | True |  |  |  |  |  |  |  |
| A | debate-sentence | 3996.250 | 427 | 99051/33476 | 0.98 | 0.01 | 1.336 | 0 |  |  |  | True | 2.12 | 0 | 0 | 2 | 62 |  |  |
| A | debate-batch5 | 2706.584 | 107 | 49868/22430 | 1.28 | 0.013 | 1.23 | 0 |  |  |  | True | 2.421 | 0 | 0 | 0 | 15 |  |  |
| B | B1-pos | 709.390 | 86 | 11213/5583 | 23.96 | 0.246 | 1.122 | 0 | 10 | 5 | 2.25 | True |  |  |  |  |  |  |  |
| B | B2-pos+zipf<4.0 | 317.835 | 32 | 4162/2540 | 8.27 | 0.084 | 1.205 | 0 | 2 | 1 | 0.61 | True |  |  |  |  |  |  |  |
| B | B2-pos+zipf<4.5 | 293.866 | 33 | 4316/2323 | 15.45 | 0.159 | 1.163 | 0 | 4 | 2 | 1.2 | True |  |  |  |  |  |  |  |
| B | B2-pos+zipf<5.0 | 133.374 | 13 | 1888/1049 | 21.24 | 0.219 | 1.129 | 0 | 4 | 5 | 1.8 | True |  |  |  |  |  |  |  |
| C | freq-tau3.0 | 424.070 | 185 | 8507/3345 | 7.23 | 0.083 | 1.193 | 0 | 0 | 0 | 0.45 | True |  |  |  |  |  |  |  |
| C | freq-tau3.8 | 170.511 | 15 | 2101/1357 | 12.48 | 0.128 | 1.169 | 0 | 5 | 3 | 0.91 | True |  |  |  |  |  |  |  |
| C | freq-tau4.5 | 161.735 | 17 | 2281/1279 | 20.33 | 0.208 | 1.131 | 0 | 0 | 2 | 1.6 | True |  |  |  |  |  |  |  |
| C | freq-tau3.8+keyness | 413.557 | 51 | 6781/3280 | 22.39 | 0.227 | 1.172 | 0 | 9 | 3 | 2.64 | True |  |  |  |  |  |  |  |
| hybrid | btp-4tier[llm,mask] | 197.586 | 20 | 3679/1579 | 9.37 | 0.115 | 1.184 | 0 | 4 | 1 |  | True |  |  |  |  |  | 36 | False |
| hybrid | btp-4tier[llm,prompt] | 323.326 | 41 | 3603/2562 | 6.2 | 0.079 | 1.177 | 0 | 32 | 0 |  | True |  |  |  |  |  | 36 | False |
| hybrid | btp-4tier[keyness,mask] | 294.955 | 35 | 4717/2338 | 20.34 | 0.207 | 1.188 | 0 | 4 | 4 |  | True |  |  |  |  |  | 66 | False |


### P3 Prosody

| path | variant | latency s | LLM calls | tokens in/out | n_sentences | audio_s | ssml_valid | n_marks | n | ref_start | ref_dur | ref_pitch_std_st | ref_voiced_frac | f0_corr | f0_corr_dtw | f0_dtw_dist | energy_corr | range_ratio | dub_flatness_st |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | analysis[pyin] | 30.317 | 0 | 0/0 | 92 | 480 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| A | ssml[retained+position] | 0.029 | 0 | 0/0 |  |  | True | 88 |  |  |  |  |  |  |  |  |  |  |  |
| A | ssml[+llm-aligner] | 123.510 | 43 | 9133/683 |  |  | True | 88 |  |  |  |  |  |  |  |  |  |  |  |
| B | rules | 0.022 | 0 | 0/0 |  |  |  |  | 92 |  |  |  |  |  |  |  |  |  |  |
| B | llm | 0.010 | 0 | 0/0 |  |  |  |  | 92 |  |  |  |  |  |  |  |  |  |  |
| B | fusion | 0.015 | 0 | 0/0 |  |  |  |  | 92 |  |  |  |  |  |  |  |  |  |  |
| C | reference-selection | 0.711 | 0 | 0/0 |  |  |  |  |  | 5 | 10 | 6.016 | 0.559 |  |  |  |  |  |  |
| eval | dub_flat.wav | 0.000 | 0 | 0/0 |  |  |  |  |  |  |  |  |  | -0.09853 | 0.4154 | 0.9981 | 0.1631 | 1.169 | 4.121 |


### P4 Chunking

| path | variant | latency s | LLM calls | tokens in/out | clean_cut_rate | mid_clause_split_rate | n_chunks | dur_mean | dur_std | dur_abs_err | pct_in_band | dur_max | n_candidates | crossing_at_cuts | det_precision | det_recall | det_f1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | sentence-greedy | 0.007 | 0 | 0/0 | 1 | 0 | 16 | 28.23 | 2.61 | 1.77 | 1 | 31.28 |  |  |  |  |  |
| baseline | fixed-30s | 0.005 | 0 | 0/0 | 0.4 | 0.867 | 16 | 29.14 | 3.17 | 0.86 | 0.938 | 32.01 |  |  |  |  |  |
| baseline | silence-greedy | 0.006 | 0 | 0/0 | 0.846 | 0.154 | 14 | 32 | 5.05 | 2 | 1 | 39.38 |  |  |  |  |  |
| A | parser+dp+vad | 0.240 | 0 | 0/0 | 1 | 0 | 14 | 32.07 | 4.05 | 2.07 | 1 | 38.92 | 45 | 0 |  |  |  |
| A | parser+dp-strict+vad | 0.240 | 0 | 0/0 | 1 | 0 | 14 | 32.07 | 4.05 | 2.07 | 1 | 38.92 | 38 | 0 |  |  |  |
| A | parser+dp-nopunct+vad | 0.225 | 0 | 0/0 | 0.667 | 0.5 | 13 | 35.48 | 7.67 | 5.48 | 0.615 | 43.86 | 45 | 46 |  |  |  |
| B | heuristic-threshold | 0.016 | 0 | 0/0 | 0.8 | 0.2 | 16 | 28 | 8.35 | 2 | 0.875 | 44.76 |  |  | 0.854 | 0.385 | 0.53 |
| B | heuristic+dp | 0.081 | 0 | 0/0 | 0.833 | 0.167 | 13 | 34.43 | 5.32 | 4.43 | 0.846 | 42.66 |  |  | 0.854 | 0.385 | 0.53 |
| B | distilgpt2-threshold | 0.418 | 0 | 0/0 | 0.643 | 0.357 | 15 | 30.81 | 8.63 | 0.81 | 0.733 | 43.94 |  |  | 0.5 | 0.176 | 0.26 |
| B | distilgpt2+dp | 0.219 | 0 | 0/0 | 0.909 | 0.091 | 12 | 38.04 | 4.4 | 8.04 | 0.583 | 44.56 |  |  | 0.5 | 0.176 | 0.26 |
| B | distilgpt2xpause+dp | 0.232 | 0 | 0/0 | 0.923 | 0.077 | 14 | 32.04 | 7.16 | 2.04 | 0.714 | 42.66 |  |  | 0.903 | 0.308 | 0.459 |
| baseline | sentence-greedy | 0.007 | 0 | 0/0 | 1 | 0 | 16 | 28.23 | 2.61 | 1.77 | 1 | 31.28 |  |  |  |  |  |
| baseline | fixed-30s | 0.005 | 0 | 0/0 | 0.4 | 0.867 | 16 | 29.14 | 3.17 | 0.86 | 0.938 | 32.01 |  |  |  |  |  |
| baseline | silence-greedy | 0.006 | 0 | 0/0 | 0.846 | 0.154 | 14 | 32 | 5.05 | 2 | 1 | 39.38 |  |  |  |  |  |
| A | parser+dp+vad | 0.241 | 0 | 0/0 | 1 | 0 | 14 | 32.07 | 4.05 | 2.07 | 1 | 38.92 | 45 | 0 |  |  |  |
| A | parser+dp-strict+vad | 0.241 | 0 | 0/0 | 1 | 0 | 14 | 32.07 | 4.05 | 2.07 | 1 | 38.92 | 38 | 0 |  |  |  |
| A | parser+dp-nopunct+vad | 0.226 | 0 | 0/0 | 0.667 | 0.5 | 13 | 35.48 | 7.67 | 5.48 | 0.615 | 43.86 | 45 | 46 |  |  |  |
| B | heuristic-threshold | 0.017 | 0 | 0/0 | 0.8 | 0.2 | 16 | 28 | 8.35 | 2 | 0.875 | 44.76 |  |  | 0.854 | 0.385 | 0.53 |
| B | heuristic+dp | 0.083 | 0 | 0/0 | 0.833 | 0.167 | 13 | 34.43 | 5.32 | 4.43 | 0.846 | 42.66 |  |  | 0.854 | 0.385 | 0.53 |
| B | HuggingFaceTB/SmolLM2-360M-threshold | 0.691 | 0 | 0/0 | 0.75 | 0.25 | 13 | 35.37 | 6.91 | 5.37 | 0.615 | 44.08 |  |  | 0.4 | 0.022 | 0.042 |
| B | HuggingFaceTB/SmolLM2-360M+dp | 0.544 | 0 | 0/0 | 0.7 | 0.3 | 11 | 41.76 | 3.92 | 11.76 | 0.182 | 44.74 |  |  | 0.4 | 0.022 | 0.042 |
| B | HuggingFaceTB/SmolLM2-360Mxpause+dp | 0.553 | 0 | 0/0 | 1 | 0 | 14 | 31.86 | 10.18 | 1.86 | 0.571 | 44.56 |  |  | 1 | 0.066 | 0.124 |
| baseline | sentence-greedy | 0.007 | 0 | 0/0 | 1 | 0 | 16 | 28.23 | 2.61 | 1.77 | 1 | 31.28 |  |  |  |  |  |
| baseline | fixed-30s | 0.005 | 0 | 0/0 | 0.4 | 0.867 | 16 | 29.14 | 3.17 | 0.86 | 0.938 | 32.01 |  |  |  |  |  |
| baseline | silence-greedy | 0.006 | 0 | 0/0 | 0.846 | 0.154 | 14 | 32 | 5.05 | 2 | 1 | 39.38 |  |  |  |  |  |
| A | parser+dp+vad | 0.240 | 0 | 0/0 | 1 | 0 | 14 | 32.07 | 4.05 | 2.07 | 1 | 38.92 | 45 | 0 |  |  |  |
| A | parser+dp-strict+vad | 0.237 | 0 | 0/0 | 1 | 0 | 14 | 32.07 | 4.05 | 2.07 | 1 | 38.92 | 38 | 0 |  |  |  |
| A | parser+dp-nopunct+vad | 0.225 | 0 | 0/0 | 0.667 | 0.5 | 13 | 35.48 | 7.67 | 5.48 | 0.615 | 43.86 | 45 | 46 |  |  |  |
| B | heuristic-threshold | 0.016 | 0 | 0/0 | 0.8 | 0.2 | 16 | 28 | 8.35 | 2 | 0.875 | 44.76 |  |  | 0.854 | 0.385 | 0.53 |
| B | heuristic+dp | 0.080 | 0 | 0/0 | 0.833 | 0.167 | 13 | 34.43 | 5.32 | 4.43 | 0.846 | 42.66 |  |  | 0.854 | 0.385 | 0.53 |
| B | Qwen/Qwen2.5-0.5B-threshold | 0.645 | 0 | 0/0 | 0.615 | 0.385 | 14 | 32.89 | 6.57 | 2.89 | 0.786 | 43.94 |  |  | 0.4 | 0.022 | 0.042 |
| B | Qwen/Qwen2.5-0.5B+dp | 0.487 | 0 | 0/0 | 0.909 | 0.091 | 12 | 37.81 | 6.23 | 7.81 | 0.5 | 44.56 |  |  | 0.4 | 0.022 | 0.042 |
| B | Qwen/Qwen2.5-0.5Bxpause+dp | 0.494 | 0 | 0/0 | 1 | 0 | 13 | 34.42 | 10.17 | 4.42 | 0.385 | 44.56 |  |  | 1 | 0.176 | 0.299 |


### P5 On-screen text

| path | variant | latency s | LLM calls | tokens in/out | n_intervals | n_unique | dedup_ratio | residual_text | seam | keyframe_s | ms_per_frame | coverage | occlusion | n_overlays | burn_s | n_pages | pdf | pdf_shaped | lines |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shared | slide-segmentation | 7.003 | 0 | 0/0 | 278 | 270 | 0.02878 |  |  |  |  |  |  |  |  |  |  |  |  |
| A | telea | 745.506 | 144 | 8542/3873 |  |  |  | 0.1186 | 0.8515 | 580.2 | 62.12 |  |  |  |  |  |  |  |  |
| A | ns | 216.569 | 0 | 0/0 |  |  |  | 0.1194 | 0.8478 | 51.06 | 18.05 |  |  |  |  |  |  |  |  |
| A | lama | 327.588 | 0 | 0/0 |  |  |  | 0.1189 | 1.036 | 162 | 27.3 |  |  |  |  |  |  |  |  |
| B | ass-overlay | 41.499 | 0 | 0/0 |  |  |  |  |  |  |  | 0.8419 | 0.0443 | 303 |  |  |  |  |  |
| B | burn-in | 353.236 | 0 | 0/0 |  |  |  |  |  |  |  |  |  |  | 353.2 |  |  |  |  |
| C | html+pdf | 48.899 | 0 | 0/0 |  |  |  |  |  |  |  |  |  |  |  | 270 | True | True | 329 |


### P6 Ambience

| path | variant | latency s | LLM calls | tokens in/out | lsd_db | lsd_shape_db | leak_db | leak_env_corr | mix_snr_db | rt60_est | n_decays |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | raw-original | 0.885 | 0 | 0/0 | 29.68 | 6.346 | 36.15 | 1 | 40.36 |  |  |
| A | gated | 2.311 | 0 | 0/0 | 0.4418 | 0.4319 | 0.2273 | 0.01732 | 40.33 |  |  |
| A | demucs | 19.801 | 0 | 0/0 | 15.99 | 6.074 | 30.58 | 0.5602 | 39.72 |  |  |
| B | room-tone+reverb | 8.296 | 0 | 0/0 | 9.199 | 5.813 | 0.09823 | -0.009508 | 41.76 | 0.1519 | 414 |


## deeplearning


### P1 Isochrony

| path | variant | latency s | LLM calls | tokens in/out | mean_stretch | max_stretch | pct_over_cap | n_segments | residual_total_s | total_hold_s | n_holds | max_hold_s | disruption | pct_at_pause | motion_at_holds_rel | unabsorbed_s | diff_mean | diff_std | spike_ratio | frozen_frac | frames_out | frames_planned | frames_synth | cut_holds | cuts_in_slowed_spans | ms_per_synth_frame | render_s | loo_n | loo_psnr | loo_ssim | loo_ms_per_frame | mci_frame_fix | dur_err_mean | pct_within_tol | ratio_mean | pct_valid | rounds_mean | chrf_vs_ref |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | uniform-stretch | 0.000 | 0 | 0/0 | 1.451 | 5.625 | 59.72 | 72 | 71.69 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| A | motion-gated | 105.751 | 0 | 0/0 |  |  |  |  |  | 47.68 | 162 | 0.32 | 34.88 | 17.9 | 0.7908 | 24 | 0.8182 | 1.453 | 188.3 | 0.176 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| B | dis | 818.216 | 0 | 0/0 |  |  |  |  |  |  |  |  |  |  |  |  | 0.793 | 1.371 | 217.5 | 0.08375 | 13792 | 13792 | 5804 | 0 | 0 | 128.8 | 818.2 | 20 | 43.06 | 0.9956 | 26.66 |  |  |  |  |  |  |  |
| B | linear | 152.238 | 0 | 0/0 |  |  |  |  |  |  |  |  |  |  |  |  | 0.7661 | 1.349 | 221.5 | 0.08375 | 13792 | 13792 | 5804 | 0 | 0 | 14.36 | 152.2 | 20 | 41.67 | 0.9942 | 0.7702 |  |  |  |  |  |  |  |
| B | rife-torch (error: RuntimeError: expected scalar type Half but found Float) | 11.432 | 0 | 0/0 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| B | ffmpeg-mci | 1486.094 | 0 | 0/0 |  |  |  |  |  |  |  |  |  |  |  |  | 0.7937 | 1.372 | 212.4 | 0.091 | 13792 | 13792 | 1792 |  |  | nan | 1486 |  |  |  |  | 92 |  |  |  |  |  |  |
| C | unconstrained | 761.618 | 69 | 5297/5703 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0.35 | 29.17 | 1.211 | 100 | 1 | 100 |
| C | prompt | 651.716 | 71 | 7401/5121 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0.3118 | 18.06 | 1.069 | 100 | 1 | 62.32 |
| C | nbest-rerank | 2030.646 | 213 | 23623/25790 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0.2605 | 36.11 | 1.126 | 100 | 1 | 90.91 |
| C | iterative | 924.095 | 95 | 18024/7278 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0.1425 | 55.56 | 1.033 | 100 | 2.375 | 55.08 |


### P2 Code-mixing (lecture sentences, no gold)

| path | variant | latency s | LLM calls | tokens in/out | cmi | latin_token_share | duration_ratio | empty_outputs | flags | sentinel_failures | mean_keep_terms | deterministic | mean_rounds | consensus_rate | first_round_approval | unparseable_critiques | stalled | tier2_terms | tier2_failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | mt-codemixed | 714.815 | 68 | 5063/5438 | 1.63 | 0.016 | 1.098 | 0 | 0 | 0 | 0 | True |  |  |  |  |  |  |  |
| A | debate-sentence | 3648.917 | 358 | 89491/30242 | 1.34 | 0.013 | 1.128 | 0 |  |  |  | True | 2.278 | 0 | 0 | 2 | 43 |  |  |
| A | debate-batch5 | 2432.755 | 79 | 43715/20102 | 1.93 | 0.019 | 1.118 | 0 |  |  |  | True | 2.133 | 0 | 0 | 0 | 15 |  |  |
| B | B1-pos | 665.545 | 64 | 9022/5328 | 21.43 | 0.214 | 1.11 | 0 | 0 | 1 | 2.78 | True |  |  |  |  |  |  |  |
| B | B2-pos+zipf<4.0 | 172.131 | 11 | 1580/1403 | 2.92 | 0.029 | 1.093 | 0 | 0 | 0 | 0.22 | True |  |  |  |  |  |  |  |
| B | B2-pos+zipf<4.5 | 519.311 | 27 | 3861/4211 | 6.28 | 0.062 | 1.127 | 0 | 1 | 2 | 0.79 | True |  |  |  |  |  |  |  |
| B | B2-pos+zipf<5.0 | 277.012 | 28 | 3786/2233 | 15.06 | 0.15 | 1.097 | 0 | 2 | 3 | 1.78 | True |  |  |  |  |  |  |  |
| C | freq-tau3.0 | 378.603 | 158 | 6886/3034 | 3.13 | 0.031 | 1.102 | 0 | 1 | 1 | 0.38 | True |  |  |  |  |  |  |  |
| C | freq-tau3.8 | 279.081 | 18 | 2629/2258 | 8.61 | 0.086 | 1.09 | 0 | 2 | 2 | 0.96 | True |  |  |  |  |  |  |  |
| C | freq-tau4.5 | 277.436 | 19 | 2758/2243 | 11.52 | 0.115 | 1.106 | 0 | 1 | 1 | 1.46 | True |  |  |  |  |  |  |  |
| C | freq-tau3.8+keyness | 838.668 | 61 | 8970/6717 | 20.9 | 0.21 | 1.144 | 0 | 8 | 9 | 3.11 | True |  |  |  |  |  |  |  |
| hybrid | btp-4tier[llm,mask] | 187.172 | 15 | 3364/1522 | 5.89 | 0.059 | 1.09 | 0 | 0 | 0 |  | True |  |  |  |  |  | 10 | False |
| hybrid | btp-4tier[llm,prompt] | 231.994 | 20 | 1931/1884 | 4.83 | 0.048 | 1.083 | 0 | 10 | 0 |  | True |  |  |  |  |  | 10 | False |
| hybrid | btp-4tier[keyness,mask] | 440.400 | 30 | 4620/3575 | 19.14 | 0.193 | 1.158 | 0 | 9 | 6 |  | True |  |  |  |  |  | 64 | False |


### P3 Prosody

| path | variant | latency s | LLM calls | tokens in/out | n_sentences | audio_s | ssml_valid | n_marks | n | ref_start | ref_dur | ref_pitch_std_st | ref_voiced_frac | f0_corr | f0_corr_dtw | f0_dtw_dist | energy_corr | range_ratio | dub_flatness_st |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | analysis[pyin] | 31.736 | 0 | 0/0 | 72 | 480 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| A | ssml[retained+position] | 0.042 | 0 | 0/0 |  |  | True | 98 |  |  |  |  |  |  |  |  |  |  |  |
| A | ssml[+llm-aligner] | 131.610 | 42 | 12620/724 |  |  | True | 98 |  |  |  |  |  |  |  |  |  |  |  |
| B | rules | 0.022 | 0 | 0/0 |  |  |  |  | 72 |  |  |  |  |  |  |  |  |  |  |
| B | llm | 0.009 | 0 | 0/0 |  |  |  |  | 72 |  |  |  |  |  |  |  |  |  |  |
| B | fusion | 0.013 | 0 | 0/0 |  |  |  |  | 72 |  |  |  |  |  |  |  |  |  |  |
| C | reference-selection | 0.681 | 0 | 0/0 |  |  |  |  |  | 2.5 | 10 | 1.25 | 0.302 |  |  |  |  |  |  |
| eval | dub_flat.wav | 0.000 | 0 | 0/0 |  |  |  |  |  |  |  |  |  | -0.06656 | 0.5011 | 1.036 | 0.2371 | 1.081 | 4.052 |


### P4 Chunking

| path | variant | latency s | LLM calls | tokens in/out | clean_cut_rate | mid_clause_split_rate | n_chunks | dur_mean | dur_std | dur_abs_err | pct_in_band | dur_max | n_candidates | crossing_at_cuts | det_precision | det_recall | det_f1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | sentence-greedy | 0.008 | 0 | 0/0 | 1 | 0 | 15 | 27.62 | 4.98 | 2.38 | 0.933 | 33.78 |  |  |  |  |  |
| baseline | fixed-30s | 0.006 | 0 | 0/0 | 0.267 | 0.933 | 16 | 28.23 | 7.91 | 1.77 | 0.812 | 47.2 |  |  |  |  |  |
| baseline | silence-greedy | 0.007 | 0 | 0/0 | 1 | 0.077 | 14 | 28.61 | 7.33 | 1.39 | 0.929 | 40 |  |  |  |  |  |
| A | parser+dp+vad | 0.304 | 0 | 0/0 | 1 | 0 | 12 | 34.64 | 7.96 | 4.64 | 0.583 | 43.08 | 19 | 0 |  |  |  |
| A | parser+dp-strict+vad | 0.303 | 0 | 0/0 | 1 | 0 | 12 | 34.64 | 7.96 | 4.64 | 0.583 | 43.08 | 15 | 0 |  |  |  |
| A | parser+dp-nopunct+vad | 0.291 | 0 | 0/0 | 0.818 | 0.182 | 12 | 34.96 | 8.54 | 4.96 | 0.5 | 44.8 | 19 | 4 |  |  |  |
| B | heuristic-threshold | 0.019 | 0 | 0/0 | 0.857 | 0.214 | 15 | 26.67 | 7.46 | 3.33 | 0.8 | 44.66 |  |  | 0.909 | 0.292 | 0.442 |
| B | heuristic+dp | 0.107 | 0 | 0/0 | 0.917 | 0.167 | 13 | 31.27 | 7.22 | 1.27 | 0.846 | 42.8 |  |  | 0.909 | 0.292 | 0.442 |
| B | distilgpt2-threshold | 0.428 | 0 | 0/0 | 0.615 | 0.385 | 14 | 29.84 | 9.13 | 0.16 | 0.714 | 44.62 |  |  | 0.444 | 0.292 | 0.352 |
| B | distilgpt2+dp | 0.279 | 0 | 0/0 | 0.909 | 0.273 | 12 | 34.43 | 8.03 | 4.43 | 0.667 | 43.56 |  |  | 0.444 | 0.292 | 0.352 |
| B | distilgpt2xpause+dp | 0.289 | 0 | 0/0 | 1 | 0.077 | 14 | 29.02 | 7.82 | 0.98 | 0.857 | 42.12 |  |  | 0.905 | 0.278 | 0.425 |
| baseline | sentence-greedy | 0.008 | 0 | 0/0 | 1 | 0 | 15 | 27.62 | 4.98 | 2.38 | 0.933 | 33.78 |  |  |  |  |  |
| baseline | fixed-30s | 0.006 | 0 | 0/0 | 0.267 | 0.933 | 16 | 28.23 | 7.91 | 1.77 | 0.812 | 47.2 |  |  |  |  |  |
| baseline | silence-greedy | 0.007 | 0 | 0/0 | 1 | 0.077 | 14 | 28.61 | 7.33 | 1.39 | 0.929 | 40 |  |  |  |  |  |
| A | parser+dp+vad | 0.303 | 0 | 0/0 | 1 | 0 | 12 | 34.64 | 7.96 | 4.64 | 0.583 | 43.08 | 19 | 0 |  |  |  |
| A | parser+dp-strict+vad | 0.301 | 0 | 0/0 | 1 | 0 | 12 | 34.64 | 7.96 | 4.64 | 0.583 | 43.08 | 15 | 0 |  |  |  |
| A | parser+dp-nopunct+vad | 0.285 | 0 | 0/0 | 0.818 | 0.182 | 12 | 34.96 | 8.54 | 4.96 | 0.5 | 44.8 | 19 | 4 |  |  |  |
| B | heuristic-threshold | 0.018 | 0 | 0/0 | 0.857 | 0.214 | 15 | 26.67 | 7.46 | 3.33 | 0.8 | 44.66 |  |  | 0.909 | 0.292 | 0.442 |
| B | heuristic+dp | 0.104 | 0 | 0/0 | 0.917 | 0.167 | 13 | 31.27 | 7.22 | 1.27 | 0.846 | 42.8 |  |  | 0.909 | 0.292 | 0.442 |
| B | HuggingFaceTB/SmolLM2-360M-threshold | 0.910 | 0 | 0/0 | 0.833 | 0.167 | 13 | 32.36 | 7.28 | 2.36 | 0.769 | 44.94 |  |  | 0 | 0 | 0 |
| B | HuggingFaceTB/SmolLM2-360M+dp | 0.752 | 0 | 0/0 | 1 | 0.1 | 11 | 38.12 | 6.43 | 8.12 | 0.455 | 44.86 |  |  | 0 | 0 | 0 |
| B | HuggingFaceTB/SmolLM2-360Mxpause+dp | 0.769 | 0 | 0/0 | 1 | 0.083 | 13 | 31.32 | 8.01 | 1.32 | 0.846 | 42.98 |  |  | 1 | 0.056 | 0.105 |
| baseline | sentence-greedy | 0.008 | 0 | 0/0 | 1 | 0 | 15 | 27.62 | 4.98 | 2.38 | 0.933 | 33.78 |  |  |  |  |  |
| baseline | fixed-30s | 0.006 | 0 | 0/0 | 0.267 | 0.933 | 16 | 28.23 | 7.91 | 1.77 | 0.812 | 47.2 |  |  |  |  |  |
| baseline | silence-greedy | 0.007 | 0 | 0/0 | 1 | 0.077 | 14 | 28.61 | 7.33 | 1.39 | 0.929 | 40 |  |  |  |  |  |
| A | parser+dp+vad | 0.294 | 0 | 0/0 | 1 | 0 | 12 | 34.64 | 7.96 | 4.64 | 0.583 | 43.08 | 19 | 0 |  |  |  |
| A | parser+dp-strict+vad | 0.289 | 0 | 0/0 | 1 | 0 | 12 | 34.64 | 7.96 | 4.64 | 0.583 | 43.08 | 15 | 0 |  |  |  |
| A | parser+dp-nopunct+vad | 0.275 | 0 | 0/0 | 0.818 | 0.182 | 12 | 34.96 | 8.54 | 4.96 | 0.5 | 44.8 | 19 | 4 |  |  |  |
| B | heuristic-threshold | 0.019 | 0 | 0/0 | 0.857 | 0.214 | 15 | 26.67 | 7.46 | 3.33 | 0.8 | 44.66 |  |  | 0.909 | 0.292 | 0.442 |
| B | heuristic+dp | 0.094 | 0 | 0/0 | 0.917 | 0.167 | 13 | 31.27 | 7.22 | 1.27 | 0.846 | 42.8 |  |  | 0.909 | 0.292 | 0.442 |
| B | Qwen/Qwen2.5-0.5B-threshold | 0.717 | 0 | 0/0 | 0.769 | 0.308 | 14 | 32.27 | 10.22 | 2.27 | 0.571 | 44.8 |  |  | 0.4 | 0.056 | 0.098 |
| B | Qwen/Qwen2.5-0.5B+dp | 0.569 | 0 | 0/0 | 0.8 | 0.2 | 11 | 38.06 | 7.73 | 8.06 | 0.545 | 44.86 |  |  | 0.4 | 0.056 | 0.098 |
| B | Qwen/Qwen2.5-0.5Bxpause+dp | 0.579 | 0 | 0/0 | 1 | 0.091 | 12 | 34.01 | 8.84 | 4.01 | 0.667 | 44.8 |  |  | 0.909 | 0.139 | 0.241 |


### P5 On-screen text

| path | variant | latency s | LLM calls | tokens in/out | n_intervals | n_unique | dedup_ratio | residual_text | seam | keyframe_s | ms_per_frame | coverage | occlusion | n_overlays | burn_s | n_pages | pdf | pdf_shaped | lines |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shared | slide-segmentation | 7.897 | 0 | 0/0 | 120 | 15 | 0.875 |  |  |  |  |  |  |  |  |  |  |  |  |
| A | telea | 558.978 | 2 | 115/24 |  |  |  | 0 | 1.201 | 39.08 | 46.58 |  |  |  |  |  |  |  |  |
| A | ns | 523.329 | 0 | 0/0 |  |  |  | 0 | 1.092 | 5.191 | 43.61 |  |  |  |  |  |  |  |  |
| A | lama | 533.230 | 0 | 0/0 |  |  |  | 0 | 1.498 | 12.11 | 44.43 |  |  |  |  |  |  |  |  |
| B | ass-overlay | 3.724 | 0 | 0/0 |  |  |  |  |  |  |  | 1 | 0.005604 | 120 |  |  |  |  |  |
| B | burn-in | 27.976 | 0 | 0/0 |  |  |  |  |  |  |  |  |  |  | 27.98 |  |  |  |  |
| C | html+pdf | 4.991 | 0 | 0/0 |  |  |  |  |  |  |  |  |  |  |  | 15 | True | True | 15 |


### P6 Ambience

| path | variant | latency s | LLM calls | tokens in/out | lsd_db | lsd_shape_db | leak_db | leak_env_corr | mix_snr_db | rt60_est | n_decays |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | raw-original | 1.077 | 0 | 0/0 | 38.85 | 6.071 | 45.07 | 1 | 47.62 |  |  |
| A | gated | 2.691 | 0 | 0/0 | 0.7227 | 0.5791 | -1.364 | -0.02316 | 47.57 |  |  |
| A | demucs | 18.113 | 0 | 0/0 | 14.55 | 6.367 | 28.79 | 0.5838 | 47.61 |  |  |
| B | room-tone+reverb | 12.226 | 0 | 0/0 | 2.91 | 2.908 | 0.01251 | 0.01499 | 49.88 | 0.3567 | 383 |


## P2 on the 26-sentence gold set (reference Hinglish + gold keep-terms)

| path | variant | latency s | LLM calls | tokens in/out | cmi | latin_token_share | duration_ratio | empty_outputs | term_recall | over_retention | chrf | flags | sentinel_failures | mean_keep_terms | deterministic | mean_rounds | consensus_rate | first_round_approval | unparseable_critiques | stalled | tier2_terms | tier2_failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | mt-codemixed | 313.513 | 26 | 1820/1871 | 0.87 | 0.009 | 1.056 | 0 | 0.013 | 0 | 23.15 | 0 | 0 | 0 | True |  |  |  |  |  |  |  |
| A | debate-sentence | 1634.900 | 141 | 36381/13016 | 1.33 | 0.013 | 1.125 | 0 | 0.038 | 0.0025 | 24.34 |  |  |  | True | 2.385 | 0 | 0 | 0 | 18 |  |  |
| A | debate-batch5 | 851.648 | 28 | 14731/6970 | 0.64 | 0.006 | 1.089 | 0 | 0.013 | 0 | 23.07 |  |  |  | True | 1.833 | 0 | 0 | 0 | 6 |  |  |
| B | B1-pos | 225.205 | 28 | 3740/1775 | 29.79 | 0.298 | 1.195 | 0 | 0.833 | 0.0251 | 55.88 | 0 | 2 | 3 | True |  |  |  |  |  |  |  |
| B | B2-pos+zipf<4.0 | 150.964 | 19 | 2397/1199 | 15.97 | 0.16 | 1.108 | 0 | 0.474 | 0 | 45.61 | 2 | 2 | 1.42 | True |  |  |  |  |  |  |  |
| B | B2-pos+zipf<4.5 | 37.165 | 4 | 497/293 | 21.13 | 0.211 | 1.093 | 0 | 0.603 | 0.0025 | 51.11 | 2 | 2 | 1.96 | True |  |  |  |  |  |  |  |
| B | B2-pos+zipf<5.0 | 35.658 | 4 | 510/281 | 28.64 | 0.286 | 1.18 | 0 | 0.795 | 0.0164 | 56.03 | 0 | 2 | 2.73 | True |  |  |  |  |  |  |  |
| C | freq-tau3.0 | 82.668 | 12 | 1352/655 | 15.54 | 0.155 | 1.095 | 0 | 0.397 | 0.0025 | 45.19 | 2 | 2 | 1.38 | True |  |  |  |  |  |  |  |
| C | freq-tau3.8 | 41.738 | 6 | 776/330 | 20.06 | 0.201 | 1.127 | 0 | 0.526 | 0.0049 | 50.71 | 2 | 2 | 1.81 | True |  |  |  |  |  |  |  |
| C | freq-tau4.5 | 69.123 | 8 | 1088/547 | 24.88 | 0.249 | 1.213 | 0 | 0.731 | 0.0092 | 55.17 | 0 | 2 | 2.46 | True |  |  |  |  |  |  |  |
| C | freq-tau3.8+keyness | 107.937 | 13 | 1733/854 | 26.69 | 0.269 | 1.123 | 0 | 0.667 | 0.0101 | 54.13 | 0 | 0 | 3.46 | True |  |  |  |  |  |  |  |
| hybrid | btp-4tier[llm,mask] | 118.722 | 11 | 1757/949 | 30.71 | 0.307 | 1.111 | 0 | 0.897 | 0.0121 | 61.79 | 0 | 0 |  | True |  |  |  |  |  | 58 | False |
| hybrid | btp-4tier[llm,prompt] | 232.329 | 25 | 2284/1829 | 4.23 | 0.042 | 1.093 | 0 | 0.077 | 0.0026 | 28.23 | 61 | 0 |  | True |  |  |  |  |  | 58 | False |
| hybrid | btp-4tier[keyness,mask] | 55.073 | 6 | 806/436 | 29.44 | 0.294 | 1.127 | 0 | 0.808 | 0.0049 | 57.24 | 0 | 0 |  | True |  |  |  |  |  | 48 | False |
