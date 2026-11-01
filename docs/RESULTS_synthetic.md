> Synthetic-input smoke benchmarks, produced by `python experiments/run_all.py` on a CPU laptop. These numbers check the plumbing and the relative behaviour of each path against known ground truth. They are **not** results on real NPTEL lectures; P2 and P1 Path C use a scripted fake LLM/translator.

# Educational dubbing research trials: results

Latency excludes evaluation. LLM calls exclude cache hits.

## P1 Visual-acoustic desynchronisation (isochrony)

_ok, 43.9 s wall_

| path | variant | latency s | LLM calls | tokens in/out | mean_stretch | max_stretch | pct_over_cap | n_segments | residual_total_s | total_hold_s | n_holds | max_hold_s | disruption | pct_at_pause | motion_at_holds_rel | unabsorbed_s | diff_mean | diff_std | spike_ratio | frozen_frac | frames_out | frames_synth | ms_per_synth_frame | render_s | loo_n | loo_psnr | loo_ssim | loo_ms_per_frame | dur_err_mean | pct_within_tol | ratio_mean | rounds_mean | chrf_vs_ref |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | uniform-stretch | 0.000 | 0 | 0/0 | 1.4 | 1.45 | 100 | 3 | 0.7652 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| A | motion-gated | 0.824 | 0 | 0/0 |  |  |  |  |  | 0.76 | 3 | 0.28 | 0 | 66.67 | 0 | 0 | 0.1194 | 0.1184 | 4.486 | 0.4345 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| B | dis | 19.555 | 0 | 0/0 |  |  |  |  |  |  |  |  |  |  |  |  | 0.1191 | 0.09857 | 3.712 | 0.3631 | 169 | 152 | 125.9 | 19.52 | 20 | 49.94 | 0.9996 | 98.01 |  |  |  |  |  |
| B | linear | 4.857 | 0 | 0/0 |  |  |  |  |  |  |  |  |  |  |  |  | 0.1179 | 0.09676 | 3.478 | 0.3631 | 169 | 152 | 27.81 | 4.803 | 20 | 36.78 | 0.9944 | 18.8 |  |  |  |  |  |
| C | unconstrained | 0.004 | 3 | 215/161 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0.8903 | 0 | 1.89 | 1 | 100 |
| C | prompt | 3.298 | 3 | 278/81 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0.1124 | 33.33 | 1.019 | 1 | 43.84 |
| C | nbest-rerank | 0.075 | 12 | 1186/640 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0.05955 | 66.67 | 0.9665 | 1 | 44.44 |
| C | iterative | 0.031 | 7 | 819/249 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0.123 | 33.33 | 0.903 | 2.333 | 36.6 |

## P2 Code-mixing dilemma

_ok, 37.0 s wall_

| path | variant | latency s | LLM calls | tokens in/out | cmi | latin_token_share | duration_ratio | empty_outputs | term_recall | over_retention | chrf | flags | sentinel_failures | mean_keep_terms | deterministic | mean_rounds | consensus_rate | first_round_approval | tier2_terms | tier2_failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | mt-codemixed | 0.042 | 26 | 2034/1151 | 0.3 | 0.003 | 0.996 | 0 | 0 | 0.0032 | 19.48 | 0 | 0 | 0 | True |  |  |  |  |  |
| A | debate-sentence | 0.164 | 110 | 22012/3756 | 21.24 | 0.212 | 0.951 | 0 | 0.385 | 0.0128 | 40.26 |  |  |  | True | 2.115 | 1 | 0.077 |  |  |
| A | debate-batch5 | 0.219 | 49 | 20996/5779 | 18.24 | 0.182 | 0.956 | 0 | 0.359 | 0.0064 | 37.72 |  |  |  | True | 3.833 | 0.5 | 0 |  |  |
| B | B1-pos | 0.923 | 26 | 3576/757 | 39.88 | 0.41 | 0.927 | 0 | 0.846 | 0.0351 | 49.97 | 0 | 0 | 3 | True |  |  |  |  |  |
| B | B2-pos+zipf<4.0 | 0.706 | 26 | 3217/933 | 20.71 | 0.21 | 0.958 | 0 | 0.487 | 0.0032 | 39.97 | 0 | 0 | 1.42 | True |  |  |  |  |  |
| B | B2-pos+zipf<4.5 | 0.739 | 26 | 3458/866 | 27.48 | 0.278 | 0.95 | 0 | 0.641 | 0.0032 | 45.37 | 0 | 0 | 1.96 | True |  |  |  |  |  |
| B | B2-pos+zipf<5.0 | 0.697 | 26 | 3573/772 | 37.83 | 0.39 | 0.925 | 0 | 0.808 | 0.0224 | 49.7 | 0 | 0 | 2.73 | True |  |  |  |  |  |
| C | freq-tau3.0 | 0.837 | 26 | 3272/925 | 21.18 | 0.212 | 0.95 | 0 | 0.449 | 0.0064 | 40.52 | 0 | 0 | 1.31 | True |  |  |  |  |  |
| C | freq-tau3.8 | 1.183 | 26 | 3448/862 | 27.03 | 0.27 | 0.944 | 0 | 0.564 | 0.0096 | 44.49 | 0 | 0 | 1.69 | True |  |  |  |  |  |
| C | freq-tau4.5 | 0.968 | 26 | 3571/797 | 34.22 | 0.349 | 0.925 | 0 | 0.756 | 0.016 | 49.16 | 0 | 0 | 2.35 | True |  |  |  |  |  |
| C | freq-tau3.8+keyness | 0.797 | 26 | 3511/783 | 33.01 | 0.347 | 0.931 | 0 | 0.679 | 0.0162 | 46.87 | 0 | 0 | 3.46 | True |  |  |  |  |  |
| hybrid | btp-4tier[llm,mask] | 0.094 | 27 | 4082/991 | 36.88 | 0.379 | 0.922 | 0 | 0.897 | 0.0032 | 55.61 | 0 | 0 |  | True |  |  |  | 78 | False |
| hybrid | btp-4tier[llm,prompt] | 0.108 | 27 | 3228/1087 | 31.4 | 0.318 | 0.932 | 0 | 0.756 | 0.0032 | 49.95 | 11 | 0 |  | True |  |  |  | 78 | False |
| hybrid | btp-4tier[keyness,mask] | 0.059 | 26 | 3452/772 | 36.22 | 0.376 | 0.924 | 0 | 0.808 | 0.0065 | 51.2 | 0 | 0 |  | True |  |  |  | 48 | False |

## P3 Prosody and pedagogical emphasis

_ok, 14.7 s wall_

| path | variant | latency s | LLM calls | tokens in/out | n_sentences | audio_s | emph_sel_precision | emph_sel_recall | emph_sel_f1 | ssml_valid | n_marks | align_acc | n | style_acc | emph_word_recall | emph_word_precision | ref_start | ref_dur | ref_pitch_std_st | ref_voiced_frac | f0_corr | f0_corr_dtw | f0_dtw_dist | energy_corr | range_ratio | dub_flatness_st | dub_emph_recall |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | analysis[pyin] | 0.886 | 0 | 0/0 | 4 | 12.88 | 1 | 1 | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| A | ssml[retained+position] | 0.001 | 0 | 0/0 |  |  |  |  |  | True | 4 | 0.75 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| A | ssml[+lexicon] | 0.001 | 0 | 0/0 |  |  |  |  |  | True | 4 | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| A | ssml[+llm-aligner] | 0.001 | 1 | 82/8 |  |  |  |  |  | True | 4 | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| B | rules | 0.000 | 0 | 0/0 |  |  |  |  |  |  |  |  | 4 | 0.5 | 0.25 | 1 |  |  |  |  |  |  |  |  |  |  |  |
| B | llm | 0.001 | 1 | 189/94 |  |  |  |  |  |  |  |  | 4 | 1 | 1 | 0.6667 |  |  |  |  |  |  |  |  |  |  |  |
| B | fusion | 0.001 | 1 | 189/94 |  |  |  |  |  |  |  |  | 4 | 1 | 1 | 0.6667 |  |  |  |  |  |  |  |  |  |  |  |
| C | reference-selection | 0.006 | 0 | 0/0 |  |  |  |  |  |  |  |  |  |  |  |  | 1.5 | 4 | 1.599 | 0.86 |  |  |  |  |  |  |  |
| eval | flat-tts | 0.000 | 0 | 0/0 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0 | 0 | 0.7569 | 0.02588 | 0.02772 | 0.03587 | 0.25 |
| eval | expressive-tts | 0.000 | 0 | 0/0 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | -0.0777 | 0.6483 | 0.3629 | -0.1009 | 1.251 | 1.657 | 1 |

## P4 Syntactic chunking

_ok, 39.3 s wall_

| path | variant | latency s | LLM calls | tokens in/out | clean_cut_rate | mid_clause_split_rate | n_chunks | dur_mean | dur_std | dur_abs_err | pct_in_band | dur_max | n_candidates | crossing_at_cuts | det_precision | det_recall | det_f1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | sentence-greedy | 0.001 | 0 | 0/0 | 0.867 | 0.133 | 16 | 29.41 | 3.29 | 0.59 | 1 | 36.61 |  |  |  |  |  |
| baseline | fixed-30s | 0.001 | 0 | 0/0 | 0.438 | 0.875 | 17 | 28.1 | 6.96 | 1.9 | 0.941 | 30.44 |  |  |  |  |  |
| baseline | silence-greedy | 0.007 | 0 | 0/0 | 0.267 | 0.733 | 16 | 28.95 | 7.69 | 1.05 | 0.938 | 38.65 |  |  |  |  |  |
| A | parser+dp | 0.260 | 0 | 0/0 | 0.929 | 0.071 | 15 | 31.33 | 3.93 | 1.33 | 1 | 38.19 | 96 | 0 |  |  |  |
| A | parser+dp-strict | 0.269 | 0 | 0/0 | 0.929 | 0.071 | 15 | 31.33 | 3.93 | 1.33 | 1 | 38.19 | 44 | 0 |  |  |  |
| A | parser+dp-nopunct | 0.265 | 0 | 0/0 | 0.909 | 0.091 | 12 | 39.52 | 3.6 | 9.52 | 0.5 | 44.82 | 96 | 27 |  |  |  |
| B | heuristic-threshold | 0.009 | 0 | 0/0 | 0.882 | 0.118 | 18 | 25.94 | 5.45 | 4.06 | 0.944 | 40.39 |  |  | 0.929 | 0.629 | 0.75 |
| B | heuristic+dp | 0.078 | 0 | 0/0 | 1 | 0 | 14 | 33.57 | 5.09 | 3.57 | 0.929 | 44.01 |  |  | 0.929 | 0.629 | 0.75 |
| B | distilgpt2-threshold | 4.656 | 0 | 0/0 | 0.533 | 0.467 | 16 | 29.68 | 10.42 | 0.32 | 0.75 | 45.36 |  |  | 0.419 | 0.242 | 0.307 |
| B | distilgpt2+dp | 2.567 | 0 | 0/0 | 0.923 | 0.077 | 14 | 33.74 | 7.03 | 3.74 | 0.786 | 44.76 |  |  | 0.419 | 0.242 | 0.307 |
| B | distilgpt2xpause+dp | 2.636 | 0 | 0/0 | 1 | 0 | 14 | 33.66 | 6.71 | 3.66 | 0.786 | 44.01 |  |  | 0.87 | 0.306 | 0.453 |

## P5 On-screen text localisation

_ok, 15.7 s wall_

| path | variant | latency s | LLM calls | tokens in/out | n_intervals | n_unique | dedup_ratio | change_recall | change_precision | det_recall | det_precision | det_f1 | residual_text | seam | keyframe_s | ms_per_frame | coverage | occlusion | n_overlays | n_pages | pdf | pdf_shaped | lines |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shared | slide-segmentation | 0.471 | 0 | 0/0 | 3 | 2 | 0.3333 | 1 | 1 | 1 | 1 | 1 |  |  |  |  |  |  |  |  |  |  |  |
| A | telea | 3.343 | 6 | 392/83 |  |  |  |  |  |  |  |  | 0 | 1.775 | 1.438 | 18.41 |  |  |  |  |  |  |  |
| B | ass-overlay | 0.180 | 0 | 0/0 |  |  |  |  |  |  |  |  |  |  |  |  | 1 | 0.06554 | 9 |  |  |  |  |
| C | html+pdf | 5.130 | 0 | 0/0 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 2 | True | True | 6 |

## P6 Continuous audio flow and ambience

_ok, 4.5 s wall_

| path | variant | latency s | LLM calls | tokens in/out | lsd_db | lsd_shape_db | leak_db | leak_env_corr | mix_snr_db | rt60_est | n_decays | rt60_err |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | raw-original | 0.019 | 0 | 0/0 | 11.82 | 9.737 | 20.16 | 1 | 22.67 |  |  |  |
| A | gated | 0.064 | 0 | 0/0 | 3.041 | 2.955 | -0.1777 | -0.04086 | 22.24 |  |  |  |
| B | room-tone+reverb | 0.113 | 0 | 0/0 | 3.003 | 2.928 | -0.007556 | -0.174 | 21.82 | 0.605 | 4 | 0.004957 |
