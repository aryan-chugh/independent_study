# Dubbing NPTEL Lectures into Indian Languages

Aryan R Chugh and Aditya Gaur
Independent Study, International Institute of Information Technology, Hyderabad, December 2026
Advisor: Prof. Vasudeva Varma

NPTEL publishes thousands of hours of engineering lectures, almost all of them in English. This project asks what an
automatic dub of such a lecture needs in order to be useful to a student who learns better in an Indian language. We built
a conventional dubbing pipeline (speech recognition, machine translation, speech synthesis and alignment to the video),
ran it on real NPTEL lectures in Hindi, and found seven distinct failures. Each failure became a study, carried out in
eight Indian languages from two language families (Hindi, Bengali, Marathi and Gujarati; Tamil, Telugu, Kannada and
Malayalam), with hypotheses stated before evaluation, development and test data kept apart, and negative controls.

This repository contains the code for all seven studies, the result files behind the numbers in the report, the report
itself and three demonstration videos.

## Contents

- [Report](#report)
- [Demonstration videos](#demonstration-videos)
- [The seven studies](#the-seven-studies)
- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Data](#data)
- [Reproducing the studies](#reproducing-the-studies)
- [Tests](#tests)
- [Evaluation protocol](#evaluation-protocol)
- [Limitations](#limitations)
- [Citation](#citation)

## Report

| File | Description |
|---|---|
| [`report/Dubbing_NPTEL_Lectures_into_Indian_Languages.pdf`](report/Dubbing_NPTEL_Lectures_into_Indian_Languages.pdf) | Final report, IEEE two-column format, 31 pages |
| [`report/Dubbing_NPTEL_Lectures_into_Indian_Languages_Extended_Version.pdf`](report/Dubbing_NPTEL_Lectures_into_Indian_Languages_Extended_Version.pdf) | Earlier extended version, 77 pages, with more detail on each study |

The LaTeX source of the final report is in [`report/ieee`](report/ieee) and the HTML source of the extended version in
[`report/src`](report/src). See [`report/README.md`](report/README.md) for how to build them.

## Demonstration videos

| File | What it shows | Length |
|---|---|---|
| [`demo/01_Hindi_Dub_NPTEL_Structural_Analysis_Lecture1.mp4`](demo/01_Hindi_Dub_NPTEL_Structural_Analysis_Lecture1.mp4) | A segment of NPTEL Structural Analysis, lecture 1, dubbed into Hindi automatically. The slide text is translated in place, technical terms are kept as students use them, each line is timed to its slide, and the voice is placed in the lecture room. A side panel shows which method acts on each line. | 43 s |
| [`demo/02_English_Original_NPTEL_Structural_Analysis_Lecture1.mp4`](demo/02_English_Original_NPTEL_Structural_Analysis_Lecture1.mp4) | The same segment in the original English, for comparison. | 39 s |
| [`demo/03_Before_After_Emphasis_Room_Matching_Teaching_Prosody.mp4`](demo/03_Before_After_Emphasis_Room_Matching_Teaching_Prosody.mp4) | Before-and-after audio for three studies: emphasis transfer in Marathi (P3), room matching on a real NPTEL lecture (P6) and teacher-style prosody in Gujarati (P7). | 54 s |

## The seven studies

The labels P1 to P7 are used throughout the code. The report presents the studies in order of importance, judged by
their impact on the learner, the strength of the evidence and novelty; the table follows the same order.

| # | Study | Question | Main result |
|---|---|---|---|
| 1 | P2, technical terms | Is keeping an English term in translation a property of the term, the language, the course or the translator? | Over 382,135 occurrences of 600 terms in human translations of 111 courses, the term explains 49% of the variation, the language 1% and the translation team 4%. Keep rates agree across languages (mean Spearman 0.70). Kept terms are written in the local script, and synthetic voices drop terms written in Latin letters in 7 of 8 languages. Placeholder tokens damage Dravidian translations. |
| 2 | P1, timing | Does a lecture dub need line-by-line isochrony, or only synchronisation with slide changes and pointing words? | Timing each line to its slide reduced frozen video in all eight lectures tested, for example from 10.95% to 6.98% of the runtime on Structural Analysis, and to 2.63% when a speed-up of up to 10% is allowed. |
| 3 | P4, sentence segmentation | Where can a long English sentence be cut so that the pieces still translate well? | A cut model trained only on Hindi reduces the chrF++ lost by translating in pieces by 40% on NPTEL text in eight languages, and by 52% on general text in six languages it never saw. The gap before a relative pronoun is safe 62% of the time for Indo-Aryan targets and 40% for Dravidian ones. |
| 4 | P3, emphasis | Can the lecturer's stressed word be carried into the synthetic voice? | After detection, word alignment and a local prosodic edit, the intended word is the most prominent in 16% to 65% of dubbed sentences, against 5% to 12% for the flat voice, significant in all eight languages with no loss of predicted quality. |
| 5 | P7, teaching register | How do native teachers sound, and can a synthetic voice be moved toward them? | Teachers in nine languages share a register (wider pitch range, more phrase-to-phrase pitch movement, more pauses; Cohen's d 0.64 to 0.75). A fitted prosody edit was teacher-specific with quality kept in 2 of 6 confirmatory languages. Inserting native discourse markers closes 8% to 35% of the gap between translated and native lecture text. |
| 6 | P6, room acoustics | Can the lecture room be estimated from the lecture audio and the dub placed in it? | On 135 held-out measured rooms, the estimate closes 72% of the gap between the dry dub and the true room under a same-room classifier (AUC 0.96), and clearly beats a wrong-room control. On real lectures the direction holds with a smaller gain. |
| 7 | P5, slides | Which slide lines should be translated, and can English slide text be erased and redrawn in Indian scripts? | A texture-gated inpainter reaches 35.3 dB PSNR, against 29.9 for Telea and 32.5 for LaMa. Correct text shaping lowers OCR read-back error by up to twelve times (Bengali 0.274 to 0.023). |

A separate measurement of real-time feasibility found that, run stage after stage on one CPU node, the pipeline is 15% to
67% slower than real time depending on the speech recogniser.

### Where to find each study

| Study | Library code | Study scripts | Result files |
|---|---|---|---|
| P2 | `isdub/p2_codemix` | `p2_term_propensity.py`, `p2_placeholder.py`, `p2_tts_terms.py`, `p2_loanword_phonology.py` | `results/82219`, `results/83866`, `results/87310`, `results/88513/p2_tts_terms` |
| P1 | `isdub/p1_isochrony` | `p1_anchors.py` | summarised in the report |
| P4 | `isdub/p4_chunking` | `align_studies.py`, `p4_chunk_mt.py` | `results/88512` |
| P3 | `isdub/p3_prosody` | `p3_emphasis_transfer.py` | `results/80325`, `results/87303` |
| P7 | `isdub/p7_regional` | `p7_native_register.py`, `p7_native_text.py`, `p7_register_fit.py`, `p7_failure_analysis.py`, `p7_native_rewrite.py` | `results/80516`, `results/82508`, `results/82603` |
| P6 | `isdub/p6_ambience` | `p6_room_benchmark.py`, `p6_same_room.py` | `results/87302` |
| P5 | `isdub/p5_onscreen` | `p5_grounding.py`, `p5_localise_bench.py` | summarised in the report |
| Real time | | `rt_profile.py` | `results/88513/rt_profile` |
| Demonstration | | `demo_dub.py`, `demo_reel.py` | `demo/` |

Study scripts are in [`experiments/`](experiments). Each result folder is named after the cluster job that produced it and
holds a `report.json` or summary file with the numbers quoted in the report.

## Repository layout

```
isdub/                 Python package
  core/                shared code: data types, LLM and MT clients with caching, audio and video I/O,
                       script-aware syllable counting, benchmarking harness
  p1_isochrony/        timing: lecture measurements, linear-programming planner, frame holds
  p2_codemix/          technical terms: cross-script transliteration miner, keep lexicon,
                       variance decomposition, placeholder and inline enforcement, loanword phonology
  p3_prosody/          emphasis: prosodic cue extraction, emphasis detection, word-level WORLD edits
  p4_chunking/         sentence segmentation: alignment-based monotone cuts, cut classifier
  p5_onscreen/         slides: keyframes, OCR grounding, text erasure, Indic text rendering
  p6_ambience/         room acoustics: noise floor, blind RT60, synthetic reverberation, spectral matching
  p7_regional/         teaching register: prosodic features, detectors, register edit
  stress/              stress-test cases for each study
experiments/           one script per study (see the table above)
  ada/                 SLURM job scripts and environment setup for the cluster runs
results/<job>/         result files of the cluster runs quoted in the report
report/                final report (PDF), LaTeX and HTML sources, figures
demo/                  demonstration videos
docs/                  research notes and per-problem write-ups
tests/                 unit tests that run offline on synthetic data
```

The repository also contains the exploratory benchmarks that preceded the studies (`experiments/p1_isochrony.py` to
`p7_regional.py`, `experiments/run_all.py` and `experiments/stress_p*.py`). They compare several candidate methods per
problem on synthetic data with known ground truth; their results are in
[`docs/RESULTS_synthetic.md`](docs/RESULTS_synthetic.md).

## Installation

Python 3.10 or later is required.

```bash
uv venv ~/.venvs/isdub --python 3.10
uv pip install --python ~/.venvs/isdub/Scripts/python.exe -e ".[all]"
uv pip install --python ~/.venvs/isdub/Scripts/python.exe https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
```

On Linux or macOS replace `Scripts/python.exe` with `bin/python`. On Windows keep the virtual environment on a short
path, because deep paths exceed the 260-character limit during installation.

The optional dependency groups in `pyproject.toml` are installed per study as needed: `seg` (Segment-any-Text), `ocr`
(EasyOCR), `inpaint` (LaMa), `separation` (Demucs), `tts` and `regional` (WORLD, Praat, faster-whisper, scikit-learn).

Some scripts can call hosted language models. Keys are read from the environment: `GEMINI_API_KEY`, `SARVAM_API_KEY`,
`OPENAI_API_KEY` and `OPENAI_BASE_URL`. The OpenAI-compatible backend defaults to a local Ollama server. None of the
seven studies requires an API key; NLLB-200 is used for translation.

## Data

No datasets are redistributed here. The studies use the following public sources, which the scripts download or read
from a local path:

| Data | Use |
|---|---|
| Shiksha (`SPRINGLab/shiksha` on Hugging Face), human translations of NPTEL transcripts | P2, P4, P7 text |
| FLORES-200 devtest | P4 zero-shot evaluation |
| FLEURS (`google/fleurs`) | P7 read-speech reference |
| OpenSLR SLR28 room impulse responses, the MIT impulse response survey, simulated rooms | P6 |
| IndicTTS speech | P6 dry speech |
| CMU Pronouncing Dictionary | P2 loanword phonology |
| NPTEL lecture videos | P1, P3, P5, P6 and the demonstration |
| Public lectures taught in Indian languages, found by search on YouTube | P7 measurements only |

The lecture lists used for the cluster runs are in `experiments/ada/lectures.txt` and
`experiments/ada/lectures_styles.txt`.

## Reproducing the studies

The full studies were run on a SLURM cluster. `experiments/ada/setup_env.sh` builds the environment there, and
`experiments/ada/run_cpu.sbatch` and `run_real.sbatch` submit the CPU and GPU runs. Each script below also runs on a
single machine given the data. The commands are the ones documented at the top of each script.

P2, technical terms:

```bash
python experiments/p2_term_propensity.py --langs hin,ben,mar,guj,tam,tel,kan,mal --max-pairs 400000
python experiments/p2_placeholder.py --langs hin,ben,mar,guj,tam,tel,kan,mal --n 200 --out runs/p2_placeholder
python experiments/p2_tts_terms.py --langs hi,bn,mr,gu,ta,te,kn,ml --n 40 --out runs/p2_tts_terms
python experiments/p2_loanword_phonology.py --terms runs/p2_propensity/terms_by_language.json --out runs/p2_loanword
```

P1, timing:

```bash
python experiments/p1_anchors.py --lecture structural=DATA/structural --segments structural=R/structural/segments.json \
    --styles experiments/ada/lectures_styles.txt --mc 30 --out runs/p1_anchors
```

P4, sentence segmentation:

```bash
python experiments/align_studies.py --langs hin,ben,mar,guj,tam,tel,kan,mal --n 3000 --n-focus 1500
python experiments/p4_chunk_mt.py --langs hin,ben,mar,guj,tam,tel,kan,mal --n-eval 300 --out runs/p4_chunk_mt
```

P3, emphasis:

```bash
python experiments/p3_emphasis_transfer.py --lecture structural=data/structural --styles experiments/ada/lectures_styles.txt \
    --langs hin,ben,mar,guj,tam,tel,kan,mal --n-sent 60 --out runs/p3_transfer
```

P7, teaching register:

```bash
python experiments/p7_native_register.py --langs bn,ta,te,hi,mr,gu,kn,ml,or --lectures 6 --out runs/p7_native
python experiments/p7_native_text.py --langs hi,bn,mr,gu,ta,te,kn,ml --lectures 40 --out runs/p7_native_text
python experiments/p7_register_fit.py --lectures-json runs/p7_native/lectures.json --out runs/p7_register_fit
python experiments/p7_failure_analysis.py results/82603/p7_register_fit/report.json
python experiments/p7_native_rewrite.py --langs hi,bn,mr,gu,ta,te,kn,ml --root runs/p7_native_text/captions \
    --out runs/p7_native_rewrite
```

`p7_register_fit.py --smoke --langs hi` runs a quick parameter-recovery test without the full data.

P6, room acoustics:

```bash
python experiments/p6_room_benchmark.py --simulated --n-rooms 40            # no download needed
python experiments/p6_room_benchmark.py --rir-dir RIRS_NOISES/real_rirs_isotropic_noises --n-rooms 40 --out runs/p6_rooms
python experiments/p6_same_room.py --mit-dir <MIT>/16khz --styles-root <style_lectures> --out runs/p6_same_room
```

P5, slides:

```bash
python experiments/p5_grounding.py --lecture structural=DATA/structural --styles experiments/ada/lectures_styles.txt \
    --lexicon lexicon.json --out runs/p5_grounding
python experiments/p5_localise_bench.py --keyframes runs/p5_grounding/label_kit --fonts ~/isdub_data/fonts --out runs/p5_localise
```

Real-time profile and demonstration:

```bash
python experiments/rt_profile.py --video cut.mp4 --video-offset 190 --sentences sentences.json \
    --lecture-audio audio.wav --out runs/rt_profile
python experiments/demo_reel.py spec.json out.mp4 --fonts ~/isdub_data/fonts
```

Run any script with `--help` for the full list of options. Outputs are written under `runs/`, which is not tracked.

## Tests

```bash
python -m pytest -q
```

The tests use synthetic inputs with known answers and need no network access, GPU or API keys.

## Evaluation protocol

All seven studies follow the same protocol, described in Section V of the report.

- The hypothesis, the primary measure and the pass criterion were written down before each evaluation.
- Data used to build a method, data that defines its target and data used to judge it were kept apart.
- Every method was compared with a baseline and with at least one negative control that should fail if the explanation
  of the effect is correct, for example emphasis placed on the wrong word or a room estimated from a different room.
- Judges were trained or validated separately from the methods they score.
- Paired tests were used where possible (Wilcoxon signed-rank, exact McNemar), p-values were adjusted with Holm's method
  across languages, and effect sizes are reported with bootstrap intervals.

Appendix A of the report lists every stated hypothesis and its outcome, including those that were rejected.

## Limitations

All judges in this work are automatic. Blind listening tests are prepared for the emphasis, room and register studies
but have not been run, so the results describe measurable properties of the dub rather than what listeners perceive.
All voices are MMS-TTS, with one read-speech voice per language, and several results depend on those voices. The native
lecture sample used in P7 is small. Section XV of the report discusses these points in full.

## Citation

```bibtex
@techreport{chugh2026dubbing,
  title       = {Dubbing {NPTEL} Lectures into Indian Languages: Seven Studies on What a Lecture Dub Needs},
  author      = {Chugh, Aryan R and Gaur, Aditya},
  institution = {International Institute of Information Technology, Hyderabad},
  type        = {Independent Study Report},
  year        = {2026},
  month       = dec,
  url         = {https://github.com/aryan-chugh/independent_study}
}
```
