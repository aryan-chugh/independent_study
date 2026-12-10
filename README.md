# Independent Study: Research Trials for Educational Dubbing

Exploratory, benchmark-first implementations of every solution path in
*Research Directions for Educational Dubbing* (Aryan & Aditya, IS document).
The bigger NPTEL dubbing pipeline (BTP) runs one production choice per stage.
This repository puts the competing ideas side by side, algorithmic, heuristic
and generative, so each one is measured on **quality, cost and latency**
before anything is promoted to production.

Everything runs on a CPU laptop. Heavy models (RIFE, LaMa, EasyOCR, XTTSv2,
Demucs, Gemini/Sarvam) are optional. Each path has a lightweight built-in
fallback, and every experiment has a `--synthetic` mode with known ground
truth, so the full suite runs with no data, no GPU and no API keys.

## Problem spaces and solution paths

| # | Problem | Path A | Path B | Path C | Reference / baseline |
|---|---|---|---|---|---|
| P1 | Isochrony (Hindi audio is 15–30% longer) | Motion-gated **micro-holds** at audio pauses | **Frame interpolation** slow-motion (DIS optical flow; RIFE / ffmpeg-MCI optional) | **Duration-constrained MT** (syllable budget prompt, n-best rerank, iterative compress) | Uniform audio time-stretch |
| P2 | Code-mixing ratio | **Multi-agent debate** (Translator ↔ 1st-year student) | **POS heuristics** (spaCy), plus a common-word filter | **Frequency thresholding** (wordfreq en/hi, corpus counts, G² keyness) | BTP four-tier hybrid (glossary + LLM terms + constrained MT + verification) |
| P3 | Prosody / emphasis loss | **Acoustic → SSML** (pYIN F0 and energy → `<prosody>`/`<emphasis>`) | **Semantic prosody tags** (LLM style labels → SSML, audio tags, Indic Parler-TTS descriptions) | **Latent voice cloning** (XTTSv2 / Parler wrappers + expressive reference picking) | Flat TTS |
| P4 | Chunking splits clauses | **VAD + dependency-parse DP** (no boundary crosses a dependency arc) | **Causal LM** P(sentence end \| prefix), streaming (distilgpt2 / SmolLM2) | – | Production: closest-to-30 s with whole sentences |
| P5 | English text on slides | **Inpainting** (text-pixel masks, TELEA/NS, LaMa optional) + Devanagari re-render | **Positioned subtitle boxes** (ASS + JSON overlay track) | **Keyframe coursebook** (scene change + dHash dedup → PDF/HTML) | – |
| P6 | "Dead" studio-clean dub | **Ambient stem** (Demucs, or speech-gated room-tone resynthesis) | **Generative room tone** (noise-floor PSD + RT60-matched synthetic reverb) | – | Dry dub |

Each problem has its own write-up in [`docs/`](docs/) covering mechanism, references,
metrics, trade-offs and next steps.

## Layout

```
isdub/
  core/          shared: types, LLM/MT clients (usage + disk cache), bench harness,
                 script-aware syllables & duration, audio/VAD, video I/O
  p1_isochrony/  p2_codemix/  p3_prosody/  p4_chunking/  p5_onscreen/  p6_ambience/
experiments/     one CLI per problem + run_all.py (writes runs/REPORT.md)
tests/           fast synthetic tests, no network
docs/            per-problem research notes
```

## Setup

```bash
uv venv ~/.venvs/isdub --python 3.10
uv pip install --python ~/.venvs/isdub/Scripts/python.exe -e ".[all]"
uv pip install --python ~/.venvs/isdub/Scripts/python.exe https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
```

On Windows, keep the venv on a short path such as `~/.venvs/isdub`, because
deep checkout paths go past the 260-character `MAX_PATH` limit during install.
The optional extras are `ocr`, `inpaint`, `separation` and `tts`; see `pyproject.toml`.

API keys are read from the environment and are only needed for real runs:
`GEMINI_API_KEY`, `SARVAM_API_KEY`, `OPENAI_API_KEY` / `OPENAI_BASE_URL`.
The `openai` backend talks to any OpenAI-compatible server and defaults to a
local Ollama, which is the cheapest way to try small open models.

## Running

```bash
python -m pytest -q                              # unit tests (synthetic, offline)
python experiments/run_all.py                    # every benchmark, synthetic → runs/REPORT.md
python experiments/p4_chunking.py --synthetic    # one problem
python experiments/p2_codemix.py --llm gemini:gemini-2.5-flash --translator sarvam   # real backends
isdub-report runs/p1.jsonl                       # re-print a results table
```

LLM backends are given as `backend:model` specs: `gemini:gemini-2.5-flash`,
`openai:qwen2.5:1.5b-instruct` (Ollama), or `sarvam` for translation. Every
call goes through `isdub.core.llm`, which does three things:

* counts calls and tokens, so cost appears in each trial's results;
* caches identical requests in `.cache/llm/`, so a re-run is free and
  deterministic (set `ISDUB_CACHE` to move it);
* can be swapped for `ScriptedLLM` in tests and in synthetic runs.

## How a trial is measured

`isdub.core.bench.run_trial(problem, path, fn, evaluate)` records:

* wall-clock latency, which excludes evaluation;
* peak Python memory;
* LLM calls and input/output tokens;
* the path's quality metrics.

Each trial appends one JSON line to `runs/<problem>.jsonl`. A path that raises
an error is logged with the error instead of stopping the sweep, because a
failure is also a result.

Results from the latest synthetic run are in
[`docs/RESULTS_synthetic.md`](docs/RESULTS_synthetic.md). They check the
plumbing and each path's relative behaviour; they are not real-lecture results.

## Final report

The final report is in [`report/`](report/): [IEEE version (PDF)](report/Dubbing_NPTEL_Final_Report_IEEE.pdf), [full version (PDF)](report/Dubbing_NPTEL_Final_Report_full.pdf), and the HTML and LaTeX sources that build them.
