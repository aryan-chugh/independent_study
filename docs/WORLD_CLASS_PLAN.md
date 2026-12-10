# From survey to world-class: upgrade and test plan (P1-P7)

Started 2026-11-13. This turns `docs/SOTA_SURVEY.md` and the real-lecture results into work items that can be built and measured.
"World-class" here has a testable meaning: on our NPTEL lectures, a path must reach or beat the best published reference for its problem,
on the metric that reference uses, and must not lose on the quality metrics that guard it. Automatic metrics are only proxies, so every
problem also ends in a small human check (listening test, legibility rating or learner quiz). Until the human check runs, results are reported
as "automatic metrics only".

The research questions built on top of these upgrades (one per problem) are in `docs/RESEARCH_DIRECTIONS.md`.

## Where each problem stands, and the bar

| # | Current best path (real lectures) | Gap shown by our own results | Bar to reach (reference) |
|---|---|---|---|
| P1 isochrony | Path C iterative MT: duration error 0.16, but chrF falls to 58 | Parler dubs overflow on 78-79% of lines (median ratio 1.29-1.32); video holds absorb only 26 s of about 50 s | Won et al. 2025 / IWSLT isometric: >= 90% of lines within +-10% of the source slot, chrF drop <= 3 vs unconstrained, <= 2% of runtime frozen or slowed |
| P2 code-mixing | BTP 4-tier hybrid: term recall 0.90, chrF 61.8 (gold set) | Debate path fails (recall <= 0.04); Gemini/Sarvam comparison blocked by quota | WMT23 terminology task: term success >= 0.95 with chrF/COMET >= the unconstrained MT; CMI per lecture reported; learner quiz |
| P3 prosody | none: Parler expressive dub follows the lecturer **less** than the flat one (F0 corr -0.05 vs 0.02, job 75009) | Utterance-level style prompts do not carry word emphasis | IIIT-H stress transfer on NPTEL (MOS 3.96) and Prakash et al. 2022 (MOS 4.09); emphasis F1 (EmphAssess protocol); speaker SIM |
| P4 chunking | Production sentence-greedy (clean cuts 1.0 with ASR punctuation) | New paths only help without punctuation | SHAS: >= 95% of oracle-segmentation translation quality; boundary F1 on unpunctuated ASR |
| P5 on-screen text | ASS overlay (fast); inpainting leaves 0.12 residual text on slide-heavy lecture | No read-back check that rendered Hindi is legible; per-frame work flickers | OCR read-back CER <= 5% on rendered Devanagari; residual text <= 0.02; zero flicker within a slide state |
| P6 ambience | Gated room-tone bed: LSD 0.44 dB, leak 0.23 dB | Demucs never measured on ADA (no weights offline); dub is not placed in the room | Blind T60 error <= 0.1 s on known rooms; dub-vs-source long-term spectrum distance; FAD; A/B "same room" test |
| P7 regional prosody | Transplant works acoustically, but a generic ramp does about as well | No language-specificity shown; no model (Path B) runs | Matched profile beats mismatched profile on its own language's fingerprint, p < 0.05; native-listener preference |

## Upgrades, in build order

Sprint 1 is code that needs no new model training and can be checked on synthetic data locally before one ADA run.

| Order | Problem | Upgrade | Survey source | Runs on |
|---|---|---|---|---|
| 1 | P4 | **SaT (wtpsplit) boundary probabilities** in the existing DP, with pause fusion; evaluated with and without punctuation | Frohmann et al. 2024 | CPU / ADA |
| 2 | P1 | **Elasticity ladder**: TTS rate +-10% -> pause compression -> micro-holds -> RIFE; report the share of overflow each layer absorbs | Federico 2020, Brannon 2023 | CPU |
| 3 | P1 | **TTS-in-the-loop reranking**: k candidates, pick by measured synthesis duration and quality | Javorsky 2025, Won 2025 | ADA |
| 4 | P6 | **Acoustic matching**: blind T60/DRR from the lecture, synthetic RIR, long-term-spectrum EQ on the dub; Demucs weights pre-fetched | Gamper 2018, FiNS 2021 | CPU |
| 5 | P5 | **Slide-state gating** (OCR/inpaint once per slide) and **OCR read-back CER** of the rendered Hindi | Survey P5 rec. 2, 4 | CPU / ADA |
| 6 | P2 | **Soft glossary + verifier** (terms as prompt hints, masking only for formulas/code); evidence glossary mined from NPTEL human translations (Shiksha) | WMT23-25, Shiksha 2024 | ADA |
| 7 | P3 | **Word-emphasis transfer**: detect emphasised English words from F0/energy, project them to Hindi words with the LLM, realise as Parler sub-utterances; add emphasis F1 and speaker-similarity metrics | StressTransfer 2025, IIIT-H 2024 | ADA |
| 8 | P7 | **Matched-vs-mismatched profile test** on real clips, and Path B (IndicF5 / Parler reference retrieval) runs | own design | ADA |

Sprint 2: IndicF5 cloning backbone for P3/P7, PP-OCRv5 detection for P5, dialogue/effects separation for P6, sliding-window MT context for P4,
Shiksha-FT IndicTrans2 as a P2 candidate. Sprint 3: learner A/B study (P2), listening tests (P3, P6, P7), the NPTEL dubbing mini-benchmark.

## Constraints

- One ADA GPU job at a time (`AssocGrpGRES`). The local machine has 7.7 GB RAM and no GPU, so models run only on ADA; local work is code and unit tests.
- Gemini free tier allows 20 requests a day and the Sarvam credit is used up, so P2 runs on the local Qwen3-8B until paid quota exists.
- Human evaluation needs people; I can build the test kits, not run them.
