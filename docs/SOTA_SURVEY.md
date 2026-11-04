# State-of-the-Art Survey: Automated Dubbing of English STEM Lectures (NPTEL) into Indian Languages

*Scope: six sub-problems in our pipeline (Hindi first; Telugu, Odia next). Compiled November 2026 from web-verified sources. Every citation below was checked against arXiv, the ACL Anthology, ISCA, CVF, NeurIPS proceedings, or an official repository or model card. Where a number comes only from an abstract, it is labelled "reported". Where I could not verify something (license terms, VRAM), I say so instead of guessing.*

**Hardware note.** "11 GB-OK" means the model should run for inference on one RTX 2080 Ti or GTX 1080 Ti. Neither card supports bf16. The 1080 Ti (Pascal) also has no tensor cores and slow fp16, so bf16-released checkpoints (Gemma-based models such as sarvam-translate) need fp16/int8/int4 conversion, and should be checked for fp16 overflow. Classes: **light** means real-time or faster on CPU or a small GPU; **medium** means fits in 11 GB and runs at roughly 0.1–1× real time; **heavy** means it needs more than 11 GB or offloading/quantisation.

---

## Executive summary

| Problem | Strongest evidence-backed move | Effort | 11 GB? |
|---|---|---|---|
| P1 Isochrony | Make the MT duration-aware with **phoneme/duration budgets, not syllable counts** (Mhaskar et al. 2024 for En→Hi; Won et al. 2025; Chronopoulou et al. 2023). Add **n-best reranking by predicted TTS duration**. Keep video manipulation (holds/RIFE) as a last resort. | Low–Med | Yes |
| P2 Code-mixing | Keep the 4-tier hybrid. Add **NPTEL-domain MT (Shiksha / IndicTrans2-FT)** as a candidate generator, **CMI + term-accuracy metrics**, and a small learner study. No published study tells us the "right" English ratio for Indian STEM learners, so our persona debate fills a real gap. | Med | Yes |
| P3 Prosody | Use **IndicF5 / Indic Parler-TTS** as the Hindi backbone, add a **language-agnostic tone-colour converter (OpenVoice V2)** for speaker identity, and do **word-level emphasis via LLM tags** (StressTransfer 2025; IIIT-H stress-transfer on NPTEL 2024). | Med | Yes |
| P4 Chunking | Replace "closest-to-30 s" with **SaT (wtpsplit) sentence segmentation + pause-aware DP**, and give the LLM a **sliding context window** (document-level MT). Use SHAS only if we segment raw audio. | Low | Yes |
| P5 On-screen text | For slides, **detect (PP-OCRv5) → inpaint (LaMa) → re-render with a real Devanagari/Telugu/Odia font (HarfBuzz shaping)**. Diffusion scene-text editors (TextCtrl, AnyText2, FLUX-Text) do not reliably render Indic scripts yet. | Med | Yes (except FLUX-Text) |
| P6 Ambience | Use **dialogue/music/effects separation** (cinematic source separation, Bandit/Banquet on DnR) or Mel-RoFormer vocals. Estimate **RT60/DRR blindly** and convolve the dub with a matched RIR (FiNS-style). Remix as Amazon's pipeline does. | Med | Yes |

---

## P1. Isochrony (Hindi dub runs 15–30% longer than English)

### 1.1 Framing
Isochrony means the dubbed speech has to fit the source speech-pause structure. It can be solved at three levels: (i) **text**, by making the translation shorter (isometric or duration-aware MT); (ii) **speech**, by fitting the TTS to a duration through speaking-rate or duration control and prosodic alignment; (iii) **video**, by stretching the picture (holds, slow motion). The Amazon line of work (Federico, Virkar, Lakew, Brannon, Thompson, Chronopoulou) works at levels (i) and (ii) and never touches the video. Brannon et al.'s analysis of 319 h of professional dubs shows that human dubbers **put naturalness and translation quality ahead of strict isometry**, and that timing constraints matter "less than commonly assumed". That argues for soft constraints. Our repo's video-side paths (A, B) do something the dubbing literature mostly avoids. They are legitimate for lecture video, which has static slides and a mostly still talking head, but they should be the fallback, not the main mechanism.

### 1.2 Best methods

| Method | Year / venue | What it does | Quality evidence | Compute | Availability |
|---|---|---|---|---|---|
| Isometric MT (Lakew, Virkar, Mathur, Federico) [arXiv 2112.08682](https://arxiv.org/abs/2112.08682) | 2021–22 | Self-learning makes a Transformer emit output near source length without n-best reranking | En→Fr/It/De/Es TED. v3 abstract claims it beats more complex isometric approaches | light (NMT) | paper |
| Isochrony-aware NMT (Tam et al.) [arXiv 2112.08548](https://arxiv.org/abs/2112.08548) | Interspeech 2022 | Injects the source pause structure into MT (implicit/explicit). The simplest variant works best | human evals of translations and dubbed video, En→De/Fr | light | paper |
| Prosodic alignment (Federico et al.) [ISCA](https://www.isca-archive.org/interspeech_2020/federico20_interspeech.html); off-screen variant (Virkar et al.) [arXiv 2204.02530](https://arxiv.org/abs/2204.02530) | Interspeech 2020 / 2022 | Segments the translation to match source phrases/pauses, with small relaxations of synchrony | better alignment accuracy and subjective dubbing quality (En→It TED) | light | paper |
| Joint translation + timing (Chronopoulou et al.) [arXiv 2302.12979](https://arxiv.org/abs/2302.12979) | 2023 | MT outputs **phonemes + durations** directly and trades quality against timing | better timing match than prior work. Releases a CC-BY De-En dubbing test set | medium | paper + data |
| VideoDubber (Wu et al.) [arXiv 2211.16934](https://arxiv.org/abs/2211.16934) | AAAI 2023 | Speech-aware length control: per-token duration as positional embeddings, plus pause tokens | better speech-length control than baselines. Film test set (En↔Zh) | medium | [project](https://speechresearch.github.io/videodubbing) |
| Length-aware NMT + adaptive duration (Rao et al., Huawei) [ACL 2023.iwslt-1.9](https://aclanthology.org/2023.iwslt-1.9) | IWSLT 2023 dubbing | Length-ratio labels, reranked by source audio duration | IWSLT'23 dubbing track entry | light | paper |
| **Isometric NMT with phoneme-count-ratio RL (Mhaskar et al., Sony India)** [ACL 2024.findings-naacl.250](https://aclanthology.org/2024.findings-naacl.250) | NAACL Findings 2024 | RL reward on the source/target **phoneme** count ratio, with a student–teacher setup to protect quality. **En→Hi** | reported ~36% gain in Phoneme Count Compliance (PCC) over SOTA on En-Hi | medium (training) | paper |
| Prompting LLMs for isometric MT (Javorský, Bojar, Yvon) [arXiv 2506.04855](https://arxiv.org/abs/2506.04855) | IWSLT 2025 | Compares prompt and demonstration designs for ±10% length control | LLMs ignore "isometric" demos; extreme-short demos plus **multiple candidates** reach the level of competitive isometric MT | API/LLM | paper |
| Duration-based Translation with LLMs (Won et al.) [ACL 2025.emnlp-demos.37](https://aclanthology.org/2025.emnlp-demos.37/) | EMNLP 2025 Demo | Predicts a target **phoneme count from source duration**, then iteratively adjusts the LLM translation | up to 24% relative gain in speech overlap, COMET competitive (En/Es/Ko) | API/LLM | paper |
| SSPO (Cui et al., Alibaba) [arXiv 2508.08550](https://arxiv.org/abs/2508.08550) | ACL 2025 | Segment-level preference optimisation (DPO-style) for duration alignment in LLM dubbing translation | "superior duration alignment". Defines duration-consistency metrics | medium–heavy (fine-tune) | paper |
| IndexTTS2 (Zhou et al., Bilibili) [arXiv 2506.21619](https://arxiv.org/abs/2506.21619) | 2025 | AR zero-shot TTS with **exact token-count duration control** plus emotion/timbre disentanglement | beats SOTA zero-shot TTS on WER/SIM/emotion (zh/en) | medium | [repo](https://github.com/index-tts/index-tts). **zh/en only, no Hindi** |
| **VFI:** RIFE (Huang et al., ECCV 2022, [arXiv 2011.06294](https://arxiv.org/abs/2011.06294)); Practical-RIFE v4.x ([repo](https://github.com/hzwer/Practical-RIFE)) | 2022–25 | Real-time intermediate flow estimation | real-time 2× at 720p on consumer GPUs | **light** | MIT |
| EMA-VFI (Zhang et al.) [arXiv 2303.00440](https://arxiv.org/abs/2303.00440) | CVPR 2023 | Inter-frame attention that extracts motion and appearance together | strong Vimeo90K/SNU-FILM at lower compute than peers of similar quality | medium | code |
| AMT (Li et al.) [arXiv 2304.09790](https://arxiv.org/abs/2304.09790) | CVPR 2023 | All-pairs correlation with multi-field flows; efficient CNN | SOTA-level at high efficiency (reported) | light–medium | code |
| FILM (Reda et al.) [arXiv 2202.04901](https://arxiv.org/abs/2202.04901) | ECCV 2022 | Large-motion interpolation | strong on large motion | medium | Apache-2.0 |
| GIMM-VFI (Guo, Li, Loy) [arXiv 2407.08680](https://arxiv.org/abs/2407.08680) | NeurIPS 2024 | Implicit motion model gives flow at **arbitrary timesteps** (useful for non-integer slow-down) | beats prior SOTA (reported) | medium | [project](https://gseancdat.github.io/projects/GIMMVFI) |
| VFIMamba (Zhang et al.) [arXiv 2407.02315](https://arxiv.org/abs/2407.02315) | NeurIPS 2024 | State-space (Mamba) VFI with a global receptive field | +0.80 dB on 4K X-TEST, +0.96 dB on 2K (reported) | medium–heavy (needs mamba CUDA kernels; untested on Pascal) | code |
| LDMVFI (Danier et al.) [arXiv 2303.09508](https://arxiv.org/abs/2303.09508) | AAAI 2024 | Latent diffusion VFI | best perceptual quality, but ~8.5 s per 480p frame (reported) | heavy | code |
| LDF-VFI (Peng et al.) [arXiv 2601.14959](https://arxiv.org/abs/2601.14959) | 2026 | Video-level autoregressive diffusion transformer, 4K via tiled VAE | SOTA on large-motion benchmarks (reported) | heavy | [code](https://github.com/xypeng9903/LDF-VFI) |
| Survey: AceVFI (Kye et al.) [arXiv 2506.01061](https://arxiv.org/abs/2506.01061) | 2025–26 | 250+ paper survey | n/a | n/a | n/a |

### 1.3 Mapping to our paths
- **Path C (duration-constrained MT)** maps directly onto Lakew 2021, Javorský 2025, Won 2025, Mhaskar 2024 and SSPO 2025. Our syllable-budget prompting approximates Won et al.'s phoneme budget. Our n-best reranking is the baseline that Lakew's Isometric MT was designed to avoid but which remains strong in practice. Javorský 2025 confirms that **multiple candidates beat any single prompt**. Our iterative compression is essentially Won et al.'s loop.
- **Missing from C:** (a) a duration budget computed in **phonemes or predicted TTS seconds**, not characters or syllables (Mhaskar, Chronopoulou and VideoDubber all argue this); (b) **pause-structure transfer** (Tam 2022; Federico/Virkar prosodic alignment); (c) a TTS-in-the-loop check, i.e. synthesising candidates and keeping the one whose actual duration fits.
- **Path A (micro-holds)** has no direct counterpart in the dubbing literature, which assumes the video cannot change. It is a sensible lecture-specific trick. Compare it with "relaxed synchrony" (Federico 2020): small boundary violations are acceptable.
- **Path B (VFI slow motion)** corresponds to the VFI literature. RIFE v4.x is still the speed/quality sweet spot. GIMM-VFI is the principled choice for arbitrary-ratio slow-down. Diffusion VFI is too slow for hour-long lectures.

### 1.4 Recommendations (impact ÷ effort, highest first)
1. **Phoneme-budget MT plus TTS-measured reranking** (High impact, Low effort, 11 GB-OK). Generate k = 5–8 candidates (vary prompts per Javorský 2025), synthesise each with the production TTS (or a fast duration predictor), and pick the best by `COMET-QE − λ·|dur/target − 1|`. This closes the loop that syllable counting leaves open.
2. **Speech-side elasticity before video-side elasticity** (High, Low). Allow TTS speaking-rate scaling within ±10–12%. Indic Parler-TTS accepts rate in its description, and F5-family models take a speed/duration input. Pause compression and relaxed boundaries (Federico 2020) come next, with micro-holds and then RIFE as the last resort. Report the share of the runtime each mechanism absorbs.
3. **Pause-structure transfer** (Med, Low). Carry source pause positions into the MT prompt as segment markers (Tam 2022) so that Hindi pauses land on the source pauses, which is where motion-gated holds are invisible anyway.
4. **Swap RIFE → GIMM-VFI only for non-integer stretch factors** (Low–Med, Med, 11 GB-OK at 720p). Keep RIFE v4.x as the default. Lecture footage is low-motion, so gains will be small. Skip LDMVFI/LDF-VFI.
5. **Research option: SSPO/RL fine-tune of a small Indic MT model** (sarvam-translate 4B with LoRA, or IndicTrans2) using a PCC or duration reward (Mhaskar 2024). High effort. LoRA in 4-bit on 11 GB is borderline but feasible for a 4B model.

### 1.5 Metrics
- **Timing:** length compliance (% of segments within ±10% of source characters; IWSLT 2022 isometric task convention), **PCC** (Mhaskar 2024), **speech overlap / duration ratio** of the synthesised dub vs source (Chronopoulou 2023; Won 2025), pause-alignment F1, and total video stretch (% of runtime frozen or slowed).
- **Quality:** COMET (with an Indic-validated variant; see IndicMT Eval, [arXiv 2212.10180](https://arxiv.org/abs/2212.10180)), chrF++. Also human MOS on dubbed clips, since Brannon 2023 shows naturalness matters more than isometry.
- **VFI:** PSNR/SSIM/LPIPS on held-out lecture frames (drop a frame, re-interpolate it), plus a flicker/temporal-consistency check. Runtime in fps at 720p/1080p.

---

## P2. Code-mixing: how much English to keep

### 2.1 Framing
NPTEL viewers learn in English-medium terminology, and pure *shuddh* Hindi (e.g. "अभिकलित्र" for computer) hurts comprehension. The real problem is **term-level keep/translate/transliterate decisions** plus **fluent Hinglish syntax** around them. The literature splits into: (a) code-mixed MT datasets and systems (PHINC, MixMT, CHAI); (b) terminology-constrained MT (Dinu 2019; WMT 2023 terminology task; LLM glossary prompting); (c) Indic MT backbones (IndicTrans2, sarvam-translate, Mayura); (d) code-mixing metrics (CMI, M-/I-index). Prakash et al.'s lecture-dubbing pipeline (2022) observes that many technical words are better transliterated than translated. I found **no controlled study of learner comprehension as a function of English-retention ratio** for Indian STEM video. This is a genuine gap that our persona-debate path can address.

### 2.2 Best methods and resources

| Method / resource | Year / venue | What it does | Evidence | Compute | Availability |
|---|---|---|---|---|---|
| IndicTrans2 (Gala et al.) [arXiv 2305.16307](https://arxiv.org/abs/2305.16307) | TMLR 2023 | En↔22 Indic NMT, BPCC corpus (230M pairs), IN22 benchmark | beats prior open/commercial systems on multiple benchmarks | 1B: medium; distilled 200M: light | [MIT, repo](https://github.com/AI4Bharat/IndicTrans2) |
| **Shiksha (Joglekar & Umesh, IIT-M)** [arXiv 2412.09025](https://arxiv.org/abs/2412.09025) | 2024 | **2.8M sentence pairs mined from NPTEL** human-translated transcripts, 8 Indic languages. Fine-tuned IndicTrans2 | >2 BLEU average gain on Flores+ for En→Indic (reported). In-domain for us | medium | HF (SPRINGLab) |
| sarvam-translate [HF card](https://huggingface.co/sarvamai/sarvam-translate) | 2025 | Gemma-3-4B fine-tune, En↔22 Indic, formal/informal styles | no benchmark on card | medium (fp16 ~8 GB; int4 easier) | **GPL-3.0** |
| Sarvam Mayura [docs](https://docs.sarvam.ai/api-reference-docs/getting-started/models/mayura) | 2024–25 | API MT with **mode = formal / modern-colloquial / classic-colloquial / code-mixed**, roman/native output script, numeral format. Covers Hi/Te/Od | vendor | API | commercial |
| IndicTrans3-beta [HF space](https://huggingface.co/spaces/ai4bharat/IndicTrans3-beta) | 2025 | Gemma-3-based successor (beta; no paper found) | unverified | medium | CC-BY-4.0 tag |
| PHINC (Srivastava & Singh) [ACL 2020.wnut-1.7](https://aclanthology.org/2020.wnut-1.7) | W-NUT 2020 | 13,738 Hinglish↔English parallel sentences (social media) | dataset | n/a | Zenodo |
| MixMT @ WMT22 (Srivastava & Singh, findings) | WMT 2022 | Shared task: Hi/En→Hinglish and Hinglish→En | top systems used large pretrained models, e.g. SIT [ACL 2022.wmt-1.114](https://aclanthology.org/2022.wmt-1.114) | n/a | data public |
| HinGE (Srivastava & Singh) [arXiv 2107.03760](https://arxiv.org/abs/2107.03760) | GEM 2021 | Hinglish generation dataset plus human quality ratings | shows BLEU-style metrics correlate poorly on code-mixed text | n/a | public |
| CHAI (Zhang et al.) [arXiv 2411.09073](https://arxiv.org/abs/2411.09073) | 2024 | RLAIF for code-mixed LLM translation | +68.45% human-adjudicated win rate vs open SOTA (reported) | heavy (training) | paper |
| LinCE (Aguilar et al.) [ACL 2020.lrec-1.223](https://aclanthology.org/2020.lrec-1.223) | LREC 2020 | Code-switching benchmark incl. Hi-En LID/POS/NER | LID baselines | n/a | leaderboard |
| Dinu et al., "Training NMT to Apply Terminology Constraints" [ACL P19-1294](https://aclanthology.org/P19-1294/) | ACL 2019 | Inline target-term annotation in the source at training time; as fast as unconstrained decoding | beats constrained decoding (En-De) | light | paper |
| Constrained decoding: Grid Beam Search (Hokamp & Liu, [arXiv 1704.07138](https://arxiv.org/abs/1704.07138)); Dynamic Beam Allocation (Post & Vilar, [arXiv 1804.06609](https://arxiv.org/abs/1804.06609)) | ACL 2017 / NAACL 2018 | Hard lexical constraints at decode time | guaranteed term inclusion, with latency and fluency cost | medium | fairseq/sockeye |
| WMT 2023 Terminology task findings (Semenov et al.) [ACL 2023.wmt-1.54](https://aclanthology.org/2023.wmt-1.54) | WMT 2023 | 21 systems; terminology via inference-time hints or weak supervision | finding: terminology-centric metrics matter; chrF/COMET under-measure terms | n/a | [HF data](https://huggingface.co/datasets/zouharvi/wmt-terminology-2023) |
| Bogoychev & Chen [arXiv 2310.05824](https://arxiv.org/abs/2310.05824) | WMT 2023 | Term-tagged NMT + constrained decoding + **LLM refinement** | LLM refinement raises term recall | medium | paper |
| Kim et al., terminology integration for LLM MT [arXiv 2410.15690](https://arxiv.org/abs/2410.15690) | WMT 2024 | Trie-based glossary extraction and prompt injection | patent domain | API/LLM | paper |
| Jaswal, "It Takes Two" [arXiv 2511.07461](https://arxiv.org/abs/2511.07461) | WMT 2025 | Term-aware NMT followed by an LLM post-editor | flexible LLM term handling beats strict constraint enforcement | API/LLM | paper |
| CMI (Gambäck & Das) [ACL L16-1292](https://aclanthology.org/L16-1292) | LREC 2016 | Code-Mixing Index = 100·(1 − max_lang/(n − u)) | standard | trivial | formula |
| M-index, I-index, burstiness (Guzmán et al. 2017; formulas as used in CALCS 2021, [arXiv 2202.09625](https://arxiv.org/abs/2202.09625)) | 2016–17 | Language balance, switch frequency, switch regularity | standard | trivial | formula |

### 2.3 Mapping to our paths
- **Path A (translator vs first-year-student debate)** is closest to CHAI's AI-feedback idea and to LLM post-editing (Bogoychev 2023, Jaswal 2025). The **student persona has no counterpart** in the literature, so it is our novelty. Validate it against real students.
- **Path B (POS heuristics)** is a rule-based Hinglish-generation baseline (HinGE includes two rule-based generators). Expect it to be brittle on multi-word terms.
- **Path C (corpus frequency / keyness)** has a natural data source we are not using: **Shiksha/NPTEL Hindi transcripts**. Words NPTEL's human translators left in English are direct evidence for the keep/translate decision.
- **Production 4-tier hybrid** (glossary → LLM term extraction → Mayura code-mixed → verification) is the "terminology-aware MT + LLM refinement" architecture that won or placed well at WMT 2023–25. **Placeholder masking** is the inference-time version of Dinu 2019. The known risk is broken Hindi morphology around the placeholder (postpositions, oblique case). The WMT 2025 finding that soft LLM handling beats hard constraints argues for *soft* hints (a glossary in the prompt) plus a verifier, with masking kept only for formulas, code and symbols.

### 2.4 Recommendations
1. **Mine the keep/translate lexicon from Shiksha/NPTEL** (High impact, Low effort). Align English terms to the human Hindi transcripts. If a term stays in English or is transliterated more than X% of the time, keep it. This gives an evidence-based Tier-1 glossary and a gold set for evaluating paths A–C.
2. **Add Shiksha-FT IndicTrans2 as a candidate generator** next to Mayura and the LLM, and choose by QE plus term accuracy (Med, Low, 11 GB-OK).
3. **Prefer soft constraints** (glossary-in-prompt plus post-verify) over hard placeholders for ordinary nouns. Keep masking for equations, variable names and code (Med, Low).
4. **Report CMI per lecture, and term accuracy** (exact or transliterated match against the glossary), not just BLEU. HinGE and MixMT show BLEU is unreliable for code-mixed output.
5. **Run a 20–30 student A/B comprehension study** (Hindi-heavy vs Hinglish vs English-heavy) with quiz scores and preference. No prior study exists; this is a likely publishable result (High, Med).
6. For Telugu/Odia: Mayura's code-mixed mode covers both; IndicTrans2 and sarvam-translate cover both. The NPTEL-derived lexicon has to be rebuilt per language because retention rates differ.

### 2.5 Metrics
COMET / chrF++ (validate per IndicMT Eval), **term accuracy / terminology success rate** (WMT 2023 style), terminology consistency across a lecture, **CMI, M-index, I-index**, human adequacy/fluency, and learner comprehension (quiz delta).

---

## P3. Prosody and emphasis transfer

### 3.1 Framing
Brannon et al. (2023) find that source audio shapes human dubs "through channels other than the words", so emphasis and emotion need to carry over. For lectures the priority is **word-level emphasis** (stressing the key term) and **speaker identity**, ahead of emotion. Three layers can do this: explicit acoustic control (F0/energy → SSML or prosody features), semantic control (text descriptions or emphasis tags), and implicit transfer via a cloned reference voice. The main constraint is **language coverage**: most top zero-shot TTS models (CosyVoice 3, IndexTTS2, Fish-Speech, F5-TTS base) do not support Hindi, Telugu or Odia, so the Indic-specific AI4Bharat models are the practical backbone.

### 3.2 Best methods

| Method | Year / venue | What it does | Evidence | Compute | Availability / langs |
|---|---|---|---|---|---|
| **IndicF5** [HF](https://huggingface.co/ai4bharat/IndicF5) | 2025 | F5-TTS trained on 1,417 h Indic speech (Rasa, IndicTTS, LIMMITS, IndicVoices-R); reference-audio prompted (prosody and timbre from the prompt) | AI4Bharat's flagship near-human claim (model card) | medium (≈F5 size) – 11 GB-OK | card says MIT (commercial terms unclear); **11 langs incl. Hi, Te, Or** |
| **Indic Parler-TTS** [HF](https://huggingface.co/ai4bharat/indic-parler-tts); RASMALAI paper (Sankar et al.) [arXiv 2505.18609](https://arxiv.org/abs/2505.18609) | Interspeech 2025 | Description-conditioned TTS: pitch, rate, expressivity, reverberation, emotion classes | 13k h / 24M description annotations; emotion rendered "with very high accuracy" (reported) | medium – 11 GB-OK | Apache-2.0; 21 langs incl. Hi, Te, Or |
| IndicVoices-R (Sankar et al.) [arXiv 2409.05356](https://arxiv.org/abs/2409.05356) | NeurIPS 2024 D&B | 1,704 h, 10,496 speakers, 22 langs; IV-R zero-shot speaker benchmark | quality comparable to LJSpeech/LibriTTS (authors) | n/a | CC-BY-4.0 (gated) |
| XTTS (Casanova et al.) [arXiv 2406.04904](https://arxiv.org/abs/2406.04904) | Interspeech 2024 | Tortoise-based multilingual zero-shot cloning, 16 langs incl. **Hindi** | SOTA in most of its 16 langs (reported) | medium – 11 GB-OK | Coqui Public Model License (non-commercial); no Te/Or |
| OpenVoice (Qin et al.) [arXiv 2312.01479](https://arxiv.org/abs/2312.01479) | 2023 | Base TTS + **tone-colour converter**; cross-lingual cloning without target-language speaker data | qualitative | light | MIT (official repo) |
| F5-TTS (Chen et al.) [arXiv 2410.06885](https://arxiv.org/abs/2410.06885) | 2024–25 | Flow-matching DiT, no duration model; Sway Sampling; speed control | strong zero-shot WER/SIM (zh/en) | medium | code MIT; base weights CC-BY-NC |
| CosyVoice 3 (Du et al.) [arXiv 2505.17589](https://arxiv.org/abs/2505.17589) | 2025 | 1.5B LLM-TTS, 1M h, 9 langs; RL post-training; CV3-Eval | beats CosyVoice 2 on content, SIM, prosody | medium–heavy | Apache-2.0; **no Hindi** |
| Fish-Speech (Liao et al.) [arXiv 2411.01156](https://arxiv.org/abs/2411.01156) | 2024 | Dual-AR LLM-TTS without G2P | ~1:15 RTF on RTX 4090 (reported) | medium | weights non-commercial; Indic coverage unverified |
| IndexTTS2 [arXiv 2506.21619](https://arxiv.org/abs/2506.21619) | 2025 | Duration control + emotion/timbre disentanglement | SOTA emotion fidelity (zh/en) | medium | zh/en only |
| SeamlessExpressive / PRETSSEL (Seamless Communication) [arXiv 2312.05187](https://arxiv.org/abs/2312.05187) | 2023 | Expressive S2ST preserving style, rate and pauses; introduces AutoPCP prosody metric | mExpresso benchmark | heavy | gated, research license; **no Hindi** in expressive model |
| Phrase-level cross-lingual prosody transfer (Swiatkowski et al., Amazon) [arXiv 2306.11662](https://arxiv.org/abs/2306.11662) | Interspeech 2023 | Phrase-level prosody embedding transfer for dubbing | +6.2% MUSHRA vs utterance-level, closing 23.2% of the gap to human dubs | medium | paper |
| Noise-robust cross-lingual prosody transfer (Swiatkowski et al.) [arXiv 2306.11658](https://arxiv.org/abs/2306.11658) | Interspeech 2023 | Prosody transfer from noisy references | closes 11.2% of the gap (reported) | medium | paper |
| **Stress transfer En→Hi on NPTEL (Akarsh et al., IIIT-H)** [arXiv 2403.04178](https://arxiv.org/abs/2403.04178) | 2024 | Stress detection on Indian-English NPTEL audio → OPUS-MT → FastPitch with stressed-word input | stress-transfer MOS ≈3.96 (reported); slightly lower audio quality | light | paper |
| StressTransfer (Chen, Song, Nakamura) [arXiv 2510.13194](https://arxiv.org/abs/2510.13194) | 2025 | **LLM maps source emphasis to target-language emphasis tags**, then tagged TTS; EmphST-Instruct and EmphST-Bench | emphasis preservation benchmark | API/LLM + TTS | paper |
| EmphAssess + EmphaClass (de Seyssel et al.) [arXiv 2312.14069](https://arxiv.org/abs/2312.14069) | EMNLP 2024 | Word-level emphasis classifier and benchmark for S2S emphasis transfer (P/R/F1) | benchmark | light | code |
| Sarvam Bulbul v2/v3 [product](https://www.sarvam.ai/text-to-speech) | 2025 | Commercial Indic TTS, 11 langs; consent-based voice cloning (v3, per vendor) | vendor claims only | API | commercial |

### 3.3 Mapping to our paths
- **Path A (acoustic F0/energy → SSML)** is the classic explicit route. Detecting emphasis by F0/energy peaks is what EmphaClass learns. Most Indic neural TTS models ignore SSML `<emphasis>`, so this path needs a TTS that honours the tags, or must fall back to per-word rate and pause manipulation.
- **Path B (LLM style tags → Indic Parler-TTS)** is the same design as **StressTransfer (2025)**, and Indic Parler-TTS is exactly the description-conditioned model the RASMALAI paper backs. The gap is that Parler descriptions are **utterance-level**, so word-level emphasis needs splitting into sub-utterances or a model with inline tags.
- **Path C (zero-shot cloning)**: XTTS-v2 is the only one of the named general models with Hindi, and it lacks Te/Or. IndicF5 is the strongest Indic cloning-style model (prompted by reference audio). OpenVoice's converter is language-agnostic and can sit after any Indic TTS.

### 3.4 Recommendations
1. **Backbone = IndicF5 (identity and prosody from a clean 5–10 s reference of the lecturer) with Indic Parler-TTS as the controllable fallback** (High impact, Low effort, 11 GB-OK). Both cover Hi/Te/Or.
2. **Emphasis pipeline: EmphaClass-style word emphasis detection on the English source → LLM projects emphasis onto the aligned Hindi words (StressTransfer recipe) → realise it** by splitting the utterance at the emphasised word and synthesising that word with a "slightly louder, slower, higher pitch" description (Parler) or a local speed change (F5). Med effort. This is the most lecture-relevant prosody gain, and the IIIT-H NPTEL study shows listeners notice it.
3. **Speaker identity via OpenVoice V2's tone-colour converter** applied to Indic Parler output when IndicF5 cloning is unstable (Med, Low, light).
4. **Don't adopt CosyVoice 3, IndexTTS2, Fish-Speech or Seamless Expressive for Hindi** unless they gain Indic support. Watch IndexTTS2's duration-control idea for P1.
5. **Licensing:** XTTS-v2 and F5 base weights are non-commercial. Indic Parler-TTS (Apache-2.0) is the cleanest for redistribution. Verify IndicF5's terms before NPTEL-scale release.

### 3.5 Metrics
logF0 RMSE and Pearson correlation after **DTW** alignment to the source (cross-lingual, so report it at phrase level), energy correlation, **emphasis P/R/F1** (EmphAssess protocol), **AutoPCP** (Seamless) for prosodic similarity, **speaker similarity** (cosine of WavLM/ECAPA embeddings), **emotion similarity** (emotion2vec embedding cosine; [arXiv 2312.15185](https://arxiv.org/abs/2312.15185)), **UTMOS** ([arXiv 2204.02152](https://arxiv.org/abs/2204.02152)) as a MOS proxy (English-trained, so treat with caution for Hindi), intelligibility as **CER via an Indic ASR**, and human MOS/MUSHRA.

---

## P4. Chunking long lectures for MT

### 4.1 Framing
Lecture ASR (Whisper-class) gives long, imperfectly punctuated transcripts. Chunking sets the MT context (longer is better for LLM coherence and terminology consistency), the TTS unit (shorter is better for timing) and the isochrony budget. The literature covers: (a) **audio segmentation for ST** (VAD vs fixed-window vs hybrid vs learned: Gaido 2021, SHAS 2022, Amrhein & Haddow 2022, DiSeg 2023); (b) **text sentence segmentation robust to missing punctuation** (SaT 2024); (c) **LLM-based segmentation of long ASR transcripts** (McCarthy et al. 2023); (d) **semantic end-of-turn detection** from voice agents (LiveKit). The robust finding is that segmentation that matches the training distribution (sentence-like units) matters more than the specific algorithm. SHAS keeps 95–98% of manual-segmentation BLEU, against 87–93% for earlier methods.

### 4.2 Best methods

| Method | Year / venue | What it does | Evidence | Compute | Availability |
|---|---|---|---|---|---|
| Hybrid segmentation (Gaido et al.) [arXiv 2104.11710](https://arxiv.org/abs/2104.11710) | ICNLSP 2021 | Combines VAD pauses with length limits | beats pure VAD across domains (reported) | light | paper |
| **SHAS (Tsiamas et al.)** [arXiv 2202.04774](https://arxiv.org/abs/2202.04774) | Interspeech 2022 | wav2vec 2.0 frame classifier + probabilistic divide-and-conquer split at min-probability frames under a max length | **95–98% of manual-segmentation BLEU** vs 87–93% for prior methods (MuST-C, mTEDx) | light–medium | code |
| Fixed-window + robust models (Amrhein & Haddow) [ACL 2022.wmt-1.13](https://aclanthology.org/2022.wmt-1.13) | WMT 2022 | Shows fixed windows work well when the model is trained for it | 5 language pairs | light | code |
| DiSeg (Zhang & Feng) [ACL 2023.findings-acl.485](https://aclanthology.org/2023.findings-acl.485) | ACL Findings 2023 | Differentiable segmentation learned jointly with simultaneous ST | SOTA SimulST (reported) | medium | code |
| LLM segmentation with finite-state constraints (McCarthy et al.) [arXiv 2310.13678](https://arxiv.org/abs/2310.13678) | EMNLP 2023 Findings | LLM splits long ASR transcripts; FST constraints prevent ill-formed output | +2.9 BLEU on TED En→De/Es/Ar (reported) | medium | paper |
| **Segment any Text, SaT (Frohmann et al.)** [arXiv 2406.16678](https://arxiv.org/abs/2406.16678) | EMNLP 2024 | Punctuation-agnostic sentence segmentation, 85 langs, ~3× faster than WtP | beats baselines incl. strong LLMs on 8 corpora (reported) | **light** | [MIT, wtpsplit](https://github.com/segment-any-text/wtpsplit) |
| LiveKit turn detector [blog](https://livekit.com/blog/using-a-transformer-to-improve-end-of-turn-detection) | 2024–25 | SmolLM-based (135M) end-of-utterance probability from the transcript | ~10 ms CPU inference (vendor) | light | LiveKit Model License |
| Document-level MT with LLMs (Wang et al.) [arXiv 2304.02210](https://arxiv.org/abs/2304.02210) | 2023 | LLMs exploit discourse context | better discourse phenomena than sentence MT | API | paper |
| Lecture-dubbing chunking by target-language rhythm (Prakash et al.) [arXiv 2211.01338](https://arxiv.org/abs/2211.01338) | 2022 | Chunk the *translated* text by target rhythm for TTS/lip-sync | part of a MOS 4.09 pipeline | light | paper |

### 4.3 Mapping to our paths
- **Baseline (closest-to-30 s whole sentences)** is a fixed-window-with-sentence-snapping scheme. Amrhein & Haddow show such schemes are respectable.
- **Path A (VAD + dependency-parse DP)** is the hybrid-segmentation family (Gaido 2021) plus syntactic scoring. SHAS is its learned counterpart, and SaT is the strongest drop-in for the "is this a sentence boundary" score.
- **Path B (causal-LM end-of-sentence probability)** is essentially the LiveKit turn detector and the LLM segmentation of McCarthy 2023. SaT is a cheaper and better-validated alternative.

### 4.4 Recommendations
1. **Replace the parse/LM boundary score with SaT (`sat-3l-sm` / `sat-12l-sm`) probabilities**. Run DP over candidate boundaries, with cost = −log P_SaT(boundary) + α·pause-length bonus + β·(len − target)². High impact, Low effort, CPU-light.
2. **Decouple MT context from TTS units.** Translate with a sliding window (the previous 2–3 chunks as read-only context plus the glossary), then split the translation back to source segment timings (Federico/Virkar prosodic alignment). This improves terminology consistency without lengthening TTS units.
3. **Use SHAS only if we bypass ASR sentence output** (e.g. to segment raw audio for the timing of holds). Otherwise Whisper timestamps plus SaT suffice.
4. **Ablation to report:** BLEU/COMET of the whole lecture against chunking scheme (re-segment hypotheses to reference with mwerSegmenter-style alignment), plus a terminology-consistency rate.

### 4.5 Metrics
Boundary F1 against manually segmented NPTEL transcripts, **downstream COMET/chrF after resegmentation**, % chunks exceeding the max duration, terminology consistency across chunks, and timing error introduced at chunk joins.

---

## P5. On-screen text localisation

### 5.1 Framing
NPTEL frames are mostly **slides, handwriting on tablets and board work**, not natural scenes. Translating them is "scene-text-to-scene-text translation" (Vaidya et al., ICPR 2024: Hindi↔English), with three stages: detection/recognition, background restoration, and re-rendering. Diffusion scene-text editors (DiffSTE, TextCtrl, AnyText/AnyText2, FLUX-Text) are SOTA for photorealistic edits, but they are trained mainly on Latin/CJK. FLUX-Text explicitly calls non-Latin glyphs a weakness of UNet-based editors, and Devanagari's conjuncts and matras are a known failure mode. For flat slide graphics, **classical inpainting plus font-shaped re-rendering** gives correct glyphs by construction.

### 5.2 Best methods

| Method | Year / venue | What it does | Evidence | Compute | Availability |
|---|---|---|---|---|---|
| PaddleOCR 3.0 / **PP-OCRv5** (Cui et al.) [arXiv 2507.05595](https://arxiv.org/abs/2507.05595) | 2025 | Detection + recognition, 106 langs incl. `devanagari_PP-OCRv5_mobile_rec`; PP-StructureV3 layout | >30% multilingual gain over PP-OCRv3 ([docs](https://www.paddleocr.ai/latest/en/version3.x/algorithm/PP-OCRv5/PP-OCRv5_multi_languages.html)) | **light** | Apache-2.0 |
| Surya [repo](https://github.com/datalab-to/surya) | 2024–26 | Line detection, OCR (90+ langs), layout, reading order | vendor benchmarks | medium | GPL code; model weights restrict commercial use |
| docTR (Mindee) / EasyOCR (JaidedAI) | — | General OCR toolkits | baseline | light | Apache-2.0 |
| LaMa (Suvorov et al.) [arXiv 2109.07161](https://arxiv.org/abs/2109.07161) | WACV 2022 | Fourier-conv inpainting, robust to large masks and high resolution | strong FID on large masks | **light** | Apache-2.0 |
| SRNet (Wu et al.) [arXiv 1908.03047](https://arxiv.org/abs/1908.03047) | ACM MM 2019 | GAN scene-text editing (text/background/fusion) | foundational | light | code (unofficial) |
| TextStyleBrush (Krishnan et al.) [arXiv 2106.08385](https://arxiv.org/abs/2106.08385) | TPAMI 2023 | One-shot text style transfer (StyleGAN2) | beats prior work + user study | medium | not released |
| MOSTEL (Qu et al.) [arXiv 2212.01982](https://arxiv.org/abs/2212.01982) | AAAI 2023 | Stroke-level modification with background reconstruction | Tamper-Syn2k/Scene | light | code |
| DiffSTE (Ji et al.) [arXiv 2304.05568](https://arxiv.org/abs/2304.05568) | TMLR 2024 | SD + instruction and character dual encoders | better legibility/style | medium | code |
| GlyphControl (Yang et al.) [arXiv 2305.18259](https://arxiv.org/abs/2305.18259) | NeurIPS 2023 | Glyph-image ControlNet for text rendering | OCR accuracy gains (Latin) | medium | code |
| AnyText (Tuo et al.) [arXiv 2311.03054](https://arxiv.org/abs/2311.03054); AnyText2 [arXiv 2411.15245](https://arxiv.org/abs/2411.15245) | 2023–24 / 2024 | Multilingual text generation and editing; AnyText2 adds per-line font and colour control, 19.8% faster | AnyText-benchmark (zh/en) | medium (SD1.5-class, 11 GB-OK) | code; zh/en focus |
| TextCtrl (Zeng et al.) [arXiv 2410.10133](https://arxiv.org/abs/2410.10133) | NeurIPS 2024 | Diffusion STE with style/glyph priors + glyph-adaptive mutual self-attention; ScenePair benchmark | better style fidelity and text accuracy (reported) | medium | code |
| FLUX-Text (Lan et al.) [arXiv 2505.03329](https://arxiv.org/abs/2505.03329) | 2025 | FLUX-Fill DiT + glyph embeddings; trained with only 100K examples | SOTA text fidelity on AnyText benchmark (reported) | **heavy** (12B; >11 GB without quantisation) | code |
| Scene-text→scene-text translation, Hindi↔English (Vaidya et al.) [arXiv 2308.03024](https://arxiv.org/abs/2308.03024) | ICPR 2024 | Cascade of STR → MT → synthesis (SRNet + diffusion background); VT-Syn 600K | first baseline; "partially addresses" the task | medium | paper |
| Indic scene-text recognition benchmark (Mathew et al.) [arXiv 2104.04437](https://arxiv.org/abs/2104.04437) | ICDAR-MOCR 2017 (arXiv 2021) | Devanagari/Telugu/Malayalam STR data | baseline | n/a | data |
| SliTraNet (Sindel et al.) [arXiv 2202.03540](https://arxiv.org/abs/2202.03540) | OAGM 2021 | 2-D + 3-D CNN slide-transition detection in lecture video | works across lecture formats (reported) | light | code |

### 5.3 Mapping to our paths
- **Path A (detection + LaMa + re-render)** follows the cascade of Vaidya et al. 2024, with LaMa in place of diffusion background generation. That is the right choice for flat slides.
- **Path B (positioned subtitle overlays)** has no research counterpart. It is a UX fallback, and the safest option for dense equations.
- **Path C (keyframe → translated PDF coursebook)**: SliTraNet / slide-transition detection plus PP-StructureV3 layout parsing is the modern stack.

### 5.4 Recommendations
1. **Swap the OCR to PP-OCRv5** (det + English rec on source slides; Devanagari rec to QA rendered output) and use **PP-StructureV3** for coursebook layout (High, Low, light).
2. **Re-render with real fonts, not diffusion.** Use HarfBuzz-shaped rendering (Pillow with libraqm, or Skia) in Noto Sans Devanagari/Telugu/Oriya, colour-matched to the median text colour and fitted to the box. Devanagari needs vertical headroom for matras and is usually wider, so allow 2-line wrap and font shrink. Correctness is guaranteed, which no diffusion STE currently guarantees for Indic scripts.
3. **Don't translate equations, code or variable names.** Classify regions (PP-StructureV3 formula/table classes) and leave them untouched. This mirrors the P2 masking policy.
4. **Slide-change gating:** run OCR, translation and inpainting once per slide state (SliTraNet or a frame-difference plus OCR-diff heuristic) and reuse the result across frames. This removes temporal flicker and cuts compute ~100×.
5. **Optional research:** fine-tune TextCtrl or AnyText2 on synthetic Devanagari slide crops (VT-Syn-style generation with Indic fonts). Med–High effort, 11 GB-OK for SD1.5-class models. FLUX-Text is out of budget.

### 5.5 Metrics
Detection H-mean, **OCR read-back accuracy of rendered target text** (CER/NED via the Devanagari recogniser; the AnyText-style "sentence accuracy" metric), translation COMET on slide strings, background restoration quality (LPIPS/FID on masked regions), temporal stability (flicker across frames of the same slide), and a human legibility rating.

---

## P6. Ambience and room tone

### 6.1 Framing
A dub that replaces the lecturer's voice with dry TTS sounds "pasted on". It needs (i) the original non-speech bed (room tone, board squeaks, audience) without speech bleed, and (ii) the dub rendered in the same acoustic space (reverb, noise floor, EQ). Amazon's dubbing pipeline does both: Federico et al. 2020 ([arXiv 2001.06785](https://arxiv.org/abs/2001.06785)) and Virkar et al. 2022 use U-Net source separation for the background, estimate reverberation from the original, and re-apply it. The listener-tested result is that this rendering step improves naturalness. For lectures, (ii) matters more than (i), because NPTEL audio is mostly single-speaker lapel/room mic with little music.

### 6.2 Best methods

| Method | Year / venue | What it does | Evidence | Compute | Availability |
|---|---|---|---|---|---|
| HTDemucs v4 (Rouard, Massa, Défossez) [arXiv 2211.08553](https://arxiv.org/abs/2211.08553) | ICASSP 2023 | Hybrid time/spectral Transformer U-Net | 9.20 dB SDR on MUSDB (with extra data) | medium – 11 GB-OK | MIT |
| BS-RoFormer (Lu et al.) [arXiv 2309.02612](https://arxiv.org/abs/2309.02612) | 2023 (SDX'23) | Band-split RoPE Transformer | 1st place SDX'23 MSS; 9.80 dB avg SDR (small model, no extra data) | medium | community impls |
| Mel-RoFormer (Wang, Lu, Won) [arXiv 2310.01809](https://arxiv.org/abs/2310.01809) | ISMIR 2023 LBD | Mel-scale overlapping bands | vocals 11.21 dB vs 11.02 (BS-RoFormer) | medium | community impls |
| **Cocktail Fork / DnR (Petermann et al.)** [arXiv 2110.09958](https://arxiv.org/abs/2110.09958) | ICASSP 2022 | **Speech / music / effects** three-stem separation + DnR dataset | ~11 dB SI-SDRi per stem (reported) | medium | MERL code + data |
| Bandit / Banquet (Watcharasupat et al.) [arXiv 2309.02539](https://arxiv.org/abs/2309.02539), [arXiv 2408.03588](https://arxiv.org/abs/2408.03588) | IEEE OJSP 2024 / ISMIR 2024 LBD | Cinematic dialogue/music/effects separation (band-split); Banquet adds a singing stem | dialogue stem above the ideal ratio mask on DnR (reported) | medium | code |
| DeepFilterNet 3 (Schröter et al.) [arXiv 2305.08227](https://arxiv.org/abs/2305.08227) | Interspeech 2023 | Real-time full-band speech enhancement | PESQ 3.17 on VB-DEMAND; RTF 0.19 single-thread CPU | **light** | MIT/Apache |
| Blind T60 CNN (Gamper & Tashev) [MSR](https://www.microsoft.com/en-us/research/publication/blind-reverberation-time-estimation-using-a-convolutional-neural-network/) | IWAENC 2018 | T60 regression from noisy reverberant speech | beats prior on ACE corpus | light | paper |
| Attention-based blind room-parameter estimation [arXiv 2402.16003](https://arxiv.org/abs/2402.16003) | 2024 | Transformer regression of room parameters from monaural noisy speech | vs CNN baselines | light | paper |
| **FiNS (Steinmetz, Ithapu, Calamia)** [arXiv 2107.07503](https://arxiv.org/abs/2107.07503) | WASPAA 2021 | **Blind time-domain RIR estimation** from reverberant speech (filtered-noise decoder) | matches T60/DRR; preferred in listening test | light | [project](https://facebookresearch.github.io/FiNS) |
| Visual Acoustic Matching (Chen, Gao, Calamia, Grauman) [arXiv 2202.06875](https://arxiv.org/abs/2202.06875) | CVPR 2022 (oral) | Re-synthesise audio to sound as if it were recorded in the pictured room | beats audio-only matching baselines | medium | code |
| AV-RIR (Ratnarajah et al.) [arXiv 2312.00834](https://arxiv.org/abs/2312.00834) | CVPR 2024 | Audio-visual RIR estimation with dereverberation as auxiliary task | 36–63% gains on acoustic metrics (reported) | medium | code |

### 6.3 Mapping to our paths
- **Path A (Demucs / MDX / RoFormer separation)** matches HTDemucs/BS-/Mel-RoFormer. These are **music** separators. Their "vocals vs rest" split is usable, but the task we actually have is **dialogue/effects separation** (Cocktail Fork, Bandit), and those models are trained on film-style mixes closer to lecture audio.
- **Path B (generative room tone + RT60-matched reverb)** matches blind T60 estimation (Gamper 2018; 2402.16003), and FiNS goes further by estimating the whole RIR, so the dub can be convolved with it in one pass. Visual Acoustic Matching and AV-RIR are the audio-visual SOTA, but they are overkill for static lecture rooms.

### 6.4 Recommendations
1. **Bed extraction:** run a dialogue/effects separator (Bandit/Banquet or the MERL Cocktail-Fork model), or fall back to Mel-RoFormer "instrumental". Then **gate the bed with a VAD on the source speech** and fill speech-occupied regions with looped room tone taken from speech-free gaps. Room tone is stationary, so looping/crossfading beats generative models here (High impact, Low–Med effort, 11 GB-OK).
2. **Acoustic matching:** estimate an RIR with FiNS (or T60 + DRR with a blind estimator, then synthesise an exponentially decaying noise RIR) once per lecture, and convolve the clean TTS with it. Add noise-floor matching (spectral-shape EQ to the source's long-term speech spectrum). Med impact, Low effort, light.
3. **Enhance the reference clips before cloning** (DeepFilterNet 3) so IndicF5/XTTS don't clone the room into the voice and then get reverberated twice (Med, Low, light).
4. **Skip generative ambience models and audio-visual acoustic matching** for NPTEL. Revisit them only for field or lab-demo footage.

### 6.5 Metrics
SI-SDR/SDR of the separated speech and bed on synthetic NPTEL-style mixes (TTS + recorded room tone), **speech-bleed level in the bed** (VAD-detected speech energy, ASR word count on the bed), **T60 / DRR estimation error** (ACE-style), Fréchet Audio Distance between dub and source non-speech regions ([arXiv 1812.08466](https://arxiv.org/abs/1812.08466)), DNSMOS/UTMOS, and an A/B "same room?" listening test (MUSHRA).

---

## Cross-cutting: end-to-end dubbing systems and education-specific work

| System / resource | Relevance |
|---|---|
| **Prakash et al., "Technology Pipeline for Large Scale Cross-Lingual Dubbing of Lecture Videos into Multiple Indian Languages"** [arXiv 2211.01338](https://arxiv.org/abs/2211.01338) (IIT-M / IIT-B / IIIT-H consortium, 2022) | Closest prior work. ASR → disfluency removal → domain-term discovery → MT → chunking by target rhythm → TTS → isochronous lip-sync. 9 languages. **MOS 4.09, lip-sync 3.74 (Hi, Ta), 75% human effort reduction**. Our baseline to beat and cite. |
| Stress transfer on NPTEL (Akarsh et al., IIIT-H) [arXiv 2403.04178](https://arxiv.org/abs/2403.04178) | Only published En→Hi emphasis-transfer study on NPTEL audio (IED-IIITH corpus). |
| Shiksha [arXiv 2412.09025](https://arxiv.org/abs/2412.09025) | NPTEL-mined technical MT corpus and models. Domain data for P1/P2. |
| BhasaAnuvaad / IndicSeamless (Sankar et al.) [ACL 2025.acl-long.1582](https://aclanthology.org/2025.acl-long.1582) | 44k h speech-translation data in 14 Indic languages + IndicSeamless S2TT model. A direct speech→Indic text alternative to ASR+MT; useful as a QE/back-off. |
| IndicST (Krutrim) [HF](https://huggingface.co/datasets/krutrim-ai-labs/IndicST) | Speech-LLM AST dataset (En + 8 Indic). |
| Amazon automatic-dubbing line: Federico 2020 ([arXiv 2001.06785](https://arxiv.org/abs/2001.06785)), Virkar 2022, Brannon 2023 ([arXiv 2212.12137](https://arxiv.org/abs/2212.12137)) | Canonical architecture (length-controlled MT → prosodic alignment → duration-controlled TTS → audio rendering) and the best human-dubbing evidence. |
| IWSLT dubbing tracks ([2023](https://iwslt.org/2023/dubbing), [2024 findings arXiv 2411.05088](https://arxiv.org/abs/2411.05088)) | Shared-task protocol for isochrony evaluation (De→En, En→Zh). |
| Duration-based LLM dubbing (Won et al., EMNLP 2025 demo); SSPO (ACL 2025) | Current LLM-era end-to-end dubbing MT. |
| VoiceCraft-Dub [arXiv 2504.02386](https://arxiv.org/abs/2504.02386); TA-Dubbing benchmark [arXiv 2505.01450](https://arxiv.org/abs/2505.01450) | Lip-synced codec-LM dubbing and film-dubbing benchmarks. Lip-sync is low priority for NPTEL (the speaker is often small or off-screen). |

**Gap statement for our report.** As of November 2026 I found no public benchmark for **educational Indic dubbing** that combines comprehension, terminology, timing and prosody. A small NPTEL Hindi dubbing test set (10–20 clips with human reference dubs or subtitles, a term glossary, emphasis annotations and a quiz per clip) would be a citable contribution. Report: COMET + term accuracy + CMI (P2), duration ratio / PCC / % stretched (P1), speaker SIM + emphasis F1 + MOS (P3), chunk-boundary F1 (P4), OCR read-back CER (P5), and an A/B naturalness test of the audio rendering (P6).

---

## Prioritised roadmap

**Sprint 1 (1–2 weeks, low effort, high impact)**
1. P4: SaT boundary scores + pause-aware DP; sliding-window MT context.
2. P1: phoneme/TTS-duration budget plus k-candidate reranking by *synthesised* duration; speech-rate elasticity ±10% before holds/RIFE.
3. P2: mine the keep/translate lexicon from Shiksha/NPTEL Hindi; add CMI + term accuracy to evaluation.
4. P6: VAD-gated bed + looped room tone; blind T60/RIR → convolve TTS; DeepFilterNet on cloning references.

**Sprint 2 (2–4 weeks, medium effort)**
5. P3: IndicF5 backbone + OpenVoice tone-colour fallback; LLM emphasis projection (StressTransfer recipe) realised via Parler sub-utterance descriptions; EmphAssess-style evaluation.
6. P5: PP-OCRv5 + slide-change gating + LaMa + HarfBuzz/Noto re-render; formula regions untouched.
7. P2: Shiksha-FT IndicTrans2 as an extra candidate; soft glossary constraints in place of hard placeholders for ordinary nouns.

**Sprint 3 (research, higher effort)**
8. P2: learner comprehension A/B study (Hindi-heavy vs Hinglish vs English-heavy).
9. P1: PCC-reward RL / SSPO-style LoRA on a 4B Indic MT model (4-bit, 11 GB borderline).
10. Build and release the NPTEL Indic dubbing mini-benchmark; extend all of the above to Telugu and Odia (IndicF5, Indic Parler-TTS, Mayura, IndicTrans2 and PP-OCRv5 cover the scripts; Noto Sans Telugu/Oriya for rendering).
