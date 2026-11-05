# SOTA P7: Regional prosody ("how speakers of each language sound") for Indic dubbing

Scope: support a training-free layer that makes machine-dubbed NPTEL lectures (English to Hindi, Telugu, Odia now; Bengali and others next) sound native to regional audiences.
Compiled: 2026-11-05. Dataset and model facts were checked against the Hugging Face API and official pages on that date. Anything not checked is labelled.

## 0. How to read this document

Evidence grades used throughout:

- **A**: I opened the abstract or page of a peer-reviewed venue paper and the claim is in it.
- **B**: I opened it, but it is a preprint, poster, slide deck or documentation page.
- **C**: I only saw a search-result snippet or a bibliography entry (secondary). Bibliographic details were cross-checked in at least one index, but I did not read the claim in the source. Treat as a lead, not a fact.

Three things to keep in mind from the start:

1. The phonetics literature on these languages is thin and partly contradictory. There is no published, verified, per-language table of rhythm metrics for Hindi, Telugu, Odia and Bengali under one protocol. I did not find one and I do not invent one.
2. Nothing I found validates "regional prosody transfer" for dubbing as a method. The pipeline proposed in Section 6 is a set of hypotheses that are cheap to test, not an established recipe.
3. Several of the newest sources (2026 arXiv) are single-group preprints. They are flagged B.

---

## 1. Phonetics and phonology of intonation and rhythm

### 1.1 The framework dispute: "phrase languages" vs "pitch-accent-like"

Most Indic intonation work uses the autosegmental-metrical (AM) framework (L and H tones, pitch accents marked `*`, boundary tones marked `%` or `-`). The central, contested question is whether Indic languages have pitch accents tied to stressed syllables, or only repetitive rises tied to phrase edges.

- **Phrase-language view.** Féry (2010), "Indian languages as intonational 'phrase languages'", in Hasnain & Chaudhury (eds.), *Problematizing Language Studies* (Festschrift for R. Agnihotri), Aakar, pp. 288-312. It proposes one model for four South Asian languages (Hindi, Bengali, Tamil, Malayalam): repetitive rising contours aligned to phrase edges and no effect of prominence (no pitch accents). Grade C for the claim (bibliography confirmed in Khan's poster reference list; content as paraphrased in Khan's poster, below).
- **Challenge.** Khan (2019), poster "InTraSAL: an intonational model for South Asian languages", ICPhS satellite workshop, 4 Aug 2019 ([PDF](https://www.reed.edu/linguistics/khan/assets/Khan2019-InTraSAL.pdf), grade B, I read the poster image). Khan reports from North Wind passage recordings that in some languages a low target marks the stressed syllable (Urdu, Hindi), in Sindhi it is the H target, and concludes "these sound like pitch accents, contra Féry". A later talk, [Khan (2024), "Intonation in a linguistic area", Univ. of Washington](https://www.reed.edu/linguistics/khan/assets/Khan2024-UW.pdf) (grade B, slides, I read the first pages only), argues the area's intonation is more complex than previously thought and that no lexical stress is "an oversimplification".

Conclusion for engineering: treat "no pitch accent, just phrase-edge rises" as a useful default model but not as settled fact. Do not build a system whose correctness depends on it.

### 1.2 Per-language summary

| Language | Best-supported description | Evidence | What is contested or missing |
|---|---|---|---|
| **Hindi** | Phrase-level rising contours: a low accent (L*) with a high boundary tone (H-) at phonological-phrase edge; focus realised mainly as post-focal pitch-range compression, not as raising the focused word; strict downstep across constituents. 20 speakers, 1,200 utterances. | A: [Patil et al. 2008, *J. South Asian Linguistics* 1](https://ojs.ub.uni-konstanz.de/jsal/index.php/jsal/article/view/3) | Whether L* marks stress (Khan) or only phrase edges (Féry). Stress placement rules in the literature disagree and are weight-based ([Roy 2017 review, arXiv:1705.03247](https://arxiv.org/abs/1705.03247), B). The review also notes declination in declaratives, rising contour in questions, and pitch reset at major syntactic boundaries (C, from search summary of the review). |
| **Bengali** | Two descriptions from two dialects. Kolkata: default L* with high boundary tones, two phrasing levels (P-phrase, I-phrase) ([Hayes & Lahiri 1991, NLLT 9:47-96](https://www.doi.org/10.1007/BF00133326), C; [PDF](https://www.brucehayes.org/papers/HayesAndLahiri1991Bengali.pdf)). Bangladeshi Standard Bengali (Dhaka-based): Khan's B-ToBI with three levels (IP, ip, AP) ([Khan 2014 in Jun (ed.), *Prosodic Typology II*, OUP, pp. 81-117](https://ouci.dntb.gov.ua/works/4ELwoRz7); [Khan 2010 JIPA 40(2):221-225](https://www.reed.edu/linguistics/khan/assets/Khan2019-InTraSAL.pdf) cited in poster refs), C. | Hayes & Lahiri and Khan differ on phrasing depth and on whether the OCP constrains tone sequences (C, search summary). Part of this may be dialect rather than disagreement; that was not verified. Poster counts: L* 47, L*H 15 (Khan 2019, B). |
| **Telugu** | Almost no AM literature found. The only systematic data point is Khan's poster: mostly L*H accentual phrases (44 L*H vs 9 L*), and an apparent effect of vowel length on where the added H lands. A phrase-break prediction study exists ([Krishna & Murthy, Interspeech 2004](https://www.isca-archive.org/interspeech_2004/krishna04_interspeech.html), C). | B | No published ToBI-style inventory located. Small passage-reading corpus behind the poster. |
| **Odia** | **No peer-reviewed intonation or rhythm study found.** Closest: a prosodically annotated Bengali and Odia speech corpus described by Kumar, Rao & Pati (ICSDA 2013, DOI 10.1109/ICSDA.2013.6709901, C), labelled for syllable duration, phrase intonation and breaks. Odia is absent from Khan's language list. | C | Any Odia claim here would be inference from Bengali (see 1.4). I leave it as a gap. |
| **Tamil** | Fall-rise-fall on each content word except the last in a phrase; the rise is either a trailing tone of L*H or a boundary tone, status unresolved; declarative-final stretch flat or gently declining (L%); two phrasing levels (AP, IP). Keane 2004 *JIPA* 34(1):111-116; Keane 2014 in *Prosodic Typology II*. Content from [Keane 2007 handout](https://linguistics.ucla.edu/people/jun/Workshop2007ICPhS/Papers/Keane_handout.pdf) and abstract (C). | C | Rise = tone of the accent or boundary tone? Poster counts L*H 47, L* 28. |
| **Kannada, Malayalam** | Khan's poster shows Kannada L*H 51 of 56 and Malayalam L* 33 / L*H 21; both marked "work in progress". Khan notes most Dravidian languages in the sample prefer L*H over plain L*. | B | Not peer-reviewed; small samples. |
| **Marathi, Gujarati** | In Khan's later corpus, "work in progress" (2019 poster). Nothing else verified. | B | Gap. |
| **Punjabi** | Has lexical tone. Evans, Yeh & Kulkarni report tone is clearest on stressed syllables (a substantial F0 fall) and may be falling, high or absent elsewhere (DOI 10.1111/1467-968x.12135, C). Studies disagree on the number of tones and cues (C). | C | Do not flatten or reshape F0 aggressively for Punjabi dubbing. |
| **Assamese** | L* dominant in Khan's poster (70 of 76). Rhythm: see 1.3. | B | |

Khan's poster summary table (counts of accentual-phrase tone patterns; indicative only, single analyst, read passages, column semantics inferred from the figure):

| Language | L* | L*H | LH* | HL* | H* |
|---|---|---|---|---|---|
| Assamese | 70 | 5 | 0 | 0 | 1 |
| Bengali | 47 | 15 | 1 | 0 | 2 |
| Hindi | 89 | 0 | 0 | 1 | 0 |
| Kannada | 0 | 51 | 0 | 0 | 5 |
| Malayalam | 33 | 21 | 0 | 0 | 2 |
| Telugu | 9 | 44 | 0 | 0 | 0 |
| Tamil | 28 | 47 | 0 | 0 | 0 |

Source: [Khan 2019 poster](https://www.reed.edu/linguistics/khan/assets/Khan2019-InTraSAL.pdf). The poster's own takeaways: repetitive L-to-H rises are the shared base; stress can attract the target away from the phrase edge in some languages; simpler accentual phrases as one moves north and east; earlier H alignment moving north and west; H* is largely absent in the area. A plain reading for dubbing: Hindi sounds "L*-dominant" and Telugu/Tamil/Kannada "rise-dominant" in this sample. That is a hint worth testing in a listening experiment, not a rule.

### 1.3 Rhythm: "syllable-timed" labels versus measurement

- The traditional label for Indic languages is "syllable-timed". Measured evidence is sparse and uneven.
- Metrics and caveats (standard definitions): %V (share of vocalic duration), ΔC and ΔV (SD of consonantal and vocalic interval durations), nPVI-V (normalised pairwise variability of successive vocalic intervals, Grabe & Low 2002, *Papers in Laboratory Phonology 7*, pp. 515-546, C), and VarcoV/VarcoC (SD divided by mean). ΔC and ΔV depend strongly on speaking rate, while %V and nPVI-V are the least rate-sensitive; this was also the finding in the Assamese study below.
- **Assamese (A).** [Dihingia & Sarmah, Speech Prosody 2020, pp. 561-565](https://gauhati.ac.in/?p=20264): five regions in three dialect areas; Assamese metrics resemble mora-timed Japanese; regions differ significantly in rhythm and rate; quadratic discriminant analysis classified region at only about 42 percent. Message: rhythm metrics carry weak regional signal, even within a language.
- **Bengali (C).** Taghva & Chaudhuri (2024, *Estudios de Fonética Experimental* 33:169-190, [DOI 10.1344/efe-2024-33-169-190](https://revistes.ub.edu/index.php/experimentalphonetics/article/view/47697)) compared Bengali L1 with English L2 and reported %V as the best L1/L2 discriminator.
- **Rhythm formants (B).** [Gogoi et al., arXiv:2410.05724](https://arxiv.org/abs/2410.05724) (submitted to ICASSP 2025) classify Bengali, Kannada, Malayalam, Marathi and Tamil with frequency-domain rhythm cues; best combined accuracy 69.2 percent over five classes. Rhythm carries some language information but is not decisive.
- **No verified nPVI-V, %V or ΔC values for Hindi, Telugu or Odia** were located. I looked specifically. Recompute them on your own matched data (Section 6).
- **Hindi vowel-duration caveat (B).** The Roy review reports an experiment finding no significant vowel-duration difference between stressed and unstressed syllables, which weakens any expectation of strong stress-driven duration contrast. Hindi schwa deletion is a major source of TTS error and must be fixed at the text/phoneme level, not by prosody tricks ([Narasimhan, Sproat & Kiraz 2004](https://forms.mpi.nl/node/48164), C).

### 1.4 Length contrasts, declination, speaking rate

- **Vowel and consonant length.** Khan's poster hints at a vowel-length effect on H placement in Telugu (B). Lexical vowel/consonant length contrasts exist in several of these languages and are widely described, but I did not retrieve a verified source for Odia or Bengali length merger; one general overview snippet claims that short and long vowels have merged in the Eastern Indo-Aryan languages (Bengali, Odia, Assamese). That source was not peer-reviewed, so grade C-, and I do not rely on it. Practical implication: when time-stretching, never uniformly stretch short and long vowels or geminates; use a forced alignment and stretch pauses and vowels in a segment-aware way.
- **Declination.** Hindi: declarative F0 declination with reset at major boundaries and strict downstep across constituents (A for downstep, Patil et al.; B for the rest, Roy). Bengali, Telugu, Odia: no verified quantitative declination data. Do not hard-code slopes.
- **Speaking rate norms.** I found no verified cross-Indic syllable-rate norms. The best-known cross-language read-speech rate studies (Pellegrino et al.) were not confirmed to include these languages. As a replacement I computed rough proxies from the FLEURS transcript tables (own measurement, read speech, utterance durations include leading and trailing silence and pauses):

| Lang (FLEURS config) | Hours (all splits) | Words/s | Non-space chars/s | Letters/s (Unicode L*) |
|---|---|---|---|---|
| Hindi hi_in | 8.7 | 2.13 | 8.61 | 5.18 |
| Gujarati gu_in | 13.1 | 1.96 | 9.72 | 5.82 |
| Punjabi pa_in | 9.0 | 2.02 | 8.40 | 4.95 |
| Odia or_in | 7.6 | 1.63 | 9.52 | 5.84 |
| Bengali bn_in | 15.6 | 1.45 | 8.13 | 4.95 |
| Assamese as_in | 15.6 | 1.40 | 7.77 | 4.88 |
| Marathi mr_in | 17.4 | 1.38 | 8.17 | 4.88 |
| Telugu te_in | 10.3 | 1.31 | 8.75 | 4.94 |
| Tamil ta_in | 12.1 | 1.23 | 9.84 | 5.77 |
| Kannada kn_in | 12.8 | 1.20 | 8.95 | 5.31 |
| Malayalam ml_in | 15.7 | 1.13 | 9.97 | 5.85 |
| English en_us | 10.3 | 2.08 | 10.26 | 10.13 |

Words/s mostly reflects how agglutinative a language is (Dravidian words are long). Characters/s across scripts is not comparable (conjuncts, matras). Use these numbers only to confirm sanity and for same-language comparison, for example "Telugu TTS output is X percent faster than FLEURS Telugu readers". They say nothing about articulation rate because pauses are included. Source tables: [FLEURS TSVs](https://huggingface.co/datasets/google/fleurs/tree/main/data).

### 1.5 Code-mixed English terms and Indian English

- **Code-switching prosody (A).** [Rao et al., Interspeech 2018](https://www.isca-archive.org/interspeech_2018/rao18_interspeech.html): in Hindi-English code-switched speeches by one speaker, pitch, intensity and syllable-duration cues differ significantly between Hindi and English segments, which the authors link to more careful articulation of the embedded English. One speaker; do not generalise.
- **Indian English intonation by L1 (A).** [Maxwell & Payne, Speech Prosody 2018](https://www.isca-archive.org/speechprosody_2018/maxwell18_speechprosody.html): Hindi and Bengali L1 speakers used L*+H in nuclear and prenuclear positions; Telugu and Tamil L1 speakers used more H* on nuclear accents; Tamil H peaks earlier; large within-speaker variation. [Maxwell, Payne & Billington, Interspeech 2018](https://www.isca-archive.org/interspeech_2018/maxwell18_interspeech.html): L1 influence on F0 level (median, max) was weak and speaker-dominated; pitch span and dynamism differed significantly between L1 and English for Bengali and Telugu speakers, not shown for Hindi and Tamil.
- Engineering consequence: absolute F0 level should be speaker-normalised and not "regionalised"; pitch span and accent shape are the better candidates for regional adjustment. English STEM terms in dubbed output are probably best treated as Indian-English-like and nativised, not as British/American.
- I found no study measuring the intonation of English loanwords inside Telugu, Odia or Bengali matrix sentences.

---

## 2. Dialect and regional variation within a language

| Language | Known prosodic facts | Resources that expose regional labels | Evidence |
|---|---|---|---|
| **Bengali** | Kolkata (Hayes & Lahiri) and Bangladeshi Standard (Khan) are described under different phrasing analyses (C). Sylheti has lexical tone, with two versus three tones disputed: [Gope & Mahanta 2014 (TAL)](https://www.isca-archive.org/tal_2014/gope14_tal.html) two-way contrast; a 2021 follow-up argues three-way (C). | [OpenSLR SLR37](https://www.openslr.org/37/): Google multi-speaker TTS data, Bangladesh Bengali (bn_bd, 586 MB) and Indian Bengali (bn_in, 416 MB), same protocol, CC BY-SA 4.0. [Vaani](https://huggingface.co/datasets/ARTPARK-IISc/Vaani) has `Bengali` and `Sylheti` configs with district labels (West Bengal districts include Kolkata, Malda, Darjeeling, Purulia, Jhargram); India only, no Bangladesh. [RegSpeech12 (arXiv:2510.24096)](https://arxiv.org/abs/2510.24096): Bangladeshi regional spontaneous speech, "released for public use" but I could not confirm host, size or licence. Ben-10 (arXiv:2510.23252) has been **withdrawn**; do not use. | B/C |
| **Odia** | **No prosodic description found.** Dialect areas (Sambalpuri, Ganjami, coastal/standard) are described phonetically in Wikipedia-level sources only. | [OpenSLR SLR103](https://www.openslr.org/103/) (MUCS 2021, read speech, 8 kHz): Odia text collected in four districts with dialect labels: Sambalpur (North Western), Mayurbhanj (North Eastern), Puri (Central and Standard), Koraput (Southern); 94.54 h train / 5.49 h test. Vaani Odisha has only four districts (Khordha, Sambalpur, Malkangiri, Nuapada) and `Odia`, `Sambalpuri`, `Desia` configs. IndicVoices has `district`/`state` columns. | B for resources; gap for prosody |
| **Telugu** | No AM-level regional description found. Computational work only: dialect ID with spectral and prosodic features (Shivaprasad & Sadanandam 2021, C); dialect-mismatch language models degrade ASR ([Yadavalli et al., NAACL SRW 2022](https://preview.aclanthology.org/setup/2022.naacl-srw.36), C); an Amrita INDICON 2022 dialect set with 9 speakers (C). | Vaani: Telangana (Adilabad, Hyderabad, Karimnagar, Komaram Bheem, Mahabubabad, Nalgonda) and Andhra Pradesh (Anantapur, Annamayya, Chittoor, Guntur, Krishna, Manyam, Sri Satya Sai, Srikakulam, Visakhapatnam), `Telugu` config. IndicVoices district labels. | B |
| **Hindi** | Small-corpus, mostly read-speech studies (2010-2016) of Khari Boli, Bhojpuri, Haryanvi, Bagheli report formant, F0 and duration differences and some dialect-ID (C, snippets). Indian-English pitch accent differs by L1 (A, above). | [Lahaja](https://huggingface.co/datasets/ai4bharat/Lahaja): 12.5 h multi-accent Hindi ASR benchmark, MIT, gated (auto-approve). Vaani Hindi-belt configs (Bhojpuri, Awadhi, Haryanvi, Bundeli, Khariboli, Magahi, Maithili and others) with district labels. | B |
| **Assamese** | Regional rhythm and rate differences exist but are only weakly classifiable (A, Dihingia & Sarmah). | Vaani Assam/Tripura districts. | A/B |

Bottom line: within-language prosodic descriptions at the dialect level do not exist for Odia or Telugu in any source I could verify. If the product promises "coastal Odia" or "Telangana Telugu", the only defensible basis is a statistical profile you compute yourself from district-labelled corpora (Vaani, IndicVoices) and validate with listeners from those regions. Also note the dialect label of a district in Vaani/IndicVoices is a place label, not a verified dialect label.

---

## 3. Datasets (checked 2026-11-05 on the Hugging Face API and official pages)

Gating note: "gated: auto" on Hugging Face means you must log in, accept the conditions and share contact details; approval is automatic. It is not manual review. Every ai4bharat/ARTPARK set below showed `gated: auto`.

Script-loader note: `datasets` 4.x (4.5.0 here) cannot run dataset scripts. Sets that ship Parquet load normally with `load_dataset(name, config)`. `openslr/openslr` ships `openslr.py` and fails; use the OpenSLR URLs directly, or the Hub's auto-converted Parquet branch `refs/convert/parquet` (its tree lists SLR32...SLR74 folders; I did not test loading). I did not download audio from any dataset; the loading statements below come from the Hub metadata (configs, file lists), not from a successful load.

| Dataset | Size | Licence | Gating | Access path | Use for this project |
|---|---|---|---|---|---|
| [google/fleurs](https://huggingface.co/datasets/google/fleurs) | read, n-way parallel sentences; per-language examples (train/val/test): bn_in 3,006/402/920; hi_in 2,120/239/418; or_in 1,081/392/883; te_in 2,302/311/472; ta_in 2,367/377/591; kn_in 2,283/368/838; ml_in 3,043/418/958; mr_in 3,269/443/1,015; gu_in 3,145/432/1,000; pa_in 1,923/251/574; as_in 2,812/418/984; ~2-4 GB per language | CC-BY-4.0 | not gated | `load_dataset("google/fleurs","bn_in")`; Parquet under `parquet-data/<cfg>`; no script file in repo. Raw `data/<cfg>/audio/*.tar.gz` and TSVs also present. | Best ungated cross-language baseline for prosody profiles. Same sentences across languages, which helps compare. Read Wikipedia-style text, many speakers. 16 kHz. |
| [Common Voice](https://huggingface.co/datasets/mozilla-foundation/common_voice_17_0) | n/a | n/a | n/a | **Not on the Hub any more.** Repo description: from October 2025 datasets are exclusively on Mozilla Data Collective (account and terms required). Hub repo has only README. Per-language hours and licence (historically CC0) should be checked on MDC; I could not confirm. | Treat as unavailable for scripted pipelines until verified. |
| [OpenSLR](https://www.openslr.org/) SLR63 ml, SLR64 mr, SLR65 ta, SLR66 te, SLR78 gu, SLR79 kn | each ~0.5-1 GB per speaker-gender archive | CC BY-SA 4.0 (Google, He et al., LREC 2020, [ACL Anthology 2020.lrec-1.800](https://www.aclweb.org/anthology/2020.lrec-1.800)) | none | direct download | Clean, short, studio-ish read sentences; Telugu SLR66 (te_in male and female, ~500 MB each) is the only ungated Telugu TTS-quality set. ShareAlike clause matters for derived releases. |
| OpenSLR SLR37 | bn_bd 586 MB, bn_in 416 MB | CC BY-SA 4.0 | none | direct | Same-protocol Bangladesh vs India Bengali, the cleanest ungated dialect contrast I found. |
| OpenSLR SLR53 | Bengali ASR, ~196K utterances | CC BY-SA 4.0 | none | direct (several ~0.9 GB zips) | Large read Bengali; ASR style, variable quality. |
| OpenSLR SLR103/104 (MUCS 2021) | Hindi 95 h, Marathi 94 h, Odia 94.5 h train (+ test); SLR104 Hindi-English and Bengali-English code-switched | SLR104: CC BY-SA 4.0. SLR103: licence links to an MSR Open Data licence page (non-standard; read it) | none | direct | Only open Odia read set with dialect-district provenance and the only open code-switched Bengali/Hindi. **8 kHz audio**, so poor for fine prosody or TTS reference. |
| IndicTTS (IIT Madras) | studio, ~10 h-scale per speaker, male and female mono + Indian English, 13 languages in the older release, a 22-language effort in [arXiv:2410.14197](https://arxiv.org/abs/2410.14197) | CC BY 4.0 per the paper and AIKosh listings; the IITM site binds a separate "License for Use of Indic TTS" | request by email | [IITM page](https://www.iitm.ac.in/donlab/indictts/database). Third-party un-gated mirrors on the Hub: SPRINGLab/IndicTTS-Hindi, IndicTTS_Telugu, IndicTTS_Bengali, IndicTTS_Odia (card licence field empty; provenance of mirrors not verified) | Highest-quality native reference clips; "prosodically rich" text per authors. Check licence before using mirrors commercially. |
| [ai4bharat/Shrutilipi](https://huggingface.co/datasets/ai4bharat/Shrutilipi) | >6,400 h, 12+ languages (config list includes bengali, hindi, odia, telugu) | CC-BY-4.0 (card; underlying text not owned by AI4Bharat) | auto | Parquet, config per language | All India Radio news: formal read register. Good for "newsreader" targets, bad proxy for lecture speech. |
| [ai4bharat/Kathbath](https://huggingface.co/datasets/ai4bharat/Kathbath) (IndicSUPERB, [arXiv:2208.11761](https://arxiv.org/abs/2208.11761)) | 1,684 h, 12 languages, 1,218 contributors, 203 districts | CC-BY-4.0 | auto | Parquet; columns fname, text, audio_filepath, lang, duration, gender, speaker_id (no district column on the Hub) | Read speech with many speakers. `ai4bharat/IndicSUPERB` is not a repo on the Hub; use Kathbath. |
| [ai4bharat/IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) ([arXiv:2403.01926](https://arxiv.org/abs/2403.01926)) | Hub card (updated Dec 2025): 23.7K h total, 11.2K h transcribed, 22 languages, 51K speakers, read 8%, extempore 76%, conversational 15%. The arXiv v1 said 7,348 h; the sizes conflict because the corpus has grown. | CC-BY-4.0 | auto | Parquet; columns include scenario, gender, age_group, area, district, state, occupation | Most natural speech and the best regional labels (district/state). Extempore speech is closest to lecture delivery. |
| [ai4bharat/indicvoices_r](https://huggingface.co/datasets/ai4bharat/indicvoices_r) ([arXiv:2409.05356](https://arxiv.org/abs/2409.05356), NeurIPS D&B 2024) | 1,704 h, 10,496 speakers, 22 languages, denoised/enhanced from IndicVoices | CC-BY-4.0 | auto | Parquet; has `utterance_pitch_mean`, `utterance_pitch_std`, `speaking_rate`, `snr`, `c50`, `district`, `state` | Pre-computed pitch and rate columns make it the cheapest source of per-language, per-district prosody statistics. Enhancement may alter prosody slightly (not checked). |
| [ai4bharat/Rasa](https://huggingface.co/datasets/ai4bharat/Rasa) ([arXiv:2407.14056](https://arxiv.org/abs/2407.14056), Interspeech 2024) | Expressive TTS; paper covers Assamese, Bengali, Tamil, 10 h neutral + 1-3 h per Ekman emotion; Hub shows configs for many more languages | CC-BY-4.0 | auto | Parquet; `style` column | Expressive references; not lecture register. |
| [ARTPARK-IISc/Vaani](https://huggingface.co/datasets/ARTPARK-IISc/Vaani) ([arXiv:2603.28714](https://arxiv.org/abs/2603.28714)) | ~31,278 h audio, 165 districts, 105 languages/dialects, ~2,122 h transcribed; 106 configs | CC-BY-4.0 | auto | Parquet; `load_dataset("ARTPARK-IISc/Vaani","Telugu",streaming=True)`; columns include language, state, district, pincode, isTranscriptionAvailable, speakerID | Only district-level source; spontaneous image-description speech recorded on phones in uncontrolled conditions; most is untranscribed. Quality varies. |
| [ai4bharat/NPTEL](https://huggingface.co/datasets/ai4bharat/NPTEL) (BhasaAnuvaad, [arXiv:2411.04699](https://arxiv.org/abs/2411.04699), ACL 2025) | English-to-Indic speech-translation pairs from NPTEL; 10 language tags (as, bn, gu, hi, kn, ml, mr, ta, te, en) | CC-BY-4.0 | auto | Parquet, `En-Indic` config | Same domain as this project (English side). Indic side is translated text, not necessarily Indic speech; check what audio each direction contains. |
| [ai4bharat/Svarah](https://huggingface.co/datasets/ai4bharat/Svarah) ([arXiv:2305.15760](https://arxiv.org/abs/2305.15760)) | 9.6 h Indian-accented English, 117 speakers, 65 districts | CC-BY-4.0 (reported on page) | auto | Parquet | Reference for Indian-accented English terms. |
| [ai4bharat/Lahaja](https://huggingface.co/datasets/ai4bharat/Lahaja) | 12.5 h, Hindi from varied accent backgrounds | MIT | auto | Parquet | Hindi regional accent evaluation. |
| LDC-IL Odia Sentence Aligned Speech Corpus | 69 h, 450 speakers (listing) | unverified | unverified | [data.ldcil.org](https://data.ldcil.org/odia-sentence-aligned-corpus) | Possible Odia read-speech source; terms not checked. |

**Prosody-annotated Indic corpora.** I found no openly downloadable ToBI-style annotated Indic corpus. Leads, none verified as downloadable: the Bengali/Odia prosodically rich corpus (Kumar, Rao & Pati 2013); SIToBI / AutoProsody, a tool that auto-produces syllable-level pitch contour labels and break indices for Tamil, Hindi and Indian English ([arXiv:2502.09661](https://arxiv.org/abs/2502.09661), B); Khan's North Wind annotations (not released as far as I could see). In practice, derive "annotations" yourself (Section 6).

---

## 4. Training-free and light-touch methods

### 4.1 Signal-processing F0 and duration manipulation

- **WORLD** decomposes speech into F0, spectral envelope and aperiodicity, allowing independent F0 and time-axis edits and re-synthesis ([Morise, Yokomori & Ozawa 2016, IEICE Trans. Inf. Syst. E99-D(7):1877-1884, DOI 10.1587/transinf.2015EDP7457](https://global.ieice.org/en_transactions/information/10.1587/transinf.2015EDP7457/_p), A-). Python wrapper `pyworld`.
- **(TD-)PSOLA**: pitch-synchronous overlap-add modification of F0 and duration ([Moulines & Charpentier 1990, *Speech Communication* 9(5-6):453-467](https://researchportal.ip-paris.fr/en/publications/pitch-synchronous-waveform-processing-techniques-for-text-to-spee/), bibliography verified). Implemented in Praat; `parselmouth` exposes it ([Jadoul, Thompson & de Boer 2018, *J. Phonetics* 71:1-15](https://parselmouth.readthedocs.io/)).
- **pYIN** F0 estimator ([Mauch & Dixon, ICASSP 2014](https://qmro.qmul.ac.uk/xmlui/handle/123456789/6040)); `librosa.pyin` implements it.
- Known limitation (general practice, not from a verified source here): large F0 or time scaling creates artefacts; modest edits sound clean. The thresholds in Section 6 are starting guesses to be set by listening, not literature values.

### 4.2 Intonation models usable for rule-based contour generation

| Model | Idea | Reference |
|---|---|---|
| Fujisaki command-response | log F0 = baseline + phrase component + accent component | [Fujisaki & Hirose 1984, J. Acoust. Soc. Japan (E) 5(4):233-242](https://www.jstage.jst.go.jp/article/ast1980/5/4/5_4_233/_article) (abstract A) |
| Tilt | events (accents, boundary tones) with amplitude, duration and tilt parameters | [Taylor 2000, *JASA* 107(3):1697-1714, DOI 10.1121/1.428453](https://era.ed.ac.uk/items/a52984ad-9dc0-420a-9006-32597d278a65) |
| PENTA | articulatory target approximation with pitch targets, range, strength, duration | [Xu 2005, "Speech melody as articulatorily implemented communicative functions", *Speech Communication* 46:220-251](https://www.homepages.ucl.ac.uk/~uclyyix/PENTAtrainer/documentations/documentations/penta.html) |
| AM/ToBI-style | L/H targets on accentual and intonation phrases | Bengali: Hayes & Lahiri 1991, Khan's B-ToBI; South Asia: InTraSAL; Tamil: Keane; Hindi: Patil et al. 2008 (Section 1) |
| SIToBI | automatic syllable-level contour and break labels | [arXiv:2502.09661](https://arxiv.org/abs/2502.09661) |

No Indic-specific Fujisaki/Tilt/PENTA parameter sets were found. If you build "accentual-phrase rise" templates (a rise per word-sized group, final low or flat, declarative), you are implementing the Féry/Khan descriptions, which are exactly the contested ones. Keep any such template parametric and small.

### 4.3 Cross-lingual prosody transfer and dubbing

- **Speech-to-speech translation with expressivity.** Seamless ([arXiv:2312.05187](https://arxiv.org/abs/2312.05187), B) includes SeamlessExpressive, which preserves vocal style plus speech rate and pauses. I did not verify its language coverage for Indic languages; check before depending on it.
- **Isochrony-based dubbing.** Amazon's line: prosodic alignment by speaking-rate match and plausible pause placement (Federico, Virkar et al., ICASSP 2021, and Tam et al., Interspeech 2022 on isochrony-aware MT: seen only in search snippets, C; [Virkar et al., Interspeech 2022, "Prosodic alignment for off-screen automatic dubbing", arXiv:2204.02530](https://arxiv.org/abs/2204.02530): listing only, B). Relevant idea for lectures: no lip-sync constraint, so segment-level duration budgeting is enough.
- **Lecture dubbing into Indian languages.** [Prakash et al., Interspeech 2023 / arXiv:2211.01338](https://arxiv.org/abs/2211.01338) (IIT Madras with IIIT-H and IIT Bombay): ASR, MT, FastSpeech2 TTS and lip-sync on NPTEL lectures into 9 languages; MOS 4.09 and lip-sync 3.74 on Hindi and Tamil on two courses; challenge listed: length differences between language families and the speaker's rhythm in extempore speech. This is the closest prior art; it does not report regional-prosody adaptation.

### 4.4 Reference-audio prompting in zero-shot TTS and what leaks

- **F5-TTS** ([arXiv:2410.06885](https://arxiv.org/abs/2410.06885)): non-autoregressive flow-matching TTS; weights on the Hub listed as `cc-by-nc-4.0`.
- **IndicF5** (AI4Bharat, MIT licence on the card): three inputs are text, a reference prompt audio, and the reference transcript; per the model card the prompt guides prosody and speaker characteristics. No paper; suggested citation is the GitHub repo.
- **XTTS** ([Casanova et al., Interspeech 2024, arXiv:2406.04904](https://arxiv.org/abs/2406.04904)): 6-second cloning, cross-lingual cloning claimed.
- **Accent leakage evidence (B, preprints, none on Indic languages):**
  - [Accent Analogy Guidance, arXiv:2609.29123](https://arxiv.org/abs/2609.29123) (Sept 2026, submitted to ICASSP 2027): in cross-lingual zero-shot TTS "the accent of the reference leaks into the target speech"; training-free sampler term; tested on OmniVoice, MaskGCT, CosyVoice 2, F5-TTS; abstract does not discuss prosody separately.
  - [Phrase-Localized Language-Contrastive Guidance, arXiv:2609.01016](https://arxiv.org/abs/2609.01016) (EMNLP 2026 Main): training-free per-phrase language guidance for code-switching TTS; foreign phrases otherwise get the primary language's accent. Relevant to English terms in Indic matrix sentences.
  - What I could not find: a measured study of XTTS accent leakage; a measured study of how much prosody (as opposed to accent/timbre) transfers from an F5-TTS or IndicF5 reference; any such study on Telugu, Odia or Bengali.
- **Indic Parler-TTS** (Apache-2.0, gated auto): natural-language descriptions control speaker (named voices), pitch (low/moderate/high), speaking rate, expressivity (monotone to expressive), emotion and recording conditions ([model card](https://huggingface.co/ai4bharat/indic-parler-tts); [Rasmalai, Interspeech 2025, arXiv:2505.18609](https://arxiv.org/abs/2505.18609)). Per my read of the paper's HTML, accent and intonation controllability is **not evaluated**; reported attribute accuracies are for pitch mean/std (86-97%), speaking rate (97%), SNR, C50, PESQ. Do not assume "describe a Telangana accent" works.
- **Voice conversion / timbre.** OpenVoice ([arXiv:2312.01479](https://arxiv.org/abs/2312.01479), MIT): the abstract states granular control over emotion, accent, rhythm, pauses and intonation, with voice styles not directly copied from the reference speaker, and a separate tone-colour (timbre) converter described as cross-lingual. OpenVoice V2 natively supports English, Spanish, French, Chinese, Japanese and Korean, so there is no Indic base TTS; the timbre converter is the useful part, applied to Indic TTS output. Whether it preserves Indic prosody and intelligibility must be tested (not in any source I found).

### 4.5 Accent conversion

Accent-conversion research targets foreign-accented to native speech. Papers surfaced in search (not opened, so C): AccentBox (arXiv:2409.09098), Convert and Speak (arXiv:2408.10096), FAC-FACodec (arXiv:2510.10785, said to preserve prosody and timing). All are trained systems; none is verified for Indic languages. A "ground-truth-free" evaluation comparison reports no method wins on all metrics (arXiv:2309.02133, C). Treat accent conversion as a fallback, not a training-free option.

### 4.6 Evaluating "nativeness"

- **Subjective.** Refined XAB accent-similarity test with listener screening and fewer listeners needed ([Zhong et al., Interspeech 2025, arXiv:2505.14410](https://arxiv.org/abs/2505.14410), A-). Objective counterparts there are segmental (vowel-formant distances, phonetic posteriorgram distances) and the paper warns WER is a poor accent metric for under-represented accents.
- **Per-dimension Indic accent benchmark.** [PSP, arXiv:2604.25476](https://arxiv.org/abs/2604.25476) (single author, preprint, April 2026): Hindi, Telugu, Tamil; six dimensions including retroflex collapse, aspiration, vowel-length fidelity, Fréchet audio distance, and "prosodic signature divergence" from 500-clip native prosodic feature matrices. Reported retroflex collapse of about 1% for Hindi, 40% for Telugu and 68% for Tamil across systems, and rankings that diverge from WER rankings; MOS correlation deferred to v2. Useful as a design pattern (distance to native distribution), not as validated ground truth.
- **L1-ID and accent classifiers.** Evidence is old and small: NISP L1 identification (five Indian languages, 345 speakers; ViT work cited in a 2023 chapter, C), CNN spectrogram accent work (C). No verified accent-ID model for Bengali/Odia/Telugu spoken in those languages. You can build one cheaply from IndicVoices-R or Kathbath language labels, but language-ID is not nativeness.

---

## 5. Indic TTS and voice systems relevant here

All checks via the Hugging Face API, model cards or vendor docs on 2026-11-05.

| System | Bengali | Odia | Telugu | Hindi | Licence | Prompt / prosody control | Gating | Comment |
|---|---|---|---|---|---|---|---|---|
| [IndicF5](https://huggingface.co/ai4bharat/IndicF5) | yes | yes | yes | yes | MIT (card); trained on ~1,417 h of Rasa, IndicTTS, LIMMITS, IndicVoices-R | Reference audio + reference text; 24 kHz output | auto | 11 languages (as, bn, gu, hi, kn, ml, mr, or, pa, ta, te). Card forbids cloning without permission. The card says a newer "Indic-Speak" model (22 languages) is available; I could not corroborate that elsewhere, so treat it as unverified. |
| [Indic Parler-TTS](https://huggingface.co/ai4bharat/indic-parler-tts) | yes (Arjun, Aditi recommended) | yes (Manas, Debjani) | yes (Prakash, Lalitha) | yes (Rohit, Divya) | Apache-2.0; training data subset of 1,806 h (GLOBE, IndicTTS, LIMMITS, Rasa) | Text descriptions: pitch, rate, expressivity, emotion, noise, voice quality | auto | 69 named speakers; emotion officially in 10 languages. No timbre cloning. Hub downloads high (143K). |
| AI4Bharat FastPitch + HiFi-GAN ([Kumar et al., ICASSP 2023, arXiv:2211.09536](https://arxiv.org/abs/2211.09536)) | yes (13 languages in total, not listed on page) | not confirmed | not confirmed | not confirmed | models released on Bhashini; licence not stated on the page | single-speaker style, no reference prompting | n/a | Baseline architecture. |
| [facebook/mms-tts-ben, -ory, -tel, -hin](https://huggingface.co/facebook/mms-tts-ben) ([MMS, arXiv:2305.13516](https://arxiv.org/abs/2305.13516)) | yes | yes (`ory`) | yes | yes | CC-BY-NC-4.0 | VITS, one voice per language, no reference | none | Non-commercial. Output prosody tends to be neutral (my expectation, not measured). |
| [coqui/XTTS-v2](https://huggingface.co/coqui/XTTS-v2) | **no** | **no** | **no** | yes (17 languages total) | Coqui Public Model License (read the text; generally treated as non-commercial) | 6-second reference | none | Not usable for Bengali, Odia, Telugu. |
| [OpenVoice V2](https://huggingface.co/myshell-ai/OpenVoiceV2) | no | no | no | no | MIT (card says free for commercial use) | tone-colour conversion from a reference | none | Timbre converter only for Indic; native languages are en, es, fr, zh, ja, ko. |
| F5-TTS base ([SWivid/F5-TTS](https://huggingface.co/SWivid/F5-TTS)) | no | no | no | no | weights CC-BY-NC-4.0 (Hub metadata) | reference audio | none | Non-Indic base; IndicF5 is the Indic-trained relative. |
| [Sarvam Bulbul](https://docs.sarvam.ai/api-reference-docs/text-to-speech/convert) (API) | bn-IN | od-IN | te-IN | hi-IN | commercial API terms | `pace` 0.5-2.0 (v3 and v4-flash); `pitch` only in the legacy v2 (-0.75 to 0.75); speaker names; code-mixed text supported | API key | No reference-audio prompting on this docs page; docs say nothing about dubbing. A recent third-party benchmark (PSP, B) evaluates Bulbul; see 4.6. |
| Indic speech translation ([ai4bharat/indic-seamless](https://huggingface.co/ai4bharat/indic-seamless)) | yes | no (as, bn, gu, hi, ta, te, ur, kn, ml, mr, sd, ne listed) | yes | yes | CC-BY-NC-4.0 | n/a (ASR/ST, not TTS) | auto | Part of the BhasaAnuvaad work (ACL 2025). |
| IIT Madras lecture dubbing pipeline (Prakash et al. 2023) | n/a | n/a | n/a | yes | research | FastSpeech2 TTS; 9 languages | n/a | Closest prior art for this exact use case. |

---

## 6. Ranked recommendation list

All of these are untested on this project's data. "Expected value" is my judgement.

### 6.1 Ranked pipelines

1. **Build per-language, per-register native prosody profiles (no synthesis involved).** Highest value, no risk, and it is the base for everything else. Sources: IndicVoices-R (pitch and rate columns already computed; extempore subset for lecture register), Kathbath/FLEURS/SLR66 as read-speech controls, Shrutilipi as formal-news control, Vaani/IndicVoices district labels for regional splits. Compute the features in 6.2 for each (language, gender, register, optionally state/district) and store percentiles, not means.
2. **Native-reference retrieval for IndicF5 (and an A/B against Indic Parler-TTS description control).** Pick reference clips from native corpora matching the target segment on gender, rate, pitch span, clip length (reasonably short, clean) and register (extempore, not news) instead of using the lecturer's English audio or one fixed Indic clip. Rationale: the reference is the only documented prosody lever on IndicF5 and the leakage literature shows references carry accent. Rationale is inferential; no Indic leakage study exists. Risks: reference noise or emotion leaking in; reference text mismatch; voice-cloning terms.
3. **Segment-level duration budgeting and pause policy.** Set the target speech rate from the language profile (articulation rate, not total rate), place pauses at clause and phrase boundaries with the profile's pause-duration distribution, and fit each segment to the source lecturer's time slot by choosing among TTS rate controls (Parler description, Bulbul `pace`) before any post-hoc time-stretch. Use a forced alignment so long vowels, geminates and pauses are scaled differently. Post-hoc WORLD/PSOLA stretch only inside a small window (suggested start: within roughly 10-15% of natural; tune by listening).
4. **Small speaker-normalised F0 adjustments.** Convert F0 to semitones relative to the speaker median. Adjust pitch span (e.g. the 5th-95th percentile range) toward the language-register profile and optionally add or relax declination; leave absolute pitch level alone (Maxwell et al.: level is speaker-dominated, span differs). Suggested ceiling: change of a couple of semitones in span and nothing at phrase-final contours until A/B tests show benefit. Skip entirely for Punjabi (tone).
5. **Timbre restoration with OpenVoice-style tone-colour conversion as the last step**, after prosody is set by steps 2-4. Check that it does not flatten the F0 span or alter rate (compute the same features before and after). If it does, drop it or apply it at lower strength.
6. **Code-mixed English terms.** Decide per term: (a) nativised pronunciation through the Indic TTS (default; matches Indian speakers and keeps rhythm), or (b) English pronunciation in the matrix language. Keep the chosen policy consistent across a lecture. If the TTS has code-switch leakage issues, the Phrase-Localized Language-Contrastive Guidance idea is sampler-level and needs model access; IndicF5 is open, so it is feasible in principle but not tested.
7. **Template contours (Fujisaki/accentual-phrase rises).** Lowest priority. They hard-code the contested Féry/Khan descriptions and risk caricature. Only try after steps 1-4 are validated, and only for one language.

### 6.2 Features and metrics to compute (CPU, per utterance or phrase)

- **F0:** `pyworld.harvest` + `stonemask` at 5-10 ms hop, or `librosa.pyin` with `fmin ~ 60-65 Hz`, `fmax ~ 400-500 Hz`, `sr=16000`, frame 1024-2048. Convert to semitones: `12*log2(f0/median_f0_speaker)`. Report median, 5th/95th percentile span, SD, mean absolute frame-to-frame change (pitch dynamism), and phrase-level linear slope (declination).
- **Phrase-final behaviour:** mean slope over the final ~150-250 ms of each phrase (rise/fall/flat counts); first-H/last-L position relative to the phrase.
- **Rate and pauses:** from forced-aligned phones (e.g. MMS alignment or any CTC aligner on Indic ASR output): articulation rate (phones/s excluding pauses), speech rate including pauses, pause rate per 10 s, pause duration distribution, share of pauses at punctuation or syntactic boundaries.
- **Rhythm:** with vowel/consonant intervals from alignment: %V, ΔC, ΔV, nPVI-V = 100/(m-1) × Σ |d_k − d_{k+1}| / ((d_k + d_{k+1})/2), VarcoV = 100 × SD/mean (definitions from the rhythm literature; see Grabe & Low and Dihingia & Sarmah). Because rate affects ΔC/ΔV strongly, prefer %V, nPVI-V and Varco measures for comparison, as Dihingia & Sarmah found.
- **Length:** vowel-duration histogram and long/short and geminate ratios per language.
- **Distances to profile:** per-feature quantile position (z or percentile) of the synthetic utterance within the native distribution for the matching (language, gender, register); Wasserstein or KS distance on semitone F0 and on log-duration distributions; optionally an embedding-based "prosodic signature" distance in the spirit of PSP (central matrix of per-clip feature vectors vs native 500-clip matrix). Do not fold everything into one number.
- **Sanity gates:** WER of an Indic ASR on the output (intelligibility); speaker similarity before/after VC; duration-fit error versus source segment time slot.

### 6.3 Minimal listening-test protocol

Goal: decide whether a modification helps native listeners without hurting intelligibility.

1. **Listeners:** at least 12-20 native speakers per language, recruited from the target region (screen by state/district and mother tongue), with a headphone check. Pilot first to estimate variance. For dialect claims (e.g. coastal vs Telangana Telugu), report results per listener region.
2. **Stimuli:** about 20 sentence-length segments per language drawn from real NPTEL translations, including technical terms and some code-mixed items. Conditions: C0 baseline (default TTS or fixed reference), C1 retrieved native reference, C2 = C1 + duration/pause policy, C3 = C2 + F0 span adjustment, C4 = C3 + VC, plus a deliberately over-modified anchor (exaggerated rate or F0 span) and a natural-recording reference.
3. **Tasks:** (a) XAB or AB preference "which sounds more like a native speaker from your region", following the refined XAB design of Zhong et al.; (b) naturalness MOS or MUSHRA-style rating; (c) intelligibility check by typing a short dictation or answering a one-line comprehension question on technical terms; (d) optional free-text "what sounded off".
4. **Controls:** randomise order and left/right, include attention-check trials, no more than about 30-40 minutes per listener.
5. **Analysis:** mixed-effects logistic regression for preferences and cumulative-link models for ratings, with listener and item random effects; report confidence intervals and per-language results; require no intelligibility loss relative to C0 before accepting any condition.
6. **Pairing with objective metrics:** check whether the distance-to-profile metrics from 6.2 predict listener preference. If they do not, discard them as proxies.

### 6.4 Risks and mitigations

- **Over-modification hurts intelligibility and naturalness.** Keep edits small, gate on ASR WER and listeners, and always ship the unmodified output as a fallback.
- **Stereotyping.** Phrases like "Hindi sounds L*-dominant, Telugu sounds sing-song" come from small, partly contested descriptions. The poster-level counts (Section 1) are from short read passages and one analyst. Prefer the data-driven profiles, avoid caricature contours, and test with local listeners.
- **Corpus-register mismatch.** FLEURS, Kathbath, IndicTTS, SLR sets and Shrutilipi are read; IndicVoices extempore and Vaani picture description are spontaneous but not lecture-like. Lecture delivery (technical terms, planned but extempore speech) has no dedicated Indic corpus I could verify; the NPTEL set in BhasaAnuvaad has English lecture audio but its Indic side should be checked. Weight profiles accordingly and re-measure on a small hand-checked lecture sample.
- **Dialect labels are weak.** District in Vaani or IndicVoices is a recording location, not a dialect annotation; speakers may be migrants or non-native. Use only as soft grouping.
- **Evidence gaps.** Odia and Telugu intonation have no peer-reviewed AM descriptions that I could find; rhythm numbers for these languages are unmeasured in my sources. Everything for them in the pipeline is empirical, not literature-backed.
- **Licensing for commercial use.** Safe-looking: Indic Parler-TTS (Apache-2.0), IndicF5 (MIT per card; check training-data terms), OpenVoice (MIT), FLEURS (CC-BY-4.0), AI4Bharat sets (CC-BY-4.0). Restricted: MMS-TTS (CC-BY-NC-4.0), F5-TTS base weights (CC-BY-NC-4.0), XTTS-v2 (Coqui Public Model License), indic-seamless (CC-BY-NC-4.0). Share-alike: OpenSLR sets (CC BY-SA 4.0) can force the same licence on derived data. MUCS SLR103 has its own licence page. Common Voice terms must be read on Mozilla Data Collective. All gated sets need per-user acceptance of conditions, and IndicF5's card prohibits cloning voices without permission, which matters when cloning NPTEL lecturers.
- **Consent and misuse.** Voice conversion of real lecturers needs their consent. Not a technical issue but a launch blocker.
- **Preprint fragility.** Many 2026 sources (PSP, accent guidance, language-contrastive guidance, Vaani paper v3) are preprints; re-check when versions change. Ben-10 was already withdrawn.

---

## 7. What I looked for and could not verify (left out on purpose)

- A verified table of nPVI-V, %V, ΔC for Hindi, Telugu, Odia, Bengali under one protocol: not found. Grabe & Low (2002) inclusion of Tamil was not confirmed; only later use (Keane 2006) appeared in a snippet.
- Odia and Telugu AM/ToBI descriptions: not found. Gujarati, Marathi: only Khan's work-in-progress poster. Hindi/Bengali/Telugu Fujisaki/Tilt parameter sets: not found.
- Cross-Indic syllable-rate norms: not found; the FLEURS proxies in 1.4 are my own and crude.
- Quantified accent or prosody leakage for XTTS, F5-TTS, IndicF5 on Indic languages: not found.
- "Indic-Speak" (22 languages): named on the IndicF5 card per my fetch; no independent page found.
- Common Voice per-language Indic hours and current licence on Mozilla Data Collective: not checked.
- SeamlessExpressive Indic language coverage: not checked.
- IndicTTS HF mirrors' licence and provenance: not verified.
- Hayes & Lahiri, Khan 2014, Keane 2004/2014, Féry 2010, Gope & Mahanta, Krishna & Murthy, Evans et al.: claims taken from search-result summaries or reference lists (grade C). Read the primary texts before quoting specifics.
- The Khan 2024 slide deck: only the first eight pages (framing slides) were read.

---

## 8. Source index (links used)

Phonetics: [Patil et al. 2008](https://ojs.ub.uni-konstanz.de/jsal/index.php/jsal/article/view/3); [Roy 2017](https://arxiv.org/abs/1705.03247); [Hayes & Lahiri 1991 PDF](https://www.brucehayes.org/papers/HayesAndLahiri1991Bengali.pdf); [Khan 2019 poster](https://www.reed.edu/linguistics/khan/assets/Khan2019-InTraSAL.pdf); [Khan 2024 slides](https://www.reed.edu/linguistics/khan/assets/Khan2024-UW.pdf); [Khan 2014 entry](https://ouci.dntb.gov.ua/works/4ELwoRz7); [Keane 2007 handout](https://linguistics.ucla.edu/people/jun/Workshop2007ICPhS/Papers/Keane_handout.pdf); [Krishna & Murthy 2004](https://www.isca-archive.org/interspeech_2004/krishna04_interspeech.html); [Dihingia & Sarmah 2020](https://gauhati.ac.in/?p=20264); [Taghva & Chaudhuri 2024](https://revistes.ub.edu/index.php/experimentalphonetics/article/view/47697); [Gogoi et al. 2024](https://arxiv.org/abs/2410.05724); [Maxwell & Payne 2018](https://www.isca-archive.org/speechprosody_2018/maxwell18_speechprosody.html); [Maxwell, Payne & Billington 2018](https://www.isca-archive.org/interspeech_2018/maxwell18_interspeech.html); [Rao et al. 2018](https://www.isca-archive.org/interspeech_2018/rao18_interspeech.html); [Gope & Mahanta 2014](https://www.isca-archive.org/tal_2014/gope14_tal.html).

Datasets: [FLEURS](https://huggingface.co/datasets/google/fleurs); [OpenSLR SLR37](https://www.openslr.org/37/), [SLR63](https://www.openslr.org/63/), [SLR66](https://www.openslr.org/66/), [SLR103](https://www.openslr.org/103/), [SLR104](https://www.openslr.org/104/); [Common Voice (HF notice)](https://huggingface.co/datasets/mozilla-foundation/common_voice_17_0); [IndicTTS](https://www.iitm.ac.in/donlab/indictts/database) and [paper](https://arxiv.org/abs/2410.14197); [Shrutilipi](https://huggingface.co/datasets/ai4bharat/Shrutilipi); [Kathbath](https://huggingface.co/datasets/ai4bharat/Kathbath); [IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices); [IndicVoices-R](https://huggingface.co/datasets/ai4bharat/indicvoices_r); [Rasa](https://huggingface.co/datasets/ai4bharat/Rasa); [Vaani](https://huggingface.co/datasets/ARTPARK-IISc/Vaani) and [paper](https://arxiv.org/abs/2603.28714); [NPTEL/BhasaAnuvaad](https://huggingface.co/datasets/ai4bharat/NPTEL); [Svarah](https://huggingface.co/datasets/ai4bharat/Svarah); [Lahaja](https://huggingface.co/datasets/ai4bharat/Lahaja); [RegSpeech12](https://arxiv.org/abs/2510.24096).

Methods and systems: [WORLD](https://global.ieice.org/en_transactions/information/10.1587/transinf.2015EDP7457/_p); [Moulines & Charpentier](https://researchportal.ip-paris.fr/en/publications/pitch-synchronous-waveform-processing-techniques-for-text-to-spee/); [Parselmouth](https://parselmouth.readthedocs.io/); [pYIN](https://qmro.qmul.ac.uk/xmlui/handle/123456789/6040); [Fujisaki & Hirose](https://www.jstage.jst.go.jp/article/ast1980/5/4/5_4_233/_article); [Tilt](https://era.ed.ac.uk/items/a52984ad-9dc0-420a-9006-32597d278a65); [PENTA](https://www.homepages.ucl.ac.uk/~uclyyix/PENTAtrainer/documentations/documentations/penta.html); [AutoProsody/SIToBI](https://arxiv.org/abs/2502.09661); [Seamless](https://arxiv.org/abs/2312.05187); [Virkar et al.](https://arxiv.org/abs/2204.02530); [Prakash et al. dubbing](https://arxiv.org/abs/2211.01338); [F5-TTS](https://arxiv.org/abs/2410.06885); [XTTS](https://arxiv.org/abs/2406.04904); [OpenVoice](https://arxiv.org/abs/2312.01479); [MMS](https://arxiv.org/abs/2305.13516); [Rasmalai/Indic Parler-TTS](https://arxiv.org/abs/2505.18609); [IndicF5](https://huggingface.co/ai4bharat/IndicF5); [Indic Parler-TTS](https://huggingface.co/ai4bharat/indic-parler-tts); [XTTS-v2](https://huggingface.co/coqui/XTTS-v2); [OpenVoice V2](https://huggingface.co/myshell-ai/OpenVoiceV2); [Sarvam TTS docs](https://docs.sarvam.ai/api-reference-docs/text-to-speech/convert); [Accent Analogy Guidance](https://arxiv.org/abs/2609.29123); [Language-Contrastive Guidance](https://arxiv.org/abs/2609.01016); [Zhong et al. XAB](https://arxiv.org/abs/2505.14410); [PSP](https://arxiv.org/abs/2604.25476).
