# P2: The code-mixing dilemma

**Problem.** If every STEM term is translated into formal Hindi (computer → संगणक, matrix → आव्यूह), students who learned these subjects in English get lost. If nothing is translated, the dub is pointless. The question is which English spans should survive in a Hindi dub, decided automatically for every lecture.

**Framing used here.** Every path reduces to choosing a per-sentence **keep-list** of English spans. One shared enforcement layer (`constrained.py`) then makes any MT backend respect that list, so the paths can be compared on the keep-list decision alone.

## Enforcing a keep-list on any MT system

| method | how | properties |
|---|---|---|
| `mask` (default) | Replace protected spans with sentinels `⟦T1⟧` before MT, then restore the original surface form afterwards. The restore tolerates `[ T1 ]` and similar mangling. If a sentinel is lost, that sentence falls back to `prompt`. | Works with any backend, including Sarvam, which has no instruction channel. Enforcement is near-deterministic. Hindi postpositions attach naturally (`⟦T1⟧ का`). Cf. Dinu et al. 2019, *Training NMT to apply terminology constraints*; placeholder masking is the standard production variant. |
| `prompt` | List the terms in the instruction (current BTP Tier 3). | Compliance is probabilistic, so Tier 4 has something to catch. |
| `none` | Plain code-mixed MT. | Baseline. |
| `inline` | Write each kept term's native spelling (`spellings`) into the English source; translate with no placeholder. Terms without a spelling are masked. | For plain NMT (NLLB, job 87310) keeps 59-88% of terms (mask 94-99%) but costs no chrF; mask costs ml -7.3, kn -4.0, ta -2.5. |
| `auto` | `inline` for Malayalam, Kannada, Tamil; `mask` otherwise (`AUTO_METHOD`). | The per-language rule measured in job 87310 for an NMT backend. |

Term matching (`terms.TermMatcher`) is a greedy longest match over normalised tokens. It ignores case, possessives (`Dijkstra's`), hyphens (`Bellman-Ford`) and plurals (`matrices`). It needs no model and gives the same answer every time.

## Paths as implemented

- **Path A: multi-agent debate** (`path_a_debate.py`). A Translator persona (an Indian professor) and a Student persona (a first-year, English-medium undergraduate). The Student must answer in a fixed JSON schema: `{"approve", "hard_words", "too_english", "comment"}`. The Translator revises until the Student approves or `max_rounds` is reached. The BTP report found three failure modes, and each has a mitigation here:
  - *Persona collapse:* the Student can run on a different model (`--student-llm`) and at a higher temperature (0.7). The run also reports `first_round_approval` to measure collapse.
  - *Latency:* `batch_size=5` debates a paragraph of numbered lines with one critique per round.
  - *Non-determinism:* every round is kept in `DebateTrace`.
- **Path B: POS heuristics** (`path_b_pos.py`).
  - **B1** keeps NOUN/PROPN and noun-modifying ADJ/participles, merging contiguous runs into multiword terms (`symmetric matrix`).
  - **B2** drops spans with English Zipf ≥ τ. This fixes the over-inclusion the BTP report found (`student`, `professor`). Phrases are scored as a whole, so `neural network` survives even though `network` is common.
- **Path C: frequency thresholding** (`path_c_frequency.py`). No new corpus is needed. `wordfreq` already aggregates Wikipedia, subtitles, news and web text in both English and Hindi.
  - The rule: keep the English term if the *formal Hindi rendering* is unfamiliar (Zipf_hi < τ_fam). If no rendering is known, keep it if it is rare in English (Zipf_en < τ_tech).
  - Renderings come from `data/en_hi_lexicon.json`, or from one cached MT call per term.
  - Every decision is logged with its reason.
  - `CorpusFrequency` swaps in counts from your own NPTEL transcripts or Hindi textbooks.
  - `keyness_terms` is a Dunning G² keyness test of the lecture against general English. It deterministically finds the lecture-specific terms that a static threshold misses, and it is a zero-cost alternative to the BTP's Tier-2 LLM call.
- **Hybrid** (`hybrid.py`). This is the BTP four-tier production reference:
  - glossary (`data/glossary.json`, ~370 terms in 4 categories)
  - single-shot LLM term extraction (or `tier2="keyness"`)
  - constrained MT
  - verification flags

## Metrics (`metrics.py`)

- **CMI** (Das & Gambäck 2014): 0 means monolingual, 50 means a balanced mix.
- **term_recall:** gold keep-terms found in Latin script in the output.
- **over_retention:** everyday English words (Zipf ≥ 5) left in English that the gold set does not keep, per output token.
- **duration_ratio:** predicted Hindi speech time ÷ English speech time. This is the P2 → P1 coupling.
- **chrF++** against the reference.
- **flags:** Tier-4 misses.
- **deterministic:** the path is re-run, and the flag says whether the output was identical.
- LLM calls and tokens come from the bench harness.

Gold set: `data/eval_sentences.json`, 26 NPTEL-style sentences across CS, maths, civil, EE and mechanical. Each has a hand-written Hinglish reference and gold keep-terms. Three sentences are deliberately non-technical, to expose over-retention.

## Measured keep lexicon (research result, used by the pipeline and the demo)

The corpus study (`experiments/p2_term_propensity.py`, job 82219; 382k occurrences of 600 terms in 8
languages and 111 courses of human NPTEL translations) found that keeping a term is mostly a property of the
term (variance share 0.49, robust to 0.41 on technical terms only, job 83866), shared across languages (mean
Spearman 0.70), and that kept terms are written in the target script (Latin share of kept 1-8%).

`keep_lexicon.py` turns that into data: `data/keep_lexicon.json` holds, per language, each term's keep rate,
the number of occurrences it rests on (>= 20) and its majority native spelling (from the loanword study,
validated with the study's cross-script skeleton match). `keep_terms(lang)` returns terms kept at >= 0.5;
`spellings(lang)` maps them to native script. `translate_constrained(..., spellings=...)` then writes kept
terms in that spelling (verification accepts either script), and a label made only of kept terms skips the
MT call. Without `spellings` the layer behaves as before (Latin restore), which the BTP comparison uses.
Hindi: 766 terms kept at >= 0.5, 754 with a validated spelling.

## Running

```bash
python experiments/p2_codemix.py --synthetic                       # fake MT + personas, no keys
python experiments/p2_codemix.py --translator sarvam --llm gemini:gemini-2.5-flash
python experiments/p2_codemix.py --translator openai:qwen2.5:7b-instruct --llm openai:qwen2.5:7b-instruct \
       --student-llm gemini:gemini-2.5-flash                       # cross-model debate
python experiments/p2_codemix.py --sentences my_lecture.txt --translator sarvam --llm gemini:gemini-2.5-flash
```

Per-sentence outputs and keep-lists go to `runs/p2/*.jsonl`. The trial table goes to `runs/p2.jsonl`.

## Synthetic smoke run (plumbing check, not a quality result)

The synthetic MT is word-by-word and renders every known technical word in formal Hindi. It obeys prompt constraints for about 85% of terms and always preserves sentinels. The synthetic Student flags formal words with Hindi Zipf < 3.5, at most three per round.

| path | variant | LLM calls | term recall | over-retention | CMI | chrF | flags |
|---|---|---|---|---|---|---|---|
| baseline | MT, no constraints | 26 | 0.00 | 0.003 | 0.3 | 19.5 | – |
| A | debate per sentence | 110 | 0.39 | 0.013 | 21.2 | 40.3 | – (2.1 rounds) |
| A | debate, batch of 5 | 49 | 0.36 | 0.006 | 18.2 | 37.7 | – (3.8 rounds) |
| B | B1 POS | 26 | 0.85 | **0.035** | 39.9 | 50.0 | 0 |
| B | B2 POS + Zipf<4.5 | 26 | 0.64 | 0.003 | 27.5 | 45.4 | 0 |
| C | freq τ_fam=4.5 | 26 | 0.76 | 0.016 | 34.2 | 49.2 | 0 |
| C | freq τ=3.8 + keyness | 26 | 0.68 | 0.016 | 33.0 | 46.9 | 0 |
| hybrid | 4-tier, mask | 27 | **0.90** | 0.003 | 36.9 | **55.6** | 0 |
| hybrid | 4-tier, prompt (BTP today) | 27 | 0.76 | 0.003 | 31.4 | 50.0 | **11** |
| hybrid | 4-tier, keyness instead of LLM | 26 | 0.81 | 0.007 | 36.2 | 51.2 | 0 |

What the smoke run already shows, and what to verify with real models:

- With the same keep-list, masking removes every Tier-4 flag that prompt injection produces (0 vs 11). This is the most actionable finding for the production pipeline. Check it with Sarvam and Gemini.
- The B1 → B2 sweep reproduces the BTP finding: B1 over-includes everyday nouns, and the Zipf filter trades recall against over-retention.
- Keyness can stand in for the Tier-2 LLM call at zero cost, losing a little recall.
- Debate costs about 4× the LLM calls for lower recall, because the Student only flags what it finds hard. Batching halves the calls.

**Caveat.** The glossary and the gold set were written by the same author, so the hybrid's recall is in-sample and optimistic. Before drawing conclusions, evaluate on transcripts from courses the glossary was not written for.

## Limitations and next steps

- Hinglish verbs (`train करना`, `resolve किया`) are kept by none of the selectors. Only debate or the MT's own code-mixed mode produces them.
- Path C judges a term by its formal rendering. Colloquial transliterations (प्रोफ़ेसर) are invisible to it, so `professor` is wrongly kept. A transliteration-aware familiarity lookup is the fix.
- Student studies with real undergraduates should replace the simulated Student, so that over-retention thresholds are calibrated on human judgements.

## Stress testing

`experiments/stress_p2.py` attacks every path with 28 adversarial cases. See [stress_p2.md](stress_p2.md) for the cases, results and the 13 bugs it found and fixed. The enforcement layer (`constrained.py`) now does the following:
- protects inline code, maths and decimals;
- repairs mangled or duplicated placeholders;
- retries a dropped placeholder once before falling back;
- strips MT commentary;
- flags English that comes back untranslated.
