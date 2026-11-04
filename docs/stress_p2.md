# P2 stress suite: breaking the code-mixing paths

`experiments/stress_p2.py` runs every P2 path (none, B1, B2, C, C+keyness, the
static glossary, the BTP hybrid with LLM or keyness Tier 2, and the Path A
debate) over 28 adversarial cases from `isdub/stress/p2_cases.py`. It writes
`runs/stress_p2.jsonl` and `runs/stress_p2/summary.md`: a table per case plus a
failure analysis listing every (case, path) outside the thresholds.

```bash
python experiments/stress_p2.py                  # offline: fake MT + scripted personas
python experiments/stress_p2.py --quick
python experiments/stress_p2.py --translator hf:Qwen/Qwen3-8B@4bit --llm hf:Qwen/Qwen3-8B@4bit   # on ADA
```

## Cases

| group | cases | what it attacks |
|---|---|---|
| policy (11) | acronyms, morphology (plurals, possessives, hyphens), polysemy-everyday, polysemy-technical, named algorithms, code identifiers, units/numbers, accented Latin, Hindi/Hinglish input, an 80-word sentence, empty input | which spans each path decides to keep in English |
| adversarial MT (12) | drop, flaky drop, duplicate, reorder, `[T1]`, `⟦T 1⟧`, bare `T1`, `<T1>`, full-width digits, `टी1`, English echoed back, chat commentary | enforcement (masking) and Tier-4 detection |
| debate (5) | student never approves, malformed JSON, comma strings instead of lists, translator ignores feedback, empty revision | Path A control flow |

Gold labels are hand-written surfaces: `keep` must survive in Latin script, and
`translate` lists everyday-sense words that a good policy must leave to the MT,
such as "the tree near the **bus** stop". Two kinds of metric are kept apart:

* **Policy metrics** are MT-independent. `policy_recall` is the share of gold spans fully covered by the keep-list. `policy_false_keep` is the share of everyday-sense words the path protected.
* **Output metrics** are measured on what the MT returned. `out_term_recall`, `numbers_preserved`, `sentinel_recovery`, retries and fallbacks belong here, along with Tier-4 `flag_precision` and `flag_recall` against an independent oracle (`truth_problems`). Tier-4 is judged only on what the path itself protected; policy misses are scored once, in the policy cases.

## Results (offline run, fake MT)

Policy cases, mean over 11 cases:

| path | policy recall | false keeps | output term recall |
|---|---|---|---|
| B1 POS | 0.98 | 0.08 | 0.98 |
| B2 POS + Zipf < 4.5 | 0.93 | 0.01 | 0.95 |
| C frequency (τ 3.8) | 0.84 | 0.03 | 0.86 |
| C + G² keyness | 0.92 | 0.05 | 0.95 |
| static glossary (Tier 1) | 0.71 | 0.01 | 0.92 |
| hybrid, LLM Tier 2 | 0.76 | 0.05 | 0.98 |
| hybrid, keyness Tier 2 | 0.88 | 0.01 | 0.96 |
| A debate (no hard constraints) | – | – | 0.81 |

Adversarial MT, summed over 12 cases × 5 sentences:
* **Corrupted placeholders:** with masking, every corruption is repaired in place with no extra MT call. That covers re-bracketing, spacing, bare `T1`, full-width digits and `टी1`.
* **Dropped placeholders:** a flaky drop is fixed by one retry. A persistent drop falls back to prompt-listed constraints.
* **Duplicated placeholders:** removed and logged, not flagged.
* **Echoed English:** retried once, then flagged `untranslated`.
* **Tier-4 accuracy:** flag precision and recall are 1.0 on every path, so every remaining bad output is flagged.
* **Prompt-only enforcement:** with no masking, the POS paths leave 27 bad outputs, against 17 with masking.

## What broke, and what was fixed

These were real bugs, found by the suite, fixed in `isdub/p2_codemix`, and covered by
`tests/test_stress_p2.py`:

1. `normalize_token` stripped the final *s* of singulars, giving bias→"bia" and lens→"len". So "biases" never matched "bias", and the same went for buses, viruses and aliases.
2. Hyphenated and closed compounds did not match: "eigen-values" ≠ "eigenvalue".
3. Accented Latin words split in two (Schrödinger, Fréchet, Poincaré), and Path C dropped them as candidates.
4. Unmasking could not recover `T1`, `<T1>`, `(T1)`, `【T1】`, full-width digits or `टी1`. Each of these silently triggered a full fallback.
5. A duplicated placeholder put the term into the dub twice, with no error.
6. A single dropped placeholder sent the whole sentence to the weaker prompt method. There was no retry.
7. English echoed back by the MT passed Tier 4, which is the BTP's "silently dubbing the English text" failure. A lone danda (`।`) also counted as a translation.
8. Chat commentary ("Here is the translation: … Note: …") went straight into the dub script.
9. Empty or whitespace input still cost an MT call.
10. Inline code and maths (`x_i`, `numpy.array`, `O(n log n)`, `10^-3`, `kN/m`) were unprotected on every path, and decimals came back as `3।14`.
11. Path B split hyphenated words ("eigen-values" → "eigen", "values"), so the hyphen was translated away. It also kept Devanagari words as "English" terms in Hinglish input.
12. Path C proposed Devanagari spans and symbols (`^`) as keep-terms.
13. Path A iterated a comma-string `hard_words` character by character. It also kept revising after an unparseable critique, after a disapproval that listed no problems, and after an unchanged or empty revision. `stop_reason` now records why each debate ended.

## Remaining weaknesses (genuine, not fixed)

* **B1 over-keeps everyday nouns** (false keeps 0.88 on `polysemy-everyday`). B2's frequency filter is the fix the IS document asked for, and it works (0.01).
* **The static glossary has no context.** It keeps "stack" in "stack the chairs", and it misses terms that aren't in the list: FFT, accented names, and *data bus* / *mean* / *mode* in their technical sense.
* **The hybrid's Tier-2 extraction** inherits the extractor's recall: the scripted extractor misses every fifth term. The deterministic keyness variant beats it offline. This needs a real LLM on ADA to settle.
* **Path A has no hard constraints.** Terms, code and decimals survive only if the personas cooperate (output recall 0.81).
* **Path C under-keeps polysemous technical words** (policy recall 0.36 on `polysemy-technical`): "mean", "mode" and "moment" all have familiar Hindi equivalents.
