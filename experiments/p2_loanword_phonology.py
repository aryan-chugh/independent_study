"""Sounding native, part 2: per-language English loanword pronunciation, from human translators' spellings.

    python experiments/p2_loanword_phonology.py --terms runs/p2_propensity/terms_by_language.json --out runs/p2_loanword

Input: the per-language term renderings mined by ``experiments/p2_term_propensity.py`` (job 76884). For every
term, the most frequent transliterated spelling (share >= ``--min-share``) is taken as the language's spelling
of that English word.

Output:
* ``report.json`` / ``summary.md``: per language, which native consonant renders each English phone; how /æ/,
  /ʌ/ and /ɔ/ are rendered; vowel insertion rates (prothesis, anaptyxis, final vowel); a compact profile vector;
  and whether the profiles group by language family;
* ``pron_lexicon_<lang>.json``: term -> native spelling with its share, for the TTS (read native script instead of
  Latin, so the voice says the term the way speakers of that language do).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from isdub.p2_codemix import loanword_phonology as LP  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--terms", required=True, help="terms_by_language.json from p2_term_propensity.py")
    ap.add_argument("--min-share", type=float, default=0.1)
    ap.add_argument("--out", default="runs/p2_loanword")
    ap.add_argument("--boot", type=int, default=300, help="bootstrap replicates over terms per language")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    import cmudict

    cmu = cmudict.dict()
    with open(args.terms, encoding="utf-8") as f:
        data = json.load(f)
    profiles, all_pairs = {}, {}
    for lang, terms in data.items():
        pairs, lex = [], {}
        for t, e in terms.items():
            tr = [r for r in e.get("renderings", []) if r[3] and r[1] >= args.min_share]
            if tr:
                word, share = tr[0][0], tr[0][1]
                pairs.append((t, word))
                lex[t] = {"spelling": word, "share": share, "keep_rate": e.get("keep_rate")}
        with open(os.path.join(args.out, f"pron_lexicon_{lang}.json"), "w", encoding="utf-8") as f:
            json.dump(lex, f, ensure_ascii=False, indent=1)
        all_pairs[lang] = pairs
        profiles[lang] = LP.adaptation_profile(pairs, lang, cmu)
        print(f"[loan] {lang}: {profiles[lang]['n_pairs_used']} pairs; {profiles[lang]['profile_vector']}", flush=True)
    import numpy as np

    rng = np.random.default_rng(0)
    boot = {}
    for lang, pairs in all_pairs.items():
        reps = []
        for _ in range(args.boot):
            idx = rng.integers(0, len(pairs), len(pairs))
            reps.append(LP.adaptation_profile([pairs[i] for i in idx], lang, cmu)["profile_vector"])
        boot[lang] = {k: [float(np.nanpercentile([r[k] for r in reps], 2.5)), float(np.nanpercentile([r[k] for r in reps], 97.5))]
                      for k in reps[0]}
    report = {"profiles": profiles, "bootstrap_ci": boot, "family_separation": LP.family_separation(profiles)}
    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1, default=float)
    keys = ["retroflex_t_d", "v_as_bh_b", "f_as_ph_p", "z_as_j", "th_as_aspirated", "ae_as_ae", "ae_as_e_ai",
            "final_vowel_rate", "prothesis_rate", "anaptyxis_per_cluster"]
    md = ["# English loanword adaptation profiles (from NPTEL translators' spellings)", "",
          "| lang | pairs | " + " | ".join(keys) + " |", "|---|---|" + "---|" * len(keys)]
    for l, p in profiles.items():
        v = p["profile_vector"]
        md.append(f"| {l} | {p['n_pairs_used']} | " + " | ".join(f"{v.get(k, float('nan')):.2f}" for k in keys) + " |")
    md += ["", "95% bootstrap intervals over terms (resampling each language's term list):", "",
           "| lang | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    for l in profiles:
        ci = report["bootstrap_ci"][l]
        md.append(f"| {l} | " + " | ".join(f"{ci[k][0]:.2f}-{ci[k][1]:.2f}" for k in keys) + " |")
    fs = report["family_separation"]
    md += ["", f"Profile distance within family {fs['mean_within_family']:.2f} vs between {fs['mean_between_family']:.2f} "
           f"(exact permutation p = {fs['perm_p']:.3f} over {fs['n_relabellings']} relabellings)", ""]
    for l, p in profiles.items():
        md.append(f"- **{l}** consonants: " + "; ".join(f"{k}->{v['top'][:3]}" for k, v in p["consonants"].items()))
        md.append(f"  vowels: " + "; ".join(f"{k}->{v['top'][:3]}" for k, v in p["vowels"].items()))
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
