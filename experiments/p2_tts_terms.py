"""P2 follow-up: what does a TTS voice say when a kept English term reaches it in Latin letters?

    python experiments/p2_tts_terms.py --langs hi,bn,mr,gu,ta,te,kn,ml --n 40 --out runs/p2_tts_terms

P2 found that human translators write kept terms in the local script (इनपुट, not "input"), and the translation layer
now does the same. This checks whether that matters for the voice, not only for style. For each language, the
40 most-attested kept terms (keep rate >= 0.5, with a validated native spelling) are synthesised alone by that
language's MMS-TTS voice twice: as the English word in Latin letters, and in its native spelling.

Measured per term: how many characters the voice's tokenizer keeps (MMS drops symbols outside its vocabulary), and
how long the synthesised speech is (frames above -35 dB of the clip peak). A term "vanishes" when less than 0.15 s
of speech comes out.

Declared before the run: H: in most languages, Latin-script terms lose most of their speech (median Latin/native
speech-duration ratio below 0.5), so a kept term must reach the voice in native script.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from isdub.p2_codemix import keep_lexicon as K  # noqa: E402

MMS = {"hi": "hin", "bn": "ben", "mr": "mar", "gu": "guj", "ta": "tam", "te": "tel", "kn": "kan", "ml": "mal"}


def speech_seconds(y: np.ndarray, sr: int, thr_db: float = -35.0, frame: float = 0.02) -> float:
    if len(y) == 0 or np.max(np.abs(y)) < 1e-6:
        return 0.0
    n = int(frame * sr)
    e = np.array([np.sqrt(np.mean(y[i:i + n] ** 2)) for i in range(0, max(1, len(y) - n), n)])
    ref = np.max(np.abs(y))
    return float(np.sum(20 * np.log10(e / ref + 1e-12) > thr_db) * frame)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--langs", default="hi,bn,mr,gu,ta,te,kn,ml")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--out", default="runs/p2_tts_terms")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    import torch
    from transformers import AutoTokenizer, VitsModel

    if os.environ.get("ISDUB_TORCH_THREADS"):
        torch.set_num_threads(int(os.environ["ISDUB_TORCH_THREADS"]))
    report = {"config": vars(args), "langs": {}}
    t0 = time.perf_counter()
    for lang in args.langs.split(","):
        lex = K.load(lang)
        terms = sorted([e for e in lex.values() if e.keep_rate >= K.KEEP_MIN_RATE and e.spelling and " " not in e.term],
                       key=lambda e: -e.decided)[: args.n]
        name = f"facebook/mms-tts-{MMS[lang]}"
        tok = AutoTokenizer.from_pretrained(name)
        model = VitsModel.from_pretrained(name).eval()
        sr = model.config.sampling_rate
        uroman = bool(getattr(tok, "is_uroman", False))
        rows = []
        for e in terms:
            r = {"term": e.term, "spelling": e.spelling, "keep_rate": e.keep_rate}
            for form, text in (("latin", e.term), ("native", e.spelling)):
                ids = tok(text, return_tensors="pt")["input_ids"]
                kept = int((ids != tok.pad_token_id).sum()) if tok.pad_token_id is not None else int(ids.numel())
                if ids.shape[-1] == 0 or kept == 0:
                    secs = 0.0
                else:
                    torch.manual_seed(0)
                    with torch.no_grad():
                        y = model(input_ids=ids).waveform[0].numpy()
                    secs = speech_seconds(y, sr)
                r[f"{form}_tokens"] = kept
                r[f"{form}_speech_s"] = round(secs, 3)
            r["ratio"] = r["latin_speech_s"] / r["native_speech_s"] if r["native_speech_s"] > 0 else float("nan")
            rows.append(r)
        ratios = np.array([r["ratio"] for r in rows if np.isfinite(r["ratio"])])
        L = {"model": name, "uses_uroman": uroman, "n_terms": len(rows),
             "median_latin_over_native": float(np.median(ratios)) if len(ratios) else float("nan"),
             "share_latin_vanishes": float(np.mean([r["latin_speech_s"] < 0.15 for r in rows])),
             "share_native_vanishes": float(np.mean([r["native_speech_s"] < 0.15 for r in rows])),
             "median_latin_tokens": float(np.median([r["latin_tokens"] for r in rows])),
             "median_native_tokens": float(np.median([r["native_tokens"] for r in rows])),
             "rows": rows}
        L["H_latin_loses_most_speech"] = bool(L["median_latin_over_native"] < 0.5)
        report["langs"][lang] = L
        print(f"[p2tts] {lang}: uroman={uroman} median Latin/native speech {L['median_latin_over_native']:.2f}; "
              f"Latin vanishes {L['share_latin_vanishes']:.2f}, native {L['share_native_vanishes']:.2f}; "
              f"tokens {L['median_latin_tokens']:.0f} vs {L['median_native_tokens']:.0f}", flush=True)
        with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=1)
    md = ["# What MMS-TTS says for kept terms: Latin letters vs native spelling", "",
          "| lang | uroman | median Latin/native speech | Latin vanishes | native vanishes | tokens Latin / native |", "|---|---|---|---|---|---|"]
    for l, L in report["langs"].items():
        md.append(f"| {l} | {L['uses_uroman']} | {L['median_latin_over_native']:.2f} | {L['share_latin_vanishes']:.2f} | "
                  f"{L['share_native_vanishes']:.2f} | {L['median_latin_tokens']:.0f} / {L['median_native_tokens']:.0f} |")
    open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"[p2tts] done in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
