"""Which P7 prosody edit costs SQUIM MOS? One parameter at a time, at each grid value, on a few TTS passages.

    python experiments/p7_quality_sweep.py --lang hi --n 6 --out runs/p7_quality_sweep

P7 v2 lost 0.24 MOS in hi (80516) and the v3 local smoke lost 0.25. Both edits combine seven parameters, so the
cost cannot be attributed from them. This sweep edits one parameter at a time (others neutral) and reports MOS
relative to the WORLD-resynthesised flat passage, plus flat vs the raw MMS output (the vocoder's own cost).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from p7_register_fit import NEUTRAL, PARAMS, apply_edit, prepare  # noqa: E402
from p7_teacher_prosody import MMS, make_passages, shiksha_sentences  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lang", default="hi")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--hub", default="")
    ap.add_argument("--dataset", default="SPRINGLab/shiksha")
    ap.add_argument("--out", default="runs/p7_quality_sweep")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    from p3_emphasis_transfer import MMSTTS, Squim

    if args.hub or args.lang != "hi":
        sents = shiksha_sentences([MMS[args.lang]], args.dataset, args.hub or os.path.join(args.out, "hub"), 60, 6, 22, 0)[MMS[args.lang]]
    else:  # no Hub access needed for the local check
        sents = ["यह एक परीक्षण वाक्य है जिसमें कई शब्द हैं ।", "हम आज गणित के एक नए विषय पर बात करेंगे ।",
                 "इस समीकरण को ध्यान से देखिए और सोचिए कि इसका हल क्या होगा ।", "पहले हम परिभाषा लिखते हैं और फिर एक उदाहरण लेते हैं ।",
                 "अब इस परिणाम का उपयोग करके हम अगला चरण निकाल सकते हैं ।", "यह विचार बहुत सरल है लेकिन इसका प्रभाव गहरा है ।"] * 30
        np.random.default_rng(3).shuffle(sents)
    tts, squim = MMSTTS(MMS[args.lang]), Squim()
    rows = []
    for pi, text in enumerate(make_passages(sents, args.n, (40, 64))[: args.n]):
        y0, spans, words = tts(text, seed=pi)
        P = prepare(y0, spans, words, text)
        flat = apply_edit(P, NEUTRAL, 1000 + pi)[0].astype(np.float32)
        raw = np.asarray(y0, np.float32)
        m_flat = squim(flat, flat)["mos"]
        rows.append({"passage": pi, "param": "vocoder", "value": "raw_mms", "d_mos": float(squim(raw, flat)["mos"] - m_flat)})
        for p, (neu, grid, _) in PARAMS.items():
            for v in grid:
                if v == neu:
                    continue
                y = apply_edit(P, dict(NEUTRAL, **{p: v}), 1000 + pi)[0].astype(np.float32)
                rows.append({"passage": pi, "param": p, "value": v, "d_mos": float(squim(y, flat)["mos"] - m_flat)})
        print(f"[p7q] passage {pi} done", flush=True)
    out = {}
    for r in rows:
        out.setdefault(r["param"], {}).setdefault(str(r["value"]), []).append(r["d_mos"])
    summ = {p: {v: [round(float(np.mean(d)), 3), round(float(np.std(d) / np.sqrt(len(d))), 3)] for v, d in vs.items()} for p, vs in out.items()}
    json.dump({"rows": rows, "summary": summ}, open(os.path.join(args.out, "quality_sweep.json"), "w"), indent=1)
    for p, vs in summ.items():
        print(f"{p:8s} " + "  ".join(f"{v}:{m:+.2f}" for v, (m, _) in vs.items()))


if __name__ == "__main__":
    main()
