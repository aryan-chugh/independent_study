"""P7 failure analysis from the v3 report (job 82603); no new run, no models.

    python experiments/p7_failure_analysis.py results/82603/p7_register_fit/report.json

Why the prosody edit fails where it fails. Per language:
* fit transfer: distance to lecture feature medians improves on DEV lectures (fitting) vs on TEST lectures (held out);
* headroom: how far flat TTS starts from the held-out teachers;
* detector validity (CV AUC);
* quality: MOS change of the full edit, the half edit and the random-direction edit, against the fitted tempo;
* the half-strength edit as an operating point (H6, declared before the full run: half > flat and MOS non-inferior).
With 8 languages these are descriptive patterns, not tests across languages.
"""
from __future__ import annotations

import json
import os
import sys


def main(path: str) -> dict:
    r = json.load(open(path, encoding="utf-8"))
    out = {}
    for lang, L in r["langs"].items():
        f = L["fit"]["teacher"]
        dist = L["distance"]
        det = L["detectors"]["summary"]
        t = det["tests"]
        q = L["quality"]
        th = L["theta_teacher"]
        out[lang] = {
            "set": "confirmatory" if lang in r["language_sets"]["confirmatory"] else "exploratory",
            "fit_gain_dev": round(f["path"][0]["D"] - f["D_dev"], 3),
            "fit_gain_test": round(dist["flat"]["to_lecture"] - dist["teacher"]["to_lecture"], 3),
            "headroom_flat_to_teachers": round(dist["flat"]["to_lecture"], 3),
            "detector_auc": round(det["validity"]["cv_auc"], 3),
            "teacher_vs_flat_gap_closed": round(t["teacher_vs_flat"]["gap_closed"], 2),
            "teacher_vs_readfit_logit": round(t["teacher_vs_readfit"]["mean"], 2),
            "tempo": th["tempo"],
            "mos_teacher": [round(x, 3) for x in q["teacher_minus_flat_mos"]],
            "mos_half": [round(x, 3) for x in q["half_minus_flat_mos"]],
            "mos_randdir": round(q["randdir"]["mos"] - q["flat"]["mos"], 3),
            "half_vs_flat_logit": round(t["half_vs_flat"]["mean"], 2),
            "half_p_holm": t["half_vs_flat"].get("p_holm", t["half_vs_flat"]["p"]),
            "half_mos_noninferior": bool(q["half_non_inferior"]),
        }
    md = ["# P7 failure analysis (from 82603)", "",
          "| lang | fit gain DEV | fit gain TEST | headroom | detector AUC | teacher-readfit | tempo | MOS full / half / random | half > flat (p) | half quality OK |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for l, a in out.items():
        md.append(f"| {l} | {a['fit_gain_dev']:+.2f} | {a['fit_gain_test']:+.2f} | {a['headroom_flat_to_teachers']:.2f} | {a['detector_auc']:.2f} | "
                  f"{a['teacher_vs_readfit_logit']:+.2f} | {a['tempo']} | {a['mos_teacher'][0]:+.2f} / {a['mos_half'][0]:+.2f} / {a['mos_randdir']:+.2f} | "
                  f"{a['half_vs_flat_logit']:+.2f} ({a['half_p_holm']:.1e}) | {a['half_mos_noninferior']} |")
    md += ["", "Readings:",
           "- Null languages (ta, kn) are the only ones whose fitted edit moves *away* from held-out teachers although it "
           "improves on the fitting lectures: the edit overfits 6 lectures per language.",
           "- Kannada also has the least headroom (flat TTS already closest to teachers) and the weakest valid detector.",
           "- The quality failures (te, bn) are the two edits that slow speech by 25% (tempo 1.25); even the random edit "
           "costs these two voices quality, so the voices are fragile under WORLD resynthesis.",
           "- Non-specific gains (te, ml): the read-fitted control scores higher than the teacher edit; te starts farthest "
           "from teachers (headroom 0.89), so any move off flat TTS looks less like TTS to the detector.",
           "- The half-strength edit is quality non-inferior in 8/8 languages and still raises P(teacher) in 6/8 "
           "(not ta, kn), including te and bn: a safe operating point."]
    base = os.path.dirname(path)
    json.dump(out, open(os.path.join(base, "failure_analysis.json"), "w", encoding="utf-8"), indent=1)
    open(os.path.join(base, "failure_analysis.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))
    return out


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/82603/p7_register_fit/report.json")
