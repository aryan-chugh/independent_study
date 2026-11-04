"""P6 stress suite: every ambience path over adversarial classrooms with known truth.

    python experiments/stress_p6.py [--quick] [--demucs]

Paths: ``baseline`` (raw original under the dub, for scale), ``A`` (speech-gated bed;
Demucs with ``--demucs``), ``B`` (generated room tone + matched reverb), ``B-rt60``
(blind RT60 estimator over a 0.2-2.0 s sweep). Inputs are handed to the library as
they arrive (stereo arrays, mismatched sample rates, DC, clipping): the paths must
cope, not the runner.

Writes ``runs/stress_p6.jsonl`` and ``runs/stress_p6/summary.md`` with a failure analysis.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np  # noqa: E402

from isdub.core import bench  # noqa: E402
from isdub.p6_ambience import (  # noqa: E402
    demucs_ambience,
    gated_ambience,
    mix_under,
    room_tone_ambience,
    source_snr_db,
)
from isdub.p6_ambience.common import resample, to_mono  # noqa: E402
from isdub.p6_ambience.metrics import leakage, log_spectral_distance, mix_snr_db  # noqa: E402
from isdub.p6_ambience.path_b_room_tone import estimate_rt60  # noqa: E402
from isdub.stress.p6_cases import rt60_sweep, stress_cases  # noqa: E402

PROBLEM = "p6-stress"
THRESH = {"leak_db": 3.0, "leak_env_corr": 0.3, "lsd_shape_db": 6.0, "mix_snr_err_db": 6.0,
          "rt60_rel_err": 0.25, "rt60_abs_err": 0.1, "dry_rt60_used": 0.3, "dc": 1e-3}


class Suite:
    def __init__(self, args):
        self.out_dir = os.path.join(args.out, "stress_p6")
        self.log = os.path.join(args.out, "stress_p6.jsonl")
        os.makedirs(self.out_dir, exist_ok=True)
        if os.path.exists(self.log):
            os.remove(self.log)
        self.results, self.failures = [], []

    def trial(self, path, variant, fn, ev, check=None):
        out, r = bench.run_trial(PROBLEM, path, fn, ev, variant=variant, log_path=self.log, track_memory=False)
        self.results.append(r)
        if r.error:
            self.failures.append(f"**{path} / {variant}** crashed: `{r.error}`")
        elif check:
            self.failures += [f"**{path} / {variant}**: {m}" for m in check(r.metrics)]
        return out, r


def score_bed(c, bed_src_rate, mix, bed_mixed, dub_mono, target_snr):
    """Bed metrics against the true ambience (at the source rate) and the final mix (at the dub rate)."""
    n = min(len(bed_src_rate), len(c.noise))
    lsd, shape = log_spectral_distance(c.noise[:n], bed_src_rate[:n], c.sr)
    m = {"lsd_db": lsd, "lsd_shape_db": shape, **leakage(bed_src_rate, to_mono(c.source), c.sr, c.speech)}
    m["mix_snr_db"] = mix_snr_db(dub_mono, bed_mixed, c.dub_sr)
    m["mix_snr_err_db"] = abs(m["mix_snr_db"] - target_snr)
    m["mix_peak"] = float(np.abs(mix).max())
    m["mix_dc"] = float(abs(np.mean(mix)))
    m["mix_len_ok"] = len(mix) == len(dub_mono)
    return m


def check_bed(c, mt):
    msgs = []
    if np.isfinite(mt.get("leak_db", np.nan)) and mt["leak_db"] > THRESH["leak_db"]:
        msgs.append(f"lecturer leaks into the bed: +{mt['leak_db']:.1f} dB during speech")
    if np.isfinite(mt.get("leak_env_corr", np.nan)) and mt["leak_env_corr"] > THRESH["leak_env_corr"]:
        msgs.append(f"bed follows the lecturer's envelope: r {mt['leak_env_corr']:.2f}")
    if mt["lsd_shape_db"] > THRESH["lsd_shape_db"]:
        msgs.append(f"bed spectrum unlike the room: shape LSD {mt['lsd_shape_db']:.1f} dB")
    if mt["mix_snr_err_db"] > THRESH["mix_snr_err_db"]:
        msgs.append(f"bed level off by {mt['mix_snr_err_db']:.1f} dB from the lecture's own balance")
    if mt["mix_peak"] > 0.999:
        msgs.append(f"mix clips (peak {mt['mix_peak']:.3f})")
    if mt["mix_dc"] > THRESH["dc"]:
        msgs.append(f"DC offset {mt['mix_dc']:.3f} carried into the mix")
    if not mt["mix_len_ok"]:
        msgs.append("mix length differs from the dub")
    return msgs


def run_case(s: Suite, c, demucs: bool):
    dub = to_mono(c.dub)
    src_mono = to_mono(c.source)
    target = source_snr_db(src_mono - np.mean(src_mono), c.sr, c.speech)

    def mixed(bed):
        """Library call: the bed is at the source rate, the deliverable at the dub rate."""
        return mix_under(dub, bed, c.dub_sr, bed_sr=c.sr, bed_level_db=-target)

    s.trial("baseline", c.name, lambda: (src_mono, *mixed(src_mono)),
            lambda o: score_bed(c, o[0], o[1], o[2], dub, target))
    variants = [("gated", lambda: gated_ambience(c.source, c.sr))]
    if demucs:
        variants.append(("demucs", lambda: demucs_ambience(c.source, c.sr)))
    for name, fn in variants:
        def trial(fn=fn):
            res = fn()
            return res.bed, *mixed(res.bed), res.info

        def check(mt):
            # The source is mostly voice, so a separator that recognised it would put well over
            # half of the energy in "vocals". Demucs puts 0.1-43% of the synthetic buzz there:
            # its leakage numbers then describe the test signal, not Demucs.
            if mt.get("vocals_fraction", 1.0) < 0.5:
                return [f"inconclusive: separator did not hear the synthetic lecturer as a voice (vocals "
                        f"{mt['vocals_fraction']:.1%} of the signal); needs real speech (ADA lecture run)"]
            return check_bed(c, mt)

        s.trial(f"A-{name}", c.name, trial,
                lambda o: {**score_bed(c, o[0], o[1], o[2], dub, target), **o[3]}, check)

    def b():
        return room_tone_ambience(c.source, c.sr, c.dub, dub_sr=c.dub_sr, bed_level_db=-target)

    def ev_b(res):
        raw = resample(res.raw_bed, c.dub_sr, c.sr)
        m = score_bed(c, np.resize(raw, len(c.noise)), res.mix, res.bed, dub, target)
        m.update(rt60_est=res.rt60.rt60, rt60_used=res.rt60_used, n_decays=res.rt60.n_decays,
                 rt60_err=abs(res.rt60_used - c.rt60))
        return m

    def check_b(mt):
        msgs = check_bed(c, mt)
        if c.expect.get("dry") and mt["rt60_used"] > THRESH["dry_rt60_used"]:
            msgs.append(f"adds a {mt['rt60_used']:.2f} s reverb to a dry studio")
        return msgs

    s.trial("B", c.name, b, ev_b, check_b)


def run_sweep(s: Suite, cases):
    for c in cases:
        def check(mt, c=c):
            lim = max(THRESH["rt60_abs_err"], THRESH["rt60_rel_err"] * c.rt60)
            if not np.isfinite(mt["rt60_est"]):
                return ["no free decay found (estimate NaN)"]
            return [f"RT60 {mt['rt60_est']:.2f} s vs true {c.rt60:.2f} s"] if mt["rt60_err"] > lim else []

        s.trial("B-rt60", c.name, lambda c=c: estimate_rt60(to_mono(c.source), c.sr),
                lambda r, c=c: {"rt60_true": c.rt60, "rt60_est": r.rt60, "rt60_err": abs(r.rt60 - c.rt60),
                                "n_decays": r.n_decays}, check)


def write_summary(s: Suite) -> str:
    lines = ["# P6 stress suite\n", f"{len(s.results)} trials, {len(s.failures)} failures.\n",
             "Baseline rows (raw original under the dub) are for scale and are not checked.\n"]
    by: dict[str, list] = {}
    for r in s.results:
        by.setdefault(r.path, []).append(r)
    for p, rows in by.items():
        lines.append(f"\n## {p}\n\n{bench.markdown_table(rows)}\n")
    lines.append("\n## Failure analysis\n")
    lines.append("Thresholds: " + ", ".join(f"{k}={v}" for k, v in THRESH.items()) + "\n")
    lines += [f"- {f}" for f in s.failures] or ["- none"]
    path = os.path.join(s.out_dir, "summary.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--demucs", action="store_true", help="include Demucs (slow on CPU)")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args(argv)
    demucs = args.demucs and importlib.util.find_spec("demucs") is not None
    if args.demucs and not demucs:
        print("[p6-stress] demucs not installed; Path A demucs skipped")
    s = Suite(args)
    for c in stress_cases(args.quick):
        run_case(s, c, demucs)
    run_sweep(s, rt60_sweep(args.quick))
    path = write_summary(s)
    print(f"{len(s.results)} trials, {len(s.failures)} failures -> {path}")
    for f in s.failures:
        print(" -", f)


if __name__ == "__main__":
    main()
