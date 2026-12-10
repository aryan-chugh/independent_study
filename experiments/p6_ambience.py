"""P6 benchmark: continuous audio flow / classroom ambience under the dub.

Synthetic (known room noise, RT60 and speech regions):
    python experiments/p6_ambience.py --synthetic [--rt60 0.6]

Real lecture:
    python experiments/p6_ambience.py --audio lecture.wav --dub dub_dry.wav [--demucs]

Writes ``runs/p6/<variant>_mix.wav`` and ``_bed.wav`` for listening tests.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np  # noqa: E402

from isdub.core import bench  # noqa: E402
from isdub.core.audio import load_audio, save_audio  # noqa: E402
from isdub.p6_ambience import (  # noqa: E402
    demucs_ambience,
    evaluate_bed,
    gated_ambience,
    mix_under,
    room_tone_ambience,
    source_snr_db,
)
from isdub.p6_ambience.common import detect_speech, speech_mask  # noqa: E402
from isdub.p6_ambience.synthetic import make_classroom  # noqa: E402

PROBLEM = "p6"


def run(args: argparse.Namespace) -> list[bench.TrialResult]:
    out_dir = os.path.join(args.out, PROBLEM)
    log = os.path.join(args.out, f"{PROBLEM}.jsonl")
    true_rt60 = None
    if args.synthetic:
        room = make_classroom(sr=args.sr, seconds=args.seconds, rt60=args.rt60, seed=args.seed)
        src, dub, sr = room.source, room.dub, room.sr
        speech = room.speech
        reference = room.noise
        true_rt60 = room.rt60
        save_audio(os.path.join(out_dir, "synthetic_source.wav"), src, sr)
    else:
        src, sr = load_audio(args.audio, sr=args.sr)
        dub, _ = load_audio(args.dub, sr=args.sr)
        speech = detect_speech(src, sr)
        m = speech_mask(len(src), sr, speech, 0.05, 0.3)
        reference = src[~m] if (~m).sum() > sr else src  # what the room sounds like without the lecturer
    level = -source_snr_db(src, sr, speech)
    results = []

    def mixed(bed):
        n = len(dub)
        return mix_under(dub, bed[:n] if len(bed) >= n else bed, sr, bed_level_db=level, duck_db=args.duck_db)

    def ev_bed(bed_raw, mix_bed, extra=None):
        m = evaluate_bed(bed_raw, sr, reference=reference, source=src, speech=speech)
        m["mix_snr_db"] = evaluate_bed(mix_bed, sr, reference=reference, source=src, speech=speech,
                                       voice=dub)["mix_snr_db"]
        return {**m, **(extra or {})}

    def save(name, mix, bed):
        save_audio(os.path.join(out_dir, f"{name}_mix.wav"), mix, sr)
        save_audio(os.path.join(out_dir, f"{name}_bed.wav"), bed, sr)

    # Baseline: the original recording (lecturer included) under the dub.
    def raw():
        return src, *mixed(src)

    out, r = bench.run_trial(PROBLEM, "baseline", raw, lambda o: ev_bed(o[0], o[2]), variant="raw-original",
                             log_path=log)
    results.append(r)
    if out:
        save("baseline_raw", out[1], out[2])

    # Path A: speech-gated residual (always) and Demucs (optional).
    # Gated uses its own VAD even on synthetic input, so it is scored on detected, not true, speech.
    a_variants = [("gated", lambda: gated_ambience(src, sr, seed=args.seed).bed)]
    if args.demucs:
        if importlib.util.find_spec("demucs") is None:
            print("[p6] Demucs not installed (pip install demucs); skipping Path A demucs")
        else:
            a_variants.append(("demucs", lambda: demucs_ambience(src, sr).bed))
    for name, fn in a_variants:
        def trial(fn=fn):
            bed = fn()
            return bed, *mixed(bed)

        out, r = bench.run_trial(PROBLEM, "A", trial, lambda o: ev_bed(o[0], o[2]), variant=name, log_path=log,
                                 track_memory=name != "demucs")
        results.append(r)
        if out:
            save(f"pathA_{name}", out[1], out[2])

    # Path B: generative room tone + matched reverb.
    def b():
        return room_tone_ambience(src, sr, dub, wet_db=args.wet_db, bed_level_db=level, duck_db=args.duck_db,
                                  seed=args.seed)

    def ev_b(res):
        extra = {"rt60_est": res.rt60.rt60, "n_decays": res.rt60.n_decays}
        if true_rt60:
            extra["rt60_err"] = abs(res.rt60.rt60 - true_rt60)
        bed_full = res.raw_bed
        if len(bed_full) < len(src):
            bed_full = np.resize(bed_full, len(src))
        return ev_bed(bed_full[: len(src)], res.bed, extra)

    out, r = bench.run_trial(PROBLEM, "B", b, ev_b, variant="room-tone+reverb", log_path=log)
    results.append(r)
    if out:
        save("pathB_roomtone", out.mix, out.bed)
        b_plain = out

    # Path B + acoustic matching: timbre EQ towards the lecturer and a tail-matched wet level.
    def bm():
        return room_tone_ambience(src, sr, dub, bed_level_db=level, duck_db=args.duck_db, seed=args.seed, match=True)

    def ev_bm(res):
        return {**ev_b(res), "wet_db_used": res.wet_db_used}

    out, r = bench.run_trial(PROBLEM, "B", bm, ev_bm, variant="room-tone+reverb+match", log_path=log)
    results.append(r)
    if out:
        save("pathB_roomtone_match", out.mix, out.bed)
        b_match = out

    # "Same room?" scores of the voice each variant puts in the mix (lower gaps = closer to the lecturer).
    from isdub.p6_ambience.acoustic_match import match_report

    voices = [("dry-dub", lambda: dub)]
    if "b_plain" in locals():
        voices.append(("room-tone+reverb", lambda: b_plain.wet_voice))
    if "b_match" in locals():
        voices.append(("room-tone+reverb+match", lambda: b_match.wet_voice))
    for name, fn in voices:
        _, r = bench.run_trial(PROBLEM, "match", fn, lambda v: match_report(src, v, sr, speech), variant=name,
                               log_path=log)
        results.append(r)
    return results


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--audio", help="original lecture audio/video")
    ap.add_argument("--dub", help="dry dubbed voice track")
    ap.add_argument("--demucs", action="store_true", help="also run Demucs (slow on CPU)")
    ap.add_argument("--sr", type=int, default=16000)
    ap.add_argument("--rt60", type=float, default=0.6, help="synthetic room RT60")
    ap.add_argument("--seconds", type=float, default=10.0, help="synthetic length")
    ap.add_argument("--wet-db", type=float, default=-8.0)
    ap.add_argument("--duck-db", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs")
    args = ap.parse_args(argv)
    if not args.synthetic and not (args.audio and args.dub):
        ap.error("give --synthetic or both --audio and --dub")
    print(bench.markdown_table(run(args)))


if __name__ == "__main__":
    main()
