"""P6 research question: how much better can a dub be placed in the room when the source is known, not guessed?

    python experiments/p6_room_benchmark.py --rir-dir RIRS_NOISES/real_rirs_isotropic_noises --n-rooms 40 --out runs/p6_rooms
    python experiments/p6_room_benchmark.py --simulated --n-rooms 40       # no download (image-source shoeboxes)

Ground truth comes from rooms whose impulse response is known: measured RIRs (e.g. OpenSLR SLR28) and,
for generalisation across room sources, simulated shoeboxes. A "lecture" is dry studio speech (IndicTTS) with
pauses, convolved with the room and given lecture-like noise. A "dub" is another speaker's dry speech; its
**oracle** rendering is the same dub convolved with the true room.

Room estimators:
* ``blind``: Path B (free decays in running speech; offset T20 fallback);
* ``env-oracle``: phase-free envelope fit with the true dry source;
* ``env-clone(e dB)``: the same fit with a phase-randomised re-synthesis carrying about ``e`` dB of magnitude error,
  a stand-in for what a cloning TTS would give (e = 0, 2, 4, 6). This sweep says how good a clone must be;
* ``wave-oracle``: waveform deconvolution (H1) with the true source. It needs sample coherence, so it is an upper
  bound that a clone cannot reach.

Matching is scored against the oracle in-room dub: log-spectral distance, tail-ratio gap and long-term-spectrum
distance. Paired one-sided Wilcoxon tests compare each informed estimator with blind.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from isdub.core import bench  # noqa: E402
from isdub.p6_ambience import room_benchmark as RB  # noqa: E402

RESULTS: list = []
SR = 16000


def trial(args, path, fn, ev=None, variant="default", params=None):
    out, r = bench.run_trial("p6", path, fn, ev, variant=variant, params=params or {}, log_path=args.log)
    RESULTS.append(r)
    return out


def dry_lectures(n: int, seconds: float, lang: str, seed: int) -> list[tuple[str, np.ndarray]]:
    """Dry studio speech joined into ``seconds``-long lectures with 0.3-0.9 s pauses (free decays for Path B)."""
    from isdub.p7_regional.corpus import iter_indictts
    from isdub.p7_regional.features import resample, to_mono

    rng = np.random.default_rng(seed)
    by_spk: dict[str, list[np.ndarray]] = {}
    try:
        if lang == "synthetic":
            raise RuntimeError("synthetic speech requested")
        for rc in iter_indictts(lang, n_max=n * 40, seed=seed):
            y = resample(to_mono(rc.y), rc.sr, SR).astype(np.float32)
            by_spk.setdefault(rc.gender, []).append(y / (np.max(np.abs(y)) + 1e-9) * 0.5)
    except Exception as e:  # noqa: BLE001 - synthetic speech-like fallback keeps the benchmark runnable
        print(f"[p6r] IndicTTS unavailable ({e}); using synthetic speech-like signals", flush=True)
    out = []
    spks = sorted(by_spk) or ["synthetic"]
    for k in range(n):
        spk = spks[k % len(spks)]
        parts, tot = [], 0
        while tot < seconds * SR:
            if spk == "synthetic":
                from isdub.p6_ambience.synthetic import speechlike

                y = speechlike(float(rng.uniform(1.5, 3.5)), SR, rng, f0=float(rng.uniform(100, 220))).astype(np.float32)
            else:
                pool = by_spk[spk]
                y = pool[int(rng.integers(len(pool)))]
            parts += [y, np.zeros(int(rng.uniform(0.3, 0.9) * SR), np.float32)]
            tot += len(y) + len(parts[-1])
        out.append((spk, np.concatenate(parts)[: int(seconds * SR)]))
    return out


def add_noise(x: np.ndarray, snr_db: float, rng) -> np.ndarray:
    from isdub.p6_ambience.synthetic import pink_noise

    act = x[np.abs(x) > 0.05 * np.max(np.abs(x))]
    p = np.mean(act ** 2) if len(act) else np.mean(x ** 2)
    nz = pink_noise(len(x), rng, SR)
    nz = nz / (np.sqrt(np.mean(nz ** 2)) + 1e-12) * np.sqrt(p / 10 ** (snr_db / 10))
    return (x + nz).astype(np.float32)


def blind_rt60(wet):
    from isdub.p6_ambience.common import detect_speech
    from isdub.p6_ambience.path_b_room_tone import estimate_rt60, offset_t20_rt60

    r = estimate_rt60(wet, SR).rt60
    return r if np.isfinite(r) else offset_t20_rt60(wet, SR, detect_speech(wet, SR))


def match_scores(matched, oracle):
    from isdub.p6_ambience.acoustic_match import ltass, ltass_distance, tail_ratio_db
    from isdub.p6_ambience.common import detect_speech

    sp = detect_speech(oracle, SR)
    return {"lsd_db": RB.spectrogram_lsd(oracle, matched, SR),
            "tail_gap_db": float(abs(tail_ratio_db(matched, SR, sp) - tail_ratio_db(oracle, SR, sp))),
            "ltass_db": float(ltass_distance(ltass(oracle, SR, sp), ltass(matched, SR, sp)))}


def reference_psd(langs: list[str], n: int = 60, seed: int = 3) -> np.ndarray | None:
    """Mean long-term speech spectrum of dry IndicTTS speech in *other* languages (other speakers than any lecture),
    male and female pooled: the reference that :func:`RB.room_eq` divides out. Nothing about the lecturer is used."""
    from isdub.p7_regional.corpus import iter_indictts
    from isdub.p7_regional.features import resample, to_mono

    psds = []
    for lang in langs:
        try:
            for rc in iter_indictts(lang, n_max=n, seed=seed):
                y = resample(to_mono(rc.y), rc.sr, SR)
                psds.append(10 ** (RB.speech_psd_db(y, SR) / 10))
        except Exception as e:  # noqa: BLE001
            print(f"[p6r] reference speech for {lang} unavailable: {e}", flush=True)
    return 10 * np.log10(np.mean(psds, 0)) if psds else None


def run_room(job):
    """Worker: one room x one lecture. Returns a row of truths, estimates and match scores."""
    name, ir, (spk, dry), (dspk, dub), snr, clone_errs, seed, ref_psd = job
    from isdub.p6_ambience.acoustic_match import fit_wet_db, tail_ratio_db
    from isdub.p6_ambience.common import detect_speech
    from isdub.p6_ambience.path_b_room_tone import add_reverb

    rng = np.random.default_rng(seed)
    truth = {"rt60": RB.rt60_from_ir(ir, SR), "drr_db": RB.drr_db(ir, SR)}
    wet = add_noise(RB.render(dry, ir), snr, rng)
    oracle_dub = add_noise(RB.render(dub, ir), snr, np.random.default_rng(seed + 1))
    est = {"blind": {"rt60": blind_rt60(wet), "drr_db": float("nan")}}
    est["env-oracle"] = RB.envelope_informed(dry, wet, SR)
    for e in clone_errs:
        est[f"env-clone({e:g}dB)"] = RB.envelope_informed(RB.clone_proxy(dry, SR, e, seed=seed), wet, SR)
    h = RB.informed_ir(dry, wet, SR)
    est["wave-oracle"] = {"rt60": RB.rt60_from_ir(h, SR), "drr_db": RB.drr_db(h, SR)}
    # Blind estimators that use only the lecture recording (deployable):
    eq = RB.room_eq(wet, ref_psd, SR) if ref_psd is not None else None
    eqs = RB.room_eq(wet, ref_psd, SR, smooth=1.0, strength=0.5) if ref_psd is not None else None  # regularised
    if eq is not None:
        est["eq+blind"] = dict(est["blind"])
        est["eq-soft+blind"] = dict(est["blind"])
    try:
        h_wpe = RB.informed_ir(RB.wpe_dry(wet, SR), wet, SR)   # dereverberated lecture -> its late room response
        est["wpe-h1"] = {"rt60": RB.rt60_from_ir(h_wpe, SR), "drr_db": RB.drr_db(h_wpe, SR)}
        if eq is not None:
            est["wpe-h1+eq"] = dict(est["wpe-h1"])
    except Exception as e:  # noqa: BLE001 - nara_wpe missing: the WPE estimators are skipped, not faked
        h_wpe = None
        print(f"[p6r] WPE skipped: {e}", flush=True)
    for v in est.values():
        v.pop("rt60_bands", None)
    # matching: every estimator renders the dub; a missing estimate falls back to 0.5 s (what Path B does)
    sp_src = detect_speech(wet, SR)
    match = {"none": match_scores(add_noise(dub, snr, np.random.default_rng(seed + 1)), oracle_dub)}
    unit = lambda x: x / (np.max(np.abs(x)) + 1e-12)  # noqa: E731
    for k, v in est.items():
        rt = v["rt60"] if np.isfinite(v["rt60"]) else 0.5
        src = RB.render(dub, eq) if k in ("eq+blind", "wpe-h1+eq") else RB.render(dub, eqs) if k == "eq-soft+blind" else dub
        if k == "wave-oracle":
            m = RB.render(dub, unit(h))
        elif k.startswith("wpe-h1"):
            m = RB.render(src, unit(h_wpe))
        else:  # same wet-level rule for every RT60 estimator, so the comparison isolates the RT60 estimate
            wdb, _ = fit_wet_db(src, SR, rt, tail_ratio_db(wet, SR, sp_src, rt60=rt), seed=seed)
            m = add_reverb(src, SR, rt, wet_db=wdb, seed=seed)
        m = m / (np.sqrt(np.mean(m ** 2)) + 1e-12) * np.sqrt(np.mean(RB.render(dub, ir) ** 2))
        match[k] = match_scores(add_noise(m, snr, np.random.default_rng(seed + 1)), oracle_dub)
    return {"room": name, "speaker": spk, "truth": truth, "est": est, "match": match}


def summarise(rows, keys):
    from scipy.stats import wilcoxon

    out = {}
    tr = np.array([r["truth"]["rt60"] for r in rows])
    td = np.array([r["truth"]["drr_db"] for r in rows])
    for k in keys:
        e = np.array([r["est"][k]["rt60"] for r in rows])
        d = np.array([r["est"][k].get("drr_db", np.nan) for r in rows])
        ok = np.isfinite(e) & np.isfinite(tr)
        err = np.abs(e - tr)
        out[k] = {"rt60_mae": float(np.mean(err[ok])) if ok.any() else float("nan"),
                  "rt60_median_ae": float(np.median(err[ok])) if ok.any() else float("nan"),
                  "rt60_bias": float(np.mean((e - tr)[ok])) if ok.any() else float("nan"),
                  "within_0.1s": float(np.mean(err[ok] <= 0.1)) if ok.any() else float("nan"),
                  "coverage": float(ok.mean()),
                  "drr_mae_db": float(np.nanmean(np.abs(d - td))) if np.isfinite(d).any() else float("nan")}
        for m in ("lsd_db", "tail_gap_db", "ltass_db"):
            out[k][f"match_{m}"] = float(np.nanmean([r["match"][k][m] for r in rows]))
        if k != "blind":
            a = np.array([r["match"]["blind"]["lsd_db"] for r in rows]) - np.array([r["match"][k]["lsd_db"] for r in rows])
            a = a[np.isfinite(a)]
            out[k]["lsd_gain_vs_blind_p"] = float(wilcoxon(a, alternative="greater").pvalue) if len(a) >= 6 and np.any(a) else float("nan")
    out["none"] = {f"match_{m}": float(np.nanmean([r["match"]["none"][m] for r in rows])) for m in ("lsd_db", "tail_gap_db", "ltass_db")}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rir-dir", help="folder of measured RIR WAVs (files with 'noise' in the name are skipped)")
    ap.add_argument("--rooms", action="append", default=[], help="extra measured set: name=folder (repeatable)")
    ap.add_argument("--ref-langs", default="ta,bn", help="IndicTTS languages for the reference speech spectrum")
    ap.add_argument("--simulated", action="store_true", help="also (or only) use simulated shoebox rooms")
    ap.add_argument("--n-rooms", type=int, default=40)
    ap.add_argument("--n-lectures", type=int, default=2)
    ap.add_argument("--seconds", type=float, default=25.0)
    ap.add_argument("--snr", type=float, default=30.0)
    ap.add_argument("--clone-errs", type=float, nargs="*", default=[0.0, 2.0, 4.0, 6.0])
    ap.add_argument("--lang", default="hi")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", default="runs/p6_rooms")
    ap.add_argument("--log", default="runs/p6_rooms.jsonl")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.perf_counter()
    room_sets = {}
    if args.rir_dir and os.path.isdir(args.rir_dir):
        rs = RB.load_rirs(args.rir_dir, SR, max_n=args.n_rooms * 4)
        rs = [(n, ir) for n, ir in rs if "noise" not in n.lower()][: args.n_rooms]
        if rs:
            room_sets["measured"] = rs
    for spec in args.rooms:
        nm, d = spec.split("=", 1)
        if os.path.isdir(d):
            rs = RB.load_rirs(d, SR, max_n=args.n_rooms)
            if rs:
                room_sets[nm] = rs
        else:
            print(f"[p6r] room set {nm}: no folder {d}", flush=True)
    if args.simulated or not room_sets:
        room_sets["simulated"] = RB.simulated_rirs(SR, args.n_rooms)
    lectures = dry_lectures(args.n_lectures, args.seconds, args.lang, seed=0)
    dubs = dry_lectures(args.n_lectures, args.seconds, args.lang, seed=7)
    ref_psd = reference_psd([x for x in args.ref_langs.split(",") if x and x != args.lang])
    print(f"[p6r] reference spectrum from {args.ref_langs}: {'ok' if ref_psd is not None else 'unavailable'}", flush=True)
    report = {}
    from concurrent.futures import ProcessPoolExecutor

    for set_name, rooms in room_sets.items():
        jobs = []
        for ri, (name, ir) in enumerate(rooms):
            for li, lec in enumerate(lectures):
                dub = next((d for d in dubs if d[0] != lec[0]), dubs[li % len(dubs)])  # another speaker voices the dub
                jobs.append((name, ir, lec, dub, args.snr, args.clone_errs, 1000 * ri + li, ref_psd))
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            rows = list(ex.map(run_room, jobs))
        keys = list(rows[0]["est"])
        summ = summarise(rows, keys)
        report[set_name] = {"n_rooms": len(rooms), "n_conditions": len(rows),
                            "truth_rt60_range": [float(np.nanmin([r["truth"]["rt60"] for r in rows])),
                                                 float(np.nanmax([r["truth"]["rt60"] for r in rows]))],
                            "summary": summ, "rows": rows}
        for k in keys:
            trial(args, "room-id", lambda s=summ[k]: s, lambda s: {m: s.get(m) for m in ("rt60_mae", "within_0.1s", "drr_mae_db",
                                                                                          "match_lsd_db", "match_tail_gap_db")},
                  f"{set_name}:{k}", {"n": len(rows), "snr": args.snr})
        print(f"[p6r] {set_name}: {len(rows)} conditions", flush=True)
    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, default=float)
    print(bench.markdown_table(RESULTS, ["rt60_mae", "within_0.1s", "drr_mae_db", "match_lsd_db", "match_tail_gap_db"]))
    print(f"[p6r] done in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
