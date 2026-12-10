"""P7 research question: does a transplanted clip sound like the target language to a judge that never saw the profile?

    python experiments/p7_judge.py --langs hi,bn,mr,gu,or,ta,te,kn,ml --n-train 600 --n-eval 40 --workers 8
    python experiments/p7_judge.py --synthetic        # tiny CI run on synthetic corpora, no downloads

The three FLEURS splits keep the roles apart, so no part of the evaluation reuses another's speakers or statistics:

* ``train``: trains the judges (:mod:`isdub.p7_regional.judge`: prosodic tokens, phrase-contour FPCA, 1-D CNN);
* ``validation``: builds the language fingerprints and profiles the transplant aims at (as in jobs 75157/75192);
* ``test``: the evaluation clips. Each is flattened (TTS-like), then transformed toward its own language's
  profile (matched), toward every other language's profile (``to:<lang>``), by the generic falling ramp,
  and by a vocoder-only control (``resynth``).

Reported:

1. **Judge validity**: language identification on natural test speakers, per-language recall, and whether
   errors stay inside the language family. With ``--indictts N``, also on a second corpus (IndicTTS,
   studio speech) that the judge was never trained on.
2. **H7**: for each judge, matched vs resynth, matched vs generic and matched vs mismatched, as the paired
   gain in the target-language posterior. One-sided Wilcoxon with Holm correction over languages.
3. **Steering**: does transplanting toward language Y raise P(Y)?
4. The old fingerprint-distance gains on the same clips, so the circular and the independent measure
   can be compared directly.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from isdub.core import bench  # noqa: E402
from isdub.p7_regional import judge as J  # noqa: E402
from isdub.p7_regional.features import analyse_clip  # noqa: E402

RESULTS: list = []


def trial(args, path, fn, ev=None, variant="default", params=None):
    out, r = bench.run_trial("p7", path, fn, ev, variant=variant, params=params or {}, log_path=args.log)
    RESULTS.append(r)
    return out


# --------------------------------------------------------------------------- data


def _cache(name: str) -> str:
    from isdub.p7_regional.corpus import _cache_path

    return _cache_path("judge", name) + ".pkl"


def _analyse_split(job):
    """Worker: analyse up to n usable clips of one language/split. Returns (lang, [(cp, y, sr)], rejected)."""
    lang, split, n, keep_audio, seed, min_s, max_s = job
    from isdub.p7_regional.corpus import iter_fleurs, iter_indictts

    it = iter_indictts(lang, n_max=int(n * 2), seed=seed) if split == "indictts" else iter_fleurs(lang, split, n_max=None, seed=seed)
    out, rej = [], 0
    for rc in it:
        dur = len(rc.y) / rc.sr
        if not (min_s <= dur <= max_s):
            rej += 1
            continue
        cp = analyse_clip(rc.y, rc.sr)
        if not cp.quality.get("usable"):
            rej += 1
            continue
        out.append((cp, rc.y if keep_audio else None, rc.sr))
        if len(out) >= n:
            break
    return lang, out, rej


def load_split(langs, split, n, workers, keep_audio=False, seed=0, min_s=2.0, max_s=20.0):
    key = f"{split}_{'-'.join(langs)}_{n}_{int(keep_audio)}_{seed}_{min_s}_{max_s}"
    path = _cache(key)
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    jobs = [(l, split, n, keep_audio, seed, min_s, max_s) for l in langs]
    res = {}
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
        for lang, items, rej in ex.map(_analyse_split, jobs):
            res[lang] = items
            print(f"[p7j] {split}/{lang}: {len(items)} clips ({rej} rejected)", flush=True)
    with open(path, "wb") as f:
        pickle.dump(res, f)
    return res


def fingerprints(langs, n_clips, workers):
    """Fingerprint set over ``langs`` from the validation split (reused from the repo when it exists)."""
    from isdub.p7_regional.build import DATA_DIR, build_set, load_set, save_set
    from isdub.p7_regional.corpus import load_records

    name = "fleurs_" + "-".join(langs)
    if os.path.exists(os.path.join(DATA_DIR, f"{name}.json")):
        return load_set(name)
    with ProcessPoolExecutor(max_workers=min(workers, len(langs))) as ex:
        loaded = list(ex.map(load_records, langs, ["fleurs"] * len(langs), [n_clips] * len(langs)))
    recs = [r for rs, _ in loaded for r in rs]
    metas = {l: m for l, (_, m) in zip(langs, loaded)}
    lib, fps = build_set(recs, langs, metas, k=8, n_boot=300)
    save_set(name, lib, fps)
    return lib, fps


# --------------------------------------------------------------------------- transforms


def _transform_clip(job):
    """Worker: all conditions for one test clip; returns {condition: ClipProsody} (audio is not kept)."""
    lang, y, sr, profiles, alpha, f0, seed = job
    from isdub.p7_regional.evaluate import flatten_prosody
    from isdub.p7_regional.path_a_transplant import generic_ramp, transplant

    out = {"orig": analyse_clip(y, sr)}
    try:
        flat = flatten_prosody(y, sr, f0)
    except Exception as e:  # noqa: BLE001 - reported as a failed clip
        return {"error": f"flatten: {e}"}
    out["flat"] = analyse_clip(flat, sr)
    conds = {"resynth": lambda: transplant(flat, sr, profiles[lang], 0.0, f0_method=f0, seed=seed).y,
             "matched": lambda: transplant(flat, sr, profiles[lang], alpha, f0_method=f0, seed=seed).y,
             "generic": lambda: generic_ramp(flat, sr, alpha, f0_method=f0, seed=seed).y}
    for other, prof in profiles.items():
        if other != lang:
            conds[f"to:{other}"] = (lambda p=prof: transplant(flat, sr, p, alpha, f0_method=f0, seed=seed).y)
    for name, fn in conds.items():
        try:
            out[name] = analyse_clip(fn(), sr)
        except Exception:  # noqa: BLE001 - one failed condition drops only that cell
            pass
    return out


# --------------------------------------------------------------------------- main


def run(args):
    langs = [l.strip() for l in args.langs.split(",") if l.strip()]
    if args.synthetic:
        return run_synthetic(args)
    from isdub.p7_regional.fingerprint import ClipRecord, fingerprint_distance
    from isdub.p7_regional.profile import Profile

    lib, fps = trial(args, "judge", lambda: fingerprints(langs, args.n_fp, args.workers),
                     lambda o: {"n_langs": len(o[1])}, "fingerprints (validation split)")
    profiles = {}
    for l in list(langs):
        try:
            profiles[l] = Profile.from_fingerprint(fps[l], lib)
        except Exception as e:  # noqa: BLE001 - a language whose fingerprint is unusable is dropped, visibly
            print(f"[p7j] dropping {l}: {e}", flush=True)
            langs.remove(l)

    train = trial(args, "judge", lambda: load_split(langs, "train", args.n_train, args.workers),
                  lambda o: {f"n_{l}": len(v) for l, v in o.items()}, "train split")
    # every forked pool runs before torch is imported (the CNN); the transform pool below is spawned
    test = trial(args, "judge", lambda: load_split(langs, "test", args.n_eval, args.workers, keep_audio=True, seed=1,
                                                   min_s=3.0, max_s=10.0),
                 lambda o: {f"n_{l}": len(v) for l, v in o.items()}, "test split")
    ind = load_split(langs, "indictts", args.indictts, args.workers, seed=2, min_s=2.0, max_s=15.0) if args.indictts else {}
    tr_cps = [cp for l in langs for cp, _, _ in train[l]]
    tr_y = [l for l in langs for _ in train[l]]
    judges = {}
    for name in args.judges.split(","):
        t0 = time.perf_counter()
        judges[name] = J.fit_judges(tr_cps, tr_y, which=(name,), cnn={"epochs": args.cnn_epochs})[name]
        print(f"[p7j] judge {name} trained in {time.perf_counter() - t0:.0f}s", flush=True)
    del train, tr_cps

    jobs = [(l, y, sr, profiles, args.alpha, args.f0, 0) for l in langs for _, y, sr in test[l]]
    t0 = time.perf_counter()
    import multiprocessing as mp

    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as ex:
        transformed = list(ex.map(_transform_clip, jobs, chunksize=1))
    print(f"[p7j] {len(jobs)} clips transformed in {time.perf_counter() - t0:.0f}s", flush=True)

    rows = []
    for (l, *_), conds in zip(jobs, transformed):
        if "error" in conds:
            continue
        post = {}
        for c, cp in conds.items():
            post[c] = {jn: jd.posteriors([cp])[0] for jn, jd in judges.items()}
            post[c]["fingerprint"] = {l: -fingerprint_distance(ClipRecord.from_prosody(cp, "x", l, "s"), fps[l], lib)["total"]}
        rows.append({"lang": l, "post": post})
    failed = len(jobs) - len(rows)

    # 1. validity on natural test speech (orig), and cross-corpus
    validity = {}
    orig_cps = [c["orig"] for c in transformed if "error" not in c]
    for jn, jd in judges.items():
        v = J.validate(jd, orig_cps, [r["lang"] for r in rows])
        validity[jn] = {"fleurs_test": v.to_dict(), "family": J.family_confusion(v, sorted(set(langs)))}
        trial(args, "judge-validity", lambda v=v: v, lambda v: {"accuracy": v.accuracy, "chance": v.chance, "macro_f1": v.macro_f1},
              f"{jn} on FLEURS test (unseen speakers)")
    if ind:
        icps = [cp for l in langs for cp, _, _ in ind.get(l, [])]
        iy = [l for l in langs for _ in ind.get(l, [])]
        if icps:
            for jn, jd in judges.items():
                v = J.validate(jd, icps, iy)
                validity[jn]["indictts"] = v.to_dict()
                trial(args, "judge-validity", lambda v=v: v, lambda v: {"accuracy": v.accuracy, "chance": v.chance,
                                                                          "macro_f1": v.macro_f1}, f"{jn} on IndicTTS (other corpus)")

    # 2-4. judged specificity; the fingerprint "judge" reproduces the earlier circular measure on the same clips
    # (its 'posterior' is minus the distance, so the same gain tables apply; steering is not defined for it)
    names = list(judges) + ["fingerprint"]
    tables = J.judged_tables(rows, names)
    for jn in names:
        e = tables[jn]["ALL"]
        trial(args, "H7", lambda e=e: e, lambda e: {"matched_vs_resynth": e["matched_vs_resynth"]["mean"],
                                                    "matched_vs_generic": e["matched_vs_generic"]["mean"],
                                                    "matched_vs_mismatched": e["matched_vs_mismatched"]["mean"],
                                                    "p_vs_mismatched": e["matched_vs_mismatched"]["p_wilcoxon"]},
              f"judge={jn}", {"alpha": args.alpha, "n_clips": len(rows)})
    fpca = judges.get("fpca")
    report = {"languages": langs, "n_clips": len(rows), "failed_clips": failed, "validity": validity, "tables": tables,
              "fpca_explained": getattr(fpca, "explained_", None),
              "fpca_language_means": fpca.language_means([c["orig"] for c in transformed if "error" not in c],
                                                         [r["lang"] for r in rows]) if fpca else None}
    with open(os.path.join(args.out, "judge_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, default=float)
    md = ["# P7: independent judges", "", f"Languages: {', '.join(langs)}; test clips: {len(rows)} ({failed} failed); alpha {args.alpha}", "",
          "## Judge validity (natural speech, unseen speakers)", "", "| judge | corpus | accuracy | chance | macro F1 | within-family share of errors (random) |",
          "|---|---|---|---|---|---|"]
    for jn, v in validity.items():
        fam = v["family"]
        for corpus in ("fleurs_test", "indictts"):
            if corpus in v:
                d = v[corpus]
                famcell = f"{fam['within_family_share']:.2f} ({fam['expected_if_random']:.2f})" if corpus == "fleurs_test" else ""
                md.append(f"| {jn} | {corpus} | {d['accuracy']:.3f} | {d['chance']:.3f} | {d['macro_f1']:.3f} | {famcell} |")
    md += ["", "## H7: target-language posterior gains", "", J.format_judged(tables)]
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


def run_synthetic(args):
    """Wiring check on the synthetic corpora (no downloads): judges must beat chance on held-out speakers."""
    from isdub.p7_regional.synthetic import SYNTH_LANGS, synth_corpus

    cps, ys, spk = [], [], []
    for name, prof in SYNTH_LANGS.items():
        for c in synth_corpus(prof, n_clips=24, n_speakers=6, seed=3):
            cps.append(analyse_clip(c.y, c.sr))
            ys.append(name)
            spk.append(c.speaker)
    held = {s for s in set(spk) if s.endswith(("4", "5"))}
    tr = [i for i, s in enumerate(spk) if s not in held]
    te = [i for i, s in enumerate(spk) if s in held] or tr
    judges = J.fit_judges([cps[i] for i in tr], [ys[i] for i in tr], which=tuple(args.judges.split(",")),
                          cnn={"epochs": args.cnn_epochs})
    out = {}
    for jn, jd in judges.items():
        v = J.validate(jd, [cps[i] for i in te], [ys[i] for i in te])
        out[jn] = v.to_dict()
        trial(args, "judge-validity", lambda v=v: v, lambda v: {"accuracy": v.accuracy, "chance": v.chance}, f"{jn} synthetic")
    print(json.dumps({k: {"accuracy": v["accuracy"], "chance": v["chance"]} for k, v in out.items()}, indent=1))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--langs", default="hi,bn,mr,gu,or,ta,te,kn,ml")
    ap.add_argument("--judges", default="tokens,fpca,cnn")
    ap.add_argument("--n-train", type=int, default=600, help="train-split clips per language for the judges")
    ap.add_argument("--n-fp", type=int, default=200, help="validation clips per language for new fingerprints")
    ap.add_argument("--n-eval", type=int, default=40, help="test-split clips per language to transform")
    ap.add_argument("--indictts", type=int, default=0, help="IndicTTS clips per language for the cross-corpus check")
    ap.add_argument("--alpha", type=float, default=0.8)
    ap.add_argument("--f0", default="dio", choices=["dio", "harvest"])
    ap.add_argument("--cnn-epochs", type=int, default=30)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default="runs/p7_judge")
    ap.add_argument("--log", default="runs/p7_judge.jsonl")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.perf_counter()
    run(args)
    print(f"\n[p7j] done in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
