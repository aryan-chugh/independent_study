"""Sounding native, part 1: how does a *teacher* in each Indian language sound, compared with read speech?

    python experiments/p7_native_register.py --langs bn,ta,te,hi,mr,gu,kn,ml,or --lectures 6 --out runs/p7_native

The P7 fingerprints so far describe *read* speech (FLEURS). A Bengali dub of a lecture should sound like a
Bengali teacher, not like a Bengali newsreader. This study measures the difference, per language:

1. **Native lecture audio.** For each language, YouTube searches for lectures taught in that language. Each
   candidate's language is verified with Whisper language ID (Odia, which Whisper does not cover, is marked
   unverified), and 6 minutes are taken from inside each lecture.
2. **Register shift.** For every prosodic feature, the lecture-vs-read difference is reported as an effect size,
   with a bootstrap CI that resamples whole lectures. A shift in the same direction in every language is a
   property of teaching. A shift in one language only is a property of that language's teaching style.
3. **Do language differences survive the register change?** Feature means per language are rank-correlated
   across the two registers. The P7 judges, trained on read speech, are tested on lecture speech and vice versa,
   with clips grouped by lecture.
4. **Teacher fingerprints.** The lecture-register fingerprint set is saved (``fingerprints_lecture.json``), so a dub
   can be transplanted toward "Bengali teacher" rather than "Bengali reader". The trained judges are pickled for
   the GPU voice-casting experiment (``experiments/p7_native_dub.py``).
5. **Lecture discourse markers.** Whisper transcripts of the lectures are compared with FLEURS sentences
   (log-odds with an informative Dirichlet prior, Monroe et al. 2008). Words over-represented in lectures are
   candidate classroom discourse markers per language. Whisper tends to drop fillers, so this undercounts them.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import re
import subprocess
import sys
import time
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from isdub.core import bench  # noqa: E402
from isdub.p7_regional import judge as J  # noqa: E402
from isdub.p7_regional.corpus import LANGS  # noqa: E402
from isdub.p7_regional.features import analyse_clip  # noqa: E402
from isdub.p7_regional.fingerprint import CORE_FEATURES, ClipRecord  # noqa: E402

RESULTS: list = []
SR = 16000
# lecturing should differ from reading most in timing, so pausing and speech rate are added to the core set
REG_FEATURES = CORE_FEATURES + ["speech_rate", "pause_rate", "pause_mean_s", "phrase_level_std_st"]
QUERIES = ["{name} medium lecture class physics", "{name} lecture mathematics class", "{name} language lecture engineering",
           "{name} medium chemistry class lecture", "NPTEL {name} lecture", "{name} lecture biology class teacher"]
WHISPER_CODES = {"hi", "bn", "ta", "te", "mr", "gu", "kn", "ml", "pa", "as"}  # Odia is not a Whisper language


def trial(args, path, fn, ev=None, variant="default", params=None):
    out, r = bench.run_trial("p7", path, fn, ev, variant=variant, params=params or {}, log_path=args.log)
    RESULTS.append(r)
    return out


# --------------------------------------------------------------------------- lecture audio


def search(query: str, n: int) -> list[tuple[str, float, str]]:
    out = subprocess.run([sys.executable, "-m", "yt_dlp", "--flat-playlist", "--print", "%(id)s|%(duration)s|%(title)s",
                          f"ytsearch{n}:{query}"], capture_output=True, text=True, timeout=180)
    res = []
    for ln in out.stdout.splitlines():
        parts = ln.split("|", 2)
        if len(parts) == 3:
            try:
                res.append((parts[0], float(parts[1]), parts[2]))
            except ValueError:
                continue
    return res


def fetch_audio(vid: str, path: str, start: float, seconds: float) -> bool:
    from isdub.core.audio import ffmpeg_bin

    if os.path.exists(path):
        return True
    tmp = path + ".dl"
    d = os.path.dirname(path)

    def partials() -> list[str]:
        return [f for f in os.listdir(d) if f.startswith(os.path.basename(tmp))]

    # One stuck video must cost one video, not the study (job 77003 died on a 900 s TimeoutExpired).
    try:
        r = subprocess.run([sys.executable, "-m", "yt_dlp", "-f", "bestaudio/best", "--no-playlist", "--socket-timeout", "60",
                            "--ffmpeg-location", ffmpeg_bin(), "--download-sections", f"*{start:.0f}-{start + seconds:.0f}",
                            "-o", tmp + ".%(ext)s", f"https://www.youtube.com/watch?v={vid}"],
                           capture_output=True, text=True, timeout=float(os.environ.get("P7N_FETCH_TIMEOUT", 420)))
        ok = r.returncode == 0
    except subprocess.TimeoutExpired:
        print(f"[native] {vid}: download timed out; skipped", flush=True)
        ok = False
    got = partials()
    if not ok or not got:
        for f in got:
            os.remove(os.path.join(d, f))
        return False
    src = os.path.join(os.path.dirname(path), got[0])
    subprocess.run([ffmpeg_bin(), "-nostdin", "-y", "-v", "error", "-i", src, "-ac", "1", "-ar", str(SR), path], check=False)
    os.remove(src)
    return os.path.exists(path)


def collect_lectures(lang: str, k: int, root: str, whisper, seconds: float, per_query: int) -> list[dict]:
    from isdub.core.audio import load_audio

    name = LANGS[lang]["name"]
    d = os.path.join(root, lang)
    os.makedirs(d, exist_ok=True)
    seen, out = set(), []
    for q in QUERIES:
        if len(out) >= k:
            break
        try:
            cands = search(q.format(name=name), per_query)
        except Exception as e:  # noqa: BLE001
            print(f"[native] search failed for {lang}: {e}", flush=True)
            continue
        for vid, dur, title in cands:
            if len(out) >= k or vid in seen or not (360 <= dur <= 7200):
                continue
            seen.add(vid)
            start = min(max(60.0, 0.2 * dur), max(0.0, dur - seconds - 30))
            path = os.path.join(d, f"{vid}.wav")
            try:
                if not fetch_audio(vid, path, start, seconds):
                    continue
                y, _ = load_audio(path, sr=SR)
            except Exception as e:  # noqa: BLE001  (a corrupt or partial file skips the video)
                print(f"[native] {lang}: skip {vid}: {e}", flush=True)
                continue
            if len(y) < 60 * SR:
                continue
            lid, p = "unverified", float("nan")
            if lang in WHISPER_CODES:
                segs, info = whisper.transcribe(y[: 30 * SR], beam_size=1, without_timestamps=True)
                list(segs)
                lid, p = info.language, float(info.language_probability)
                if lid != lang or p < 0.5:
                    print(f"[native] {lang}: reject {vid} ({title[:50]!r}): Whisper says {lid} {p:.2f}", flush=True)
                    continue
            out.append({"lang": lang, "id": vid, "title": title, "duration": dur, "start": start, "path": path,
                        "lid": lid, "lid_p": p})
            print(f"[native] {lang}: keep {vid} {title[:60]!r} (LID {lid} {p:.2f})", flush=True)
    return out


def lecture_clips(lec: dict, clip_s: float = 8.0, max_clips: int = 40) -> list:
    from isdub.core.audio import load_audio

    y, _ = load_audio(lec["path"], sr=SR)
    n = int(clip_s * SR)
    cps = []
    for s in range(0, len(y) - n, n):
        cp = analyse_clip(y[s: s + n], SR)
        if cp.quality.get("usable") and (not np.isfinite(cp.quality.get("snr_db", np.nan)) or cp.quality["snr_db"] >= 8):
            cps.append(cp)
        if len(cps) >= max_clips:
            break
    return cps


# --------------------------------------------------------------------------- analyses


def register_shift(lec_feats: dict, read_feats: dict, langs, n_boot: int = 1000, seed: int = 0) -> dict:
    """Per language and feature: Cohen's d (lecture - read) with a lecture-cluster bootstrap CI."""
    rng = np.random.default_rng(seed)
    out = {}
    for l in langs:
        out[l] = {}
        lecs = lec_feats.get(l, {})
        if len(lecs) < 2 or l not in read_feats:
            continue
        for f in REG_FEATURES:
            r = np.array([x.get(f, np.nan) for x in read_feats[l]], float)
            r = r[np.isfinite(r)]
            per_lec = [np.array([x.get(f, np.nan) for x in v], float) for v in lecs.values()]
            per_lec = [v[np.isfinite(v)] for v in per_lec if np.isfinite(v).any()]
            if len(r) < 10 or len(per_lec) < 2:
                continue
            def d_of(groups):
                a = np.concatenate(groups)
                sd = math.sqrt((a.var() + r.var()) / 2) + 1e-9
                return (a.mean() - r.mean()) / sd
            d = d_of(per_lec)
            bs = [d_of([per_lec[i] for i in rng.integers(0, len(per_lec), len(per_lec))]) for _ in range(n_boot)]
            out[l][f] = {"d": float(d), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                         "lecture_mean": float(np.concatenate(per_lec).mean()), "read_mean": float(r.mean())}
    consistent = {}
    for f in REG_FEATURES:
        ds = [out[l][f]["d"] for l in langs if f in out.get(l, {})]
        sig = [l for l in langs if f in out.get(l, {}) and (out[l][f]["ci95"][0] > 0 or out[l][f]["ci95"][1] < 0)]
        if ds:
            consistent[f] = {"mean_d": float(np.mean(ds)), "same_sign_share": float(max(np.mean(np.array(ds) > 0), np.mean(np.array(ds) < 0))),
                             "languages_with_ci_excluding_0": sig}
    return {"per_language": out, "across_languages": consistent}


def ordering_persistence(lec_feats, read_feats, langs) -> dict:
    from scipy.stats import spearmanr

    out = {}
    for f in REG_FEATURES:
        a, b = [], []
        for l in langs:
            if lec_feats.get(l) and read_feats.get(l):
                la = np.array([x.get(f, np.nan) for v in lec_feats[l].values() for x in v], float)
                rb = np.array([x.get(f, np.nan) for x in read_feats[l]], float)
                if np.isfinite(la).sum() > 10 and np.isfinite(rb).sum() > 10:
                    a.append(np.nanmean(la))
                    b.append(np.nanmean(rb))
        if len(a) >= 4:
            out[f] = {"spearman": float(spearmanr(a, b).correlation), "n_langs": len(a)}
    return out


def log_odds_markers(lec_tokens: Counter, ref_tokens: Counter, top: int = 15, min_count: int = 5) -> list:
    """Monroe et al. (2008) log-odds ratio with an informative Dirichlet prior; z-scored."""
    prior = lec_tokens + ref_tokens
    a0 = sum(prior.values())
    n1, n2 = sum(lec_tokens.values()), sum(ref_tokens.values())
    res = []
    for w, c in lec_tokens.items():
        if c < min_count:
            continue
        aw = prior[w]
        l1 = math.log((c + aw) / (n1 + a0 - c - aw))
        l2 = math.log((ref_tokens[w] + aw) / (n2 + a0 - ref_tokens[w] - aw))
        var = 1 / (c + aw) + 1 / (ref_tokens[w] + aw)
        res.append((w, c, (l1 - l2) / math.sqrt(var)))
    res.sort(key=lambda x: -x[2])
    return [(w, c, round(z, 2)) for w, c, z in res[:top]]


def tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[\wऀ-ൿ]+", text.lower()) if not t.isdigit()]


def fleurs_texts(lang: str, n: int = 400) -> list[str]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    p = hf_hub_download("google/fleurs", f"{LANGS[lang]['fleurs']}/validation/0000.parquet", repo_type="dataset",
                        revision="refs/convert/parquet")
    return pq.read_table(p, columns=["transcription"]).column(0).to_pylist()[:n]


# --------------------------------------------------------------------------- main


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--langs", default="bn,ta,te,hi,mr,gu,kn,ml,or")
    ap.add_argument("--lectures", type=int, default=6, help="verified lectures per language")
    ap.add_argument("--seconds", type=float, default=360.0, help="audio taken from inside each lecture")
    ap.add_argument("--per-query", type=int, default=8)
    ap.add_argument("--n-read", type=int, default=400, help="FLEURS train clips per language (read register)")
    ap.add_argument("--asr", default="medium")
    ap.add_argument("--asr-seconds", type=float, default=150.0, help="transcribed per lecture for discourse markers (0 skips)")
    ap.add_argument("--lectures-json", default="", help="reuse a previous run's lectures.json (skips search, download, LID)")
    ap.add_argument("--cnn-epochs", type=int, default=25)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--root", default="runs/p7_native/audio")
    ap.add_argument("--out", default="runs/p7_native")
    ap.add_argument("--log", default="runs/p7_native.jsonl")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.perf_counter()
    langs = [l.strip() for l in args.langs.split(",") if l.strip()]
    from faster_whisper import WhisperModel
    from p7_judge import load_split

    # read register first (forked pools before torch / CTranslate2 threads exist)
    read = trial(args, "native-register", lambda: load_split(langs, "train", args.n_read, args.workers),
                 lambda o: {f"n_{l}": len(v) for l, v in o.items()}, "FLEURS read clips")
    whisper = None
    if args.lectures_json and os.path.exists(args.lectures_json):  # job 77359 spent 7 h collecting; reuse it
        with open(args.lectures_json, encoding="utf-8") as f:
            prev = json.load(f)
        lectures = {l: [lec for lec in prev.get(l, []) if os.path.exists(lec["path"])] for l in langs}
        print(f"[native] reusing {args.lectures_json}: " + ", ".join(f"{l}={len(v)}" for l, v in lectures.items()), flush=True)
    else:
        whisper = WhisperModel(args.asr, device="cpu", compute_type="int8", cpu_threads=args.workers)
        lectures = {l: collect_lectures(l, args.lectures, args.root, whisper, args.seconds, args.per_query) for l in langs}
    with open(os.path.join(args.out, "lectures.json"), "w", encoding="utf-8") as f:
        json.dump(lectures, f, ensure_ascii=False, indent=1)

    lec_cps, lec_feats, read_feats = {}, {}, {}
    for l in langs:
        read_feats[l] = [ClipRecord.from_prosody(cp, "r", l, "s").features for cp, _, _ in read.get(l, [])]
        for lec in lectures[l]:
            cps = lecture_clips(lec)
            if cps:
                lec_cps.setdefault(l, {})[lec["id"]] = cps
                lec_feats.setdefault(l, {})[lec["id"]] = [ClipRecord.from_prosody(cp, "x", l, lec["id"]).features for cp in cps]
        print(f"[native] {l}: {len(lec_cps.get(l, {}))} lectures, {sum(len(v) for v in lec_cps.get(l, {}).values())} clips", flush=True)
    langs_ok = [l for l in langs if len(lec_cps.get(l, {})) >= 2]
    report = {"languages": langs, "languages_with_lectures": langs_ok,
              "n_lectures": {l: len(lec_cps.get(l, {})) for l in langs},
              "register_shift": register_shift(lec_feats, read_feats, langs_ok),
              "ordering_persistence": ordering_persistence(lec_feats, read_feats, langs_ok)}

    # teacher fingerprints (lecture register), saved next to the results
    from isdub.p7_regional.build import build_set, save_set

    recs = [ClipRecord.from_prosody(cp, f"{lid}-{i}", l, lid) for l in langs_ok for lid, cps in lec_cps[l].items()
            for i, cp in enumerate(cps)]
    for r in recs:
        r.features.setdefault("_median_f0", float("nan"))
    if len(langs_ok) >= 2:
        try:
            lib, fps = build_set(recs, langs_ok, {l: {"name": "YouTube lectures", "speaker_proxy": "lecture id"} for l in langs_ok},
                                 k=8, n_boot=300)
            report["teacher_fingerprints"] = save_set("lecture_" + "-".join(langs_ok), lib, fps, directory=args.out)
        except Exception as e:  # noqa: BLE001
            report["teacher_fingerprints"] = f"failed: {e!r}"

    # judges: read -> lecture, lecture -> read (lecture-grouped), lecture -> lecture (grouped CV)
    import multiprocessing  # noqa: F401  (torch is imported only from here on)

    tr_cps = [cp for l in langs_ok for cp, _, _ in read[l]]
    tr_y = [l for l in langs_ok for _ in read[l]]
    lc = [(cp, l, lid) for l in langs_ok for lid, cps in lec_cps[l].items() for cp in cps]
    L_cps, L_y, L_g = [c[0] for c in lc], [c[1] for c in lc], np.array([c[2] for c in lc])
    cross = {}
    judges_read = J.fit_judges(tr_cps, tr_y, cnn={"epochs": args.cnn_epochs})
    for jn, jd in judges_read.items():
        v = J.validate(jd, L_cps, L_y)
        post = jd.posteriors(L_cps)
        correct = []
        for lid in sorted(set(L_g)):  # a lecture is identified correctly if its mean posterior picks its language
            idx = np.flatnonzero(L_g == lid)
            mean_p = {k: float(np.mean([post[i][k] for i in idx])) for k in post[0]}
            correct.append(max(mean_p, key=mean_p.get) == L_y[idx[0]])
        lec_acc = np.mean(correct)
        cross[f"read->lecture:{jn}"] = {"clip_accuracy": v.accuracy, "chance": v.chance, "lecture_accuracy": float(lec_acc),
                                        "family": J.family_confusion(v, sorted(set(L_y)))}
    from sklearn.model_selection import GroupKFold

    for jn in ("tokens", "fpca", "cnn"):
        pred = np.empty(len(L_y), dtype=object)
        k = min(5, len(set(L_g)))
        for tr, te in GroupKFold(k).split(L_cps, L_y, L_g):
            jd = J.fit_judges([L_cps[i] for i in tr], [L_y[i] for i in tr], which=(jn,), cnn={"epochs": args.cnn_epochs})[jn]
            for i, p in zip(te, jd.posteriors([L_cps[i] for i in te])):
                pred[i] = max(p, key=p.get)
        acc = float(np.mean(pred == np.array(L_y)))
        cross[f"lecture->lecture(grouped CV):{jn}"] = {"clip_accuracy": acc}
    judges_lec = J.fit_judges(L_cps, L_y, cnn={"epochs": args.cnn_epochs})
    for jn, jd in judges_lec.items():
        v = J.validate(jd, tr_cps, tr_y)
        cross[f"lecture->read:{jn}"] = {"clip_accuracy": v.accuracy, "chance": v.chance}
    report["judges_cross_register"] = cross
    for k, v in cross.items():
        trial(args, "native-register", lambda v=v: v, lambda v: {"clip_accuracy": v["clip_accuracy"]}, k)
    with open(os.path.join(args.out, "judges.pkl"), "wb") as f:
        pickle.dump({"read": judges_read, "lecture": judges_lec, "languages": langs_ok}, f)

    write_outputs(args, report, cross, {})  # job 77359 lost everything to a time limit inside the ASR stage below

    # discourse markers
    markers = {}
    if args.asr_seconds > 0 and whisper is None:
        whisper = WhisperModel(args.asr, device="cpu", compute_type="int8", cpu_threads=args.workers)
    for l in langs_ok:
        if l not in WHISPER_CODES or args.asr_seconds <= 0:
            continue
        lt = Counter()
        from isdub.core.audio import load_audio

        for lec in lectures[l]:
            y, _ = load_audio(lec["path"], sr=SR)
            segs, _ = whisper.transcribe(y[: int(args.asr_seconds * SR)], language=l, beam_size=1, vad_filter=True)
            lt.update(tokens(" ".join(s.text for s in segs)))
        try:
            ref = Counter(t for s in fleurs_texts(l) for t in tokens(s))
        except Exception as e:  # noqa: BLE001
            print(f"[native] {l}: FLEURS texts unavailable: {e}", flush=True)
            continue
        markers[l] = {"n_tokens_lecture": sum(lt.values()), "top_over_represented": log_odds_markers(lt, ref)}
    report["discourse_markers"] = markers
    write_outputs(args, report, cross, markers)
    print(f"[native] done in {time.perf_counter() - t0:.0f}s")


def write_outputs(args, report: dict, cross: dict, markers: dict) -> None:
    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1, default=float)
    md = ["# Sounding native, part 1: teacher vs read register", "",
          "Lectures per language: " + ", ".join(f"{l}={n}" for l, n in report["n_lectures"].items()), "",
          "## Register shift (Cohen's d, lecture - read; features where the shift has the same sign in most languages)", "",
          "| feature | mean d | same-sign share | languages with CI excluding 0 |", "|---|---|---|---|"]
    for f, e in sorted(report["register_shift"]["across_languages"].items(), key=lambda kv: -abs(kv[1]["mean_d"])):
        md.append(f"| {f} | {e['mean_d']:+.2f} | {e['same_sign_share']:.2f} | {', '.join(e['languages_with_ci_excluding_0'])} |")
    md += ["", "## Language ordering across registers (Spearman over languages)", "",
           ", ".join(f"{f}: {e['spearman']:+.2f}" for f, e in report["ordering_persistence"].items()), "",
           "## Judges across registers", ""] + [f"- {k}: {v}" for k, v in cross.items()] + ["", "## Discourse markers", ""]
    md += [f"- {l}: {m['top_over_represented'][:10]}" for l, m in markers.items()]
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    main()
