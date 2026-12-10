"""Sounding like a teacher: move TTS prosody toward the measured native-teacher register, judged on real lectures.

    python experiments/p7_teacher_prosody.py --lectures-json <78738>/p7_native/lectures.json --out runs/p7_teacher

Job 78738 found that native teachers in all 9 languages speak with a wider pitch range, more phrase-to-phrase
pitch variation, and more and longer pauses than read speech (FLEURS). A dub voiced by an off-the-shelf TTS
(MMS-TTS, trained on read Bible speech) inherits read prosody. This study:

1. **Judges** (per language, lecture vs read, clips grouped by lecture in 5-fold CV): ``summary``, logistic
   regression on the 18 register features; ``fpca``, phrase-contour shapes; ``tokens``, prosodic token n-grams.
   ``fpca`` and ``tokens`` never see the summary statistics the edits target, so they are the less circular test.
2. **TTS clips.** 2-3 Shiksha target-language sentences (about 8 s) are synthesised with MMS-TTS, then
   re-synthesised with WORLD (``flat``) so every condition shares the same vocoder.
3. **Edits.**
   - ``range``: pitch range scaled toward the lecture median f0_std (k <= 2.5).
   - ``phrase``: per-phrase pitch offsets, sized from the lecture-minus-read phrase-level spread.
   - ``pauses``: silences at phrase boundaries, with count and length matched to the lecture pause rate and
     mean pause.
   - ``teacher``: all three.
   - Controls: ``jitter`` adds smooth random pitch noise with the same added pitch variance as ``teacher``;
     ``randpause`` puts the same pauses at random word boundaries; ``unstructured`` combines both.
4. **Hypotheses**, Holm over languages:
   - H1: flat TTS is judged read (P(lecture) < 0.5).
   - H2: teacher > flat on every judge.
   - H3: teacher > unstructured.
   - H4: SQUIM MOS for teacher is non-inferior to flat (margin 0.2).
   A blind A/B listening kit (flat vs teacher) is written for the human test.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from isdub.core import bench  # noqa: E402

SR = 16000
MMS = {"hi": "hin", "bn": "ben", "mr": "mar", "gu": "guj", "ta": "tam", "te": "tel", "kn": "kan", "ml": "mal", "or": "ory"}
FLEURS_LANGS = ["bn", "ta", "te", "hi", "mr", "gu", "kn", "ml", "or"]  # 77359's order: reuses its decoded cache
PUNCT = re.compile(r"[,;:।॥.?!|]+$")
CONDS = ["flat", "range", "phrase", "pauses", "teacher", "jitter", "randpause", "unstructured"]
RESULTS: list = []


def trial(args, path, fn, ev=None, variant="default", params=None):
    out, r = bench.run_trial("p7", path, fn, ev, variant=variant, params=params or {}, log_path=args.log)
    RESULTS.append(r)
    return out


# --------------------------------------------------------------------------- text


def shiksha_sentences(langs3: list[str], dataset: str, cache_dir: str, n: int, min_w: int, max_w: int, seed: int) -> dict:
    from p2_mine_lexicon import hub_files, iter_rows

    import isdub.p2_codemix.term_propensity as TP

    out = {l: [] for l in langs3}
    seen = {l: set() for l in langs3}
    for p in hub_files(dataset, cache_dir):
        for r in iter_rows(p):
            s, t = TP.lang_code(r.get("src_lang")), TP.lang_code(r.get("tgt_lang"))
            l, x = (t, r.get("tgt_text")) if s == "eng" and t in out else (s, r.get("src_text")) if t == "eng" and s in out else (None, None)
            if l is None or not isinstance(x, str) or len(out[l]) >= 20 * n:
                continue
            w = x.split()
            if min_w <= len(w) <= max_w and x not in seen[l] and not re.search(r"[A-Za-z]{3,}", x):
                seen[l].add(x)
                out[l].append(x.strip())
        if all(len(v) >= 20 * n for v in out.values()):
            break
    rng = np.random.default_rng(seed)
    return {l: [v[i] for i in rng.permutation(len(v))] for l, v in out.items()}


def make_passages(sents: list[str], n: int, target_words: tuple[int, int]) -> list[str]:
    out, cur = [], []
    for s in sents:
        cur.append(s if PUNCT.search(s) else s + " ।")
        nw = sum(len(c.split()) for c in cur)
        if nw >= target_words[0]:
            if nw <= target_words[1]:
                out.append(" ".join(cur))
            cur = []
        if len(out) >= n:
            break
    return out


# --------------------------------------------------------------------------- edits


def text_words(text: str) -> tuple[list[str], set[int]]:
    """Words as MMS-TTS sees them (punctuation-only tokens such as a free-standing danda are dropped by its
    tokenizer) and the indices of words followed by punctuation."""
    words, br = [], set()
    for t in text.split():
        if re.fullmatch(r"[^\w]+", t):
            if words:
                br.add(len(words) - 1)
            continue
        words.append(t)
        if PUNCT.search(t):
            br.add(len(words) - 1)
    return words, br


def phrase_breaks(text: str, n_words: int, max_len: int = 7) -> list[int]:
    """Indices b: a phrase ends after word b. Punctuation when the TTS kept the word count; else every ~max_len.

    Fixed after job 79547: make_passages separates the danda (" ।"), MMS drops it, so the raw token count never
    matched and every passage fell back to a break every ~7 words regardless of the sentence ends."""
    words, brs = text_words(text)
    br = sorted(b for b in brs if b < n_words - 1) if len(words) == n_words else []
    out, last = [], -1
    for b in sorted(set(br)):
        while b - last > max_len + 2:  # split very long phrases
            last += max_len
            out.append(last)
        out.append(b)
        last = b
    while n_words - 1 - last > max_len + 2:
        last += max_len
        out.append(last)
    return out


def ramp_weights(n: int, a: int, b: int, r: int) -> np.ndarray:
    w = np.zeros(n)
    w[max(a, 0):min(b, n)] = 1.0
    for k in range(r):
        v = 0.5 - 0.5 * np.cos(np.pi * (k + 1) / (r + 1))
        if 0 <= a - r + k < n:
            w[a - r + k] = max(w[a - r + k], v)
        if 0 <= b + r - 1 - k < n:
            w[b + r - 1 - k] = max(w[b + r - 1 - k], v)
    return w


class Edits:
    """WORLD analysis of one TTS clip, then pitch edits and pause insertion on the shared parameters."""

    def __init__(self, y: np.ndarray, spans: list[tuple[int, int]], breaks: list[int], fp: float = 5.0):
        import pyworld as pw

        self.fp, self.spf = fp, SR * fp / 1000
        x = np.ascontiguousarray(y, dtype=np.float64)
        f0, t = pw.dio(x, SR, frame_period=fp)
        self.f0 = pw.stonemask(x, f0, t, SR)
        self.sp = pw.cheaptrick(x, self.f0, t, SR)
        self.ap = pw.d4c(x, self.f0, t, SR)
        self.spans, self.breaks = spans, breaks
        v = self.f0 > 0
        self.st = np.where(v, 12 * np.log2(np.maximum(self.f0, 1) / 100.0), np.nan)
        self.med = float(np.nanmedian(self.st)) if v.any() else 0.0
        self.sd = float(np.nanstd(self.st)) if v.any() else 0.0

    def synth(self, st: np.ndarray) -> np.ndarray:
        import pyworld as pw

        f0 = np.where(np.isfinite(st), 100.0 * 2 ** (np.nan_to_num(st) / 12), 0.0)
        return pw.synthesize(np.ascontiguousarray(f0), self.sp, self.ap, SR, self.fp).astype(np.float64)

    def ranged(self, k: float) -> np.ndarray:
        return self.med + k * (self.st - self.med)

    def phrased(self, st: np.ndarray, sd: float, rng) -> np.ndarray:
        n, out = len(st), st.copy()
        edges = [0] + [b + 1 for b in self.breaks] + [len(self.spans)]
        offs = rng.normal(0, sd, len(edges) - 1)
        offs -= offs.mean()
        for (a, b), o in zip(zip(edges[:-1], edges[1:]), offs):
            if b <= a:
                continue
            fa, fb = int(self.spans[a][0] / self.spf), int(self.spans[b - 1][1] / self.spf)
            out = out + o * ramp_weights(n, fa, fb, 6)
        return out

    def jittered(self, add_sd: float, rng) -> np.ndarray:
        n = len(self.st)
        z = rng.normal(0, 1, n + 80)
        z = np.convolve(z, np.hanning(41) / np.hanning(41).sum(), mode="same")[40:40 + n]
        z = (z - z.mean()) / (z.std() + 1e-9)
        return self.st + add_sd * z


def insert_pauses(y: np.ndarray, spans: list[tuple[int, int]], after: list[int], durs: list[float], rng) -> np.ndarray:
    """Silence (at -60 dB noise) between word ``b`` and ``b+1`` for each b in ``after``."""
    cuts = []
    for b, d in zip(after, durs):
        if b + 1 >= len(spans):
            continue
        at = int((spans[b][1] + spans[b + 1][0]) / 2)
        cuts.append((min(at, len(y)), d))
    out, last = [], 0
    floor = 10 ** (-60 / 20) * (np.std(y) + 1e-9)
    for at, d in sorted(cuts):
        out += [y[last:at], rng.normal(0, floor, int(d * SR))]
        last = at
    out.append(y[last:])
    return np.concatenate(out)


def pause_plan(n_add: int, mean_s: float, breaks: list[int], n_words: int, rng, random_pos: bool) -> tuple[list[int], list[float]]:
    pool = breaks if not random_pos else [i for i in range(n_words - 1) if i not in set(breaks)] or list(range(n_words - 1))
    if not pool or n_add <= 0:
        return [], []
    pos = sorted(rng.choice(pool, size=min(n_add, len(pool)), replace=False).tolist())
    shape = 2.0
    durs = np.clip(rng.gamma(shape, mean_s / shape, len(pos)), 0.15, 1.6).tolist()
    return pos, durs


# --------------------------------------------------------------------------- judges


def feat_matrix(cps, names):
    return np.array([[cp.features().get(f, np.nan) for f in names] for cp in cps], float)


class SummaryJudge:
    def __init__(self, names):
        self.names = names

    def fit(self, cps, y):
        from sklearn.linear_model import LogisticRegression

        X = feat_matrix(cps, self.names)
        self.med = np.nanmedian(X, 0)
        self.med = np.where(np.isfinite(self.med), self.med, 0.0)
        X = np.where(np.isfinite(X), X, self.med)
        self.mu, self.sdv = X.mean(0), X.std(0) + 1e-9
        self.m = LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced").fit((X - self.mu) / self.sdv, y)
        return self

    def p_lecture(self, cps):
        X = feat_matrix(cps, self.names)
        X = np.where(np.isfinite(X), X, self.med)
        return self.m.predict_proba((X - self.mu) / self.sdv)[:, 1]


class ProsodyJudge:
    """Binary wrapper around the P7 judges (labels 'lecture' / 'read')."""

    def __init__(self, kind, epochs=25):
        self.kind, self.epochs = kind, epochs

    def fit(self, cps, y):
        from isdub.p7_regional import judge as J

        kw = {"cnn": {"epochs": self.epochs}} if self.kind == "cnn" else {}
        self.j = J.fit_judges(cps, ["lecture" if v else "read" for v in y], which=(self.kind,), **kw)[self.kind]
        return self

    def p_lecture(self, cps):
        return np.array([p.get("lecture", 0.0) for p in self.j.posteriors(cps)])


def make_judge(kind, names, epochs):
    return SummaryJudge(names) if kind == "summary" else ProsodyJudge(kind, epochs)


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def judge_validity(kind, names, cps, y, groups, epochs, folds=5) -> dict:
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    pred = np.zeros(len(y))
    for tr, te in GroupKFold(min(folds, len(set(groups)))).split(cps, y, groups):
        j = make_judge(kind, names, epochs).fit([cps[i] for i in tr], y[tr])
        pred[te] = j.p_lecture([cps[i] for i in te])
    lg = logit(pred)
    return {"cv_auc": float(roc_auc_score(y, pred)), "lecture_logit": float(lg[y == 1].mean()), "read_logit": float(lg[y == 0].mean()),
            "cv_acc": float(np.mean((pred > 0.5) == y))}


# --------------------------------------------------------------------------- stats


def paired(a, b, alternative="greater", n_boot=2000, seed=0) -> dict:
    from scipy.stats import wilcoxon

    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    p = float(wilcoxon(d, alternative=alternative).pvalue) if np.any(d) else 1.0
    return {"mean": float(d.mean()), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "p": p, "n": int(len(d))}


def holm(ps):
    order = np.argsort(ps)
    out, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        out[i] = run
    return out


# --------------------------------------------------------------------------- main


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--langs", default="hi,bn,mr,gu,ta,te,kn,ml")
    ap.add_argument("--lectures-json", required=True, help="lectures.json from p7_native_register (audio paths)")
    ap.add_argument("--n-read", type=int, default=400)
    ap.add_argument("--n-clips", type=int, default=50, help="TTS passages per language")
    ap.add_argument("--judges", default="summary,fpca,tokens")
    ap.add_argument("--cnn-epochs", type=int, default=25)
    ap.add_argument("--max-k", type=float, default=2.5)
    ap.add_argument("--mos-margin", type=float, default=0.2)
    ap.add_argument("--kit", type=int, default=20)
    ap.add_argument("--dataset", default="SPRINGLab/shiksha")
    ap.add_argument("--hub", default="", help="Shiksha download cache (default <out>/hub)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--smoke", action="store_true", help="local test: lectures/read are synthetic TTS variants")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/p7_teacher")
    ap.add_argument("--log", default="runs/p7_teacher.jsonl")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.perf_counter()
    from isdub.core.audio import save_audio
    from isdub.p7_regional.features import analyse_clip

    from p3_emphasis_transfer import MMSTTS, Squim
    from p7_native_register import REG_FEATURES, lecture_clips

    langs = [l for l in args.langs.split(",") if l in MMS]
    kinds = [k for k in args.judges.split(",") if k]
    with open(args.lectures_json, encoding="utf-8") as f:
        lectures = json.load(f)
    if not args.smoke:
        from p7_judge import load_split

        read = load_split(FLEURS_LANGS, "train", args.n_read, args.workers)
        texts = shiksha_sentences([MMS[l] for l in langs], args.dataset, args.hub or os.path.join(args.out, "hub"), args.n_clips, 6, 22, args.seed)
    else:
        read, texts = {}, {}
    try:
        squim = Squim()
    except Exception as e:  # noqa: BLE001
        squim = None
        print(f"[p7tp] SQUIM unavailable: {e}", flush=True)
    report = {"config": vars(args), "langs": {}}
    kit_key = []
    for l in langs:
        t1 = time.perf_counter()
        rng = np.random.default_rng(args.seed)
        try:
            tts = MMSTTS(MMS[l])
        except Exception as e:  # noqa: BLE001
            print(f"[p7tp] {l}: no MMS-TTS ({e}); skipped", flush=True)
            continue
        if args.smoke:
            passages = [p for p in lectures.get(l, [])]  # smoke: lectures.json holds raw passages
            lec_cps, lec_g, read_cps = [], [], []
            for i, p in enumerate(passages):
                y, sp, w = tts(p, seed=i)
                e = Edits(y, sp, phrase_breaks(p, len(w)))
                read_cps.append(analyse_clip(e.synth(e.st), SR))
                yy = insert_pauses(e.synth(e.phrased(e.ranged(1.8), 2.0, rng)), sp, phrase_breaks(p, len(w), 4), [0.5] * 10, rng)
                lec_cps.append(analyse_clip(yy, SR))
                lec_g.append(f"L{i % 3}")
            passages = passages[: max(4, len(passages) // 2)]
        else:
            lec_cps, lec_g = [], []
            for lec in lectures.get(l, []):
                if not os.path.exists(lec["path"]):
                    continue
                cps = lecture_clips(lec)
                lec_cps += cps
                lec_g += [lec["id"]] * len(cps)
            read_cps = [cp for cp, _, _ in read.get(l, [])]
            passages = make_passages(texts.get(MMS[l], []), args.n_clips, (22, 40))
        if len(set(lec_g)) < 2 or len(read_cps) < (4 if args.smoke else 20) or not passages:
            print(f"[p7tp] {l}: not enough data (lectures {len(set(lec_g))}, read {len(read_cps)}, passages {len(passages)})", flush=True)
            continue
        cps = lec_cps + read_cps
        y = np.array([1] * len(lec_cps) + [0] * len(read_cps))
        groups = np.array(lec_g + [f"read{i % 5}" for i in range(len(read_cps))])
        F_lec, F_read = feat_matrix(lec_cps, REG_FEATURES), feat_matrix(read_cps, REG_FEATURES)
        med = lambda F, f: float(np.nanmedian(F[:, REG_FEATURES.index(f)]))  # noqa: E731
        target = {"f0_std_st": med(F_lec, "f0_std_st"), "pause_rate": med(F_lec, "pause_rate"), "pause_mean_s": med(F_lec, "pause_mean_s"),
                  "phrase_sd": float(np.sqrt(max(med(F_lec, "phrase_level_std_st") ** 2 - med(F_read, "phrase_level_std_st") ** 2, 0.25)))}
        judges, validity = {}, {}
        for k in kinds:
            validity[k] = judge_validity(k, REG_FEATURES, cps, y, groups, args.cnn_epochs)
            judges[k] = make_judge(k, REG_FEATURES, args.cnn_epochs).fit(cps, y)
        print(f"[p7tp] {l}: judges " + ", ".join(f"{k} AUC {v['cv_auc']:.3f}" for k, v in validity.items()) +
              f"; targets {json.dumps({k: round(v, 3) for k, v in target.items()})}", flush=True)

        rows, clips, ref_clip = [], {c: [] for c in CONDS}, None
        for pi, text in enumerate(passages):
            try:
                y0, spans, words = tts(text, seed=pi)
            except Exception as e:  # noqa: BLE001
                print(f"[p7tp] {l}: TTS failed: {e}", flush=True)
                continue
            if len(words) < 8:
                continue
            br = phrase_breaks(text, len(words))
            e = Edits(y0, spans, br)
            if not np.isfinite(e.sd) or e.sd <= 0:
                continue
            prng = np.random.default_rng(args.seed * 1000 + pi)
            k = float(np.clip(target["f0_std_st"] / e.sd, 1.0, args.max_k))
            st_teacher = e.phrased(e.ranged(k), target["phrase_sd"], prng)
            add_sd = float(np.sqrt(max(np.nanvar(st_teacher) - e.sd ** 2, 0.0)))
            flat = e.synth(e.st)
            dur = len(flat) / SR
            flat_rate = analyse_clip(flat, SR).features().get("pause_rate", 0.0)
            flat_rate = 0.0 if not np.isfinite(flat_rate) else flat_rate
            n_add = int(round(max(0.0, target["pause_rate"] - flat_rate) * dur))
            pos, durs = pause_plan(n_add, target["pause_mean_s"], br, len(words), prng, False)
            rpos, _ = pause_plan(len(pos), target["pause_mean_s"], br, len(words), prng, True)
            ys = {"flat": flat, "range": e.synth(e.ranged(k)), "phrase": e.synth(e.phrased(e.st, target["phrase_sd"], np.random.default_rng(pi)))}
            ys["pauses"] = insert_pauses(flat, spans, pos, durs, prng)
            ys["teacher"] = insert_pauses(e.synth(st_teacher), spans, pos, durs, prng)
            ys["jitter"] = e.synth(e.jittered(add_sd, prng))
            ys["randpause"] = insert_pauses(flat, spans, rpos, durs[: len(rpos)], prng)
            ys["unstructured"] = insert_pauses(ys["jitter"], spans, rpos, durs[: len(rpos)], prng)
            row = {"i": pi, "n_words": len(words), "k": k, "n_pauses": len(pos), "dur_s": dur}
            ok = True
            for c, yy in ys.items():
                cp = analyse_clip(yy, SR)
                if not cp.quality.get("usable"):
                    ok = False
                    break
                clips[c].append(cp)
            if not ok:
                for c in ys:
                    if len(clips[c]) > len(rows):
                        clips[c].pop()
                continue
            if squim is not None:
                if ref_clip is None:
                    ref_clip = flat.astype(np.float32)
                for c in ("flat", "teacher", "unstructured"):
                    try:
                        row.update({f"{c}_{q}": v for q, v in squim(ys[c].astype(np.float32), ref_clip).items()})
                    except Exception as ex:  # noqa: BLE001
                        print(f"[p7tp] squim failed: {ex}", flush=True)
            rows.append(row)
            if len(rows) <= args.kit:
                kd = os.path.join(args.out, "kit", l)
                os.makedirs(kd, exist_ok=True)
                order = ["flat", "teacher"]
                np.random.default_rng(7000 + pi).shuffle(order)
                for kk, c in enumerate(order):
                    save_audio(os.path.join(kd, f"p{pi:03d}_{'ab'[kk]}.wav"), ys[c].astype(np.float32), SR)
                kit_key.append({"lang": l, "item": f"p{pi:03d}", "a": order[0], "b": order[1], "text": text})
            if len(rows) <= 3:
                ed = os.path.join(args.out, "examples", l)
                os.makedirs(ed, exist_ok=True)
                for c in ("flat", "teacher", "unstructured"):
                    save_audio(os.path.join(ed, f"p{pi:03d}_{c}.wav"), ys[c].astype(np.float32), SR)
        if len(rows) < (4 if args.smoke else 8):
            print(f"[p7tp] {l}: only {len(rows)} usable passages; skipped", flush=True)
            continue
        per_judge = {}
        for kname, j in judges.items():
            lg = {c: logit(j.p_lecture(clips[c])) for c in CONDS}
            val = validity[kname]
            gap = val["lecture_logit"] - val["read_logit"]
            tests = {c: paired(lg[c], lg["flat"]) for c in CONDS if c != "flat"}
            tests["teacher_vs_unstructured"] = paired(lg["teacher"], lg["unstructured"])
            tests["range_vs_jitter"] = paired(lg["range"], lg["jitter"])
            tests["pauses_vs_randpause"] = paired(lg["pauses"], lg["randpause"])
            for t in tests.values():
                t["gap_closed"] = t["mean"] / gap if gap > 0 else float("nan")
            per_judge[kname] = {"validity": val, "gap_logit": gap, "tests": tests,
                                "p_lecture": {c: float(np.mean(1 / (1 + np.exp(-v)))) for c, v in lg.items()},
                                "share_judged_lecture": {c: float(np.mean(v > 0)) for c, v in lg.items()}}
        res = {"n_passages": len(rows), "n_lecture_clips": len(lec_cps), "n_lectures": len(set(lec_g)), "n_read_clips": len(read_cps),
               "targets": target, "mean_k": float(np.mean([r["k"] for r in rows])), "mean_pauses_added": float(np.mean([r["n_pauses"] for r in rows])),
               "judges": per_judge,
               "features": {c: {f: float(np.nanmedian(feat_matrix(clips[c], REG_FEATURES)[:, i])) for i, f in enumerate(REG_FEATURES)}
                            for c in ("flat", "teacher", "unstructured")},
               "features_lecture": {f: float(np.nanmedian(F_lec[:, i])) for i, f in enumerate(REG_FEATURES)},
               "features_read": {f: float(np.nanmedian(F_read[:, i])) for i, f in enumerate(REG_FEATURES)}}
        if squim is not None and any("flat_mos" in r for r in rows):
            q = [r for r in rows if "flat_mos" in r and "teacher_mos" in r]
            res["quality"] = {c: {m: float(np.mean([r[f"{c}_{m}"] for r in q])) for m in ("mos", "stoi", "pesq", "si_sdr")}
                              for c in ("flat", "teacher", "unstructured")}
            d = np.array([r["teacher_mos"] - r["flat_mos"] for r in q])
            bs = [d[np.random.default_rng(b).integers(0, len(d), len(d))].mean() for b in range(2000)]
            res["quality"]["teacher_minus_flat_mos"] = [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            res["quality"]["non_inferior"] = bool(np.percentile(bs, 2.5) > -args.mos_margin)
        report["langs"][l] = res
        for kname, pj in per_judge.items():
            t = pj["tests"]
            print(f"[p7tp] {l} [{kname}] AUC {pj['validity']['cv_auc']:.3f}; P(lecture) flat {pj['p_lecture']['flat']:.2f} -> teacher "
                  f"{pj['p_lecture']['teacher']:.2f} (unstructured {pj['p_lecture']['unstructured']:.2f}); gap closed teacher "
                  f"{t['teacher']['gap_closed']:.2f}, vs unstructured {t['teacher_vs_unstructured']['gap_closed']:+.2f}", flush=True)
        print(f"[p7tp] {l}: {len(rows)} passages, k {res['mean_k']:.2f}, +{res['mean_pauses_added']:.1f} pauses, "
              f"MOS {json.dumps(res.get('quality', {}).get('teacher_minus_flat_mos'))} in {time.perf_counter() - t1:.0f}s", flush=True)
        trial(args, "teacher-prosody", lambda r=res: r,
              lambda r: {f"gap_closed_{k}": v["tests"]["teacher"]["gap_closed"] for k, v in r["judges"].items()}, l)

    ls = list(report["langs"])
    for k in kinds:
        for tn in ("teacher", "teacher_vs_unstructured", "range", "phrase", "pauses", "range_vs_jitter", "pauses_vs_randpause"):
            idx = [l for l in ls if k in report["langs"][l]["judges"]]
            for l, q in zip(idx, holm([report["langs"][l]["judges"][k]["tests"][tn]["p"] for l in idx]) if idx else []):
                report["langs"][l]["judges"][k]["tests"][tn]["p_holm"] = q
    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1, default=float)
    if kit_key:
        with open(os.path.join(args.out, "kit", "answer_key.csv"), "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(kit_key[0]))
            w.writeheader()
            w.writerows(kit_key)

    def cell(t):
        return f"{t['gap_closed']:+.2f} (p={t.get('p_holm', t['p']):.2g})"

    md = ["# P7: sounding like a teacher (TTS prosody moved toward the native-teacher register)", "",
          "Judges: lecture vs read clips of the same language, 5-fold CV grouped by lecture. Gap closed = mean logit change /",
          "(lecture - read mean CV logit). p = one-sided Wilcoxon, Holm over languages.", "",
          "| lang | judge | AUC | P(lecture) flat -> teacher | teacher vs flat | teacher vs unstructured | range | phrase | pauses | MOS teacher - flat [95% CI] |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for l in ls:
        r = report["langs"][l]
        q = r.get("quality", {}).get("teacher_minus_flat_mos")
        qs = f"{q[0]:+.2f} [{q[1]:+.2f}, {q[2]:+.2f}]" if q else "n/a"
        for k, pj in r["judges"].items():
            t = pj["tests"]
            md.append(f"| {l} | {k} | {pj['validity']['cv_auc']:.3f} | {pj['p_lecture']['flat']:.2f} -> {pj['p_lecture']['teacher']:.2f} | "
                      f"{cell(t['teacher'])} | {cell(t['teacher_vs_unstructured'])} | {cell(t['range'])} | {cell(t['phrase'])} | "
                      f"{cell(t['pauses'])} | {qs} |")
    md += ["", "Feature medians (flat TTS / teacher edit / real lectures / read speech):", ""]
    for l in ls:
        r = report["langs"][l]
        md.append(f"- {l}: " + "; ".join(f"{f} {r['features']['flat'][f]:.2f}/{r['features']['teacher'][f]:.2f}/"
                                         f"{r['features_lecture'][f]:.2f}/{r['features_read'][f]:.2f}"
                                         for f in ("f0_std_st", "f0_range_st", "phrase_level_std_st", "pause_rate", "pause_mean_s")))
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"[p7tp] done in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
