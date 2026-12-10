"""P3 research question: can the lecturer's word-level emphasis be carried into the dub, audibly and without
hurting quality, in eight Indian languages?

    python experiments/p3_emphasis_transfer.py --lecture structural=data/structural --styles experiments/ada/lectures_styles.txt \
        --langs hin,ben,mar,guj,tam,tel,kan,mal --n-sent 60 --out runs/p3_transfer

Job 75009 showed that sentence-level style prompts do not carry emphasis (the "expressive" dub followed the lecturer
*less*). Emphasis is a property of one word, so it has to be moved word to word:

1. **Source emphasis**: on real English lectures, sentences with one clearly emphasised content word (fused z-score of
   pitch peak, loudness, lengthening and preceding pause, :func:`isdub.p3_prosody.analysis.word_prosody`, computed
   within the sentence; >= ``--min-z`` and ``--margin`` above the runner-up).
2. **Mapping**: NLLB translation and the mBERT/IterMax word aligner (job 77000) give the target word.
3. **Realisation**: MMS-TTS (VITS) synthesises the sentence; word boundaries come from its own duration predictor;
   the WORLD vocoder raises the target word's F0 (+``--st`` semitones), level (+``--gain`` dB) and duration
   (x``--stretch``) with raised-cosine ramps.

Conditions, all through the same WORLD analysis/synthesis so that vocoding is not confounded with emphasis:
``flat`` (vocoder only), ``transfer`` (the aligned word), ``misplaced`` (another content word; control).

Measured:

* **Recoverability**: an acoustic prominence detector that is not told where the edit is (same fusion as the source
  side, per-character lengthening) picks the most prominent word; top-1 hit rate on the intended word vs chance
  (1/n words) and vs ``flat``; exact McNemar test (paired), Holm over languages. ``misplaced`` must move the
  detector to the misplaced word (specificity).
* **Cost**: SQUIM (torchaudio) no-reference STOI/PESQ/SI-SDR and MOS (non-matching reference) for ``flat`` vs
  ``transfer``; non-inferiority margin ``--mos-margin``.
* A listening-test kit (``kit/``: which word is stressed?) for human confirmation; automatic numbers are not the
  final word.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from isdub.core import bench  # noqa: E402

SR = 16000
FAMILY = {"hin": "indo-aryan", "ben": "indo-aryan", "mar": "indo-aryan", "guj": "indo-aryan",
          "tam": "dravidian", "tel": "dravidian", "kan": "dravidian", "mal": "dravidian"}
RESULTS: list = []


def trial(args, path, fn, ev=None, variant="default", params=None):
    out, r = bench.run_trial("p3", path, fn, ev, variant=variant, params=params or {}, log_path=args.log)
    RESULTS.append(r)
    return out


# --------------------------------------------------------------------------- source emphasis


def source_sentences(lectures: dict[str, str], min_z: float, margin: float, min_words: int, max_words: int,
                     min_start: float = 0.0) -> tuple[list[dict], dict]:
    from isdub.core.audio import load_audio
    from isdub.core.types import Word
    from isdub.p3_prosody.analysis import STOPWORDS, clean_token, extract_prosody, group_sentences, word_prosody

    from p1_anchors import load_words

    out, content_z, function_z = [], [], []
    for name, d in lectures.items():
        words = [Word(w["text"], w["start"], w["end"]) for w in load_words(os.path.join(d, "words.json"))]
        y, _ = load_audio(os.path.join(d, "audio.wav"), sr=SR)
        track = extract_prosody(y, SR, method="yin")
        for g in group_sentences(words):
            ws = [words[i] for i in g]
            if not (min_words <= len(ws) <= max_words) or ws[0].start < min_start:
                continue
            wp = word_prosody(track, ws)
            for r in wp:
                (function_z if clean_token(r.text) in STOPWORDS else content_z).append(r.emphasis)
            cand = sorted([r for r in wp if clean_token(r.text) not in STOPWORDS and len(clean_token(r.text)) >= 3],
                          key=lambda r: -r.emphasis)
            if len(cand) < 2 or cand[0].emphasis < min_z or cand[0].emphasis - cand[1].emphasis < margin:
                continue
            out.append({"lecture": name, "text": " ".join(w.text for w in ws), "words": [w.text for w in ws],
                        "emph": cand[0].index, "emph_word": cand[0].text, "z": round(cand[0].emphasis, 2)})
    validity = {"content_mean_z": float(np.mean(content_z)) if content_z else float("nan"),
                "function_mean_z": float(np.mean(function_z)) if function_z else float("nan")}
    return out, validity


# --------------------------------------------------------------------------- TTS with word timings


class MMSTTS:
    """facebook/mms-tts-<lang> with per-word sample spans from its own duration predictor."""

    def __init__(self, lang: str):
        from transformers import AutoTokenizer, VitsModel

        self.tok = AutoTokenizer.from_pretrained(f"facebook/mms-tts-{lang}")
        self.model = VitsModel.from_pretrained(f"facebook/mms-tts-{lang}").eval()
        self.hop = int(np.prod(self.model.config.upsample_rates))
        self.space = self.tok.convert_tokens_to_ids(" ")
        self._logdur = None
        self.model.duration_predictor.register_forward_hook(lambda m, i, o: setattr(self, "_logdur", o))

    def __call__(self, text: str, seed: int = 0) -> tuple[np.ndarray, list[tuple[int, int]], list[str]]:
        import torch

        enc = self.tok(text, return_tensors="pt")
        torch.manual_seed(seed)
        with torch.inference_mode():
            wav = self.model(**enc).waveform[0].numpy()
        dur = torch.ceil(torch.exp(self._logdur) * enc["attention_mask"].unsqueeze(1) / self.model.speaking_rate)[0, 0].numpy()
        ends = np.cumsum(dur) * self.hop
        ids = enc["input_ids"][0].tolist()
        spans, words, cur, start = [], [], [], None
        for k, t in enumerate(ids):
            s0 = int(ends[k - 1]) if k else 0
            if t == self.space:
                if cur:
                    spans.append((start, s0))
                    words.append("".join(cur))
                cur, start = [], None
                continue
            tokstr = self.tok.convert_ids_to_tokens(t)
            if t != self.tok.pad_token_id:
                if start is None:
                    start = s0
                cur.append(tokstr)
        if cur:
            spans.append((start, int(ends[-1])))
            words.append("".join(cur))
        return wav.astype(np.float64), spans, words


# --------------------------------------------------------------------------- emphasis realisation (WORLD)


def world(y: np.ndarray, sr: int, spans: list[tuple[int, int]], target: int | None, st: float, gain_db: float,
          stretch: float, ramp_s: float = 0.03, fp: float = 5.0) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """WORLD re-synthesis; when ``target`` is given, that word gets +st semitones, +gain dB and x stretch."""
    import pyworld as pw

    x = np.ascontiguousarray(y, dtype=np.float64)
    f0, t = pw.dio(x, sr, frame_period=fp)
    f0 = pw.stonemask(x, f0, t, sr)
    sp = pw.cheaptrick(x, f0, t, sr)
    ap = pw.d4c(x, f0, t, sr)
    n = len(f0)
    spf = sr * fp / 1000
    new_spans = list(spans)
    if target is not None:
        a, b = int(spans[target][0] / spf), max(int(spans[target][1] / spf), int(spans[target][0] / spf) + 1)
        r = max(1, int(ramp_s * 1000 / fp))
        w = np.zeros(n)
        w[a:b] = 1.0
        for k in range(r):
            v = 0.5 - 0.5 * np.cos(np.pi * (k + 1) / (r + 1))
            if a - r + k >= 0:
                w[a - r + k] = max(w[a - r + k], v)
            if b + r - 1 - k < n:
                w[b + r - 1 - k] = max(w[b + r - 1 - k], v)
        f0 = np.where(f0 > 0, f0 * 2 ** (st * w / 12), 0.0)
        sp = sp * (10 ** (gain_db * w / 10))[:, None]
        m = max(b - a, 1)
        new = int(round(m * stretch))
        idx = np.r_[np.arange(a), np.linspace(a, b - 1, new), np.arange(b, n)]
        lo = np.floor(idx).astype(int)
        hi = np.minimum(lo + 1, n - 1)
        fr = (idx - lo)[:, None]
        sp = (1 - fr) * sp[lo] + fr * sp[hi]
        ap = (1 - fr) * ap[lo] + fr * ap[hi]
        f0 = f0[np.round(idx).astype(int).clip(0, n - 1)]
        add = int((new - m) * spf)
        new_spans = [(s, e) if e <= spans[target][0] else (s + add, e + add) if s >= spans[target][1] else (s, e + add)
                     for s, e in spans]
    out = pw.synthesize(np.ascontiguousarray(f0), np.ascontiguousarray(sp), np.ascontiguousarray(ap), sr, fp)
    return out.astype(np.float32), new_spans


def prominence(y: np.ndarray, sr: int, spans: list[tuple[int, int]], words: list[str]) -> np.ndarray:
    """Per-word fused prominence z (pitch peak, loudness, per-character lengthening), blind to any edit location."""
    from isdub.p3_prosody.analysis import _z, extract_prosody

    tr = extract_prosody(y, sr, method="yin")
    st = tr.semitones()
    pk, en, du = [], [], []
    for (s, e), w in zip(spans, words):
        sl = tr.frames(s / sr, e / sr)
        seg = st[sl]
        v = seg[np.isfinite(seg)]
        pk.append(float(np.percentile(v, 90)) if v.size else np.nan)
        en.append(float(tr.energy_db[sl].mean()) if tr.energy_db[sl].size else np.nan)
        du.append(np.log(max((e - s) / sr, 1e-3) / max(len(w), 1)))
    return _z(0.4 * _z(np.array(pk)) + 0.3 * _z(np.array(en)) + 0.3 * _z(np.array(du)))


# --------------------------------------------------------------------------- stats


def mcnemar_greater(a: np.ndarray, b: np.ndarray) -> float:
    """Exact one-sided McNemar: P(a hits more than b) on paired binary outcomes."""
    from scipy.stats import binomtest

    n10 = int(np.sum(a & ~b))
    n01 = int(np.sum(~a & b))
    return float(binomtest(n10, n10 + n01, 0.5, alternative="greater").pvalue) if n10 + n01 else 1.0


def holm(ps):
    order = np.argsort(ps)
    out, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        out[i] = run
    return out


class Squim:
    def __init__(self):
        import torchaudio

        self.obj = torchaudio.pipelines.SQUIM_OBJECTIVE.get_model().eval()
        self.subj = torchaudio.pipelines.SQUIM_SUBJECTIVE.get_model().eval()

    def __call__(self, y: np.ndarray, ref: np.ndarray) -> dict:
        import torch

        with torch.inference_mode():
            x = torch.tensor(y, dtype=torch.float32)[None]
            stoi, pesq, sisdr = self.obj(x)
            mos = self.subj(x, torch.tensor(ref, dtype=torch.float32)[None])
        return {"stoi": float(stoi), "pesq": float(pesq), "si_sdr": float(sisdr), "mos": float(mos)}


# --------------------------------------------------------------------------- main


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lecture", action="append", default=[], help="name=dir with audio.wav and words.json")
    ap.add_argument("--styles", help="name|source|minutes file (style lectures, downloaded and transcribed on CPU)")
    ap.add_argument("--styles-root", default="runs/p3_transfer/lectures")
    ap.add_argument("--asr", default="medium.en")
    ap.add_argument("--langs", default="hin,ben,mar,guj,tam,tel,kan,mal")
    ap.add_argument("--n-sent", type=int, default=60, help="sentences per language")
    ap.add_argument("--min-start", type=float, default=0.0,
                    help="only sentences starting at or after this second (a confirmatory run uses material the first run never saw)")
    ap.add_argument("--min-z", type=float, default=1.5)
    ap.add_argument("--margin", type=float, default=0.5)
    ap.add_argument("--min-words", type=int, default=6)
    ap.add_argument("--max-words", type=int, default=28)
    ap.add_argument("--st", type=float, default=3.0)
    ap.add_argument("--gain", type=float, default=3.0)
    ap.add_argument("--stretch", type=float, default=1.2)
    ap.add_argument("--levels", default="mild=2:2:1.1,strong=4.5:4.5:1.3",
                    help="extra emphasis strengths name=st:dB:stretch (dose-response; the primary test uses --st/--gain/--stretch)")
    ap.add_argument("--mos-margin", type=float, default=0.2)
    ap.add_argument("--kit", type=int, default=12, help="sentences per language in the listening kit")
    ap.add_argument("--mt", default="facebook/nllb-200-distilled-600M")
    ap.add_argument("--out", default="runs/p3_transfer")
    ap.add_argument("--log", default="runs/p3_transfer.jsonl")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.perf_counter()
    if os.environ.get("ISDUB_TORCH_THREADS"):
        import torch

        torch.set_num_threads(int(os.environ["ISDUB_TORCH_THREADS"]))
    from isdub.core.audio import save_audio
    from isdub.p4_chunking import alignment as AL

    from p1_anchors import prepare_extra_isolated as prepare_extra
    from p4_chunk_mt import NLLB, Translator

    levels = {}
    for spec in [s for s in args.levels.split(",") if s]:
        n_, v_ = spec.split("=")
        levels[n_] = tuple(float(x) for x in v_.split(":"))
    lect = dict(x.split("=", 1) for x in args.lecture)
    if args.styles:
        with open(args.styles, encoding="utf-8") as f:
            for ln in f:
                if ln.strip() and not ln.startswith("#"):
                    name, source, minutes = ln.strip().split("|")
                    d = prepare_extra(name, source, float(minutes), args.styles_root, args.asr)
                    if d:
                        lect[name] = d
    sents, validity = source_sentences(lect, args.min_z, args.margin, args.min_words, args.max_words, args.min_start)
    print(f"[p3t] {len(sents)} sentences with one clear emphasis from {len(lect)} lectures; detector validity "
          f"(content vs function words, mean z): {validity}", flush=True)
    rng = np.random.default_rng(0)
    sents = [sents[i] for i in rng.permutation(len(sents))[: args.n_sent]]
    mt, aligner = Translator(args.mt), AL.EmbeddingAligner("bert-base-multilingual-cased", 8)
    try:
        squim = Squim()
    except Exception as e:  # noqa: BLE001 - quality is then reported as unavailable, not invented
        squim = None
        print(f"[p3t] SQUIM unavailable: {e}", flush=True)
    report = {"validity": validity, "n_source": len(sents), "min_start_s": args.min_start,
              "params": {"st": args.st, "gain_db": args.gain, "stretch": args.stretch},
              "langs": {}}
    kit_rows = []
    for l in [x for x in args.langs.split(",") if x in NLLB]:
        t1 = time.perf_counter()
        try:
            tts = MMSTTS(l)
        except Exception as e:  # noqa: BLE001
            print(f"[p3t] {l}: no MMS-TTS ({e}); skipped", flush=True)
            continue
        hyps = mt([s["text"] for s in sents], NLLB[l])
        links = aligner.align_batch([s["words"] for s in sents], [h.split() for h in hyps])
        rows, ref_clip = [], None
        for si, (s, h, L) in enumerate(zip(sents, hyps, links)):
            tw = sorted({j for i, j in L if i == s["emph"]})
            tgt_words = h.split()
            if not tw or len(tgt_words) < 4:
                continue
            j = max(tw, key=lambda k: len(tgt_words[k]))
            try:
                y, spans, words = tts(h, seed=si)
            except Exception as e:  # noqa: BLE001
                print(f"[p3t] {l}: TTS failed on sentence {si}: {e}", flush=True)
                continue
            if len(words) != len(tgt_words):        # the tokenizer dropped or merged words; mapping unsafe
                continue
            others = [k for k in range(len(words)) if k != j and len(words[k]) >= 3 and abs(k - j) >= 2]
            if not others:
                continue
            mis = int(np.random.default_rng(si).choice(others))
            cond = {"flat": world(y, SR, spans, None, args.st, args.gain, args.stretch),
                    "transfer": world(y, SR, spans, j, args.st, args.gain, args.stretch),
                    "misplaced": world(y, SR, spans, mis, args.st, args.gain, args.stretch)}
            for name, (st_, g_, s_) in levels.items():     # dose-response: other emphasis strengths
                cond[f"transfer@{name}"] = world(y, SR, spans, j, st_, g_, s_)
            row = {"i": si, "n_words": len(words), "target": j, "misplaced": mis}
            for c, (yy, sp) in cond.items():
                p = prominence(yy, SR, sp, words)
                row[f"{c}_top"] = int(np.nanargmax(p))
                row[f"{c}_z_target"] = float(p[j])
                row[f"{c}_z_mis"] = float(p[mis])
            if squim is not None:
                if ref_clip is None:
                    ref_clip = cond["flat"][0]
                else:
                    for c in ["flat", "transfer"] + [f"transfer@{n}" for n in levels]:
                        row.update({f"{c}_{k}": v for k, v in squim(cond[c][0], ref_clip).items()})
            rows.append(row)
            if len([r for r in rows]) <= args.kit:
                kd = os.path.join(args.out, "kit", l)
                os.makedirs(kd, exist_ok=True)
                order = ["flat", "transfer", "misplaced"]
                np.random.default_rng(1000 + si).shuffle(order)
                for k, c in enumerate(order):
                    save_audio(os.path.join(kd, f"s{si:03d}_{'abc'[k]}.wav"), cond[c][0], SR)
                kit_rows.append({"lang": l, "sentence": si, "text": h, "words": " | ".join(words),
                                 **{f"clip_{'abc'[k]}": c for k, c in enumerate(order)},
                                 "transfer_word": words[j], "misplaced_word": words[mis], "source": s["text"], "source_word": s["emph_word"]})
        if len(rows) < 10:
            print(f"[p3t] {l}: only {len(rows)} usable sentences; skipped", flush=True)
            continue
        hit = {c: np.array([r[f"{c}_top"] == r["target"] for r in rows]) for c in ("flat", "transfer", "misplaced")}
        mis_hit = np.array([r["misplaced_top"] == r["misplaced"] for r in rows])
        dose = {}
        for n_, (st_, g_, s_) in levels.items():
            h_ = np.array([r[f"transfer@{n_}_top"] == r["target"] for r in rows])
            dose[n_] = {"st": st_, "gain_db": g_, "stretch": s_, "top1": float(h_.mean()),
                        "p_vs_flat": mcnemar_greater(h_, hit["flat"])}
            if squim is not None and any(f"transfer@{n_}_mos" in r for r in rows):
                dose[n_]["mos"] = float(np.mean([r[f"transfer@{n_}_mos"] for r in rows if f"transfer@{n_}_mos" in r]))
        res = {"family": FAMILY.get(l), "n": len(rows), "chance": float(np.mean([1 / r["n_words"] for r in rows])),
               "top1": {c: float(v.mean()) for c, v in hit.items()}, "dose_response": dose,
               "misplaced_moves_detector": float(mis_hit.mean()),
               "p_transfer_vs_flat": mcnemar_greater(hit["transfer"], hit["flat"]),
               "z_target": {c: float(np.mean([r[f"{c}_z_target"] for r in rows])) for c in ("flat", "transfer", "misplaced")}}
        if squim is not None and any("flat_mos" in r for r in rows):
            q = [r for r in rows if "flat_mos" in r]
            res["quality"] = {k: {"flat": float(np.mean([r[f"flat_{k}"] for r in q])),
                                  "transfer": float(np.mean([r[f"transfer_{k}"] for r in q]))} for k in ("mos", "stoi", "pesq", "si_sdr")}
            d = np.array([r["transfer_mos"] - r["flat_mos"] for r in q])
            bs = [d[np.random.default_rng(b).integers(0, len(d), len(d))].mean() for b in range(2000)]
            res["quality"]["mos_diff_ci"] = [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            res["quality"]["non_inferior"] = bool(np.percentile(bs, 2.5) > -args.mos_margin)
        report["langs"][l] = res
        print(f"[p3t] {l}: n={len(rows)} top-1 on the intended word: flat {res['top1']['flat']:.2f}, transfer "
              f"{res['top1']['transfer']:.2f} (chance {res['chance']:.2f}); misplaced moves detector "
              f"{res['misplaced_moves_detector']:.2f}; p={res['p_transfer_vs_flat']:.2g} in {time.perf_counter() - t1:.0f}s", flush=True)
        trial(args, "emphasis-transfer", lambda r=res: r, lambda r: {"top1_flat": r["top1"]["flat"], "top1_transfer": r["top1"]["transfer"],
                                                                     "chance": r["chance"], "mis_moves": r["misplaced_moves_detector"]}, l, {"n": res["n"]})
    ls = list(report["langs"])
    for l, ph in zip(ls, holm([report["langs"][l]["p_transfer_vs_flat"] for l in ls])):
        report["langs"][l]["p_holm"] = ph
    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, ensure_ascii=False, default=float)
    if kit_rows:
        with open(os.path.join(args.out, "kit", "answer_key.csv"), "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(kit_rows[0]))
            w.writeheader()
            w.writerows(kit_rows)
    md = ["# P3: word-level emphasis transfer", "", f"Source sentences with one clear emphasis: {len(sents)}; detector validity "
          f"(mean z, content vs function words): {validity['content_mean_z']:.2f} vs {validity['function_mean_z']:.2f}", "",
          f"Primary transfer: +{args.st:g} st, +{args.gain:g} dB, x{args.stretch:g} duration; sentences starting at or after "
          f"{args.min_start:g} s", "",
          "| lang | family | n | chance | top-1 flat | top-1 transfer | Holm p | misplaced moves detector | MOS flat -> transfer [95% CI of diff] |",
          "|---|---|---|---|---|---|---|---|---|"]
    for l, r in report["langs"].items():
        q = r.get("quality")
        qc = f"{q['mos']['flat']:.2f} -> {q['mos']['transfer']:.2f} [{q['mos_diff_ci'][1]:+.2f}, {q['mos_diff_ci'][2]:+.2f}]" if q else "n/a"
        md.append(f"| {l} | {r['family']} | {r['n']} | {r['chance']:.2f} | {r['top1']['flat']:.2f} | {r['top1']['transfer']:.2f} | "
                  f"{r['p_holm']:.2g} | {r['misplaced_moves_detector']:.2f} | {qc} |")
    md += ["", "Dose-response (top-1 on the intended word; MOS) per emphasis strength:", ""]
    for l, r in report["langs"].items():
        cells = [f"primary {r['top1']['transfer']:.2f}" + (f" / MOS {r['quality']['mos']['transfer']:.2f}" if r.get("quality") else "")]
        cells += [f"{n} {d['top1']:.2f}" + (f" / MOS {d['mos']:.2f}" if "mos" in d else "") for n, d in r["dose_response"].items()]
        md.append(f"- {l}: flat {r['top1']['flat']:.2f}; " + "; ".join(cells))
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"[p3t] done in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
