"""Sounding native, part 3 (GPU): which levers make a dubbed lecture sound like a native teacher of each language?

    python experiments/p7_native_dub.py --langs ben,tam,tel,hin,mar,guj,kan,mal --n 20 \
        --lexicon-dir runs/p2_loanword --native-dir runs/p7_native --out runs/p7_native_dub

Factorial design per target language L, on human-written NPTEL sentences of L that contain an English term:

* **voice**: L's own Indic Parler-TTS speaker vs a non-native one (Hindi's Divya; Bengali's Aditi for Hindi). Female
  voices throughout, because Tamil's speakers are both female;
* **terms**: the English term as human translators spell it in L (part 2's pronunciation lexicon) vs Latin script;
* **prosody** (on native voice + native spelling): none vs transplant toward L's *teacher* fingerprint (part 1)
  vs toward L's *read-speech* fingerprint.

Scored per clip by three judges that measure different things:
* Whisper language-ID posterior P(L): segmental and phonotactic nativeness;
* the P7 prosody-only judges (part 1, trained on natural speech): P(L) from F0, energy and timing only;
* term survival: whether Whisper's L transcript contains the term (Latin or native spelling, skeleton match).

A listening kit (WAVs + ``manifest.csv``, MUSHRA-style nativeness / intelligibility columns) is written for native
listeners. Paired one-sided Wilcoxon tests per factor, Holm-corrected over languages.

``--tts none`` replaces Parler with a speech-like placeholder, so the pipeline can be tested without a GPU.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from isdub.core import bench  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
TWO = {"hin": "hi", "ben": "bn", "mar": "mr", "guj": "gu", "tam": "ta", "tel": "te", "kan": "kn", "mal": "ml", "ori": "or"}
NATIVE_VOICE = {"hin": "Divya", "ben": "Aditi", "mar": "Sunita", "guj": "Neha", "tam": "Jaya", "tel": "Lalitha",
                "kan": "Anu", "mal": "Anjali", "ori": "Debjani"}
RESULTS: list = []


def trial(args, path, fn, ev=None, variant="default", params=None):
    out, r = bench.run_trial("p7", path, fn, ev, variant=variant, params=params or {}, log_path=args.log)
    RESULTS.append(r)
    return out


def pick_sentences(lang: str, lexicon: dict, n: int, args) -> list[dict]:
    """Human-written target sentences containing a spelling from the pronunciation lexicon (one term each)."""
    from p2_term_propensity import load_corpora

    class A:
        pass

    a = A()
    a.pairs, a.dataset, a.max_pairs, a.out = None, "SPRINGLab/shiksha", args.max_pairs, args.out
    corp = load_corpora(a, [lang])[lang]
    by_spelling = {v["spelling"]: t for t, v in lexicon.items() if (v.get("keep_rate") or 0) >= 0.5 and len(t) >= 4}
    rng = np.random.default_rng(0)
    out, used = [], set()
    for i in rng.permutation(len(corp.tgt)):
        words = corp.tgt[i].split()
        if not (6 <= len(words) <= 18):
            continue
        hit = [w for w in words if w.strip(",.।?!") in by_spelling]
        if len(hit) != 1:
            continue
        sp = hit[0].strip(",.।?!")
        term = by_spelling[sp]
        if term in used:
            continue
        used.add(term)
        out.append({"text": corp.tgt[i], "spelling": sp, "term": term, "latin": corp.tgt[i].replace(sp, term)})
        if len(out) >= n:
            break
    return out


def synth(jobs: list[dict], tts: str) -> None:
    todo = [j for j in jobs if not os.path.exists(j["out"])]
    if not todo:
        return
    if tts == "none":
        from isdub.core.audio import save_audio
        from isdub.p6_ambience.synthetic import speechlike

        rng = np.random.default_rng(0)
        for j in todo:
            save_audio(j["out"], speechlike(2.0 + 0.1 * len(j["text"].split()), 16000, rng).astype(np.float32), 16000)
        return
    tts_py = os.environ.get("ISDUB_TTS_PY")
    if not tts_py:
        raise SystemExit("ISDUB_TTS_PY is not set (Parler venv)")
    jp = os.path.join(os.path.dirname(todo[0]["out"]), "tts_jobs.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(todo, f, ensure_ascii=False)
    subprocess.run([tts_py, os.path.join(HERE, "ada", "tts_parler.py"), jp], check=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--langs", default="ben,tam,tel,hin,mar,guj,kan,mal")
    ap.add_argument("--n", type=int, default=20, help="sentences per language")
    ap.add_argument("--max-pairs", type=int, default=40_000)
    ap.add_argument("--lexicon-dir", required=True, help="dir with pron_lexicon_<lang>.json (p2_loanword_phonology.py)")
    ap.add_argument("--native-dir", required=True, help="dir with judges.pkl and fingerprints_lecture json (p7_native_register.py)")
    ap.add_argument("--tts", default="parler", choices=["parler", "none"])
    ap.add_argument("--asr", default="medium")
    ap.add_argument("--out", default="runs/p7_native_dub")
    ap.add_argument("--log", default="runs/p7_native_dub.jsonl")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.perf_counter()
    from isdub.p3_prosody.path_b_semantic import SentenceStyle, SpeakerProfile, render_description

    langs = [l.strip() for l in args.langs.split(",") if l.strip()]
    plan, items = [], {}
    for l in langs:
        lp = os.path.join(args.lexicon_dir, f"pron_lexicon_{l}.json")
        if not os.path.exists(lp):
            print(f"[ndub] {l}: no pronunciation lexicon; skipped", flush=True)
            continue
        with open(lp, encoding="utf-8") as f:
            lex = json.load(f)
        sents = pick_sentences(l, lex, args.n, args)
        items[l] = sents
        voices = {"native": NATIVE_VOICE[l], "cross": "Aditi" if l == "hin" else "Divya"}
        for k, s in enumerate(sents):
            for vname, spk in voices.items():
                for tname in ("native", "latin"):
                    text = s["text"] if tname == "native" else s["latin"]
                    desc = render_description(SentenceStyle("neutral", 0.1), SpeakerProfile(gender="female", name=spk))
                    out = os.path.join(args.out, "wav", l, f"{k:03d}_{vname}_{tname}.wav")
                    os.makedirs(os.path.dirname(out), exist_ok=True)
                    plan.append({"text": text, "description": desc, "out": out, "lang": l, "item": k, "voice": vname,
                                 "terms": tname})
    synth([{k: p[k] for k in ("text", "description", "out")} for p in plan], args.tts)

    # prosody conditions on native voice + native spelling
    from isdub.core.audio import load_audio, save_audio
    from isdub.p7_regional.build import load_set
    from isdub.p7_regional.path_a_transplant import transplant
    from isdub.p7_regional.profile import Profile

    teacher = None
    for f in os.listdir(args.native_dir):
        if f.startswith("lecture_") and f.endswith(".json"):
            teacher = load_set(f[:-5], args.native_dir)
    read_set = None
    try:
        read_set = load_set("fleurs_" + "-".join(TWO[l] for l in langs if l in TWO))
    except FileNotFoundError:
        try:
            read_set = load_set("fleurs_hi-bn-mr-gu-or-ta-te-kn-ml")
        except FileNotFoundError:
            pass
    extra = []
    for p in [p for p in plan if p["voice"] == "native" and p["terms"] == "native"]:
        y, sr = load_audio(p["out"], sr=None)
        for cname, st in (("teacher", teacher), ("read", read_set)):
            if st is None or TWO[p["lang"]] not in st[1]:
                continue
            try:
                prof = Profile.from_fingerprint(st[1][TWO[p["lang"]]], st[0])
                out = p["out"].replace("_native_native.wav", f"_native_native_{cname}.wav")
                if not os.path.exists(out):
                    save_audio(out, transplant(y, sr, prof, 0.8, f0_method="dio").y, sr)
                extra.append({**p, "out": out, "prosody": cname})
            except Exception as e:  # noqa: BLE001
                print(f"[ndub] transplant {cname} failed for {p['out']}: {e}", flush=True)
    for p in plan:
        p.setdefault("prosody", "none")
    plan += extra

    # judges
    from faster_whisper import WhisperModel

    from isdub.p2_codemix.term_propensity import skeleton_en_v, skeleton_indic, skel_match
    from isdub.p7_regional.features import analyse_clip

    asr = WhisperModel(args.asr, device="cuda" if os.environ.get("CUDA_VISIBLE_DEVICES", "") not in ("", "-1") else "cpu",
                       compute_type="int8")
    jd = {}
    jp = os.path.join(args.native_dir, "judges.pkl")
    if os.path.exists(jp):
        with open(jp, "rb") as f:
            jd = pickle.load(f)
    rows = []
    for p in plan:
        y, sr = load_audio(p["out"], sr=16000)
        two = TWO[p["lang"]]
        segs, info = asr.transcribe(y, beam_size=1, without_timestamps=True)
        list(segs)
        probs = dict(info.all_language_probs or [])
        segs2, _ = asr.transcribe(y, language=two if two != "or" else None, beam_size=1)
        hyp = " ".join(s.text for s in segs2)
        term = items[p["lang"]][p["item"]]["term"]
        t_sk = skeleton_en_v(term)
        survived = term.lower() in hyp.lower() or any(skel_match(t_sk, skeleton_indic(w)) for w in hyp.split())
        row = {**{k: p[k] for k in ("lang", "item", "voice", "terms", "prosody")}, "whisper_p_lang": float(probs.get(two, 0.0)),
               "whisper_top": info.language, "term_survived": bool(survived)}
        cp = analyse_clip(y, 16000)
        for reg in ("read", "lecture"):
            for name, j in (jd.get(reg) or {}).items():
                row[f"judge_{reg}_{name}"] = float(j.posteriors([cp])[0].get(two, np.nan)) if cp.quality.get("usable") else np.nan
        rows.append(row)

    # factor tests
    from isdub.p7_regional.judge import holm, paired_gain

    def key(r):
        return (r["lang"], r["item"])

    def contrast(sel_a, sel_b, metric):
        A = {key(r): r[metric] for r in rows if sel_a(r)}
        B = {key(r): r[metric] for r in rows if sel_b(r)}
        ks = sorted(set(A) & set(B))
        return paired_gain([float(A[k]) for k in ks], [float(B[k]) for k in ks])

    metrics = ["whisper_p_lang", "term_survived"] + sorted({k for r in rows for k in r if k.startswith("judge_")})
    tests = {
        "native_voice_vs_cross": (lambda r: r["voice"] == "native" and r["terms"] == "native" and r["prosody"] == "none",
                                  lambda r: r["voice"] == "cross" and r["terms"] == "native" and r["prosody"] == "none"),
        "native_spelling_vs_latin": (lambda r: r["voice"] == "native" and r["terms"] == "native" and r["prosody"] == "none",
                                     lambda r: r["voice"] == "native" and r["terms"] == "latin" and r["prosody"] == "none"),
        "teacher_prosody_vs_none": (lambda r: r["prosody"] == "teacher",
                                    lambda r: r["voice"] == "native" and r["terms"] == "native" and r["prosody"] == "none"),
        "teacher_vs_read_prosody": (lambda r: r["prosody"] == "teacher", lambda r: r["prosody"] == "read"),
    }
    results = {}
    for tn, (a, b) in tests.items():
        results[tn] = {}
        for m in metrics:
            per_lang = {}
            for l in items:
                per_lang[l] = contrast(lambda r, a=a, l=l: a(r) and r["lang"] == l, lambda r, b=b, l=l: b(r) and r["lang"] == l, m)
            holm(list(per_lang.values()))
            results[tn][m] = {"ALL": contrast(a, b, m), "per_language": per_lang}
            trial(args, "native-dub", lambda e=results[tn][m]["ALL"]: e, lambda e: {"gain": e["mean"], "p": e["p_wilcoxon"]},
                  f"{tn}:{m}", {"n_langs": len(items)})
    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump({"items": items, "rows": rows, "tests": results}, f, ensure_ascii=False, indent=1, default=float)
    with open(os.path.join(args.out, "manifest.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "lang", "item", "text_shown_to_listener", "nativeness_0_100", "intelligibility_0_100", "term_heard_correctly_y_n"])
        rng = np.random.default_rng(1)
        for p in [plan[i] for i in rng.permutation(len(plan))]:  # shuffled, condition hidden from the listener
            w.writerow([os.path.relpath(p["out"], args.out), p["lang"], p["item"], items[p["lang"]][p["item"]]["text"], "", "", ""])
    with open(os.path.join(args.out, "manifest_key.json"), "w", encoding="utf-8") as f:
        json.dump([{**{k: p[k] for k in ("lang", "item", "voice", "terms", "prosody")}, "file": os.path.relpath(p["out"], args.out)}
                   for p in plan], f, indent=1)
    print(bench.markdown_table(RESULTS, ["gain", "p"]))
    print(f"[ndub] done in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
