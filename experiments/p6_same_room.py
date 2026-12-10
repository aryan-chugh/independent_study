"""P6: does the dub sound like it was recorded in the lecture's room? A same-room judge on held-out real rooms.

    python experiments/p6_same_room.py --mit-dir <MIT>/16khz --styles-root <style_lectures> --out runs/p6_same_room

Log-spectral distance to an oracle (job 77609) is not what a viewer notices. A viewer notices that the dubbed
voice sits in a different acoustic space from the lecture: dry, no room tone, no tail. This study asks that
question directly.

1. **Rooms.** The MIT environmental IR survey (271 real places, Traer & McDermott 2016) is split in half, disjoint.
   Each room also gets its own stationary noise signature (spectral tilt, a fan/hum bump, an SNR), because a
   real room's noise is part of what identifies it.
2. **Voices.** Dry IndicTTS speakers (language x gender), split into training and test voices. Every pair the
   judge sees has two different speakers, so it must judge the room, not the voice.
3. **Same-room judges.**
   - ``channel``: features of the recording channel, i.e. relative noise-floor spectrum, steepest band decays,
     envelope modulation depth, SNR and speech-active long-term spectrum. The model is gradient boosting on
     |difference| features.
   - ``mfcc``: a generic control judge on MFCC means and standard deviations.
   Both are trained on training rooms and voices and validated on held-out rooms and voices (AUC).
4. **Dub conditions** (test rooms; lecture voice != dub voice), scored as P(same room) against lecture segments:
   - ``dry``: the studio dub.
   - ``noise``: plus Path B's room-tone bed.
   - ``pathB``: plus bed and reverb with the blind RT60.
   - ``pathB-match``: plus long-term-spectrum EQ and a tail-matched wet level.
   - ``wrong-room``: Path B measured on a different room's lecture.
   - ``oracle``: the dub through the true IR with the true noise.
   Gap closed = (condition - dry) / (oracle - dry).
5. **Real NPTEL lectures.** The same conditions without the oracle. Path B is measured on 60 s of each lecture,
   and P(same room) is taken against other segments of that lecture. Same-lecture segment pairs are reported
   as a reference; they share the speaker, so the reference is optimistic.
Hypotheses (one-sided Wilcoxon over rooms or lectures):
- pathB > dry.
- pathB > wrong-room: the room has to be the right one.
- pathB-match >= pathB.
A blind same-room listening kit is written.

Follow-up (2026-11-17), diagnosing the real-lecture gap (pathB-match 0.21 vs same-lecture reference 0.43, job 79550).
Declared before the rerun. Three extra real-lecture conditions:
- ``other-lecture-ref``: real speech from a *different* NPTEL lecture (other speaker, other room, real recording
  chain). If it scores near 0, the judge separates real rooms; if it scores like the dub, the 0.43 reference owes
  much to the shared speaker.
- ``dry+chain`` and ``pathB-match+chain``: the dub passed through the lecture's recording chain, i.e. band-limited
  to the lecture's measured bandwidth and AAC-encoded at 48 kbps. H-chain: pathB-match+chain > pathB-match
  (one-sided Wilcoxon over lecture x voice). If it holds, part of the gap is the channel, not the room.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from isdub.core import bench  # noqa: E402
from isdub.p6_ambience import room_benchmark as RB  # noqa: E402

SR = 16000
RESULTS: list = []
CONDS = ["dry", "noise", "pathB", "pathB-match", "wrong-room", "oracle"]


def trial(args, path, fn, ev=None, variant="default", params=None):
    out, r = bench.run_trial("p6", path, fn, ev, variant=variant, params=params or {}, log_path=args.log)
    RESULTS.append(r)
    return out


# --------------------------------------------------------------------------- material


def voices(langs: list[str], per_voice: int, seed: int) -> dict[str, list[np.ndarray]]:
    """Dry studio utterances keyed by '<lang>-<gender>' (one IndicTTS speaker each)."""
    from isdub.p7_regional.corpus import iter_indictts
    from isdub.p7_regional.features import resample, to_mono

    out: dict[str, list[np.ndarray]] = {}
    for l in langs:
        try:
            for rc in iter_indictts(l, n_max=per_voice * 3, seed=seed):
                y = resample(to_mono(rc.y), rc.sr, SR).astype(np.float32)
                if len(y) < SR:
                    continue
                k = f"{l}-{rc.gender}"
                if len(out.setdefault(k, [])) < per_voice:
                    out[k].append(y / (np.max(np.abs(y)) + 1e-9) * 0.5)
        except Exception as e:  # noqa: BLE001
            print(f"[p6s] IndicTTS {l} unavailable: {e}", flush=True)
    return {k: v for k, v in out.items() if len(v) >= 5}


def speech(pool: list[np.ndarray], seconds: float, rng) -> np.ndarray:
    parts, tot = [], 0
    while tot < seconds * SR:
        y = pool[int(rng.integers(len(pool)))]
        parts += [y, np.zeros(int(rng.uniform(0.3, 0.9) * SR), np.float32)]
        tot += len(y) + len(parts[-1])
    return np.concatenate(parts)[: int(seconds * SR)]


class RoomNoise:
    """A room's own stationary noise: pinkish tilt, an optional fan/hum bump, mains hum, fixed SNR."""

    def __init__(self, rng):
        self.tilt = float(rng.uniform(-4.0, 1.0))         # dB/octave relative to white
        self.bump_f = float(np.exp(rng.uniform(np.log(80), np.log(4000))))
        self.bump_db = float(rng.uniform(0, 15)) if rng.random() < 0.7 else 0.0
        self.hum = float(rng.uniform(0.0, 0.3)) if rng.random() < 0.3 else 0.0
        self.snr = float(rng.uniform(8, 30))

    def make(self, n: int, rng) -> np.ndarray:
        f = np.fft.rfftfreq(2 * n, 1 / SR)
        g_db = self.tilt * np.log2(np.maximum(f, 50) / 1000) + self.bump_db * np.exp(-0.5 * (np.log2(np.maximum(f, 1) / self.bump_f) / 0.4) ** 2)
        spec = (rng.normal(size=len(f)) + 1j * rng.normal(size=len(f))) * 10 ** (g_db / 20)
        x = np.fft.irfft(spec)[:n]
        x = x / (np.std(x) + 1e-12)
        if self.hum:
            t = np.arange(n) / SR
            x = x + self.hum * sum(np.sin(2 * np.pi * 50 * h * t + h) / h for h in (1, 2, 3)) / 0.5
        return (x * (1 + 0.05 * np.sin(2 * np.pi * 0.2 * np.arange(n) / SR))).astype(np.float32)


def in_room(dry: np.ndarray, ir: np.ndarray, noise: RoomNoise, rng) -> np.ndarray:
    wet = RB.render(dry, ir) if ir is not None else dry.astype(np.float64)
    act = wet[np.abs(wet) > 0.05 * np.max(np.abs(wet)) + 1e-12]
    lvl = np.sqrt(np.mean(act ** 2)) if act.size else np.sqrt(np.mean(wet ** 2))
    nz = noise.make(len(wet), rng) * lvl * 10 ** (-noise.snr / 20)
    y = wet + nz
    return (y / (np.max(np.abs(y)) + 1e-9) * 0.7).astype(np.float32)


# --------------------------------------------------------------------------- features


BANDS = np.geomspace(100, 7500, 17)
OCT = ((250, 500), (500, 1000), (1000, 2000), (2000, 4000))


def channel_features(y: np.ndarray) -> np.ndarray:
    from scipy.signal import stft

    y = np.asarray(y, np.float64)
    f, _, Z = stft(y, SR, nperseg=512, noverlap=512 - 160)
    P = np.abs(Z) ** 2 + 1e-12
    E = np.stack([10 * np.log10(P[(f >= a) & (f < b)].sum(0)) for a, b in zip(BANDS[:-1], BANDS[1:])])
    e = 10 * np.log10(P.sum(0))
    sp_mask = e > np.percentile(e, 90) - 25
    sp_level = float(np.median(e[sp_mask])) if sp_mask.any() else float(np.median(e))
    nf = np.percentile(E, 10, axis=1) - sp_level
    ltas = E[:, sp_mask].mean(1) if sp_mask.any() else E.mean(1)
    ltas = ltas - ltas.mean()
    dec, mod = [], []
    for a, b in OCT:
        env_lin = P[(f >= a) & (f < b)].sum(0)
        env = 10 * np.log10(env_lin)
        k = 5  # 50 ms slope windows
        sl = np.array([np.polyfit(np.arange(k) / 100.0, env[i:i + k], 1)[0] for i in range(0, len(env) - k, 2)])
        dec.append(float(np.percentile(sl, 5)) / 100.0 if sl.size else 0.0)
        em = env_lin - env_lin.mean()
        F = np.fft.rfft(em)
        fm = np.fft.rfftfreq(len(em), 0.01)
        bp = np.fft.irfft(F * ((fm >= 2) & (fm <= 8)), len(em))
        mod.append(float(np.std(bp) / (env_lin.mean() + 1e-12)))
    snr = sp_level - float(np.percentile(e, 10))
    return np.concatenate([nf, ltas, dec, mod, [snr / 10.0]])


def mfcc_features(y: np.ndarray) -> np.ndarray:
    import librosa

    m = librosa.feature.mfcc(y=np.asarray(y, np.float32), sr=SR, n_mfcc=13)
    return np.concatenate([m.mean(1), m.std(1)])


FEATS = {"channel": channel_features, "mfcc": mfcc_features}


class PairJudge:
    def __init__(self):
        from sklearn.ensemble import HistGradientBoostingClassifier

        self.m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=15, l2_regularization=1.0)

    @staticmethod
    def x(fa, fb):
        return np.abs(np.asarray(fa) - np.asarray(fb))

    def fit(self, pairs, y):
        self.m.fit(np.array([self.x(a, b) for a, b in pairs]), y)
        return self

    def p(self, fa, fb):
        return float(self.m.predict_proba(self.x(fa, fb)[None])[0, 1])


def make_pairs(clips: list[tuple[str, str, np.ndarray]], rng, n_neg_per_pos: float = 1.0):
    """clips: (room, voice, features). Positives: same room, different voice. Negatives: different rooms and voices."""
    by_room: dict[str, list[int]] = {}
    for i, (r, _, _) in enumerate(clips):
        by_room.setdefault(r, []).append(i)
    pos = [(i, j) for idx in by_room.values() for a, i in enumerate(idx) for j in idx[a + 1:] if clips[i][1] != clips[j][1]]
    neg, tries = [], 0
    while len(neg) < int(len(pos) * n_neg_per_pos) and tries < 50 * len(pos) + 100:
        tries += 1
        i, j = rng.integers(len(clips), size=2)
        if clips[i][0] != clips[j][0] and clips[i][1] != clips[j][1]:
            neg.append((int(i), int(j)))
    return pos, neg


# --------------------------------------------------------------------------- stats


def paired(a, b, alternative="greater", n_boot=2000) -> dict:
    from scipy.stats import wilcoxon

    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(0)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    p = float(wilcoxon(d, alternative=alternative).pvalue) if np.any(d) and len(d) > 1 else 1.0
    return {"mean": float(d.mean()), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "p": p, "n": int(len(d))}


def path_b(lecture: np.ndarray, dub: np.ndarray, match: bool, seed: int):
    from isdub.p6_ambience.path_b_room_tone import room_tone_ambience

    return room_tone_ambience(lecture, SR, dub, match=match, seed=seed)


def band_edges(ref: np.ndarray, floor_db: float = 30.0) -> tuple[float, float]:
    """Lowest and highest frequency where the lecture's long-term spectrum is within ``floor_db`` of its speech band."""
    from scipy.signal import welch

    f, pxx = welch(ref, SR, nperseg=2048)
    db = 10 * np.log10(pxx + 1e-20)
    db = np.convolve(db, np.ones(5) / 5, mode="same")
    ref_db = float(np.median(db[(f >= 300) & (f <= 3400)]))
    above = db >= ref_db - floor_db
    i = int(np.searchsorted(f, 300.0))       # walk down from the speech band to the first bin below the floor
    while i > 0 and above[i - 1]:
        i -= 1
    j = int(np.searchsorted(f, 3400.0))      # and up
    while j < len(f) - 1 and above[j + 1]:
        j += 1
    return float(max(f[i], 40.0)), float(min(f[j], SR / 2 - 100))


def recording_chain(y: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """The lecture's channel as far as it can be measured: its bandwidth, then a lossy AAC round trip (48 kbps)."""
    import subprocess
    import tempfile

    from scipy.signal import butter, sosfiltfilt

    lo, hi = band_edges(ref)
    sos = butter(6, [lo, hi], btype="band", fs=SR, output="sos") if lo > 45 else butter(6, hi, btype="low", fs=SR, output="sos")
    z = sosfiltfilt(sos, y).astype(np.float32)
    try:
        import imageio_ffmpeg
        import soundfile as sf

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        with tempfile.TemporaryDirectory() as td:
            a, b, c = (os.path.join(td, n) for n in ("a.wav", "b.m4a", "c.wav"))
            sf.write(a, z / (np.max(np.abs(z)) + 1e-9) * 0.7, SR)
            subprocess.run([exe, "-nostdin", "-y", "-v", "error", "-i", a, "-c:a", "aac", "-b:a", "48k", b], check=True)
            subprocess.run([exe, "-nostdin", "-y", "-v", "error", "-i", b, "-ar", str(SR), "-ac", "1", c], check=True)
            w, _ = sf.read(c, dtype="float32")
            z = w[: len(z)] if len(w) >= len(z) else np.pad(w, (0, len(z) - len(w)))
    except Exception as e:  # noqa: BLE001
        print(f"[p6s] AAC round trip unavailable ({e}); band-limit only", flush=True)
    return z


def conditions(lecture_src, other_src, dub, oracle_fn, seed):
    """All dub renderings for one lecture; levels normalised so loudness is not a cue."""
    out = {"dry": dub.astype(np.float32)}
    rb = path_b(lecture_src, dub, False, seed)
    out["noise"] = (dub + rb.bed[: len(dub)]).astype(np.float32) if len(rb.bed) >= len(dub) else rb.mix.astype(np.float32)
    out["pathB"] = rb.mix.astype(np.float32)
    out["pathB-match"] = path_b(lecture_src, dub, True, seed).mix.astype(np.float32)
    out["wrong-room"] = path_b(other_src, dub, False, seed).mix.astype(np.float32)
    if oracle_fn is not None:
        out["oracle"] = oracle_fn(dub)
    return {k: (v / (np.max(np.abs(v)) + 1e-9) * 0.7).astype(np.float32) for k, v in out.items()}, rb


# --------------------------------------------------------------------------- main


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mit-dir", required=True)
    ap.add_argument("--styles-root", default="none", help="directories with audio.wav (real NPTEL lectures)")
    ap.add_argument("--voice-langs", default="hi,ta,bn,te,mr,kn")
    ap.add_argument("--test-voice-langs", default="mr,kn", help="voices held out from judge training")
    ap.add_argument("--per-voice", type=int, default=40)
    ap.add_argument("--clips-per-room", type=int, default=4)
    ap.add_argument("--clip-s", type=float, default=6.0)
    ap.add_argument("--lecture-s", type=float, default=30.0)
    ap.add_argument("--max-rooms", type=int, default=271)
    ap.add_argument("--kit", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/p6_same_room")
    ap.add_argument("--log", default="runs/p6_same_room.jsonl")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.perf_counter()
    from isdub.core.audio import load_audio, save_audio

    rng = np.random.default_rng(args.seed)
    rirs = RB.load_rirs(args.mit_dir, SR, max_n=args.max_rooms, max_s=2.0, seed=args.seed)
    if len(rirs) < 20:
        raise SystemExit(f"[p6s] only {len(rirs)} IRs in {args.mit_dir}")
    order = rng.permutation(len(rirs))
    half = len(rirs) // 2
    train_rooms = [(rirs[i][0], rirs[i][1], RoomNoise(rng)) for i in order[:half]]
    test_rooms = [(rirs[i][0], rirs[i][1], RoomNoise(rng)) for i in order[half:]]
    vs = voices(args.voice_langs.split(","), args.per_voice, args.seed)
    test_l = set(args.test_voice_langs.split(","))
    v_train = [k for k in vs if k.split("-")[0] not in test_l]
    v_test = [k for k in vs if k.split("-")[0] in test_l]
    print(f"[p6s] {len(rirs)} MIT rooms ({len(train_rooms)} train / {len(test_rooms)} test); voices train {v_train} test {v_test}", flush=True)
    if len(v_train) < 2 or len(v_test) < 2:
        raise SystemExit("[p6s] need >= 2 training and >= 2 test voices")

    def room_clips(rooms, vkeys, n_per):
        clips = []
        for name, ir, nz in rooms:
            for k in range(n_per):
                v = vkeys[k % len(vkeys)] if n_per <= len(vkeys) else vkeys[int(rng.integers(len(vkeys)))]
                y = in_room(speech(vs[v], args.clip_s, rng), ir, nz, rng)
                clips.append((name, v, y))
        return clips

    tr_clips = room_clips(train_rooms, v_train, min(args.clips_per_room, len(v_train)))
    te_clips = room_clips(test_rooms, v_test, min(args.clips_per_room, len(v_test)))
    judges, validity = {}, {}
    for fn, fx in FEATS.items():
        ftr = [(r, v, fx(y)) for r, v, y in tr_clips]
        fte = [(r, v, fx(y)) for r, v, y in te_clips]
        pos, neg = make_pairs(ftr, rng)
        pairs = [(ftr[i][2], ftr[j][2]) for i, j in pos + neg]
        judges[fn] = PairJudge().fit(pairs, np.array([1] * len(pos) + [0] * len(neg)))
        tpos, tneg = make_pairs(fte, rng)
        from sklearn.metrics import roc_auc_score

        ps = [judges[fn].p(fte[i][2], fte[j][2]) for i, j in tpos + tneg]
        yy = np.array([1] * len(tpos) + [0] * len(tneg))
        validity[fn] = {"held_out_auc": float(roc_auc_score(yy, ps)), "n_train_pairs": len(pairs), "n_test_pairs": len(yy),
                        "p_same_pos": float(np.mean(np.array(ps)[yy == 1])), "p_same_neg": float(np.mean(np.array(ps)[yy == 0]))}
        print(f"[p6s] judge {fn}: held-out rooms+voices AUC {validity[fn]['held_out_auc']:.3f} "
              f"(P(same) same-room {validity[fn]['p_same_pos']:.2f}, different {validity[fn]['p_same_neg']:.2f})", flush=True)

    # ---------------- simulated test rooms: dub conditions
    rows, kit = [], []
    kd = os.path.join(args.out, "kit")
    ed = os.path.join(args.out, "examples")
    os.makedirs(kd, exist_ok=True)
    os.makedirs(ed, exist_ok=True)
    for ri, (name, ir, nz) in enumerate(test_rooms):
        lv, dv = v_test[ri % len(v_test)], None
        cands = [v for v in v_test if v != lv and v.split("-")[1] != lv.split("-")[1]] or [v for v in v_test if v != lv]
        dv = cands[ri % len(cands)]
        lec = in_room(speech(vs[lv], args.lecture_s, rng), ir, nz, rng)
        segs = [in_room(speech(vs[lv], args.clip_s, rng), ir, nz, rng) for _ in range(3)]
        oname, oir, onz = test_rooms[(ri + 1 + int(rng.integers(len(test_rooms) - 1))) % len(test_rooms)]
        other = in_room(speech(vs[lv], args.lecture_s, rng), oir, onz, rng)
        dub = speech(vs[dv], args.clip_s, rng)
        try:
            cond, rb = conditions(lec, other, dub, lambda d: in_room(d, ir, nz, rng), seed=ri)
        except Exception as e:  # noqa: BLE001
            print(f"[p6s] room {name}: Path B failed: {e}", flush=True)
            continue
        row = {"room": name, "rt60_true": RB.rt60_from_ir(ir, SR), "rt60_est": float(rb.rt60_used), "snr": nz.snr}
        for fn, fx in FEATS.items():
            fsegs = [fx(s) for s in segs]
            for c, yv in cond.items():
                fc = fx(yv)
                row[f"{fn}_{c}"] = float(np.mean([judges[fn].p(fs, fc) for fs in fsegs]))
        rows.append(row)
        if ri < 4:
            for c in ("dry", "pathB", "pathB-match", "oracle"):
                save_audio(os.path.join(ed, f"sim{ri}_{c}.wav"), cond[c], SR)
            save_audio(os.path.join(ed, f"sim{ri}_lecture.wav"), segs[0], SR)
        if len(kit) < args.kit // 2:
            c = ["dry", "pathB-match"][len(kit) % 2]
            item = f"sim{ri:03d}"
            save_audio(os.path.join(kd, f"{item}_lecture.wav"), segs[0], SR)
            save_audio(os.path.join(kd, f"{item}_dub.wav"), cond[c], SR)
            kit.append({"item": item, "source": "simulated", "dub_condition": c})
        if ri % 20 == 0:
            print(f"[p6s] sim room {ri + 1}/{len(test_rooms)}", flush=True)

    def summarise(rws, conds, has_oracle):
        res = {}
        for fn in FEATS:
            m = {c: float(np.mean([r[f"{fn}_{c}"] for r in rws])) for c in conds}
            tests = {f"{c}_vs_dry": paired([r[f"{fn}_{c}"] for r in rws], [r[f"{fn}_dry"] for r in rws]) for c in conds if c != "dry"}
            tests["pathB_vs_wrong-room"] = paired([r[f"{fn}_pathB"] for r in rws], [r[f"{fn}_wrong-room"] for r in rws])
            tests["pathB-match_vs_pathB"] = paired([r[f"{fn}_pathB-match"] for r in rws], [r[f"{fn}_pathB"] for r in rws], "two-sided")
            if has_oracle:
                span = m["oracle"] - m["dry"]
                for c in conds:
                    tests.setdefault(f"{c}_vs_dry", {})["gap_closed"] = (m[c] - m["dry"]) / span if span > 0 else float("nan")
            share = {c: float(np.mean([r[f"{fn}_{c}"] > 0.5 for r in rws])) for c in conds}
            res[fn] = {"p_same": m, "share_judged_same": share, "tests": tests}
        return res

    report = {"config": vars(args), "validity": validity, "n_test_rooms": len(rows),
              "simulated": summarise(rows, CONDS, True) if rows else {}}
    if rows:
        report["rt60_mae_s"] = float(np.nanmean([abs(r["rt60_true"] - r["rt60_est"]) for r in rows if r["rt60_est"] > 0]))

    # ---------------- real NPTEL lectures
    lect = sorted(glob.glob(os.path.join(args.styles_root, "*", "audio.wav"))) if args.styles_root != "none" else []
    real_rows = []
    audio = {}
    for p in lect:
        try:
            y, _ = load_audio(p, sr=SR)
        except Exception as e:  # noqa: BLE001
            print(f"[p6s] {p}: {e}", flush=True)
            continue
        if len(y) >= 4 * 60 * SR:
            audio[os.path.basename(os.path.dirname(p))] = y.astype(np.float32)
    names = sorted(audio)
    for li, nm in enumerate(names):
        y = audio[nm]
        src = y[60 * SR: 120 * SR]
        segs = [y[int(t * SR): int((t + args.clip_s) * SR)] for t in (150, 200, 230)]
        same_ref = y[int(170 * SR): int((170 + args.clip_s) * SR)]
        other = audio[names[(li + 1) % len(names)]][60 * SR: 120 * SR] if len(names) > 1 else src
        for di, dv in enumerate(v_test):
            dub = speech(vs[dv], args.clip_s, np.random.default_rng(100 * li + di))
            try:
                cond, rb = conditions(src, other, dub, None, seed=100 * li + di)
            except Exception as e:  # noqa: BLE001
                print(f"[p6s] {nm}: Path B failed: {e}", flush=True)
                continue
            cond["same-lecture-ref"] = same_ref
            if len(names) > 1:
                oy = audio[names[(li + 1) % len(names)]]
                cond["other-lecture-ref"] = oy[int(170 * SR): int((170 + args.clip_s) * SR)]
            for base in ("dry", "pathB-match"):
                ch = recording_chain(cond[base], src)
                cond[f"{base}+chain"] = (ch / (np.max(np.abs(ch)) + 1e-9) * 0.7).astype(np.float32)
            row = {"lecture": nm, "dub_voice": dv, "rt60_est": float(rb.rt60_used), "rt60_source": rb.rt60_source,
                   "band_edges_hz": [round(x) for x in band_edges(src)]}
            for fn, fx in FEATS.items():
                fsegs = [fx(s) for s in segs]
                for c, yv in cond.items():
                    row[f"{fn}_{c}"] = float(np.mean([judges[fn].p(fs, fx(yv)) for fs in fsegs]))
            real_rows.append(row)
            if di == 0:
                save_audio(os.path.join(ed, f"real_{nm}_lecture.wav"), segs[0], SR)
                for c in ("dry", "pathB", "pathB-match", "pathB-match+chain"):
                    save_audio(os.path.join(ed, f"real_{nm}_{c}.wav"), cond[c], SR)
                if len(kit) < args.kit:
                    c = ["dry", "pathB-match"][li % 2]
                    save_audio(os.path.join(kd, f"real{li:02d}_lecture.wav"), segs[0], SR)
                    save_audio(os.path.join(kd, f"real{li:02d}_dub.wav"), cond[c], SR)
                    kit.append({"item": f"real{li:02d}", "source": nm, "dub_condition": c})
        print(f"[p6s] real {nm}: " + ", ".join(f"{c} {np.mean([r[f'channel_{c}'] for r in real_rows if r['lecture'] == nm]):.2f}"
                                             for c in ("dry", "noise", "pathB", "pathB-match", "wrong-room", "same-lecture-ref",
                                                       "dry+chain", "pathB-match+chain", "other-lecture-ref")
                                             if any(f"channel_{c}" in r for r in real_rows)), flush=True)
    if len(real_rows) >= 3:
        rc = [c for c in CONDS if c != "oracle"]
        report["real"] = summarise(real_rows, rc, False)
        for fn in FEATS:
            report["real"][fn]["p_same"]["same-lecture-ref (same speaker)"] = float(np.mean([r[f"{fn}_same-lecture-ref"] for r in real_rows]))
            extra = {c: [r[f"{fn}_{c}"] for r in real_rows if f"{fn}_{c}" in r]
                     for c in ("dry+chain", "pathB-match+chain", "other-lecture-ref")}
            for c, v in extra.items():
                if v:
                    report["real"][fn]["p_same"][c] = float(np.mean(v))
            t = report["real"][fn]["tests"]
            if extra["pathB-match+chain"]:
                t["pathB-match+chain_vs_pathB-match"] = paired(extra["pathB-match+chain"], [r[f"{fn}_pathB-match"] for r in real_rows])
                t["dry+chain_vs_dry"] = paired(extra["dry+chain"], [r[f"{fn}_dry"] for r in real_rows])
            if extra["other-lecture-ref"]:
                t["pathB-match_vs_other-lecture-ref"] = paired([r[f"{fn}_pathB-match"] for r in real_rows], extra["other-lecture-ref"], "two-sided")
                t["same-lecture-ref_vs_other-lecture-ref"] = paired([r[f"{fn}_same-lecture-ref"] for r in real_rows], extra["other-lecture-ref"])
        report["real_lectures"] = names
    with open(os.path.join(args.out, "rows.jsonl"), "w", encoding="utf-8") as f:
        for r in rows + real_rows:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, default=float)
    if kit:
        with open(os.path.join(kd, "answer_key.csv"), "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(kit[0]))
            w.writeheader()
            w.writerows(kit)

    md = ["# P6: does the dub sound like it was recorded in the lecture's room?", "",
          "Judge validity on held-out MIT rooms and held-out voices (pairs always have different speakers):", ""]
    md += [f"- {fn}: AUC {v['held_out_auc']:.3f}; mean P(same) same-room {v['p_same_pos']:.2f} vs different {v['p_same_neg']:.2f}"
           for fn, v in validity.items()]
    for part, title in (("simulated", f"Held-out MIT rooms (n={len(rows)})"), ("real", f"Real NPTEL lectures ({len(names)} lectures x {len(v_test)} dub voices)")):
        if part not in report or not report[part]:
            continue
        md += ["", f"## {title}", "", "| judge | condition | P(same room) | judged same | vs dry (p) | gap closed |", "|---|---|---|---|---|---|"]
        for fn, r in report[part].items():
            for c, v in r["p_same"].items():
                t = r["tests"].get(f"{c}_vs_dry", {})
                gc = t.get("gap_closed")
                vs_dry = "{:+.3f} (p={:.2g})".format(t["mean"], t["p"]) if "mean" in t else ""
                gcs = "" if gc is None else "{:.2f}".format(gc)
                share = r["share_judged_same"].get(c, float("nan"))
                md.append(f"| {fn} | {c} | {v:.3f} | {share:.2f} | {vs_dry} | {gcs} |")
            for k in ("pathB_vs_wrong-room", "pathB-match_vs_pathB"):
                t = r["tests"][k]
                md.append(f"| {fn} | {k} | {t['mean']:+.3f} [{t['ci'][0]:+.3f}, {t['ci'][1]:+.3f}] | | p={t['p']:.2g} | |")
    if "rt60_mae_s" in report:
        md += ["", f"Blind RT60 MAE on test rooms: {report['rt60_mae_s']:.2f} s"]
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    trial(args, "same-room", lambda: report, lambda r: {"auc_channel": r["validity"]["channel"]["held_out_auc"]})
    print(f"[p6s] done in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
