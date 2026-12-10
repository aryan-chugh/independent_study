"""P5: what in-place slide translation needs, measured with ground truth (CPU).

    python experiments/p5_localise_bench.py --keyframes runs/p5_grounding/label_kit --fonts ~/isdub_data/fonts \
        --out runs/p5_localise

Translating a slide in place has two failure points that a viewer sees at once: the English must disappear without a
smudge, and the Indic text drawn in its place must be *readable*. Both are measured here against ground truth.

Part A: script rendering (8 scripts)
    Short phrases from human translations (Shiksha) are drawn with complex-script shaping (HarfBuzz via libraqm)
    and without it (Pillow's basic layout: what Windows wheels, OpenCV-based tools and many subtitle burners give).
    Measures: share of phrases whose pixels change at all (how often the script needs shaping), and read-back
    character error rate by a target-script OCR (EasyOCR; bn, hi, kn, mr, ta, te) that was trained on real text, so
    it knows nothing of our renderer. Shaped vs basic: paired one-sided Wilcoxon, Holm over languages.

Part B: text removal on real lecture slides
    Keyframes of real NPTEL/YouTube lectures (p5_grounding's label kit). In each, a region with *no* existing text
    (EasyOCR detection) gets a synthetic English line in a slide-like colour; the untouched region is the ground truth.
    Removal methods: OpenCV Telea and Navier-Stokes, big-LaMa, a flat fill (median colour of the surrounding ring),
    and a **texture-gated hybrid**: flat fill when the ring is plain, LaMa otherwise. The gate threshold is chosen
    on a calibration half of the keyframes and evaluated on the other half. Measures: PSNR inside the mask, SSIM of
    the surrounding crop, residual text (OCR reads characters of the removed line back), wall time. Results are also
    split by background texture tertile.

Montages (``examples/``) show each script shaped vs basic, and each removal method on the same slide.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time
import unicodedata

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from isdub.core import bench  # noqa: E402

SCRIPTS = {"hi": ("hin", "NotoSansDevanagari", (0x0900, 0x097F)), "mr": ("mar", "NotoSansDevanagari", (0x0900, 0x097F)),
           "bn": ("ben", "NotoSansBengali", (0x0980, 0x09FF)), "gu": ("guj", "NotoSansGujarati", (0x0A80, 0x0AFF)),
           "ta": ("tam", "NotoSansTamil", (0x0B80, 0x0BFF)), "te": ("tel", "NotoSansTelugu", (0x0C00, 0x0C7F)),
           "kn": ("kan", "NotoSansKannada", (0x0C80, 0x0CFF)), "ml": ("mal", "NotoSansMalayalam", (0x0D00, 0x0D7F))}
EASYOCR = {"hi", "mr", "bn", "ta", "te", "kn"}
RESULTS: list = []


def trial(args, path, fn, ev=None, variant="default", params=None):
    out, r = bench.run_trial("p5", path, fn, ev, variant=variant, params=params or {}, log_path=args.log)
    RESULTS.append(r)
    return out


def font_path(fonts: str, family: str) -> str:
    p = os.path.join(os.path.expanduser(fonts), f"{family}-Regular.ttf")
    if os.path.exists(p):
        return p
    for alt in ("C:/Windows/Fonts/Nirmala.ttf", "C:/Windows/Fonts/NirmalaUI.ttf"):
        if os.path.exists(alt):
            return alt
    raise FileNotFoundError(p)


def cer(hyp: str, ref: str) -> float:
    h = re.sub(r"\s+", "", unicodedata.normalize("NFC", hyp))
    r = re.sub(r"\s+", "", unicodedata.normalize("NFC", ref))
    if not r:
        return float(bool(h))
    d = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, hc in enumerate(h, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (rc != hc))
    return min(1.0, d[len(h)] / len(r))


def paired(a, b, alternative="greater", n_boot=2000, seed=0) -> dict:
    from scipy.stats import wilcoxon

    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)] if len(d) else [0.0]
    p = float(wilcoxon(d, alternative=alternative).pvalue) if np.any(d) else 1.0
    return {"mean": float(d.mean()) if len(d) else float("nan"), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "p": p, "n": int(len(d))}


def holm(ps: list[float]) -> list[float]:
    order = np.argsort(ps)
    out, run = [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        out[i] = run
    return out


# --------------------------------------------------------------------------- Part A: script rendering


def phrases(texts: list[str], block: tuple[int, int], n: int, seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    out, seen = [], set()
    for i in rng.permutation(len(texts)):
        toks = [t for t in re.split(r"[\s।॥.,;:!?()\"'\-]+", texts[int(i)]) if t]
        ok = [t for t in toks if t and all(block[0] <= ord(c) <= block[1] or c in "\u200c\u200d" for c in t)]
        if len(ok) < 2:
            continue
        k = int(rng.integers(2, 5))
        s = int(rng.integers(0, max(1, len(ok) - k + 1)))
        ph = " ".join(ok[s: s + k])
        if 8 <= len(ph) <= 28 and ph not in seen:
            seen.add(ph)
            out.append(ph)
        if len(out) >= n:
            break
    return out


def render_card(text: str, font: str, layout: str, size: int = 40) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont

    eng = ImageFont.Layout.RAQM if layout == "shaped" else ImageFont.Layout.BASIC
    f = ImageFont.truetype(font, size, layout_engine=eng)
    probe = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    x0, y0, x1, y1 = probe.textbbox((0, 0), text, font=f)
    img = Image.new("RGB", (x1 - x0 + 40, y1 - y0 + 30), "white")
    ImageDraw.Draw(img).text((20 - x0, 15 - y0), text, font=f, fill="black")
    return np.array(img)[..., ::-1].copy()


def ocr_text(reader, img: np.ndarray) -> str:
    res = reader.readtext(img[..., ::-1], detail=1, paragraph=False)
    res = sorted(res, key=lambda r: (min(p[0] for p in r[0])))
    return " ".join(r[1] for r in res)


def part_a(args, langs: list[str], corp: dict, ex_dir: str) -> dict:
    import cv2
    import easyocr
    from PIL import features

    raqm = bool(features.check("raqm"))
    out = {"raqm": raqm, "langs": {}}
    if not raqm:
        print("[p5l] Pillow has no libraqm: 'shaped' cannot be rendered; Part A skipped", flush=True)
        return out
    for l in langs:
        t1 = time.perf_counter()
        code, fam, block = SCRIPTS[l]
        c = corp.get(code)
        if c is None:
            continue
        font = font_path(args.fonts, fam)
        phr = phrases(c.tgt, block, args.n_phrases, args.seed)
        imgs = {k: [render_card(p, font, k) for p in phr] for k in ("shaped", "basic")}
        differs = np.array([a.shape != b.shape or not np.array_equal(a, b) for a, b in zip(imgs["shaped"], imgs["basic"])])
        res = {"n": len(phr), "share_needs_shaping": float(differs.mean()) if len(phr) else float("nan"), "font": os.path.basename(font)}
        reader = None
        if l in EASYOCR:
            for combo in ([l, "en"], [l]):  # some EasyOCR models (ta) only load with their own character set
                try:
                    reader = easyocr.Reader(combo, gpu=False, verbose=False)
                    break
                except Exception as e:  # noqa: BLE001
                    print(f"[p5l] A {l}: EasyOCR {combo} failed to load ({type(e).__name__}); trying next", flush=True)
        if reader is not None:
            e = {k: np.array([cer(ocr_text(reader, im), p) for im, p in zip(v, phr)]) for k, v in imgs.items()}
            res.update({"cer_shaped": float(e["shaped"].mean()), "cer_basic": float(e["basic"].mean()),
                        "exact_shaped": float(np.mean(e["shaped"] == 0)), "exact_basic": float(np.mean(e["basic"] == 0)),
                        "cer_basic_minus_shaped": paired(e["basic"], e["shaped"]),
                        "cer_on_affected": {"shaped": float(e["shaped"][differs].mean()) if differs.any() else float("nan"),
                                            "basic": float(e["basic"][differs].mean()) if differs.any() else float("nan")}})
        # montage: 4 affected phrases, shaped (left) vs basic (right)
        rows = []
        for i in [i for i in range(len(phr)) if differs[i]][:4]:
            a, b = imgs["shaped"][i], imgs["basic"][i]
            h = max(a.shape[0], b.shape[0])
            pad = lambda im: cv2.copyMakeBorder(im, 0, h - im.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))  # noqa: E731
            sep = np.full((h, 6, 3), 160, np.uint8)
            rows.append(np.hstack([pad(a), sep, pad(b)]))
        if rows:
            w = max(r.shape[1] for r in rows)
            rows = [cv2.copyMakeBorder(r, 0, 4, 0, w - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for r in rows]
            cv2.imwrite(os.path.join(ex_dir, f"shaping_{l}.png"), np.vstack(rows))
        out["langs"][l] = res
        print(f"[p5l] A {l}: {len(phr)} phrases, needs shaping {res['share_needs_shaping']:.2f}"
              + (f", CER shaped {res['cer_shaped']:.3f} vs basic {res['cer_basic']:.3f}" if "cer_shaped" in res else "")
              + f" in {time.perf_counter() - t1:.0f}s", flush=True)
        trial(args, "A-shaping", lambda r=res: r, lambda r: {k: r[k] for k in ("share_needs_shaping", "cer_shaped", "cer_basic") if k in r}, l)
    ls = [l for l in out["langs"] if "cer_basic_minus_shaped" in out["langs"][l]]
    for l, q in zip(ls, holm([out["langs"][l]["cer_basic_minus_shaped"]["p"] for l in ls])):
        out["langs"][l]["cer_basic_minus_shaped"]["p_holm"] = q
    return out


# --------------------------------------------------------------------------- Part B: text removal


def ssim_gray(a: np.ndarray, b: np.ndarray) -> float:
    import cv2

    a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float64)
    b = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    g = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)  # noqa: E731
    ma, mb = g(a), g(b)
    va, vb, cov = g(a * a) - ma ** 2, g(b * b) - mb ** 2, g(a * b) - ma * mb
    return float(np.mean(((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2))))


def psnr_masked(a: np.ndarray, b: np.ndarray, m: np.ndarray) -> float:
    d = (a.astype(np.float64) - b.astype(np.float64))[m > 0]
    mse = float(np.mean(d ** 2)) if d.size else 0.0
    return float(min(60.0, 10 * np.log10(255 ** 2 / max(mse, 1e-12))))  # capped: a perfect fill would dominate means


def ring_texture(img: np.ndarray, m: np.ndarray, width: int = 8) -> float:
    import cv2

    k = np.ones((2 * width + 1, 2 * width + 1), np.uint8)
    ring = (cv2.dilate(m, k) > 0) & (m == 0)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)
    return float(g[ring].std()) if ring.any() else 0.0


def flat_fill(img: np.ndarray, m: np.ndarray, width: int = 8) -> np.ndarray:
    import cv2

    k = np.ones((2 * width + 1, 2 * width + 1), np.uint8)
    ring = (cv2.dilate(m, k) > 0) & (m == 0)
    out = img.copy()
    out[m > 0] = np.median(img[ring], axis=0) if ring.any() else 255
    return out


def place_text(img: np.ndarray, boxes: list, words: list[str], font: str, rng) -> tuple | None:
    """Draw an English line where there is no text; returns (with_text, mask, box, text) or None."""
    from PIL import Image, ImageDraw, ImageFont

    H, W = img.shape[:2]
    for _ in range(60):
        h = int(rng.integers(16, 40))
        text = " ".join(rng.choice(words, size=int(rng.integers(2, 6))))
        f = ImageFont.truetype(font, h)
        x0, y0, x1, y1 = ImageDraw.Draw(Image.new("RGB", (8, 8))).textbbox((0, 0), text, font=f)
        tw, th = x1 - x0, y1 - y0
        if tw >= W - 40:
            continue
        x, y = int(rng.integers(20, W - tw - 20)), int(rng.integers(20, max(21, H - th - 20)))
        bx = (x - 4, y - 4, tw + 8, th + 8)
        if any(not (bx[0] + bx[2] + 6 < b[0] or b[0] + b[2] + 6 < bx[0] or bx[1] + bx[3] + 6 < b[1] or b[1] + b[3] + 6 < bx[1])
               for b in boxes):
            continue
        region = img[bx[1]: bx[1] + bx[3], bx[0]: bx[0] + bx[2]]
        lum = float(region.mean())
        palette = [(20, 20, 20), (140, 40, 10), (10, 10, 170), (30, 100, 20)] if lum > 110 else [(250, 250, 250), (60, 220, 250)]
        col = palette[int(rng.integers(0, len(palette)))]
        pil = Image.fromarray(img[..., ::-1].copy())
        ImageDraw.Draw(pil).text((x - x0, y - y0), text, font=f, fill=col[::-1])
        m = np.zeros((H, W), np.uint8)
        m[bx[1]: bx[1] + bx[3], bx[0]: bx[0] + bx[2]] = 255
        return np.array(pil)[..., ::-1].copy(), m, bx, text
    return None


def part_b(args, ex_dir: str) -> dict:
    import cv2
    import easyocr

    from isdub.p5_onscreen.path_a_inpaint import inpaint

    files = sorted(glob.glob(os.path.join(args.keyframes, "*.jpg")))
    if not files:
        print(f"[p5l] no keyframes in {args.keyframes}; Part B skipped", flush=True)
        return {}
    rng = np.random.default_rng(args.seed)
    by_lect: dict[str, list[str]] = {}
    for f in files:
        by_lect.setdefault(os.path.basename(f).split("_state")[0], []).append(f)
    per = max(1, args.n_keyframes // len(by_lect))
    pick = [f for v in by_lect.values() for f in list(rng.permutation(v))[:per]]
    reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    font = font_path(args.fonts, "NotoSans") if os.path.exists(os.path.join(os.path.expanduser(args.fonts), "NotoSans-Regular.ttf")) \
        else "C:/Windows/Fonts/arial.ttf"
    words = ("force stress beam matrix vector energy kernel gradient loss model data tree graph node array circuit current "
             "voltage reaction mole density probability random variable theorem proof equation system design input output "
             "layer network function value example definition property analysis method step result").split()
    methods = ["telea", "ns", "lama", "flat"]
    # Probe every inpainter once: job 78228 scored a corrupt LaMa checkpoint as the untouched input 293 times.
    probe = np.full((96, 160, 3), 200, np.uint8)
    pm = np.zeros((96, 160), np.uint8)
    pm[40:56, 40:120] = 255
    for me in ("telea", "ns", "lama"):
        out = inpaint(probe, pm, backend=me)  # raises: a broken method must stop Part B, not be scored
        if out.shape[:2] != probe.shape[:2]:
            raise RuntimeError(f"{me} returned shape {out.shape}")
    rows, examples = [], 0
    for fi, f in enumerate(pick):
        img = cv2.imread(f)
        if img is None:
            continue
        try:
            det = reader.detect(img[..., ::-1])
            hb = det[0][0] if det and det[0] else []
            boxes = [(int(b[0]), int(b[2]), int(b[1] - b[0]), int(b[3] - b[2])) for b in hb]
        except Exception:  # noqa: BLE001
            boxes = []
        for _ in range(args.boxes_per_frame):
            pl = place_text(img, boxes, words, font, rng)
            if pl is None:
                break
            wt, m, bx, text = pl
            boxes.append(bx)
            pad = max(48, bx[3] * 2)
            cy0, cy1 = max(0, bx[1] - pad), min(img.shape[0], bx[1] + bx[3] + pad)
            cx0, cx1 = max(0, bx[0] - pad), min(img.shape[1], bx[0] + bx[2] + pad)
            gt, src, mm = img[cy0:cy1, cx0:cx1], wt[cy0:cy1, cx0:cx1], m[cy0:cy1, cx0:cx1]
            r = {"file": os.path.basename(f), "lecture": os.path.basename(f).split("_state")[0], "h": bx[3], "w": bx[2],
                 "texture": ring_texture(src, mm), "calib": fi % 2 == 0, "text": text}
            outs = {}
            for me in methods:
                t = time.perf_counter()
                try:
                    o = flat_fill(src, mm) if me == "flat" else inpaint(src, mm, backend=me)
                except Exception as e:  # noqa: BLE001
                    raise RuntimeError(f"{me} failed after passing the probe: {e}") from e
                if o.shape != src.shape:
                    o = cv2.resize(o, (src.shape[1], src.shape[0]))
                r[f"{me}_s"] = time.perf_counter() - t
                r[f"{me}_psnr"] = psnr_masked(o, gt, mm)
                r[f"{me}_ssim"] = ssim_gray(o, gt)
                y0, x0 = bx[1] - cy0, bx[0] - cx0
                left = ocr_text(reader, o[max(0, y0 - 6): y0 + bx[3] + 6, max(0, x0 - 6): x0 + bx[2] + 6])
                r[f"{me}_residual"] = float(1 - cer(left, text)) if left.strip() else 0.0
                outs[me] = o
            rows.append(r)
            if examples < 8 and r["texture"] > 8:
                tiles = [src] + [outs[me] for me in methods]
                cv2.imwrite(os.path.join(ex_dir, f"removal_{examples}.png"),
                            np.hstack([np.pad(t, ((4, 4), (4, 4), (0, 0)), constant_values=200) for t in tiles]))
                examples += 1
        if fi % 20 == 0:
            print(f"[p5l] B {fi + 1}/{len(pick)} keyframes, {len(rows)} boxes", flush=True)
    if not rows:
        return {}
    tex = np.array([r["texture"] for r in rows])
    calib = np.array([r["calib"] for r in rows])
    # gate: flat when ring texture < tau, else LaMa; tau chosen on the calibration half only
    cands = np.unique(np.percentile(tex[calib], np.linspace(0, 100, 41)))

    def gated(tau, sel, key):
        return np.array([r[f"flat_{key}"] if r["texture"] < tau else r[f"lama_{key}"] for r, s in zip(rows, sel) if s])

    tau = float(max(cands, key=lambda t: gated(t, calib, "psnr").mean())) if calib.any() else float(np.median(tex))
    for r in rows:
        g = "flat" if r["texture"] < tau else "lama"
        for k in ("psnr", "ssim", "residual", "s"):
            r[f"gated_{k}"] = r[f"{g}_{k}"]
    test = [r for r in rows if not r["calib"]]
    allm = methods + ["gated"]
    col = lambda rs, k: np.array([r[k] for r in rs])  # noqa: E731
    summ = {me: {k: float(col(test, f"{me}_{k}").mean()) for k in ("psnr", "ssim", "residual", "s")} for me in allm}
    tt = np.array([r["texture"] for r in test])
    edges = np.percentile(tt, [33.3, 66.7]) if len(tt) >= 3 else [0, 0]
    tert = {}
    for name, lo, hi in (("plain", -1, edges[0]), ("mid", edges[0], edges[1]), ("textured", edges[1], 1e9)):
        sel = [r for r in test if lo < r["texture"] <= hi]
        if sel:
            tert[name] = {"n": len(sel), **{me: float(col(sel, f"{me}_psnr").mean()) for me in allm}}
    tests = {"lama_vs_telea": paired(col(test, "lama_psnr"), col(test, "telea_psnr")),
             "lama_vs_ns": paired(col(test, "lama_psnr"), col(test, "ns_psnr")),
             "flat_vs_telea": paired(col(test, "flat_psnr"), col(test, "telea_psnr")),
             "gated_vs_telea": paired(col(test, "gated_psnr"), col(test, "telea_psnr")),
             "gated_vs_lama": paired(col(test, "gated_psnr"), col(test, "lama_psnr"), alternative="two-sided")}
    res = {"n_boxes": len(rows), "n_test": len(test), "n_keyframes": len(pick), "lectures": sorted(by_lect),
           "gate_tau": tau, "gate_lama_share_test": float(np.mean(tt >= tau)) if len(tt) else float("nan"),
           "summary_test": summ, "by_texture_test": tert, "tests": tests}
    with open(os.path.join(args.out, "removal_rows.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    trial(args, "B-removal", lambda r=res: r, lambda r: {f"{me}_psnr": r["summary_test"][me]["psnr"] for me in allm})
    return res


# --------------------------------------------------------------------------- main


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--langs", default="hi,mr,bn,gu,ta,te,kn,ml")
    ap.add_argument("--parts", default="A,B")
    ap.add_argument("--n-phrases", type=int, default=150)
    ap.add_argument("--keyframes", default="runs/p5_grounding/label_kit")
    ap.add_argument("--n-keyframes", type=int, default=160)
    ap.add_argument("--boxes-per-frame", type=int, default=2)
    ap.add_argument("--fonts", default="~/isdub_data/fonts")
    ap.add_argument("--dataset", default="SPRINGLab/shiksha")
    ap.add_argument("--pairs", default=None, help="TSV en<TAB>tgt<TAB>course for one language (testing)")
    ap.add_argument("--max-pairs", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/p5_localise")
    ap.add_argument("--log", default="runs/p5_localise.jsonl")
    args = ap.parse_args(argv)
    ex = os.path.join(args.out, "examples")
    os.makedirs(ex, exist_ok=True)
    t0 = time.perf_counter()
    langs = [l for l in args.langs.split(",") if l in SCRIPTS]
    report = {}
    if "A" in args.parts:
        from p2_term_propensity import load_corpora

        class _A:
            pass

        la = _A()
        la.pairs, la.dataset, la.max_pairs, la.out = args.pairs, args.dataset, args.max_pairs, args.out
        codes = sorted({SCRIPTS[l][0] for l in langs})
        report["A_shaping"] = part_a(args, langs, load_corpora(la, codes), ex)
    if "B" in args.parts:
        report["B_removal"] = part_b(args, ex)
    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, ensure_ascii=False, default=float)
    md = ["# P5: in-place slide localisation, measured against ground truth", ""]
    a = report.get("A_shaping", {}).get("langs", {})
    if a:
        md += ["## A. Indic text rendering: shaped vs basic layout", "",
               "| lang | phrases | needs shaping | OCR CER shaped | OCR CER basic | exact read shaped / basic | p (Holm) |", "|---|---|---|---|---|---|---|"]
        for l, r in a.items():
            if "cer_shaped" in r:
                md.append(f"| {l} | {r['n']} | {100 * r['share_needs_shaping']:.0f}% | {r['cer_shaped']:.3f} | {r['cer_basic']:.3f} | "
                          f"{100 * r['exact_shaped']:.0f}% / {100 * r['exact_basic']:.0f}% | {r['cer_basic_minus_shaped'].get('p_holm', float('nan')):.2g} |")
            else:
                md.append(f"| {l} | {r['n']} | {100 * r['share_needs_shaping']:.0f}% | (no OCR) | | | |")
    b = report.get("B_removal")
    if b:
        md += ["", f"## B. Removing English text from real slides ({b['n_test']} held-out boxes, {b['n_keyframes']} keyframes)", "",
               "| method | PSNR in mask (dB) | SSIM crop | residual text | s / box |", "|---|---|---|---|---|"]
        for me, s in b["summary_test"].items():
            md.append(f"| {me} | {s['psnr']:.2f} | {s['ssim']:.4f} | {s['residual']:.3f} | {s['s']:.3f} |")
        md += ["", f"Gate: flat fill if ring texture < {b['gate_tau']:.1f}, else LaMa (LaMa used on {100 * b['gate_lama_share_test']:.0f}% of held-out boxes).", "",
               "| background | n | " + " | ".join(b["summary_test"]) + " |", "|---|---|" + "---|" * len(b["summary_test"])]
        for name, t in b["by_texture_test"].items():
            md.append(f"| {name} | {t['n']} | " + " | ".join(f"{t[me]:.2f}" for me in b["summary_test"]) + " |")
        md += ["", "| test | mean dB | 95% CI | p |", "|---|---|---|---|"]
        for k, v in b["tests"].items():
            md.append(f"| {k} | {v['mean']:+.2f} | [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}] | {v['p']:.2g} |")
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"[p5l] done in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
