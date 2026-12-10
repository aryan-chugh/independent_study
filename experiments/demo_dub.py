"""Showcase demo: a real NPTEL lecture window dubbed into Hindi with the study's components.

Window: "Structural Analysis" lecture 1, sentences 36-42 (about 205-244 s), where the slide builds up
"loads -> structure -> response". What runs, in order:
  P2  the keep list is looked up in the mined keep lexicon (isdub.p2_codemix.keep_lexicon, job 82219): every
      term of the window with Hindi keep rate >= 0.5 stays, written in its majority Devanagari spelling.
      Speech: Gemini with that list (NLLB fallback). Slide text: NLLB through the pipeline's enforcement layer
      (translate_constrained, mask method, native spellings), so slide and speech use the same words.
  TTS MMS-TTS Hindi (flat voice; the expressive/emphasis edits are shown separately).
  P1  timing: the study's operating point (isdub.p1_isochrony.anchors.plan_referential, job 77608): each
      line stays within the slide state it belongs to (+-0.5 s), speech is sped up to at most 1.10x before
      any hold, and holds go where a freeze is least visible (one LP over the window). The line-by-line
      baseline on the same LP is solved too and reported for comparison.
  P5  slide text: OCR boxes, NS inpainting, shaped Devanagari rendering; one localised still per slide state.
  P6  the dry dub is placed in the lecture's room (Path B + match: room tone, blind RT60 reverb, EQ).
Writes dub_hindi_demo.mp4, original_english.mp4 and report.json to --out. Runs on an ADA CPU node.
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SR = 16000
FPS = 25
W, H = 1280, 720
SLIDE = ["Structural Analysis & Design", "LOADS", "(input)", "STRUCTURE", "(system)", "RESPONSE ?", "(output)",
         "STRUCTURAL ANALYSIS", "STRUCTURAL DESIGN",
         "Structural Analysis is the application of solid mechanics to predict the response (in terms of forces "
         "and displacements) of a given structure (existing or proposed) subject to specified loads."]
PROMPT = """You are dubbing a university engineering lecture from English into spoken Hindi, as an Indian
professor would say it in class. Rules:
- Keep these English terms as English loanwords, written in Devanagari exactly so: {keep}.
- Translate every other word into natural, simple Hindi (standard technical words such as संरचना, विश्लेषण, डिज़ाइन).
- Write only Devanagari script: no Latin letters, no Latin digits, no symbols such as & or ?.
- Keep each item about as short as the English; spoken lines must fit the same time slot.
Return a JSON array with exactly one Hindi string per input item, in order.

Items:
{items}"""


def log(*a):
    print("[demo]", *a, flush=True)


# ----------------------------------------------------------------------------- translation (P2 policy)
def _post(url, body, headers, timeout=300):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()[:200]
    except Exception as e:  # noqa: BLE001
        return -1, repr(e)[:200]


def p2_keep(texts):
    """P2 decision from the mined lexicon: kept terms of this window and their spellings, plus a report row for
    every lexicon term found (kept or translated)."""
    from isdub.p2_codemix import keep_lexicon as K
    found = K.keep_list_for(texts, "hi")
    keep = {t: e.spelling for t, e in found.items() if e.keep_rate >= K.KEEP_MIN_RATE and e.spelling}
    rows = {t: {"keep_rate": e.keep_rate, "spelling": e.spelling, "decided": e.decided, "kept": t in keep}
            for t, e in found.items()}
    return keep, rows


def gemini(items, model, keep_map):
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?" + urllib.parse.urlencode({"key": key})
    keep = ", ".join(f"{k} → {v}" for k, v in keep_map.items()) or "(none)"
    body = {"contents": [{"parts": [{"text": PROMPT.format(keep=keep, items=json.dumps(items, ensure_ascii=False, indent=0))}]}],
            "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"}}
    st, js = _post(url, body, {})
    if st != 200:
        return None, f"{model}: HTTP {st}"
    try:
        out = json.loads(js["candidates"][0]["content"]["parts"][0]["text"])
    except Exception as e:  # noqa: BLE001
        return None, f"{model}: bad reply {e!r}"[:200]
    if not (isinstance(out, list) and len(out) == len(items) and all(isinstance(o, str) and o.strip() for o in out)):
        return None, f"{model}: wrong shape"
    import re
    if any(re.search(r"[A-Za-z]", o) for o in out):
        return None, f"{model}: Latin letters in output"
    return [o.strip() for o in out], None


class NLLB:
    """NLLB-200 (600M) with the translator interface the P2 enforcement layer expects."""
    name = "facebook/nllb-200-distilled-600M"

    def __init__(self):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(self.name, src_lang="eng_Latn")
        self.m = AutoModelForSeq2SeqLM.from_pretrained(self.name)

    def translate(self, text, src="en", tgt="hi", mode="code-mixed"):
        x = self.tok(text, return_tensors="pt")
        y = self.m.generate(**x, forced_bos_token_id=self.tok.convert_tokens_to_ids("hin_Deva"), max_new_tokens=200)
        return self.tok.batch_decode(y, skip_special_tokens=True)[0]


def nllb_constrained(items, keep):
    """Every item through translate_constrained (mask method, native spellings): the pipeline's P2 layer."""
    from isdub.p2_codemix.constrained import translate_constrained
    tr, outs, logs = NLLB(), [], []
    for x in items:
        r = translate_constrained(tr, x, list(keep), method="mask", spellings=keep)
        outs.append(r.out)
        logs.append({"src": x, "out": r.out, "missing_terms": r.missing_terms, "sentinels": r.sentinel_total,
                     "sentinel_failures": r.sentinel_failures, "fell_back": r.fell_back})
    return outs, logs


def translate(items, models, keep, tries=4, fallback=True):
    errs = []
    for model in models:
        for k in range(tries):
            out, err = gemini(items, model, keep)
            if out:
                return out, model, errs
            errs.append(err)
            log("translation retry:", err)
            time.sleep(20 * (k + 1))
    if not fallback:
        return None, None, errs
    log("falling back to NLLB")
    return nllb_constrained(items, keep)[0], "nllb-200-distilled-600M", errs


# ----------------------------------------------------------------------------- TTS
def mms_tts(texts, seed=0):
    import torch
    from transformers import AutoTokenizer, VitsModel
    tok = AutoTokenizer.from_pretrained("facebook/mms-tts-hin")
    m = VitsModel.from_pretrained("facebook/mms-tts-hin")
    sr = m.config.sampling_rate
    out = []
    for t in texts:
        torch.manual_seed(seed)
        with torch.no_grad():
            y = m(**tok(t, return_tensors="pt")).waveform[0].numpy()
        out.append(y.astype(np.float32))
    return out, sr


def trim(y, sr, thr_db=-40):
    a = np.abs(y)
    if not a.any():
        return y
    on = np.where(a > a.max() * 10 ** (thr_db / 20))[0]
    pad = int(0.03 * sr)
    return y[max(0, on[0] - pad): on[-1] + pad]


def ffmpeg_exe():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def tempo(y, sr, factor):
    if abs(factor - 1) < 1e-3:
        return y
    import soundfile as sf
    with tempfile.TemporaryDirectory() as d:
        a, b = os.path.join(d, "a.wav"), os.path.join(d, "b.wav")
        sf.write(a, y, sr)
        subprocess.run([ffmpeg_exe(), "-nostdin", "-y", "-v", "error", "-i", a, "-af", f"atempo={factor:.4f}", b], check=True)
        return sf.read(b, dtype="float32")[0]


# ----------------------------------------------------------------------------- video I/O
def read_frames(path, t0, t1):
    import cv2
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or FPS
    cap.set(cv2.CAP_PROP_POS_MSEC, t0 * 1000)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok or cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 > t1 + 1 / fps:
            break
        frames.append(f)
    return frames, fps


def slide_states(frames, thr=1.5, settle=6):
    """Index of the state each frame belongs to.

    Builds fade in over many frames, so consecutive-frame differences stay small (job 86207 found none).
    Compare each frame with the current state's reference instead: a new state starts once the frame
    differs from the reference and then stays put for ``settle`` frames (the fade has finished).
    """
    g = [f.astype(np.float32).mean(axis=2) for f in frames]
    h, w = g[0].shape
    keep = np.ones((h, w), bool)
    keep[int(0.78 * h):, : int(0.2 * w)] = False  # the animated NPTEL logo, bottom left
    g = [x[keep] for x in g]
    starts, ref = [0], g[0]
    i = 1
    while i < len(g):
        if np.abs(g[i] - ref).mean() > thr:
            j = i
            while j + settle < len(g) and j - i < 50 and np.abs(g[j + settle] - g[j]).mean() > 0.6:
                j += 1
            k = min(j + settle, len(g) - 1)
            starts.append(i)
            ref = g[k]
            i = k + 1
        else:
            i += 1
    state = np.zeros(len(frames), int)
    for k, s in enumerate(starts):
        state[s:] = k
    return state, starts


# ----------------------------------------------------------------------------- P5 slide localisation
def _colors(patch):
    px = patch.reshape(-1, 3).astype(np.float32)
    lum = px.mean(1)
    c = np.stack([px[lum <= np.percentile(lum, 10)].mean(0), px[lum >= np.percentile(lum, 90)].mean(0)])
    for _ in range(8):
        lab = np.argmin(((px[:, None] - c[None]) ** 2).sum(-1), 1)
        for j in (0, 1):
            if np.any(lab == j):
                c[j] = px[lab == j].mean(0)
    lab = lab.reshape(patch.shape[:2])
    border = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    bg = int(np.bincount(border, minlength=2).argmax())
    return c[1 - bg], lab != bg


def localise_still(frame, reader, slide_tr, font):
    import cv2
    from isdub.p5_onscreen.render import draw_texts, fit_text_layout, line_tops
    res = reader.readtext(frame[..., ::-1], paragraph=False)
    boxes = []
    for pts, text, conf in res:
        if conf < 0.3:
            continue
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        boxes.append([int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)), text])
    # group: the definition paragraph (lines low on the slide) becomes one box
    para = [b for b in boxes if b[1] > 340 and b[0] < 420]
    rest = sorted([b for b in boxes if b not in para], key=lambda b: b[1])
    groups = []
    for b in rest:  # stacked label lines ("STRUCTURAL" over "ANALYSIS") form one label
        for g in groups:
            last = g[-1]
            cx, lcx = (b[0] + b[2]) / 2, (last[0] + last[2]) / 2
            if (b[4].isupper() and last[4].isupper() and abs(cx - lcx) < 40
                    and 0 <= b[1] - last[3] < 0.8 * (last[3] - last[1])):
                g.append(b)
                break
        else:
            groups.append([b])
    groups += [para] if para else []
    mask = np.zeros(frame.shape[:2], np.uint8)
    plan = []
    for g in groups:
        x0, y0 = min(b[0] for b in g), min(b[1] for b in g)
        x1, y1 = max(b[2] for b in g), max(b[3] for b in g)
        text = " ".join(b[4] for b in sorted(g, key=lambda b: (b[1], b[0])))
        if text.strip().upper() in ("NPTEL",) or len(text.strip()) < 2:
            continue
        # merge multi-line labels like "STRUCTURAL / ANALYSIS"
        best = difflib.get_close_matches(text, SLIDE, n=1, cutoff=0.45)
        if not best:
            best = difflib.get_close_matches(text.upper(), [s.upper() for s in SLIDE], n=1, cutoff=0.45)
            best = [SLIDE[[s.upper() for s in SLIDE].index(best[0])]] if best else []
        if not best:
            log("unmatched slide text, left as is:", text)
            continue
        tr = slide_tr[SLIDE.index(best[0])]
        for b in g:
            p = frame[max(0, b[1] - 2): b[3] + 2, max(0, b[0] - 2): b[2] + 2]
            col, m = _colors(p)
            mask[max(0, b[1] - 2): b[3] + 2, max(0, b[0] - 2): b[2] + 2][m] = 255
        col, _ = _colors(frame[y0:y1, x0:x1])
        plan.append((text, tr, x0, y0, x1 - x0, y1 - y0, len(g), col))
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    clean = cv2.inpaint(frame, mask, 5, cv2.INPAINT_NS) if mask.any() else frame.copy()
    items = []
    for text, tr, x, y, w, h, nl, col in plan:
        lines, size, _ = fit_text_layout(tr, w + 8, h + 6, font, max_lines=max(2, nl + 1))
        for ln, ly in zip(lines, line_tops(lines, size, y, h, font)):
            items.append((ln, x, ly, size, tuple(int(c) for c in col)))
    out = draw_texts(clean, items, font)
    return out, [{"en": p[0], "hi": p[1], "box": p[2:6]} for p in plan]


# ----------------------------------------------------------------------------- panel
def panel_renderer(font_hi, font_en):
    from PIL import Image, ImageDraw, ImageFont, features
    raqm = features.check("raqm")
    lay = ImageFont.Layout.RAQM if raqm else ImageFont.Layout.BASIC
    F = {}

    def f(path, size):
        if (path, size) not in F:
            F[(path, size)] = ImageFont.truetype(path, size, layout_engine=lay)
        return F[(path, size)]

    def wrap(draw, text, font, width):
        words, lines, cur = text.split(), [], ""
        for w_ in words:
            t = (cur + " " + w_).strip()
            if draw.textlength(t, font=font) <= width:
                cur = t
            else:
                lines.append(cur)
                cur = w_
        if cur:
            lines.append(cur)
        return lines

    def fw(word, size):  # ADA's Devanagari font has no Latin glyphs and vice versa: pick per word
        return f(font_hi, size) if any("ऀ" <= c <= "ॿ" for c in word) else f(font_en, size)

    def mlen(d, text, size):
        return sum(d.textlength(w, font=fw(w, size)) for w in text.split()) + d.textlength(" ", font=f(font_en, size)) * max(0, len(text.split()) - 1)

    def mwrap(d, text, size, width):
        out, cur = [], ""
        for w_ in text.split():
            t = (cur + " " + w_).strip()
            if mlen(d, t, size) <= width:
                cur = t
            else:
                out.append(cur)
                cur = w_
        return out + ([cur] if cur else [])

    def mdraw(d, x, y, text, size, fill):
        sp = d.textlength(" ", font=f(font_en, size))
        base = y + f(font_en, size).getmetrics()[0]  # shared baseline: the two fonts have different ascents
        for w_ in text.split():
            ft = fw(w_, size)
            d.text((x, base), w_, font=ft, fill=fill, anchor="ls")
            x += d.textlength(w_, font=ft) + sp

    def draw(state):
        im = Image.new("RGB", (W, H), (22, 33, 58))
        d = ImageDraw.Draw(im)
        d.text((40, 22), "Automatic Hindi dub of a real NPTEL lecture", font=f(font_en, 26), fill=(243, 238, 227))
        d.text((40, 56), "Structural Analysis, lecture 1  ·  English audio replaced, slide translated",
               font=f(font_en, 18), fill=(159, 170, 192))
        x0, wd = 800, 440
        y = 110
        d.text((x0, y), "NOW SPEAKING (HINDI)", font=f(font_en, 16), fill=(227, 168, 87))
        y += 30
        for ln in wrap(d, state.get("hi", ""), f(font_hi, 28), wd)[:5]:
            d.text((x0, y), ln, font=f(font_hi, 28), fill=(243, 238, 227))
            y += 44
        y += 10
        d.text((x0, y), "LECTURER SAID (ENGLISH)", font=f(font_en, 16), fill=(159, 170, 192))
        y += 26
        for ln in wrap(d, state.get("en", ""), f(font_en, 19), wd)[:4]:
            d.text((x0, y), ln, font=f(font_en, 19), fill=(159, 170, 192))
            y += 27
        # component chips
        y = 470
        chips = [("P2", state.get("p2", "")),
                 ("P5", "Slide text translated in place"),
                 ("P1", state.get("p1", "Line starts where the English line started")),
                 ("P6", state.get("p6", "Voice placed in the lecture's room"))]
        for tag, txt in chips:
            hot = tag == "P1" and state.get("hold")
            d.rounded_rectangle((x0, y, x0 + wd, y + 52), radius=10,
                                fill=(178, 74, 20) if hot else (31, 44, 74), outline=(51, 66, 106))
            d.text((x0 + 14, y + 13), tag, font=f(font_en, 20), fill=(227, 168, 87) if not hot else (250, 247, 240))
            lines = mwrap(d, txt, 17, wd - 70)[:2]
            ty = y + (14 if len(lines) == 1 else 4)
            for ln in lines:
                mdraw(d, x0 + 60, ty, ln, 17, (243, 238, 227))
                ty += 22
            y += 60
        return np.asarray(im)[..., ::-1].copy()
    return draw


# ----------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="cut of the lecture video")
    ap.add_argument("--video-offset", type=float, default=190.0, help="lecture time of the cut's first frame")
    ap.add_argument("--sentences", required=True)
    ap.add_argument("--lecture-audio", required=True, help="full lecture audio, for the P6 room estimate")
    ap.add_argument("--first", type=int, default=36)
    ap.add_argument("--last", type=int, default=42)
    ap.add_argument("--fonts", default=os.path.expanduser("~/isdub_data/fonts"))
    ap.add_argument("--models", default="gemini-3.8-flash,gemini-3.1-pro-preview")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    import cv2
    import soundfile as sf
    rep = {"window": [a.first, a.last]}
    font_hi = os.path.join(a.fonts, "NotoSansDevanagari-Regular.ttf")
    font_en = os.path.join(a.fonts, "NotoSans-Regular.ttf")
    os.environ["ISDUB_FONT"] = font_hi

    S = json.load(open(a.sentences, encoding="utf-8"))[a.first: a.last + 1]
    W0 = S[0]["start"] - 0.25
    W1 = S[-1]["end"] + 0.6
    en = [s["text"] for s in S]

    # ---- P2: keep list from the mined lexicon, then translation
    from isdub.p2_codemix.constrained import apply_spellings, verify_terms
    keep, p2_rows = p2_keep(en + SLIDE)
    log("P2 lexicon terms in this window:", json.dumps(p2_rows, ensure_ascii=False))
    rep["p2_lexicon"] = p2_rows
    trp = os.path.join(a.out, "translations.json")
    norm = [x.capitalize() if x.isupper() else x for x in SLIDE]  # all-caps labels mistranslate (job 86207)
    tr = json.load(open(trp, encoding="utf-8")) if os.path.exists(trp) else {}
    if not tr.get("speech") or tr["speech_model"].startswith("nllb"):  # (another) try for the LLM with the keep list
        hi, model, errs = translate(en, a.models.split(","), keep, tries=1 if tr else 4, fallback=not tr)
        if hi:
            tr.update(speech=hi, speech_model=model, errors=tr.get("errors", []) + errs)
    if tr.get("slide_norm") != 2:  # slide text through the pipeline's P2 enforcement layer (deterministic)
        sl, slog = nllb_constrained(norm, keep)
        tr.update(slide=sl, slide_model="nllb-200-distilled-600M + translate_constrained(mask, native spellings)",
                  slide_log=slog, slide_norm=2)
    # the same rule for speech: kept terms in their majority spelling, then the Tier-4 check
    tr["speech"] = [apply_spellings(h, list(keep), keep) for h in tr["speech"]]
    tr["speech_missing_terms"] = [verify_terms(e_, h_, list(keep), keep) for e_, h_ in zip(en, tr["speech"])]
    json.dump(tr, open(trp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    log("translation:", tr["speech_model"], tr["slide_model"], "missing:", tr["speech_missing_terms"])
    for e_, h_ in zip(en, tr["speech"]):
        log(" ", e_, "=>", h_)
    rep["translation"] = tr

    # ---- TTS
    clips, tsr = mms_tts(tr["speech"])
    clips = [trim(c, tsr) for c in clips]
    if tsr != SR:
        import librosa
        clips = [librosa.resample(c, orig_sr=tsr, target_sr=SR) for c in clips]
    clips = [c / (np.abs(c).max() + 1e-9) * 0.7 for c in clips]

    # ---- video + slide states (source time)
    frames, vfps = read_frames(a.video, W0 - a.video_offset, W1 - a.video_offset)
    src_t = W0 + np.arange(len(frames)) / vfps
    state, starts = slide_states(frames)
    diffs = [float(np.abs(frames[k].astype(np.float32) - frames[0].astype(np.float32)).mean()) for k in range(0, len(frames), 50)]
    log("mean |frame - first frame| every 2 s:", [round(x, 2) for x in diffs])
    change_t = [float(src_t[s]) for s in starts[1:]]
    log(f"{len(frames)} frames at {vfps} fps; slide-state changes at", [round(t, 2) for t in change_t])
    rep["slide_changes_s"] = change_t

    # ---- P1: the study's operating point (one LP over the window, times relative to W0)
    from isdub.p1_isochrony import anchors as A
    span = W1 - W0
    r_st = [s["start"] - W0 for s in S]
    r_en = [s["end"] - W0 for s in S]
    dubs = [len(c) / SR for c in clips]
    bounds = [st / vfps for st in starts] + [len(frames) / vfps]
    states = [(b0, b1) for b0, b1 in zip(bounds[:-1], bounds[1:])]
    small = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (160, 90)).astype(np.int16) for f in frames]
    motion = np.array([0.0] + [float(np.abs(b - a_).mean()) for a_, b in zip(small, small[1:])], np.float32)
    sol, prob = A.plan_referential(r_st, r_en, dubs, states, motion, vfps, span)  # no word timings: no deictic windows
    iso, piso = A.plan_isochrony(r_st, r_en, dubs, motion, vfps, span)
    if sol.status != "optimal":
        raise RuntimeError(f"P1 plan {sol.status}")
    holds = [(W0 + t, h) for t, h in A.holds_of(sol, prob)]
    rep["p1"] = {"method": "anchors.plan_referential (state windows, tau 0.5 s, speed-first, max 1.10x)",
                 "states_s": [[round(W0 + x, 2), round(W0 + y, 2)] for x, y in states],
                 "referential": sol.summary(prob), "isochrony_same_lp": iso.summary(piso)}
    plan = [{"i": a.first + i, "src_start": s["start"], "out_start": round(float(sol.starts_out[i]), 2),
             "dub_s": round(dubs[i], 2), "speed": round(dubs[i] / float(sol.lengths[i]), 3)} for i, s in enumerate(S)]
    rep["timing"] = plan
    log("P1:", json.dumps(rep["p1"]))
    log("timing:", json.dumps(plan))
    total = span + sum(h for _, h in holds)

    # ---- dub track (output time)
    track = np.zeros(int((total + 1) * SR), np.float32)
    seg = []
    for i, s in enumerate(S):
        y = tempo(clips[i], SR, plan[i]["speed"]) if plan[i]["speed"] > 1.001 else clips[i]
        o0 = float(sol.starts_out[i])
        o = int(o0 * SR)
        track[o: o + len(y)] += y[: len(track) - o]
        seg.append((o0, o0 + len(y) / SR))
    track = track[: int(total * SR)]

    # ---- P6 room
    from isdub.p6_ambience.path_b_room_tone import room_tone_ambience
    lec, lsr = sf.read(a.lecture_audio, dtype="float32")
    if lec.ndim > 1:
        lec = lec.mean(1)
    if lsr != SR:
        import librosa
        lec = librosa.resample(lec, orig_sr=lsr, target_sr=SR)
    rt = room_tone_ambience(lec, SR, track, match=True, seed=0)
    mix = rt.mix.astype(np.float32)
    mix = mix / (np.abs(mix).max() + 1e-9) * 0.89
    rep["p6"] = {"rt60": float(rt.rt60_used), "rt60_source": rt.rt60_source, "wet_db": float(rt.wet_db_used),
                 "bed_level_db": float(rt.bed_level_db), "matched": bool(rt.matched)}
    log("p6:", rep["p6"])
    sf.write(os.path.join(a.out, "dub_dry.wav"), track, SR)
    sf.write(os.path.join(a.out, "dub_room.wav"), mix, SR)

    # ---- P5 localised stills, one per slide state
    import easyocr
    reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    stills, slide_rep = {}, []
    for k, s0 in enumerate(starts):
        idx = [j for j in range(len(frames)) if state[j] == k]
        mid = idx[min(len(idx) - 1, max(0, len(idx) // 2))]
        img, info = localise_still(frames[mid], reader, tr["slide"], font_hi)
        stills[k] = img
        slide_rep.append({"state": k, "from_s": float(src_t[s0]), "boxes": info})
        cv2.imwrite(os.path.join(a.out, f"slide_state{k}_en.png"), frames[mid])
        cv2.imwrite(os.path.join(a.out, f"slide_state{k}_hi.png"), img)
    rep["p5"] = slide_rep

    # ---- render
    kept_all = sorted(set(keep.values()))
    iso_held = float(rep["p1"]["isochrony_same_lp"].get("video_hold_s", float("nan")))
    draw = panel_renderer(font_hi, font_en)
    cache = {}
    vx, vy, vw, vh = 40, 96, 720, 576
    held_total = sum(h for _, h in holds)
    p6_txt = (f"Voice placed in the lecture's room: room tone, reverb (RT60 {rep['p6']['rt60']:.2f} s), EQ"
              if rep["p6"]["rt60"] > 0 else "Voice placed in the lecture's room: room tone and EQ")

    def src_of(tau):  # output time -> (source time, holding?)
        t = tau + W0
        for at, h in sorted(holds):
            if t < at:
                return t, False
            if t < at + h:
                return at, True
            t -= h
        return t, False

    def enc(path, n, frame_fn, audio):
        wav = path + ".wav"
        sf.write(wav, audio, SR)
        p = subprocess.Popen([ffmpeg_exe(), "-nostdin", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                              "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", wav, "-c:v", "libx264", "-crf", "20",
                              "-preset", "medium", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-shortest",
                              "-movflags", "+faststart", path], stdin=subprocess.PIPE)
        for j in range(n):
            p.stdin.write(frame_fn(j).tobytes())
        p.stdin.close()
        p.wait()
        os.remove(wav)

    def frame_at_src(t):
        j = int(np.clip(round((t - W0) * vfps), 0, len(frames) - 1))
        return j

    intro = 2.5

    def dub_frame(n):
        tau = n / FPS - intro
        if tau < 0:
            key = ("intro",)
            if key not in cache:
                im = draw({"hi": "", "en": "", "kept": kept_all})
                im[:] = (22, 33, 58)
                from PIL import Image, ImageDraw, ImageFont
                pil = Image.fromarray(im[..., ::-1].copy())
                d = ImageDraw.Draw(pil)
                d.text((120, 250), "NPTEL lecture, English to Hindi", font=ImageFont.truetype(font_en, 54), fill=(243, 238, 227))
                mt = ("LLM translation with the P2 keep list" if not tr["speech_model"].startswith("nllb")
                      else "NLLB-600M translation")
                d.text((120, 330), f"ASR  ›  {mt}  ›  MMS TTS  ›  P1 timing  ›  P5 slide  ›  P6 room",
                       font=ImageFont.truetype(font_en, 24), fill=(201, 211, 224))
                d.text((120, 380), "Every step automatic; nothing hand-edited.", font=ImageFont.truetype(font_en, 24),
                       fill=(227, 168, 87))
                cache[key] = np.asarray(pil)[..., ::-1].copy()
            return cache[key]
        t, holding = src_of(tau)
        j = frame_at_src(t)
        cur = max([i for i, (a0, a1) in enumerate(seg) if a0 <= tau + 0.05] or [0])
        p1 = (f"Video held {[h for at, h in holds if abs(at - t) < 1e-6][0]:.1f} s on a still frame; voice ≤1.10×"
              if holding else f"Each line stays on its slide: {held_total:.1f} s of holds (line-by-line: {iso_held:.1f} s)")
        key = ("p", cur, holding, p1)
        if key not in cache:
            said = [(t_, v) for t_, v in keep.items() if v in tr["speech"][cur]]  # only what was actually said
            p2 = ("Kept, as NPTEL translators do: " + "  ".join(f"{v} {p2_rows[t_]['keep_rate']:.0%}" for t_, v in said)
                  if said else "No term in this line that translators keep")
            cache[key] = draw({"hi": tr["speech"][cur], "en": en[cur], "p2": p2,
                               "p1": p1, "hold": holding, "p6": p6_txt})
        im = cache[key].copy()
        im[vy: vy + vh, vx: vx + vw] = cv2.resize(stills[int(state[j])], (vw, vh), interpolation=cv2.INTER_CUBIC)
        return im

    n_dub = int((intro + total) * FPS)
    audio = np.concatenate([np.zeros(int(intro * SR), np.float32), mix])
    enc(os.path.join(a.out, "dub_hindi_demo.mp4"), n_dub, dub_frame, audio)

    # original English, same window, same frame
    eng = lec[int(W0 * SR): int(W1 * SR)]
    eng = eng / (np.abs(eng).max() + 1e-9) * 0.89
    base = draw({"hi": "", "en": "", "kept": []})
    base[:, 790:] = (22, 33, 58)

    def eng_frame(n):
        t = W0 + n / FPS
        j = frame_at_src(t)
        cur = max([i for i, s in enumerate(S) if s["start"] <= t + 0.05] or [0])
        key = ("e", cur)
        if key not in cache:
            from PIL import Image, ImageDraw, ImageFont
            pil = Image.fromarray(base[..., ::-1].copy())
            d = ImageDraw.Draw(pil)
            d.text((800, 110), "ORIGINAL (ENGLISH)", font=ImageFont.truetype(font_en, 16), fill=(227, 168, 87))
            yy, cur_line = 140, ""
            fnt = ImageFont.truetype(font_en, 22)
            for w_ in en[cur].split():
                if d.textlength((cur_line + " " + w_).strip(), font=fnt) > 440:
                    d.text((800, yy), cur_line, font=fnt, fill=(243, 238, 227))
                    yy += 32
                    cur_line = w_
                else:
                    cur_line = (cur_line + " " + w_).strip()
            d.text((800, yy), cur_line, font=fnt, fill=(243, 238, 227))
            cache[key] = np.asarray(pil)[..., ::-1].copy()
        im = cache[key].copy()
        im[vy: vy + vh, vx: vx + vw] = cv2.resize(frames[j], (vw, vh), interpolation=cv2.INTER_CUBIC)
        return im

    enc(os.path.join(a.out, "original_english.mp4"), int((W1 - W0) * FPS), eng_frame, eng)
    rep["durations_s"] = {"original": W1 - W0, "dub": total, "holds": holds, "intro": intro}
    json.dump(rep, open(os.path.join(a.out, "report.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1,
              default=float)
    log("done", rep["durations_s"])


if __name__ == "__main__":
    main()
