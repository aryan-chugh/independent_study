"""Before/after reel: short audio comparisons from the measured studies, rendered as one 1280x720 video.

    python experiments/demo_reel.py spec.json out.mp4 --fonts ~/isdub_data/fonts

spec.json: {"segments": [{"tag", "title", "result", "parts": [{"label", "wav", "start"?, "dur"?,
            "text"?, "highlight"?, "note"?}]}]}. Each part plays in turn; the playing part is marked.
Every clip comes from a study's own output folder; nothing is re-synthesised here.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess

import numpy as np
import soundfile as sf

W, H, FPS, SR = 1280, 720, 25, 16000
BG, INK, SOFT, ACC, CARD, HOT = (22, 33, 58), (243, 238, 227), (159, 170, 192), (227, 168, 87), (31, 44, 74), (178, 74, 20)


def load(path, start=0.0, dur=None):
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(1)
    if sr != SR:
        import librosa
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    y = y[int(start * SR):]
    if dur:
        y = y[: int(dur * SR)]
        f = int(0.05 * SR)
        y[-f:] *= np.linspace(1, 0, f)
    return y / (np.abs(y).max() + 1e-9) * 0.8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("out")
    ap.add_argument("--fonts", default=os.path.expanduser("~/isdub_data/fonts"))
    a = ap.parse_args()
    from PIL import Image, ImageDraw, ImageFont, features
    import imageio_ffmpeg
    lay = ImageFont.Layout.RAQM if features.check("raqm") else ImageFont.Layout.BASIC
    print("[reel] raqm", features.check("raqm"), flush=True)
    fonts = {"en": os.path.join(a.fonts, "NotoSans-Regular.ttf"), "hi": os.path.join(a.fonts, "NotoSansDevanagari-Regular.ttf"),
             "bn": os.path.join(a.fonts, "NotoSansBengali-Regular.ttf"), "ta": os.path.join(a.fonts, "NotoSansTamil-Regular.ttf")}
    FC = {}

    def F(k, s):
        if (k, s) not in FC:
            FC[(k, s)] = ImageFont.truetype(fonts[k], s, layout_engine=lay)
        return FC[(k, s)]

    spec = json.load(open(a.spec, encoding="utf-8"))
    gap, intro = 0.5, 1.6
    timeline, audio = [], [np.zeros(0, np.float32)]
    t = 0.0
    for si, seg in enumerate(spec["segments"]):
        timeline.append(("card", si, None, t, t + intro))
        audio.append(np.zeros(int(intro * SR), np.float32))
        t += intro
        for pi, p in enumerate(seg["parts"]):
            y = load(p["wav"], p.get("start", 0.0), p.get("dur"))
            timeline.append(("part", si, pi, t, t + len(y) / SR))
            audio += [y, np.zeros(int(gap * SR), np.float32)]
            t += len(y) / SR + gap
    total = t
    audio = np.concatenate(audio)

    def fw(word, size, base="en"):
        if any("ऀ" <= c <= "ॿ" for c in word):
            return F("hi", size)
        return F(base, size)

    def mdraw(d, x, y, text, size, fill):
        sp = d.textlength(" ", font=F("en", size))
        base = y + F("en", size).getmetrics()[0]  # shared baseline: the two fonts have different ascents
        for w in text.split():
            ft = fw(w, size)
            d.text((x, base), w, font=ft, fill=fill, anchor="ls")
            x += d.textlength(w, font=ft) + sp

    def wrap(d, text, font, width):
        out, cur = [], ""
        for w in text.split():
            c = (cur + " " + w).strip()
            if d.textlength(c, font=font) <= width:
                cur = c
            else:
                out.append(cur)
                cur = w
        return out + ([cur] if cur else [])

    cache = {}

    def frame(kind, si, pi, frac):
        key = (kind, si, pi, round(frac, 2))
        if key in cache:
            return cache[key]
        seg = spec["segments"][si]
        im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(im)
        d.text((60, 40), seg["tag"], font=F("en", 24), fill=ACC)
        mdraw(d, 60, 76, seg["title"], 40, INK)
        if kind == "card":
            mdraw(d, 60, 300, seg["title"], 52, INK)
            yy = 390
            for ln in wrap(d, seg.get("result", ""), F("en", 26), 1100):
                d.text((60, yy), ln, font=F("en", 26), fill=ACC)
                yy += 38
            im2 = np.asarray(im)
            cache[key] = im2
            return im2
        lang = seg.get("script", "hi")
        y0 = 160
        if seg.get("text"):
            ft = F(lang, 34)
            x, yy = 60, y0
            hl = seg.get("highlight")
            for w in seg["text"].split():
                wl = d.textlength(w + " ", font=ft)
                if x + wl > W - 60:
                    x, yy = 60, yy + 54
                hot = hl and hl in w and seg["parts"][pi].get("emph")
                d.text((x, yy), w, font=ft, fill=ACC if hot else INK)
                x += wl
            if seg.get("gloss"):
                d.text((60, yy + 56), seg["gloss"], font=F("en", 22), fill=SOFT)
            y0 = yy + 110
        # parts list
        yy = max(y0, 300)
        for j, p in enumerate(seg["parts"]):
            on = j == pi
            d.rounded_rectangle((60, yy, W - 60, yy + 70), radius=12, fill=HOT if on else CARD)
            if on:
                d.polygon([(84, yy + 22), (84, yy + 48), (106, yy + 35)], fill=INK)
            d.text((124, yy + 18), p["label"], font=F("en", 28), fill=INK)
            if p.get("note"):
                mdraw(d, 640, yy + 22, p["note"], 22, INK if on else SOFT)
            if on and frac > 0.002:
                d.rectangle((60, yy + 66, 60 + int((W - 120) * frac), yy + 70), fill=ACC)
            yy += 84
        yy += 10
        for ln in wrap(d, seg.get("result", ""), F("en", 22), W - 120)[:3]:
            d.text((60, yy), ln, font=F("en", 22), fill=SOFT)
            yy += 32
        im2 = np.asarray(im)
        cache[key] = im2
        return im2

    wav = a.out + ".wav"
    sf.write(wav, audio, SR)
    p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-y", "-v", "error", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", wav, "-c:v", "libx264",
                          "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-shortest",
                          "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)
    n = int(total * FPS)
    for k in range(n):
        tt = k / FPS
        ev = next((e for e in timeline if e[3] <= tt < e[4]), timeline[-1])
        frac = 0.0 if ev[0] == "card" else min(1.0, max(0.0, (tt - ev[3]) / max(1e-3, ev[4] - ev[3])))
        p.stdin.write(frame(ev[0], ev[1], ev[2], frac).tobytes())
    p.stdin.close()
    p.wait()
    os.remove(wav)
    print("[reel] done", round(total, 1), "s", flush=True)


if __name__ == "__main__":
    main()
