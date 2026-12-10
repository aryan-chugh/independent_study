"""Turn one real lecture into every input the six experiments need.

    python experiments/ada/prepare_lecture.py --source "https://youtu.be/..." --minutes 8 \
        --out data/lectures/structural --llm openai:gemma2:9b

Steps (each is skipped when its output already exists, so a re-queued job resumes):

1. ``video.mp4``      first N minutes, re-encoded to constant 25 fps / <=720p H.264
2. ``words.json``     faster-whisper word timestamps (punctuated)
3. ``sentences.*``    sentence spans grouped exactly as P3 groups them
4. ``translations.txt`` code-mixed Hindi, one line per sentence, via the chosen LLM
5. ``styles.json``    P3 Path B style labels per sentence (same LLM)
6. ``dub_flat/`` and ``dub_expressive/``  Indic Parler-TTS clips (gated model, run in
   its own venv via tts_parler.py): one neutral description vs. the Path B description
   per sentence. Without Parler access, MMS-TTS makes ``dub_flat/`` only, from a
   Devanagari-only rewrite of each line (``tts_text.txt``).
7. ``dub_*.wav`` + ``dub_*_words.json``  clips laid out without overlap (each starts at
   its source start or right after the previous clip), with Whisper word timings
8. ``segments.json``  P1 input: source span, translation, real dubbed duration and
   pause positions measured on the flat dub
"""
from __future__ import annotations

import argparse
import contextlib
import glob
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from isdub.core.audio import ffmpeg_bin, frame_rms, load_audio, save_audio  # noqa: E402
from isdub.core.device import FRESH_ENV, cuda_context_open, default_device, restart_for_gpu_child  # noqa: E402
from isdub.core.llm import HFLocalLLM, LLMTranslator, get_llm  # noqa: E402
from isdub.core.types import Segment, Word, load_words_json  # noqa: E402
from isdub.core.text import repetition_ratio  # noqa: E402
from isdub.p1_isochrony.path_c_constrained_mt import candidate_problem  # noqa: E402
from isdub.p1_isochrony.timing import pause_fractions_from_words  # noqa: E402
from isdub.p3_prosody.analysis import group_sentences  # noqa: E402
from isdub.p3_prosody.path_b_semantic import (  # noqa: E402
    SemanticProsodyTagger,
    SentenceStyle,
    SpeakerProfile,
    render_description,
    styles_to_json,
)


def log(msg: str) -> None:
    print(f"[prepare] {msg}", flush=True)


def fetch_video(source: str, minutes: float, out: str) -> None:
    raw = out + ".download.mp4"
    if os.path.exists(source):
        raw = source
    elif not os.path.exists(raw):
        log(f"downloading {source}")
        subprocess.run([sys.executable, "-m", "yt_dlp", "-f", "bv*[height<=720]+ba/b[height<=720]/b",
                        "--merge-output-format", "mp4", "--no-playlist", "-o", raw, source], check=True)
    subprocess.run([ffmpeg_bin(), "-nostdin", "-y", "-v", "error", "-i", raw, "-t", str(minutes * 60),
                    "-vf", "scale='min(1280,iw)':-2,fps=25", "-c:v", "libx264", "-crf", "20", "-preset", "fast",
                    "-c:a", "aac", "-b:a", "192k", "-ar", "44100", out], check=True)


def transcribe(audio: str, model_name: str, language: str, offset: float = 0.0, model=None) -> list[Word]:
    from faster_whisper import WhisperModel

    # Pascal GPUs (ADA's 1080 Ti) have no fast fp16 path; int8 is quick and accurate.
    model = model or WhisperModel(model_name, device=default_device(), compute_type="int8")
    segs, _ = model.transcribe(audio, language=language, word_timestamps=True, vad_filter=True, beam_size=5)
    words = []
    for s in segs:
        for w in s.words or []:
            words.append(Word(w.word.strip(), round(w.start + offset, 3), round(w.end + offset, 3),
                              round(float(w.probability), 3)))
    return words


def trim_silence(y: np.ndarray, sr: int, margin_db: float = 35.0, pad_s: float = 0.03) -> np.ndarray:
    rms, hop = frame_rms(y, sr, 10)
    db = 20 * np.log10(rms)
    on = np.where(db > db.max() - margin_db)[0]
    if len(on) == 0:
        return y
    a = max(0, int((on[0] * hop - pad_s) * sr))
    b = min(len(y), int(((on[-1] + 1) * hop + pad_s) * sr))
    return y[a:b]


MMS_LANG = {"hi": "hin", "te": "tel", "od": "ory", "or": "ory", "ta": "tam", "bn": "ben", "mr": "mar",
            "kn": "kan", "ml": "mal", "gu": "guj"}


def devanagari_script(trans: list[str], llm, cache_path: str) -> list[str]:
    """Rewrite code-mixed lines into native script only, for TTS engines that drop Latin text."""
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            return [ln.strip() for ln in f if ln.strip()]
    out = []
    for t in trans:
        prompt = ("Rewrite this sentence entirely in Devanagari script for a text-to-speech engine. "
                  "Transliterate every English word phonetically as an Indian lecturer would say it "
                  "(e.g. 'matrix' -> 'मैट्रिक्स', 'NPTEL' -> 'एन पी टी ई एल') and write digits as words. "
                  "Change nothing else. Return only the sentence.\n\n" + t)
        out.append(" ".join(llm.complete(prompt, max_tokens=512)[0].split()) or t)
    with open(cache_path, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    return out


def mms_tts(items: list[tuple[str, str]], lang: str) -> None:
    """facebook/mms-tts-<lang> (VITS, ~36M params, CC-BY-NC): tiny, not gated, no style control."""
    import torch
    from transformers import AutoTokenizer, VitsModel

    repo = f"facebook/mms-tts-{MMS_LANG.get(lang, lang)}"
    dev = default_device()
    model = VitsModel.from_pretrained(repo).to(dev).eval()
    tok = AutoTokenizer.from_pretrained(repo)
    sr = model.config.sampling_rate
    for text, path in items:
        # MMS drops characters outside its vocabulary, so a line of digits or symbols can
        # tokenise to nothing and crash the encoder; keep the timeline with brief silence.
        inputs = tok(text, return_tensors="pt").to(dev)
        wav = None
        if inputs["input_ids"].shape[1] >= 2:
            try:
                with torch.no_grad():
                    wav = model(**inputs).waveform[0].cpu().numpy()
            except RuntimeError as e:
                log(f"MMS failed on {text[:40]!r} ({str(e)[:60]}); using silence")
        if wav is None:
            log(f"no speakable text in {text[:40]!r}; using 0.4 s of silence")
            wav = np.zeros(int(0.4 * sr), np.float32)
        save_audio(path, wav, sr)
    del model


def repair_translations(sents: list[Segment], trans: list[str], llm, tgt: str, tries: int = 3) -> list[int]:
    """Re-translate lines whose translation is unusable; return the indices that changed.

    Job 58335 had two decoding loops: "So, we deal with the" came back as 1 149 Hindi
    characters (a 52 s dub), and a long sentence as 1 064 characters (47 s). Those two lines
    made up most of the video residual P1 reported. Each bad line is retried at a higher
    temperature with an explicit no-repetition instruction; the least repetitive usable
    reply wins. A line that never comes back clean keeps its least repetitive version and is logged.
    """
    mt = LLMTranslator(llm)
    changed = []
    for k, (s, t) in enumerate(zip(sents, trans)):
        prob = candidate_problem(t, s.text, tgt)
        if not prob:
            continue
        best, best_r = t, (1, repetition_ratio(t), len(t))
        for attempt in range(tries):
            extra = ("Translate it exactly once. Never repeat a phrase. If the English sentence is cut off, "
                     "translate only the words that are there.")
            p = (f"Translate this lecture sentence into natural spoken code-mixed Hindi, keeping English technical "
                 f"terms in Latin script. {extra} Return only the translation.\n\nText:\n{s.text}") if tgt == "hi" \
                else None
            out = (llm.complete(p, temperature=0.3 + 0.2 * attempt)[0].strip() if p
                   else mt.translate(s.text, tgt=tgt, mode="code-mixed", extra=extra))
            out = " ".join(out.split())
            r = (int(bool(candidate_problem(out, s.text, tgt))), repetition_ratio(out), len(out))
            if r < best_r:
                best, best_r = out, r
            if not r[0]:
                break
        log(f"line {k}: {prob} ({len(t)} chars) -> {'fixed' if not best_r[0] else 'STILL BAD'} ({len(best)} chars)")
        if best != t:
            trans[k] = best
            changed.append(k)
    return changed


def free_gpu() -> None:
    """Drop cached LLM weights and return memory to CUDA before the next big model."""
    import gc

    HFLocalLLM.unload_all()
    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except ImportError:
        pass


def write_json(path: str, obj) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="URL, ytsearch1:<query>, or a local video file")
    ap.add_argument("--minutes", type=float, default=8.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--llm", required=True, help="LLM spec for translation and style tags")
    ap.add_argument("--whisper", default="large-v3")
    ap.add_argument("--tgt", default="hi")
    ap.add_argument("--speaker", default="Rohit", help="Indic Parler-TTS speaker name ('' for unnamed)")
    ap.add_argument("--gender", default="male")
    ap.add_argument("--tts", choices=["auto", "parler", "mms", "none"], default="auto",
                    help="auto: Indic Parler-TTS when ISDUB_TTS_PY points at its venv, else MMS-TTS")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    P = lambda name: os.path.join(args.out, name)  # noqa: E731

    if not os.path.exists(P("video.mp4")):
        fetch_video(args.source, args.minutes, P("video.mp4"))
    if not os.path.exists(P("audio.wav")):
        y, sr = load_audio(P("video.mp4"), sr=16000)
        save_audio(P("audio.wav"), y, sr)

    whisper = None
    asr_ran = not os.path.exists(P("words.json"))  # CTranslate2 holds its own CUDA context
    if asr_ran:
        from faster_whisper import WhisperModel

        log(f"ASR with faster-whisper {args.whisper} on {default_device()}")
        whisper = WhisperModel(args.whisper, device=default_device(), compute_type="int8")
        words = transcribe(P("audio.wav"), args.whisper, "en", model=whisper)
        write_json(P("words.json"), [w.__dict__ for w in words])
        whisper = None
        free_gpu()
    words = load_words_json(P("words.json"))

    groups = group_sentences(words)
    sents = [Segment(words[g[0]].start, words[g[-1]].end, " ".join(words[i].text for i in g)) for g in groups]
    write_json(P("sentences.json"), [{"start": s.start, "end": s.end, "text": s.text} for s in sents])
    with open(P("sentences.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(s.text for s in sents) + "\n")
    log(f"{len(words)} words, {len(sents)} sentences")

    llm = get_llm(args.llm)
    if not os.path.exists(P("translations.txt")):
        mt = LLMTranslator(llm)
        trans = []
        for k, s in enumerate(sents):
            ctx = f"Previous sentence (context only, do not translate): {sents[k - 1].text}" if k else None
            trans.append(" ".join(mt.translate(s.text, tgt=args.tgt, mode="code-mixed", extra=ctx).split()))
        with open(P("translations.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(trans) + "\n")
    with open(P("translations.txt"), encoding="utf-8") as f:
        trans = [ln.strip() for ln in f if ln.strip()]
    assert len(trans) == len(sents), "translation count mismatch; delete translations.txt and rerun"
    # The fresh process (restart_for_gpu_child below) only synthesises: the first run already repaired
    # what it could, and retrying a line that stayed bad would load the LLM onto the GPU again.
    fixed = [] if os.environ.get(FRESH_ENV) else repair_translations(sents, trans, llm, args.tgt)
    if fixed:
        with open(P("translations.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(trans) + "\n")
        # The dubs of repaired lines are stale: drop those clips and everything assembled from them.
        for d in glob.glob(P("dub_*")):
            if os.path.isdir(d):
                for k in fixed:
                    with contextlib.suppress(FileNotFoundError):
                        os.remove(os.path.join(d, f"{k:04d}.wav"))
            else:
                os.remove(d)
        with contextlib.suppress(FileNotFoundError):
            os.remove(P("segments.json"))
    # A line with no audio span is a Whisper artefact (a repeated sentence or a fragment cut at the
    # end of the excerpt): the lecturer did not say it there, so it gets no dub.
    silent = {k for k, s in enumerate(sents) if s.end - s.start < 0.05}
    if silent:
        log(f"{len(silent)} zero-length ASR lines get no dub: {sorted(silent)}")

    if not os.path.exists(P("styles.json")):
        styles = SemanticProsodyTagger(llm).classify([s.text for s in sents])
        with open(P("styles.json"), "w", encoding="utf-8") as f:
            f.write(styles_to_json(styles))
    with open(P("styles.json"), encoding="utf-8") as f:
        styles = [SentenceStyle(**d) for d in json.load(f)]

    backend = args.tts
    if backend == "auto":
        backend = "parler" if os.environ.get("ISDUB_TTS_PY") else "mms"
    if backend == "none":
        free_gpu()
        return
    if backend == "parler":
        speaker = SpeakerProfile(gender=args.gender, name=args.speaker or None)
        variants = {
            "flat": [render_description(SentenceStyle("neutral", 0.1), speaker)] * len(sents),
            "expressive": [render_description(st, speaker) for st in styles],
        }
        tts_text = trans
    else:
        # MMS has no style control (flat dub only) and reads Devanagari only, so English
        # terms are transliterated first or they would silently vanish from the audio.
        variants = {"flat": None}
        tts_text = devanagari_script(trans, llm, P("tts_text.txt"))
    free_gpu()  # an 11 GB card cannot hold the LLM and a TTS model together
    if backend == "parler":  # everything above is on disk now; Parler needs a process with no CUDA context
        restart_for_gpu_child(used_gpu=asr_ran or cuda_context_open())
    log(f"TTS backend: {backend}")

    for name, descs in variants.items():
        clip_dir = P(f"dub_{name}")
        os.makedirs(clip_dir, exist_ok=True)
        paths = [os.path.join(clip_dir, f"{k:04d}.wav") for k in range(len(sents))]
        # Clips of zero-length lines made by an earlier run are replaced by silence too.
        for k in silent:
            if os.path.exists(paths[k]) and load_audio(paths[k], sr=None)[0].size > 1600:
                os.remove(paths[k])
        todo = [k for k, path in enumerate(paths) if not os.path.exists(path)]
        if todo:  # anything assembled from the old clips (or restored from another node's cache) is stale
            for stale in (f"dub_{name}.wav", f"dub_{name}_words.json", f"dub_{name}_clips.json", "segments.json"):
                with contextlib.suppress(FileNotFoundError):
                    os.remove(P(stale))
        for k in [k for k in todo if k in silent]:
            save_audio(paths[k], np.zeros(800, np.float32), 16000)  # 50 ms of silence
        todo = [k for k in todo if k not in silent]
        if todo and backend == "parler":
            jobs = P(f"dub_{name}_jobs.json")
            write_json(jobs, [{"text": tts_text[k], "description": descs[k], "out": paths[k]} for k in todo])
            subprocess.run([os.environ["ISDUB_TTS_PY"], os.path.join(os.path.dirname(__file__), "tts_parler.py"),
                            jobs], check=True)
        elif todo:
            mms_tts([(tts_text[k], paths[k]) for k in todo], args.tgt)
        for k in todo:
            y, sr = load_audio(paths[k], sr=None)
            save_audio(paths[k], trim_silence(y, sr), sr)
        log(f"{name}: {len(paths)} clips ({len(todo)} new)")

    free_gpu()
    if whisper is None:
        from faster_whisper import WhisperModel

        whisper = WhisperModel(args.whisper, device=default_device(), compute_type="int8")
    sr = 16000
    for name in variants:
        if os.path.exists(P(f"dub_{name}_words.json")):
            continue
        track, all_words, clip_info, t = [], [], [], 0.0
        for k, s in enumerate(sents):
            y, _ = load_audio(os.path.join(P(f"dub_{name}"), f"{k:04d}.wav"), sr=sr)
            start = max(s.start, t + 0.1 if k else s.start)
            cw = transcribe(os.path.join(P(f"dub_{name}"), f"{k:04d}.wav"), args.whisper, args.tgt, model=whisper)
            if cw and not cw[-1].text.endswith(("।", ".", "?", "!")):
                cw[-1].text += "।"  # keep P3's sentence grouping aligned with the source
            elif not cw:
                cw = [Word("…।", 0.0, len(y) / sr)]
            all_words += [Word(w.text, round(w.start + start, 3), round(w.end + start, 3), w.prob) for w in cw]
            clip_info.append({"start": start, "duration": len(y) / sr, "words": [w.__dict__ for w in cw]})
            track.append((int(start * sr), y))
            t = start + len(y) / sr
        out = np.zeros(max(a + len(y) for a, y in track) + sr, np.float32)
        for a, y in track:
            out[a : a + len(y)] += y
        save_audio(P(f"dub_{name}.wav"), out, sr)
        write_json(P(f"dub_{name}_words.json"), [w.__dict__ for w in all_words])
        write_json(P(f"dub_{name}_clips.json"), clip_info)

    with open(P("dub_flat_clips.json"), encoding="utf-8") as f:
        clips = json.load(f)
    segments = []
    for s, tr, c in zip(sents, trans, clips):
        cw = [Word(**w) for w in c["words"]]
        segments.append(Segment(s.start, s.end, s.text, "" if len(segments) in silent else tr, meta={
            "dubbed_duration": round(c["duration"], 3) if len(segments) not in silent else 0.0,
            **({"no_dub": "zero-length ASR line"} if len(segments) in silent else {}),
            "pauses": pause_fractions_from_words(cw),
            "target_s": round(s.end - s.start, 3),
        }).to_dict())
    write_json(P("segments.json"), segments)
    over = [sg["meta"]["dubbed_duration"] / max(sg["end"] - sg["start"], 1e-3) for sg in segments]
    log(f"segments.json written; dub/source duration ratio median {np.median(over):.2f}, "
        f"{np.mean(np.array(over) > 1.0):.0%} of lines overflow")


if __name__ == "__main__":
    main()
