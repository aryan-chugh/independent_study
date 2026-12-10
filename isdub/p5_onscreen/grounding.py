"""Speech-slide grounding: which on-screen lines does the lecturer talk about, and when?

Research direction P5 (docs/RESEARCH_DIRECTIONS.md). Mayer's signalling principle says that highlighting what is
being spoken about helps learning. His redundancy principle says that full on-screen text repeating the narration
can hurt. Both turn on one quantity nobody reports for lecture video: *how much of a slide the lecturer actually
refers to, and when*. This module measures it from OCR of each visual state's keyframe and the ASR word timings.

A slide line counts as *referenced* when enough of its content words (lower-cased, lightly stemmed, stop-words
removed) are spoken while the slide is on screen. The first such time is its *reference time*. Grounding
precision is only an estimate until hand labels exist; :func:`labelling_rows` writes the sheet for that.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

STOP = set("""a an the of to in on at for with by from as is are was were be been being this that these those it its
and or but if then so we you they he she i our your their there here what which who whom when where how why not no
can will would should could may might must do does did have has had into over under than also just very more most
such each any all some one two three let us now see look okay ok right yes""".split())


def stem(w: str) -> str:
    for suf in ("ations", "ation", "ings", "ing", "ies", "es", "s", "ed", "ly"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)] + ("y" if suf == "ies" else "")
    return w


def content_tokens(text: str) -> list[str]:
    return [stem(w) for w in re.findall(r"[a-z][a-z0-9\-]{2,}", text.lower()) if w not in STOP]


@dataclass
class SlideLine:
    state: int
    text: str
    tokens: list[str]
    box: tuple[int, int, int, int]
    referenced: bool = False
    ref_time: float | None = None
    overlap: float = 0.0


@dataclass
class StateGrounding:
    index: int
    start: float
    end: float
    lines: list[SlideLine] = field(default_factory=list)
    spoken_tokens: int = 0
    spoken_on_slide: int = 0       # spoken content tokens that also appear on the slide


def ground(states: list[tuple[float, float]], lines_per_state: list[list[tuple[str, tuple]]], words: list[dict], *,
           min_overlap: float = 0.5, min_tokens: int = 1, lag_s: float = 0.0) -> list[StateGrounding]:
    """``words``: ASR words with ``text``/``start``/``end``. A line is referenced when at least ``min_overlap`` of
    its content tokens (and at least ``min_tokens``) are spoken during its state (optionally extended by ``lag_s``)."""
    out = []
    for si, ((a, b), lines) in enumerate(zip(states, lines_per_state)):
        spoken = [(stem(re.sub(r"[^a-z0-9\-]", "", w["text"].lower())), float(w["start"])) for w in words
                  if a <= float(w["start"]) < b + lag_s]
        spoken = [(t, s) for t, s in spoken if len(t) >= 3 and t not in STOP]
        first: dict[str, float] = {}
        for t, s in spoken:
            first.setdefault(t, s)
        sg = StateGrounding(si, a, b)
        slide_vocab = set()
        for text, box in lines:
            toks = content_tokens(text)
            if not toks:
                continue
            slide_vocab |= set(toks)
            hit = [t for t in set(toks) if t in first]
            ov = len(hit) / len(set(toks))
            ln = SlideLine(si, text, toks, tuple(box), overlap=ov)
            if ov >= min_overlap and len(hit) >= min_tokens:
                ln.referenced = True
                ln.ref_time = min(first[t] for t in hit)
            sg.lines.append(ln)
        sg.spoken_tokens = len(spoken)
        sg.spoken_on_slide = sum(t in slide_vocab for t, _ in spoken)
        out.append(sg)
    return out


def grounding_stats(gs: list[StateGrounding], min_state_s: float = 3.0) -> dict:
    """Lecture-level summary over states that last at least ``min_state_s`` and carry text."""
    sel = [g for g in gs if g.end - g.start >= min_state_s and g.lines]
    lines = [ln for g in sel for ln in g.lines]
    lags = [ln.ref_time - g.start for g in sel for ln in g.lines if ln.referenced]
    rel = [(ln.ref_time - g.start) / max(g.end - g.start, 1e-6) for g in sel for ln in g.lines if ln.referenced]
    spoken = sum(g.spoken_tokens for g in sel)
    return {"n_states_with_text": len(sel), "n_lines": len(lines),
            "share_lines_referenced": float(np.mean([ln.referenced for ln in lines])) if lines else float("nan"),
            "median_ref_lag_s": float(np.median(lags)) if lags else float("nan"),
            "median_ref_position": float(np.median(rel)) if rel else float("nan"),
            "share_speech_on_slide": sum(g.spoken_on_slide for g in sel) / spoken if spoken else float("nan"),
            "share_states_no_reference": float(np.mean([not any(l.referenced for l in g.lines) for g in sel])) if sel else float("nan"),
            "words_on_slides": sum(len(ln.tokens) for ln in lines)}


def term_consistency(gs: list[StateGrounding], lexicon: dict[str, dict], keep_threshold: float = 0.5, min_n: int = 10) -> dict:
    """Slide terms whose audio rendering (P2 keep rates mined from human translations) would be *translated*.

    If the slide is left in English while the dub translates such a term, audio and screen disagree. These terms
    are exactly the ones a localisation policy has to treat consistently.
    """
    terms = {t: e for t, e in lexicon.items() if e.get("n", e.get("decided", 0)) >= min_n}
    seen, translated = Counter(), Counter()
    for g in gs:
        txt = " " + " ".join(ln.text.lower() for ln in g.lines) + " "
        for t, e in terms.items():
            if f" {t} " in txt or f" {t}s " in txt:
                seen[t] += 1
                if (e.get("keep_rate") or 0.0) < keep_threshold:
                    translated[t] += 1
    return {"slide_terms": len(seen), "translated_in_audio": len(translated),
            "share_inconsistent_if_slide_untouched": len(translated) / len(seen) if seen else float("nan"),
            "examples": sorted(translated, key=lambda t: -seen[t])[:15]}


def labelling_rows(lecture: str, gs: list[StateGrounding]) -> list[dict]:
    """One row per slide line for a human to mark: referenced (y/n) and the time it is first referred to."""
    rows = []
    for g in gs:
        for k, ln in enumerate(g.lines):
            rows.append({"lecture": lecture, "state": g.index, "state_start_s": round(g.start, 1), "state_end_s": round(g.end, 1),
                         "line": k, "text": ln.text, "pred_referenced": int(ln.referenced),
                         "pred_ref_time_s": round(ln.ref_time, 1) if ln.ref_time is not None else "",
                         "human_referenced": "", "human_ref_time_s": "", "notes": ""})
    return rows
