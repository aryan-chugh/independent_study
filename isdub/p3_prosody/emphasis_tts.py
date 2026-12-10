"""Word-level emphasis with a TTS that only takes utterance-level descriptions.

Indic Parler-TTS conditions on one description per utterance and ignores SSML, which is
why the expressive dub of job 75009 changed the voice but not where the stress fell.
The survey's P3 recommendation 2 (StressTransfer 2025; IIIT-H NPTEL stress transfer 2024)
is realised here by splitting each Hindi sentence at the projected emphasised words:

    [तो इस] [beam का] [bending moment निकालते हैं]
              ^ emphasised chunk: "high pitch, emphatic, very expressive, slightly slow"

Each chunk is synthesised separately and the chunks are joined with short gaps. A
"split-flat" control synthesises the same chunks with the neutral description, so any
difference between "split-emph" and "split-flat" is the emphasis, not the splitting.

Hindi postpositions and auxiliaries after an emphasised word stay in its chunk, so a
chunk never starts with "का" or "है".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.text import count_syllables
from ..core.types import Word
from .path_a_ssml import clean_target
from .path_b_semantic import SentenceStyle, SpeakerProfile, render_description

HI_CLITICS = {"का", "की", "के", "को", "में", "से", "पर", "ने", "है", "हैं", "था", "थे", "थी", "भी", "ही", "तो", "तक",
              "वाला", "वाले", "वाली", "हो", "होता", "होती", "होते", "गया", "गए", "गई", "रहा", "रहे", "रही"}


@dataclass
class Chunk:
    text: str
    tokens: list[int]   # token indices (of clean_target(sentence).split()) in this chunk
    emphasised: bool


def split_for_emphasis(target: str, emph_idx: set[int]) -> list[Chunk]:
    """Chunks of the target sentence; each emphasised token heads its own chunk with trailing clitics."""
    toks = clean_target(target).split()
    chunks: list[Chunk] = []
    i = 0
    while i < len(toks):
        if i in emph_idx:
            j = i + 1
            while j < len(toks) and j not in emph_idx and toks[j].strip("।,.?!") in HI_CLITICS:
                j += 1
            chunks.append(Chunk(" ".join(toks[i:j]), list(range(i, j)), True))
            i = j
        else:
            j = i
            while j < len(toks) and j not in emph_idx:
                j += 1
            chunks.append(Chunk(" ".join(toks[i:j]), list(range(i, j)), False))
            i = j
    return chunks


def descriptions(speaker: SpeakerProfile | None = None) -> tuple[str, str]:
    """(neutral description, emphasis description) for the same named speaker."""
    sp = speaker or SpeakerProfile(gender="male", name="Rohit")
    base = render_description(SentenceStyle("neutral", 0.1), sp)
    hi = SpeakerProfile(gender=sp.gender, name=sp.name, pitch="high", recording=sp.recording)
    return base, render_description(SentenceStyle("emphatic", 0.9), hi)


def assemble(clips: list[np.ndarray], sr: int, gap_s: float = 0.04, fade_s: float = 0.008
             ) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Join trimmed chunk clips with short silences; returns audio and each chunk's (start, end) in s."""
    gap = np.zeros(int(gap_s * sr), np.float32)
    nf = int(fade_s * sr)
    out, spans, t = [], [], 0.0
    for k, c in enumerate(clips):
        c = np.asarray(c, np.float32).copy()
        if nf and len(c) > 2 * nf:
            ramp = np.linspace(0, 1, nf, dtype=np.float32)
            c[:nf] *= ramp
            c[-nf:] *= ramp[::-1]
        if k:
            out.append(gap)
            t += len(gap) / sr
        spans.append((t, t + len(c) / sr))
        out.append(c)
        t += len(c) / sr
    return (np.concatenate(out) if out else np.zeros(0, np.float32)), spans


def approx_words(chunks: list[Chunk], spans: list[tuple[float, float]], toks: list[str], lang: str = "hi"
                 ) -> list[Word]:
    """Word timings inside each chunk, split in proportion to syllable counts (an approximation)."""
    words: list[Word] = []
    for ch, (a, b) in zip(chunks, spans):
        syl = np.array([max(1, count_syllables(toks[i], lang)) for i in ch.tokens], float)
        edges = a + (b - a) * np.concatenate([[0], np.cumsum(syl) / syl.sum()])
        words += [Word(toks[i], float(edges[k]), float(edges[k + 1])) for k, i in enumerate(ch.tokens)]
    return words


def chunk_contrast(track, chunks: list[Chunk], spans: list[tuple[float, float]]) -> dict[str, float]:
    """Emphasised chunks vs the rest of the sentence: F0 (st), energy (dB) and time per syllable (ratio)."""
    st = track.semitones()

    def feats(sel):
        f0, en = [], []
        for a, b in sel:
            sl = track.frames(a, b)
            v = st[sl][np.isfinite(st[sl])]
            if v.size:
                f0.append(np.percentile(v, 90))
            if track.energy_db[sl].size:
                en.append(np.percentile(track.energy_db[sl], 90))
        return (np.mean(f0) if f0 else np.nan), (np.mean(en) if en else np.nan)

    e_sp = [s for c, s in zip(chunks, spans) if c.emphasised]
    o_sp = [s for c, s in zip(chunks, spans) if not c.emphasised]
    if not e_sp or not o_sp:
        return {}
    (fe, ee), (fo, eo) = feats(e_sp), feats(o_sp)

    def rate(sel_chunks, sel_spans):
        dur = sum(b - a for a, b in sel_spans)
        syl = sum(max(1, count_syllables(c.text)) for c in sel_chunks)
        return dur / max(syl, 1)

    re_ = rate([c for c in chunks if c.emphasised], e_sp)
    ro = rate([c for c in chunks if not c.emphasised], o_sp)
    return {"f0_contrast_st": float(fe - fo), "energy_contrast_db": float(ee - eo),
            "syl_time_ratio": float(re_ / ro) if ro > 0 else float("nan")}
