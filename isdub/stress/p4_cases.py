"""P4 stress cases: transcripts and timings designed to break each chunking path.

Every case carries an explicit ground truth that does not come from the code
under test: ``gold_ends`` are the indices of words that end a sentence (for
the run-on case: an independent clause), taken from how the case was built,
never from punctuation heuristics. ``gold_words`` hold the correctly
punctuated text, used to parse the gold dependency structure.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from isdub.core.text import english_syllables
from isdub.core.types import Word
from isdub.p4_chunking.common import clean_word
from isdub.p4_chunking.synthetic import load_sentences, synthesize


@dataclass
class P4Case:
    name: str
    tags: list[str]
    words: list[Word]          # what the chunker sees (ASR view)
    gold_words: list[Word]     # same words, true punctuation
    gold_ends: list[int]
    target: float = 30.0
    min_dur: float = 8.0
    max_dur: float = 45.0
    notes: str = ""
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        assert len(self.words) == len(self.gold_words), self.name
        assert all(0 <= e < len(self.words) for e in self.gold_ends), self.name


def _strip(text: str) -> str:
    return re.sub(r"[.,?!;:…\"“”]+", "", text)


def time_sentences(sentences: list[str], seed: int = 0, syl_rate: float = 4.6, sent_gap=(0.35, 1.0),
                   comma_gap=(0.18, 0.4), word_gap=(0.02, 0.1), t0: float = 0.5) -> tuple[list[Word], list[int]]:
    """Clean timing for given sentences: no hesitations, no ASR noise. Returns (words, gold_ends)."""
    rng = np.random.default_rng(seed)
    words, ends, t = [], [], t0
    for sent in sentences:
        toks = sent.split()
        for k, tok in enumerate(toks):
            dur = english_syllables(clean_word(tok) or "a") / syl_rate * rng.uniform(0.85, 1.2) + 0.04
            words.append(Word(tok, round(t, 3), round(t + dur, 3)))
            t += dur
            if k == len(toks) - 1:
                ends.append(len(words) - 1)
                t += rng.uniform(*sent_gap)
            elif tok.endswith((",", ";")):
                t += rng.uniform(*comma_gap)
            else:
                t += rng.uniform(*word_gap)
    return words, ends


def _case_from_synth(name, tags, lec, notes="", **kw) -> P4Case:
    return P4Case(name, tags, lec.asr_words, lec.gold_words, lec.gold_ends, notes=notes, **kw)


# --------------------------------------------------------------------------- builders

def clean_control(seed: int = 0) -> P4Case:
    lec = synthesize(seed=seed)
    return _case_from_synth("control", ["control"], lec, "the default synthetic lecture (ASR punctuation noise)")


def no_punctuation(seed: int = 0) -> P4Case:
    lec = synthesize(seed=seed, drop_period_prob=0.0, spurious_period_prob=0.0)
    asr = [Word(_strip(w.text).lower() or w.text, w.start, w.end) for w in lec.gold_words]
    return P4Case("no-punctuation", ["asr", "punctuation"], asr, lec.gold_words, lec.gold_ends,
                  notes="ASR emitted no punctuation at all: full-stop heuristics have nothing to go on")


RUNON_CLAUSES = [
    "we first compute the support reactions using the equilibrium equations",
    "then we draw the free body diagram of the left segment",
    "the shear force at the section is the sum of all vertical loads",
    "the bending moment is obtained by taking moments about the cut",
    "this moment is maximum where the shear force changes sign",
    "for a simply supported beam the maximum occurs at mid span",
    "the deflection follows by integrating the curvature twice",
    "the boundary conditions fix the two constants of integration",
    "a stiffer beam deflects less for the same applied load",
    "doubling the depth reduces the deflection by a factor of eight",
    "this is why deep beams are preferred for long spans",
    "finally we check the stresses against the permissible values",
    "if the stresses are too high the section must be redesigned",
]


def runon_90s(seed: int = 0) -> P4Case:
    """One ~90 s sentence; acceptable cuts are the clause ends before each ", and"."""
    text = ", and ".join(RUNON_CLAUSES) + "."
    toks = text.split()
    gold_ends = [i for i, t in enumerate(toks) if t.endswith(",")] + [len(toks) - 1]
    words, _ = time_sentences([text], seed=seed, syl_rate=3.2, comma_gap=(0.25, 0.5))  # a slow, ~90 s run-on
    dur = words[-1].end - words[0].start
    return P4Case("runon-90s", ["runon", "max-dur"], words, list(words), gold_ends,
                  notes=f"a single {dur:.0f} s sentence: must respect max_dur and cut at clause ends "
                        "(gold = clause ends; mid-clause metric is not meaningful here)",
                  extra={"skip_mid_clause": True})


SHORT = ["Okay.", "Right.", "Yes.", "Good question.", "Look here.", "So that is it.", "Exactly.", "Now see.",
         "Very good.", "Fine.", "Any doubts?", "No?", "Good.", "Let us move on.", "Clear?"]


def short_sentences(seed: int = 0) -> P4Case:
    rng = np.random.default_rng(seed)
    sents = [str(rng.choice(SHORT)) for _ in range(140)]
    words, ends = time_sentences(sents, seed=seed)
    return P4Case("short-sentences", ["short"], words, list(words), ends,
                  notes="140 sentences of 1-3 words: many valid cuts, min_dur binds")


def filler_trap(seed: int = 0, extra_pause: float = 1.8) -> P4Case:
    """Hesitations (with fillers) inside half the sentences, made *longer* than sentence pauses."""
    lec = synthesize(seed=seed, hesitation_prob=0.6, filler_prob=1.0, drop_period_prob=0.0,
                     spurious_period_prob=0.0)
    fillers = {i for i, w in enumerate(lec.gold_words) if clean_word(w.text) in ("um", "uh", "so")
               and i not in set(lec.gold_ends) and i - 1 not in set(lec.gold_ends)}
    shift, asr, gold = 0.0, [], []
    for i, (a, g) in enumerate(zip(lec.asr_words, lec.gold_words)):
        if i in fillers:
            shift += extra_pause
        asr.append(Word(a.text, round(a.start + shift, 3), round(a.end + shift, 3)))
        gold.append(Word(g.text, round(g.start + shift, 3), round(g.end + shift, 3)))
    return P4Case("filler-trap", ["hesitation", "silence-trap"], asr, gold, lec.gold_ends,
                  notes=f"{len(fillers)} mid-clause hesitations padded to >2 s: longer than most sentence pauses")


def bad_timestamps(seed: int = 0) -> P4Case:
    lec = synthesize(seed=seed)
    rng = np.random.default_rng(seed + 7)
    words = [Word(w.text, w.start, w.end) for w in lec.asr_words]
    for i in range(1, len(words)):
        r = rng.random()
        if r < 0.10:     # overlap with the previous word
            words[i] = Word(words[i].text, round(words[i - 1].end - 0.12, 3), words[i].end)
        elif r < 0.15:   # zero duration
            words[i] = Word(words[i].text, words[i].start, words[i].start)
        elif r < 0.18:   # out of order: starts before the previous word
            words[i] = Word(words[i].text, round(words[i - 1].start - 0.3, 3), round(words[i - 1].start - 0.1, 3))
    return P4Case("bad-timestamps", ["timestamps"], words, lec.gold_words, lec.gold_ends,
                  notes="overlapping, zero-duration and non-monotonic word timestamps (~18 % of words)")


ABBREV = [
    "As Dr. Rao showed last week, the matrix is symmetric.",
    "We need a test, i.e. a check that the solution is unique.",
    "Some materials, e.g. steel and aluminium, are ductile.",
    "Look at Fig. 2 for the loading diagram.",
    "From Eq. 3 the stress is 3.5 MPa at the top fibre.",
    "He said “this is the critical section.”",
    "The answer is approximately 0.75 of the yield load.",
    "Prof. Sharma calls this the U.S. code approach.",
    "Wait… let us recheck the units before we continue.",
    "The value lies between 2.5 and 4.0 for most beams.",
]


def abbreviations(seed: int = 0) -> P4Case:
    rng = np.random.default_rng(seed)
    sents = [ABBREV[i % len(ABBREV)] for i in rng.permutation(len(ABBREV) * 4)]
    words, ends = time_sentences(sents, seed=seed)
    return P4Case("abbreviations", ["punctuation", "abbreviation"], words, list(words), ends,
                  notes="Dr. / i.e. / e.g. / Fig. 2 / Eq. 3 / 3.5 / quotes / ellipsis: dots that are not sentence ends")


def long_gaps(seed: int = 0) -> P4Case:
    lec = synthesize(seed=seed)
    gaps = {lec.gold_ends[len(lec.gold_ends) // 3]: 150.0, lec.gold_ends[2 * len(lec.gold_ends) // 3]: 240.0}
    shift, asr, gold = 0.0, [], []
    for i, (a, g) in enumerate(zip(lec.asr_words, lec.gold_words)):
        asr.append(Word(a.text, round(a.start + shift, 3), round(a.end + shift, 3)))
        gold.append(Word(g.text, round(g.start + shift, 3), round(g.end + shift, 3)))
        shift += gaps.get(i, 0.0)
    return P4Case("long-gaps", ["silence", "max-dur"], asr, gold, lec.gold_ends,
                  notes="2.5 and 4 minute silences (lecturer writing): no chunk may span a gap")


def tiny() -> P4Case:
    words, ends = time_sentences(["Thank you very much."])
    return P4Case("tiny", ["edge"], words, list(words), ends, notes="shorter than min_dur")


def empty() -> P4Case:
    return P4Case("empty", ["edge"], [], [], [], notes="no words at all")


def other_target(target: float, seed: int = 0) -> P4Case:
    lec = synthesize(seed=seed)
    return P4Case(f"target-{target:g}s", ["target"], lec.asr_words, lec.gold_words, lec.gold_ends,
                  target=target, min_dur=round(target / 3, 1), max_dur=round(target * 1.5, 1),
                  notes=f"target {target:g} s, min {target / 3:g} s, max {target * 1.5:g} s")


HINGLISH = [
    "So aaj hum matrix multiplication ka ek simple example dekhenge.",
    "Pehle humein dono matrices ka order check karna hai.",
    "Agar columns aur rows match nahi karte, toh multiplication possible nahi hai.",
    "Ab first row ko first column se multiply karo.",
    "Har element ka product nikalo aur sab ko add kar do.",
    "Yeh result humare answer matrix ka pehla entry hai.",
    "Isi tarah baaki entries bhi calculate hoti hain.",
    "Dhyaan rahe ki matrix multiplication commutative nahi hota.",
    "Matlab A into B aur B into A alag ho sakte hain.",
    "Chaliye ab ek numerical example solve karte hain.",
    "Maan lo A ek two by three matrix hai.",
    "Aur B ek three by two matrix hai.",
    "Toh product AB ek two by two matrix hoga.",
    "Ab hum iska determinant bhi nikal sakte hain.",
    "Determinant zero hai toh matrix singular kehlata hai.",
]


def hinglish(seed: int = 0) -> P4Case:
    words, ends = time_sentences(HINGLISH * 3, seed=seed)
    asr = [Word(_strip(w.text).lower() or w.text, w.start, w.end) for w in words]
    return P4Case("hinglish", ["code-switch", "punctuation"], asr, words, ends,
                  notes="romanised Hindi-English code-switching, unpunctuated: English parser/LM are off-domain")


def all_cases(quick: bool = False) -> list[P4Case]:
    if quick:
        return [clean_control(), no_punctuation(), runon_90s(), bad_timestamps(), long_gaps(), tiny(), empty()]
    return [clean_control(), no_punctuation(), runon_90s(), short_sentences(), filler_trap(), bad_timestamps(),
            abbreviations(), long_gaps(), tiny(), empty(), other_target(15.0), other_target(45.0), hinglish()]
