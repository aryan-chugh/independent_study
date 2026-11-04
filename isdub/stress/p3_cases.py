"""P3 stress cases: inputs built to break prosody analysis, alignment, SSML and tagging.

Every case carries its ground truth, so the runner can score instead of eyeball:

* ``speech``    - lecturer audio + word timings; truth = stressed word indices, the
                  synthesised F0 and voicing (monotone, expressive, subtle, noisy,
                  music bed, very low/high voices, missing fundamental, jittered or
                  missing word timestamps)
* ``dub``       - a dub rendered at 0.8x / 1.0x / 1.25x speed (+ a flat dub); truth =
                  which dub words should be prominent
* ``align``     - emphasised source words and translations with gold target indices
                  (code-mixed, and pure Hindi with no shared terms)
* ``sentences`` - translations that merge or split source sentences
* ``ssml``      - translations full of XML hazards
* ``tagger``    - malformed / adversarial LLM style-tagger replies
* ``contour``   - sanity pairs for the contour metrics (identical, unrelated, warped)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from ..core.types import Word
from ..p3_prosody.synthetic import SENTENCES, Rendition, SynthSentence, _render

# Six more sentences so emphasis statistics are not decided by four words.
EXTRA = [
    SynthSentence("Remember that the eigenvalues must be positive.", [3, 6],
                  "याद रखिए कि eigenvalues positive होने चाहिए।", [3, 4], "emphatic"),
    SynthSentence("Be careful, the matrix might be singular.", [1, 6],
                  "सावधान रहिए, matrix singular हो सकता है।", [0, 3], "cautionary"),
    SynthSentence("This is a beautiful result about convergence.", [3],
                  "convergence के बारे में यह एक सुंदर result है।", [6], "enthusiastic"),
    SynthSentence("So overall the algorithm runs in linear time.", [6],
                  "तो कुल मिलाकर algorithm linear time में चलता है।", [4], "summarising"),
    SynthSentence("Why does the variance increase here?", [3], "यहाँ variance क्यों बढ़ता है?", [1],
                  "questioning", question=True),
    SynthSentence("We define the kernel as a similarity function.", [3],
                  "हम kernel को एक similarity function के रूप में define करते हैं।", [1], "explanatory"),
]
STRESS_SENTENCES = SENTENCES + EXTRA

# Fully translated Hindi (no Latin terms survive) with gold indices of the stressed words.
PURE_HINDI = {
    0: ("आज हम प्रवणता अवतरण पढ़ेंगे।", {4: 2}),
    1: ("सीखने की दर बेहद ज़रूरी है।", {4: 3}),
    4: ("याद रखिए कि आइगेन मान धनात्मक होने चाहिए।", {3: 3, 6: 5}),
    5: ("सावधान रहिए, आव्यूह अव्युत्क्रमणीय हो सकता है।", {1: 0, 6: 3}),
    8: ("यहाँ प्रसरण क्यों बढ़ता है?", {3: 1}),
}
STRESS_LEXICON = {
    "extremely": ["बेहद"], "important": ["ज़रूरी"], "gradient": ["प्रवणता"], "eigenvalues": ["आइगेन"],
    "positive": ["धनात्मक"], "careful": ["सावधान"], "singular": ["अव्युत्क्रमणीय"], "variance": ["प्रसरण"],
    "beautiful": ["सुंदर"], "decreases": ["कम"],
}


@dataclass
class P3Case:
    name: str
    kind: str
    tags: tuple[str, ...]
    inputs: dict
    truth: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- audio helpers


def _active_power(y: np.ndarray, voiced: np.ndarray) -> float:
    v = y[voiced] if voiced.any() else y
    return float(np.mean(v.astype(np.float64) ** 2))


def add_at_snr(y: np.ndarray, noise: np.ndarray, snr_db: float, voiced: np.ndarray) -> np.ndarray:
    noise = np.resize(noise, len(y)).astype(np.float64)
    scale = np.sqrt(_active_power(y, voiced) / max(np.mean(noise**2), 1e-20) / 10 ** (snr_db / 10))
    return (y + scale * noise).astype(np.float32)


def babble(n: int, sr: int, seed: int, talkers: int = 5) -> np.ndarray:
    """Several overlapping synthetic talkers: speech-shaped, harmonic, non-stationary."""
    rng = np.random.default_rng(seed)
    out = np.zeros(n)
    pool = [s.words for s in STRESS_SENTENCES]
    for k in range(talkers):
        order = rng.permutation(len(pool))
        sents = [pool[i] for i in order[:6]]
        r = _render(sents, [[] for _ in sents], [False] * len(sents), sr, rng, lang="en",
                    base_f0=float(rng.uniform(90, 240)), sentence_gap=0.1)
        x = np.roll(np.resize(r.y.astype(np.float64), n), int(rng.integers(0, n)))
        out += x
    return out


def music(n: int, sr: int, seed: int) -> np.ndarray:
    """Sustained harmonic chords with slow attacks: tonal, F0-confusing background."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / sr
    out = np.zeros(n)
    chord_len = int(1.6 * sr)
    for c0 in range(0, n, chord_len):
        root = 110 * 2 ** (rng.integers(0, 12) / 12)
        seg = slice(c0, min(n, c0 + chord_len))
        env = np.sin(np.pi * np.linspace(0, 1, seg.stop - seg.start)) ** 0.5
        for semis in (0, 4, 7, 12):
            f = root * 2 ** (semis / 12)
            for h in range(1, 6):
                if h * f < sr / 2 - 200:
                    out[seg] += env * np.sin(2 * np.pi * h * f * t[seg]) / h**1.5
    return out


def white(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(n)


# --------------------------------------------------------------------------- speech cases


def render_source(sentences: list[SynthSentence] = STRESS_SENTENCES, sr: int = 16000, seed: int = 0,
                  **kw) -> Rendition:
    rng = np.random.default_rng(seed)
    return _render([s.words for s in sentences], [s.emph for s in sentences], [s.question for s in sentences],
                   sr, rng, lang="en", **kw)


def jitter_words(words: list[Word], sigma_s: float, seed: int) -> list[Word]:
    """ASR-style boundary errors: each boundary moves by N(0, sigma); order is kept."""
    rng = np.random.default_rng(seed)
    out = []
    for w in words:
        a = w.start + rng.normal(0, sigma_s)
        b = w.end + rng.normal(0, sigma_s)
        if b < a + 0.03:
            a, b = min(a, b), max(a, b) + 0.03
        out.append(Word(w.text, max(0.0, a), b, w.prob))
    return out


def drop_words(words: list[Word], gold: list[int], frac: float, seed: int) -> tuple[list[Word], list[int]]:
    """Delete ``frac`` of the words (ASR deletions); gold indices are remapped, deleted gold words vanish."""
    rng = np.random.default_rng(seed)
    keep = sorted(rng.choice(len(words), size=len(words) - int(round(frac * len(words))), replace=False))
    remap = {old: new for new, old in enumerate(keep)}
    return [words[i] for i in keep], [remap[g] for g in gold if g in remap]


def speech_cases(sr: int = 16000, quick: bool = False) -> list[P3Case]:
    cases: list[P3Case] = []

    def add(name, tags, rend: Rendition, y=None, words=None, gold=None, base_f0=120.0):
        cases.append(P3Case(name, "speech", tags,
                            {"y": rend.y if y is None else y, "sr": sr, "words": words or rend.words},
                            {"gold": rend.emph_global if gold is None else gold, "rendition": rend,
                             "base_f0": base_f0}))

    # Real lecturers stress words by ~2-4 st and ~3-5 dB on top of +/-1.5 dB natural word-to-word
    # loudness variation; the unit-test synthetic (+5 st, +6 dB, no jitter) is far too easy to
    # discriminate between methods, so every degradation below starts from this realistic profile.
    real = dict(emph_st=3.0, emph_gain=1.6, emph_stretch=1.2, level_jitter_db=1.5)
    clean = render_source(sr=sr, **real)
    add("clean", ("reference",), clean)
    add("easy-unit-test-profile", ("easy",), render_source(sr=sr))
    mono = render_source(sr=sr, flat=True, level_jitter_db=1.5)
    add("monotone", ("false-positive",), mono, gold=[])
    add("monotone-loud-jitter", ("false-positive",), render_source(sr=sr, flat=True, level_jitter_db=3.0), gold=[])
    add("expressive", ("easy",), render_source(sr=sr, emph_st=7.0, emph_gain=2.5, level_jitter_db=1.5))
    add("subtle", ("hard",), render_source(sr=sr, emph_st=1.5, emph_gain=1.3, emph_stretch=1.1,
                                           level_jitter_db=1.5))
    snrs = (10, 0) if quick else (20, 10, 5, 0)
    for snr in snrs:
        add(f"white-{snr}dB", ("noise",), clean, y=add_at_snr(clean.y, white(len(clean.y), 1), snr,
                                                                clean.voiced_true))
    for snr in ((5,) if quick else (10, 5, 0)):
        add(f"babble-{snr}dB", ("noise", "babble"), clean,
            y=add_at_snr(clean.y, babble(len(clean.y), sr, 2), snr, clean.voiced_true))
    for snr in ((5,) if quick else (10, 5)):
        add(f"music-{snr}dB", ("noise", "music"), clean,
            y=add_at_snr(clean.y, music(len(clean.y), sr, 3), snr, clean.voiced_true))
    add("low-voice-70Hz", ("register",), render_source(sr=sr, base_f0=70.0, **real), base_f0=70.0)
    add("high-voice-350Hz", ("register",), render_source(sr=sr, base_f0=350.0, **real), base_f0=350.0)
    # Stressed peaks of an animated high voice go to ~450 Hz, above a fixed 400 Hz search ceiling.
    add("high-voice-expressive", ("register", "range-trap"),
        render_source(sr=sr, base_f0=300.0, emph_st=7.0, emph_gain=1.8, level_jitter_db=1.5), base_f0=300.0)
    add("missing-fundamental", ("octave-trap",), render_source(sr=sr, drop_fundamental=True, **real))
    for sig in ((0.15,) if quick else (0.05, 0.15)):
        add(f"jitter-{int(sig * 1000)}ms", ("timestamps",), clean, words=jitter_words(clean.words, sig, 4))
    w, g = drop_words(clean.words, clean.emph_global, 0.15, 5)
    add("missing-words-15pct", ("timestamps",), clean, words=w, gold=g)
    return cases


def dub_cases(sr: int = 16000, quick: bool = False) -> list[P3Case]:
    """Expressive dubs at different speaking rates; emphasis must survive uniform time-scaling."""
    sents = STRESS_SENTENCES
    tw = [s.translation.split() for s in sents]
    te = [s.tgt_emph for s in sents]
    qs = [s.question for s in sents]
    out = []
    for rate in ((1.25,) if quick else (0.8, 1.0, 1.25)):
        r = _render(tw, te, qs, sr, np.random.default_rng(11), lang="hi", base_f0=110, rate=rate, level_jitter_db=1.0)
        out.append(P3Case(f"dub-expressive-x{rate}", "dub", ("time-stretch",), {"y": r.y, "sr": sr, "words": r.words},
                          {"expected": r.emph_global, "rendition": r, "should_be_prominent": True}))
    r = _render(tw, te, qs, sr, np.random.default_rng(12), lang="hi", base_f0=110, flat=True, level_jitter_db=1.0)
    exp = _render(tw, te, qs, sr, np.random.default_rng(12), lang="hi", base_f0=110).emph_global
    out.append(P3Case("dub-flat", "dub", ("contrast",), {"y": r.y, "sr": sr, "words": r.words},
                      {"expected": exp, "rendition": r, "should_be_prominent": False}))
    return out


# --------------------------------------------------------------------------- text cases


def align_cases() -> list[P3Case]:
    cases = []
    for k, s in enumerate(STRESS_SENTENCES):
        gold = dict(zip(s.emph, s.tgt_emph))
        cases.append(P3Case(f"align-codemixed-{k}", "align", ("code-mixed",),
                            {"src_tokens": s.words, "emph": s.emph, "target": s.translation},
                            {"gold": gold}))
    for k, (tgt, gold) in PURE_HINDI.items():
        s = STRESS_SENTENCES[k]
        cases.append(P3Case(f"align-pure-hindi-{k}", "align", ("no-shared-terms",),
                            {"src_tokens": s.words, "emph": list(gold), "target": tgt}, {"gold": gold}))
    return cases


def sentence_mismatch_cases() -> list[P3Case]:
    """Translations that merge sentences 1+2 or split sentence 3 into two lines."""
    src = [s.text for s in STRESS_SENTENCES[:6]]
    tr = [s.translation for s in STRESS_SENTENCES[:6]]
    merged = [tr[0], tr[1].rstrip("।") + " और " + tr[2], *tr[3:]]
    split = [*tr[:3], "यह simple update", "एक minimum तक converge करता है।", *tr[4:]]
    return [
        P3Case("sentences-merged", "sentences", ("count-mismatch",), {"src": src, "translations": merged},
               {"pairs": [[0], [1, 2], [3], [4], [5]]}),
        P3Case("sentences-split", "sentences", ("count-mismatch",), {"src": src, "translations": split},
               {"pairs": [[0], [1], [2], [3], [3], [4], [5]]}),
    ]


SSML_HAZARDS = [
    ("lt-gt-amp", "अगर x < y & y > z तो x < z होता है।"),
    ("literal-break", 'यहाँ <break time="10s"/> लिखा है।'),
    ("closing-tag", "यह </speak> टैग नहीं है।"),
    ("quotes", "उन्होंने कहा \"gradient\" और 'descent' ज़रूरी हैं।"),
    ("control-chars", "पहला\x0cदूसरा\x1b तीसरा\x00 शब्द।"),
    ("cdata", "<![CDATA[ x ]]> और <!-- comment --> भी।"),
    ("entity", "&amp; &lt; &#x41; &nbsp; जैसे entities।"),
    ("emoji-math", "∑ x² ≈ π 🚀 बहुत तेज़।"),
]


def ssml_cases() -> list[P3Case]:
    return [P3Case(f"ssml-{name}", "ssml", ("injection",), {"text": t}, {}) for name, t in SSML_HAZARDS]


def tagger_cases() -> list[P3Case]:
    sents = [s.text for s in STRESS_SENTENCES]
    gold = [s.style for s in STRESS_SENTENCES]
    good = [{"i": i, "style": st, "intensity": 0.6, "emphasis_words": [s.words[s.emph[0]].strip(".,?")]}
            for i, (s, st) in enumerate(zip(STRESS_SENTENCES, gold))]
    replies = {
        "well-formed": json.dumps({"items": good}),
        "code-fenced": "```json\n" + json.dumps({"items": good}) + "\n```",
        "bare-list": json.dumps(good),
        "index-keyed": json.dumps({str(it["i"]): {k: v for k, v in it.items() if k != "i"} for it in good}),
        "prose-not-json": "Sentence 0 is explanatory, sentence 1 is emphatic, and so on.",
        "truncated": json.dumps({"items": good})[:120],
        "missing-half": json.dumps({"items": good[::2]}),
        "out-of-range-index": json.dumps({"items": [{**it, "i": it["i"] + 100} for it in good]}),
        "unknown-labels": json.dumps({"items": [{**it, "style": "Excited"} for it in good]}),
        "label-case-space": json.dumps({"items": [{**it, "style": f"  {it['style'].upper()} "} for it in good]}),
        "string-emphasis": json.dumps({"items": [{**it, "emphasis_words": it["emphasis_words"][0]} for it in good]}),
        "bad-intensity": json.dumps({"items": [{**it, "intensity": v} for it, v in
                                               zip(good, ["high", None, "NaN", 7, -3, "0.5", 0.4, 1e9, "inf", 0.2])]}),
        "float-string-index": json.dumps({"items": [{**it, "i": f"{it['i']}.0"} for it in good]}),
        "non-dict-items": json.dumps({"items": ["explanatory", 3, None, *good[3:]]}),
        "raises": RuntimeError("CUDA out of memory"),
    }
    return [P3Case(f"tagger-{name}", "tagger", ("llm-robustness",), {"sentences": sents, "reply": reply},
                   {"gold": gold}) for name, reply in replies.items()]


def contour_cases(sr: int = 16000) -> list[P3Case]:
    """Signal pairs whose contour similarity is known in advance (with sentence spans).

    ``other-sentences`` is the trap that exposed DTW inflation: different words, same
    speaking style (every sentence declines), so raw DTW r is high by construction and
    only the null-baseline excess may call it unrelated.
    """
    sents = STRESS_SENTENCES[:6]
    a = render_source(sents, sr=sr, seed=21)
    other = render_source(STRESS_SENTENCES[4:10], sr=sr, seed=22, base_f0=125)
    inverted = render_source(sents, sr=sr, seed=21, invert=True)
    # Non-uniform warp: first half 0.75x speed, second half 1.4x (pitch untouched).
    w1 = render_source(sents[:3], sr=sr, seed=21, rate=0.75)
    w2 = render_source(sents[3:], sr=sr, seed=23, rate=1.4)
    off = len(w1.y) / sr
    w_spans = w1.spans + [(s + off, e + off) for s, e in w2.spans]
    flat = render_source(sents, sr=sr, seed=21, flat=True)

    def case(name, dub, spans, expect):
        return P3Case(f"contour-{name}", "contour", ("sanity",),
                      {"src": a.y, "dub": dub, "sr": sr, "pairs": list(zip(a.spans, spans))}, {"expect": expect})

    return [
        case("identical", a.y.copy(), a.spans, "high"),
        case("warped", np.concatenate([w1.y, w2.y]), w_spans, "high-dtw"),
        case("other-sentences", other.y, other.spans, "no-excess"),
        case("inverted", inverted.y, inverted.spans, "low"),
        case("flat", flat.y, flat.spans, "flat"),
    ]


def all_cases(quick: bool = False, sr: int = 16000) -> list[P3Case]:
    return (speech_cases(sr, quick) + dub_cases(sr, quick) + align_cases() + sentence_mismatch_cases()
            + ssml_cases() + tagger_cases() + contour_cases(sr))
