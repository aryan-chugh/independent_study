"""Script-aware text utilities: tokenisation, syllable counting, duration estimates.

Syllables are the unit that links translation length to audio length (P1 Path C,
P2 duration sensitivity), so counting them correctly for mixed Latin/Indic text
matters more than it first appears.

Indic counting works on any Brahmi-derived Unicode block (Devanagari, Bengali,
Gurmukhi, Gujarati, Odia, Tamil, Telugu, Kannada, Malayalam) because they share
the ISCII-derived layout: independent vowels at +0x05..+0x14, consonants at
+0x15..+0x39 (+0x58..+0x5F), dependent vowel signs at +0x3E..+0x4C and the
virama at +0x4D.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Iterable

INDIC_BLOCKS = {
    "deva": 0x0900, "beng": 0x0980, "guru": 0x0A00, "gujr": 0x0A80, "orya": 0x0B00,
    "taml": 0x0B80, "telu": 0x0C00, "knda": 0x0C80, "mlym": 0x0D00,
}
LANG_SCRIPT = {"hi": "deva", "mr": "deva", "ne": "deva", "bn": "beng", "pa": "guru", "gu": "gujr",
               "od": "orya", "or": "orya", "ta": "taml", "te": "telu", "kn": "knda", "ml": "mlym"}
# Languages whose word-final inherent vowel is normally not pronounced.
SCHWA_DELETING = {"hi", "pa", "gu", "mr"}

# Typical lecture speaking rates in syllables/second. These are starting
# points; calibrate per voice with :func:`fit_rate` on real TTS output.
DEFAULT_SYL_RATE = {"en": 4.6, "hi": 5.6, "te": 6.0, "od": 5.4, "or": 5.4, "ta": 6.2, "bn": 5.5,
                    "mr": 5.6, "kn": 6.0, "ml": 6.4, "gu": 5.6}

_TOKEN = re.compile(r"[\wऀ-෿‌‍]+(?:['’][\w]+)?", re.UNICODE)
_SENT_END = re.compile(r"(?<=[.!?।॥])\s+")


def script_of_char(ch: str) -> str:
    cp = ord(ch)
    if ch.isascii():
        return "latn" if ch.isalpha() else "other"
    for name, base in INDIC_BLOCKS.items():
        if base <= cp < base + 0x80:
            return name
    if unicodedata.category(ch).startswith("L"):
        return "latn" if "LATIN" in unicodedata.name(ch, "") else "other"
    return "other"


def script_of(token: str) -> str:
    """Dominant script of a token: ``latn``, an Indic block name, or ``other``."""
    counts: dict[str, int] = {}
    for ch in token:
        s = script_of_char(ch)
        if s != "other":
            counts[s] = counts.get(s, 0) + 1
    return max(counts, key=counts.get) if counts else "other"


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text)


def split_sentences(text: str) -> list[str]:
    """Light sentence splitter that understands the danda (।)."""
    return [s.strip() for s in _SENT_END.split(text.strip()) if s.strip()]


# --------------------------------------------------------------------------- syllables


def _indic_offset(ch: str) -> tuple[str, int] | None:
    cp = ord(ch)
    for name, base in INDIC_BLOCKS.items():
        if base <= cp < base + 0x80:
            return name, cp - base
    return None


def indic_syllables(word: str, schwa_deletion: bool = True) -> int:
    """Count spoken syllables in one Indic-script word.

    Each independent vowel and each consonant *not* followed by a virama is a
    syllable nucleus (the consonant carries an inherent or dependent vowel).
    With ``schwa_deletion`` a bare word-final consonant loses its inherent
    vowel (Hindi कमल = ka-mal, 2 syllables, not 3).
    """
    n = 0
    chars = list(word)
    last_bare_consonant = False
    for i, ch in enumerate(chars):
        info = _indic_offset(ch)
        if info is None:
            continue
        _, off = info
        nxt = _indic_offset(chars[i + 1])[1] if i + 1 < len(chars) and _indic_offset(chars[i + 1]) else None
        is_cons = 0x15 <= off <= 0x39 or 0x58 <= off <= 0x5F
        is_indep_vowel = 0x05 <= off <= 0x14 or off in (0x60, 0x61)
        if is_indep_vowel:
            n += 1
            last_bare_consonant = False
        elif is_cons:
            if nxt == 0x3C and i + 2 < len(chars):  # nukta, look one further
                nxt2 = _indic_offset(chars[i + 2])
                nxt = nxt2[1] if nxt2 else None
            if nxt == 0x4D:  # virama -> conjunct, no nucleus
                last_bare_consonant = False
                continue
            n += 1
            last_bare_consonant = nxt is None or not (0x3E <= nxt <= 0x4C or nxt in (0x62, 0x63))
            # anusvara/visarga/candrabindu after a bare consonant still leave it bare
            if nxt in (0x01, 0x02, 0x03):
                last_bare_consonant = True
        elif 0x3E <= off <= 0x4C:
            last_bare_consonant = False
    if schwa_deletion and last_bare_consonant and n > 1:
        n -= 1
    return max(n, 1) if any(_indic_offset(c) for c in chars) else 0


_EN_VOWELS = re.compile(r"[aeiouy]+")


def english_syllables(word: str) -> int:
    """Vowel-group heuristic with the usual English corrections. ~90% exact."""
    w = word.lower().strip("'’")
    w = re.sub(r"[^a-z]", "", w)
    if not w:
        return 0
    if len(w) <= 3:
        return 1
    if w.isupper() or (len(w) <= 5 and not _EN_VOWELS.search(w)):
        return len(w)  # acronyms are spelled out: "CUDA" handled by caller casing
    w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w)
    w = re.sub(r"^y", "", w)
    return max(1, len(_EN_VOWELS.findall(w)))


_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_CV_ACRONYM = re.compile(r"^(?:[BCDFGHJKLMNPQRSTVWXYZ][AEIOU])+[BCDFGHJKLMNPQRSTVWXYZ]?$")


def number_syllables(num: str) -> int:
    """Spoken syllables of a number read aloud ("2024" -> do ha-zaar chau-bees = 5).

    Hindi-style reading: 1-10 are one syllable, 11-99 about two; "sau" adds one,
    "hazaar" two and "lakh" one. Decimals read the integer part, "point", then one
    syllable per digit. Strings over seven digits (ids) are read digit by digit.
    """
    num = num.replace(",", "")
    if "." in num:
        whole, _, frac = num.partition(".")
        return number_syllables(whole) + 1 + len(frac)
    if len(num) > 7:
        return len(num)

    def below_100(n: int) -> int:
        return 0 if n == 0 else 1 if n <= 10 else 2

    n, out = int(num), 0
    if n >= 100000:
        out += below_100(n // 100000) + 1  # lakh
        n %= 100000
    if n >= 1000:
        out += below_100(n // 1000) + 2  # hazaar
        n %= 1000
    if n >= 100:
        out += below_100(n // 100) + 1  # sau
        n %= 100
    return max(1, out + below_100(n))


def _is_acronym(tok: str) -> bool:
    return len(tok) >= 2 and tok.isupper() and tok.isalpha() and tok.isascii()


def _acronym_syllables(tok: str) -> int:
    """CUDA, NASA, RAM are read as words; GPU, FFT, NPTEL are spelled out (W = "double-u", 3)."""
    if len(tok) >= 3 and _CV_ACRONYM.match(tok):
        return max(1, len(_EN_VOWELS.findall(tok.lower())))
    return sum(1 if c != "W" else 3 for c in tok)


def count_syllables(text: str, lang: str = "hi") -> int:
    """Syllables in possibly code-mixed text. Latin tokens use English rules."""
    total = 0
    schwa = lang in SCHWA_DELETING
    # Big-O notation is read "o of n": the "of" has no token of its own.
    text = re.sub(r"\b([OΘΩ])\(", r"\1 of (", text)
    total += sum(number_syllables(n) for n in _NUMBER.findall(text))
    text = _NUMBER.sub(" ", text)
    for tok in tokens(text):
        sc = script_of(tok)
        if sc == "latn":
            total += _acronym_syllables(tok) if _is_acronym(tok) else english_syllables(tok)
        elif sc in INDIC_BLOCKS:
            total += indic_syllables(tok, schwa_deletion=schwa)
    return total


def estimate_duration(text: str, lang: str = "hi", syl_rate: float | None = None,
                      pause_per_comma: float = 0.12) -> float:
    """Predicted speech duration in seconds for ``text`` spoken in ``lang``."""
    rate = syl_rate or DEFAULT_SYL_RATE.get(lang, 5.5)
    pauses = text.count(",") + text.count("،")
    return count_syllables(text, lang) / rate + pause_per_comma * pauses


def fit_rate(texts: Iterable[str], durations: Iterable[float], lang: str) -> float:
    """Least-squares syllables/second through the origin from real TTS output."""
    syl = [count_syllables(t, lang) for t in texts]
    dur = list(durations)
    num = sum(s * d for s, d in zip(syl, dur))
    den = sum(d * d for d in dur)
    if den == 0:
        raise ValueError("no durations")
    return num / den


# --------------------------------------------------------------------------- similarity


def chrf(hyp: str, ref: str) -> float:
    """chrF++ (0-100). Uses sacrebleu when installed, else a char 6-gram F2."""
    try:
        from sacrebleu.metrics import CHRF

        return float(CHRF(word_order=2).sentence_score(hyp, [ref]).score)
    except ImportError:
        pass

    def grams(s: str, n: int) -> dict[str, int]:
        s = s.replace(" ", "")
        out: dict[str, int] = {}
        for i in range(len(s) - n + 1):
            g = s[i : i + n]
            out[g] = out.get(g, 0) + 1
        return out

    precs, recs = [], []
    for n in range(1, 7):
        h, r = grams(hyp, n), grams(ref, n)
        if not h or not r:
            continue
        overlap = sum(min(c, r.get(g, 0)) for g, c in h.items())
        precs.append(overlap / sum(h.values()))
        recs.append(overlap / sum(r.values()))
    if not precs:
        return 0.0
    p, r = sum(precs) / len(precs), sum(recs) / len(recs)
    beta2 = 4.0
    return 0.0 if p + r == 0 else 100 * (1 + beta2) * p * r / (beta2 * p + r)


def repetition_ratio(text: str, n: int = 3) -> float:
    """Share of repeated word n-grams: 0 for normal prose, near 1 for a decoding loop.

    LLM translators sometimes fall into a loop ("हम अपने अंग्रेजी में ..., एस ओ, हम अपने
    अंग्रेजी में ...") and return a paragraph for a five-word sentence. Lines shorter
    than ``n + 5`` words score 0, since short lines repeat words legitimately.
    """
    w = (text or "").split()
    if len(w) < n + 5:
        return 0.0
    grams = list(zip(*(w[i:] for i in range(n))))
    return 1.0 - len(set(grams)) / len(grams)
