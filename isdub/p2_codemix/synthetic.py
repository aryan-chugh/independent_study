"""Offline stand-ins for MT and LLM personas, so every path runs with no API key.

The fake MT imitates the failure the IS document describes: left alone it
renders technical words in formal Hindi (matrix -> आव्यूह), so a path only
scores well if its keep-list is good. Prompt-injected constraints are obeyed
for ~85% of terms (a deterministic hash decides which), mimicking the
probabilistic compliance of real LLM translators; sentinels always survive.

The fake student flags formal Hindi renderings that are rare in real Hindi
text (wordfreq familiarity), at most three per round, so debates take several
rounds to converge the way real ones do.
"""
from __future__ import annotations

import json
import re
import zlib

from isdub.core.llm import ScriptedLLM

from .terms import TermMatcher, load_lexicon, normalize_token

PROMPT_COMPLIANCE = 0.85
_SENT = re.compile(r"⟦T\d+⟧")
_L = "A-Za-z0-9À-ÖØ-öø-ɏ"  # Latin incl. accented letters (Schrödinger), as a real MT keeps them
_WORDPIECE = re.compile(rf"[{_L}]+(?:['’][{_L}]+)?")
_PIECE = re.compile(rf"⟦T\d+⟧|[{_L}]+(?:['’][{_L}]+)?|[ऀ-ॿ]+|[^\s{_L}ऀ-ॿ]")
_NUMBERED = re.compile(r"^\s*(\d+)\.\s+")


def _complies(term: str) -> bool:
    return zlib.crc32(term.lower().encode()) % 100 < PROMPT_COMPLIANCE * 100


def _lookup(word: str) -> str | None:
    lex = load_lexicon()
    w = word.lower()
    for key in (w, normalize_token(w)):
        if key in lex["technical"]:
            return lex["technical"][key]
        if key in lex["general"]:
            return lex["general"][key]
    return None


def fake_translate_line(text: str, keep_terms: list[str] | None = None, strict: bool = True) -> str:
    """Word-by-word English->Hindi with a keep-list. ``strict=False`` = prompt compliance."""
    keep = [t for t in (keep_terms or []) if strict or _complies(t)]
    protected = TermMatcher(keep).find(text) if keep else []
    out: list[str] = []
    pos = 0
    for m in protected + [None]:
        seg_end = m.start if m else len(text)
        for piece in _PIECE.findall(text[pos:seg_end]):
            if _SENT.fullmatch(piece) or re.fullmatch(r"[ऀ-ॿ]+", piece):
                out.append(piece)
            elif _WORDPIECE.fullmatch(piece):
                hi = _lookup(piece)
                if hi is None:
                    out.append(piece)          # unknown word: left in English, like real MT
                elif hi:
                    out.append(hi)
            elif piece in ".?!":
                out.append("।" if piece == "." else piece)
            elif piece in ",;:":
                out.append(piece)
        if m:
            out.append(m.surface)
            pos = m.end
    s = " ".join(out)
    return re.sub(r"\s+([,।?!;:])", r"\1", s).strip()


def fake_translate(text: str, keep_terms: list[str] | None = None, strict: bool = True) -> str:
    lines = []
    for line in text.splitlines() or [text]:
        m = _NUMBERED.match(line)
        prefix = f"{m.group(1)}. " if m else ""
        body = line[m.end():] if m else line
        if body.strip():
            lines.append(prefix + fake_translate_line(body, keep_terms, strict))
    return "\n".join(lines)


# --------------------------------------------------------------------------- personas


def _hard_words(translation: str, limit: int = 3) -> list[str]:
    try:
        from wordfreq import zipf_frequency
    except ImportError:  # pragma: no cover
        zipf_frequency = None
    hard = []
    for en, hi in load_lexicon()["technical"].items():
        if hi and hi in translation:
            fam = zipf_frequency(hi, "hi") if zipf_frequency else 0.0
            if fam < 3.5:
                hard.append(hi)
    return sorted(set(hard), key=translation.index)[:limit]


def _too_english(translation: str) -> list[str]:
    try:
        from wordfreq import zipf_frequency
    except ImportError:  # pragma: no cover
        return []
    lex = load_lexicon()["general"]
    out = []
    for w in re.findall(r"[A-Za-z]+", translation):
        if w.lower() in lex and lex[w.lower()] and zipf_frequency(w, "en") >= 5.0:
            out.append(w)
    return sorted(set(out))


def _reverse_technical() -> dict[str, str]:
    return {hi: en for en, hi in load_lexicon()["technical"].items() if hi}


def _section(prompt: str, header: str) -> str:
    """Text after ``header`` up to the next blank line (prompt sections are blank-line separated)."""
    i = prompt.find(header)
    if i < 0:
        return ""
    return prompt[i + len(header):].split("\n\n", 1)[0].strip()


def synthetic_responder(prompt: str, system: str | None) -> str:
    sys_l = (system or "").lower()
    if "first-year undergraduate" in sys_l:
        trans = _section(prompt, "Translation:\n")
        hard, eng = _hard_words(trans), _too_english(trans)
        return json.dumps({"approve": not hard and not eng, "hard_words": hard, "too_english": eng,
                           "comment": "ok" if not hard and not eng else "some words are hard to follow"},
                          ensure_ascii=False)
    if "Student feedback" in prompt:
        src = _section(prompt, "Source:\n")
        prev = _section(prompt, "Previous translation:\n")
        hard = json.loads(_section(prompt, "Hard words (JSON):\n") or "[]")
        eng = {w.lower() for w in json.loads(_section(prompt, "Unnecessary English (JSON):\n") or "[]")}
        rev = _reverse_technical()
        keep = {w for w in re.findall(r"[A-Za-z][A-Za-z']*", prev) if w.lower() not in eng}
        keep |= {rev[h] for h in hard if h in rev}
        return fake_translate(src, sorted(keep))
    if "Source:\n" in prompt and "translator" in sys_l:
        return fake_translate(_section(prompt, "Source:\n"))
    if "Return a JSON array of terms" in prompt:
        transcript = prompt.split("Transcript:\n", 1)[-1]
        tech = load_lexicon()["technical"]
        found = []
        for w in re.findall(r"[A-Za-z]+(?:'[a-z]+)?", transcript):
            n = normalize_token(w)
            if n in tech and n not in found:
                found.append(n)
        return json.dumps([t for i, t in enumerate(found) if i % 5 != 4])  # imperfect recall
    if "Text:\n" in prompt:
        text = prompt.split("Text:\n", 1)[1]
        m = re.search(r"Keep these terms exactly as written, in English/Latin script: (.*?)\.\n", prompt)
        keep = [t.strip() for t in m.group(1).split(",")] if m else []
        return fake_translate(text, keep, strict=False)
    return ""


def synthetic_llm() -> ScriptedLLM:
    return ScriptedLLM(synthetic_responder)
