"""Path A - multi-agent debate between a Translator and a 1st-year Student.

The Translator drafts code-mixed Hindi; the Student (an English-medium
first-year engineering undergraduate) returns structured JSON critique:
formal Hindi words they would not recognise, and English words that should
have been Hindi. The Translator revises until the Student approves or
``max_rounds`` is hit.

Mitigations for the failure modes listed in the BTP P2 report:

* persona collapse - the Student can run on a *different* model and/or a
  higher temperature (``student_llm``, ``student_temperature``), and must
  answer in a fixed JSON schema so "looks fine" is not an option without
  listing zero issues;
* latency - ``batch_size > 1`` debates a whole paragraph of numbered lines per
  round instead of each sentence (one critique per paragraph);
* non-determinism - every round's critique is recorded so runs can be audited
  and compared (``DebateTrace``).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from isdub.core.llm import LLM, parse_json

TRANSLATOR_SYSTEM = (
    "You are the translator: an experienced Indian engineering professor who dubs English NPTEL "
    "lectures into natural spoken Hindi for Indian university students. Write the way professors "
    "actually speak in class: Hindi grammar, with English technical terms kept in Latin script "
    "where students know them in English. Never use rare Sanskritised coinages for technical terms."
)
STUDENT_SYSTEM = (
    "You are a first-year undergraduate engineering student in India. You studied science in "
    "English medium, speak Hindi at home, and know technical terms only in English. You are "
    "reviewing a Hindi dubbing script. Be honest and specific: list every Hindi word you would "
    "not understand, and every everyday English word that should simply have been Hindi. "
    'Reply with JSON only: {"approve": bool, "hard_words": [..], "too_english": [..], "comment": str}.'
)


@dataclass
class DebateRound:
    translation: str
    approve: bool
    hard_words: list[str]
    too_english: list[str]
    comment: str = ""
    parsed: bool = True      # the student's reply was usable JSON

    @property
    def disagreement(self) -> int:
        return len(self.hard_words) + len(self.too_english)


@dataclass
class DebateTrace:
    src: str
    rounds: list[DebateRound] = field(default_factory=list)
    final: str = ""
    consensus: bool = False
    # consensus | max_rounds | no_actionable_feedback | translator_stalled | critique_unparseable | empty_source
    stop_reason: str = ""

    @property
    def trajectory(self) -> list[int]:
        return [r.disagreement for r in self.rounds]


def _initial_prompt(src: str, numbered: bool) -> str:
    fmt = ("Translate each numbered line separately and keep the numbering (one output line per input line). "
           if numbered else "")
    return f"{fmt}Translate this lecture text into spoken code-mixed Hindi.\n\nSource:\n{src}\n\nReturn only the translation."


def _student_prompt(src: str, trans: str) -> str:
    return (f"Source (English):\n{src}\n\nTranslation:\n{trans}\n\n"
            "Would a first-year student follow this easily when hearing it? Reply with the JSON object.")


def _revision_prompt(src: str, prev: str, crit: DebateRound, numbered: bool) -> str:
    keep_num = "Keep the numbering, one line per input line. " if numbered else ""
    return (
        f"Source:\n{src}\n\nPrevious translation:\n{prev}\n\n"
        f"Student feedback: {crit.comment}\n\n"
        f"Hard words (JSON):\n{json.dumps(crit.hard_words, ensure_ascii=False)}\n\n"
        f"Unnecessary English (JSON):\n{json.dumps(crit.too_english, ensure_ascii=False)}\n\n"
        "Revise the translation: replace each hard Hindi word with the familiar English term, and translate "
        f"each unnecessary English word into everyday Hindi. Change nothing else. {keep_num}"
        "Return only the revised translation."
    )


def _word_list(v) -> list[str]:
    """LLMs return lists, comma strings or null for the same field; iterating a string gives characters."""
    if v is None:
        return []
    if isinstance(v, str):
        v = re.split(r"[,;\n]", v)
    elif not isinstance(v, (list, tuple)):
        v = [v]
    return [str(w).strip() for w in v if str(w).strip()]


def _as_bool(v) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in ("true", "yes", "1", "approve", "approved")
    return bool(v)


def _critique(llm: LLM, src: str, trans: str, temperature: float, retries: int = 1) -> DebateRound:
    d = None
    for _ in range(retries + 1):
        raw = llm.complete(_student_prompt(src, trans), system=STUDENT_SYSTEM, temperature=temperature,
                           json_mode=True, max_tokens=400)[0]
        d = parse_json(raw, default=None)
        if isinstance(d, dict):
            break
    if not isinstance(d, dict):
        return DebateRound(trans, False, [], [], "unparseable critique", parsed=False)
    hard, eng = _word_list(d.get("hard_words")), _word_list(d.get("too_english"))
    approve = _as_bool(d.get("approve", False)) and not hard and not eng
    return DebateRound(trans, approve, hard, eng, str(d.get("comment", "") or ""))


def debate(
    src: str,
    translator_llm: LLM,
    student_llm: LLM | None = None,
    *,
    max_rounds: int = 4,
    translator_temperature: float = 0.0,
    student_temperature: float = 0.7,
    numbered: bool = False,
) -> DebateTrace:
    """Run one debate over ``src`` (a sentence, or numbered lines when ``numbered``)."""
    student_llm = student_llm or translator_llm
    trace = DebateTrace(src)
    if not src.strip():
        trace.stop_reason = "empty_source"
        return trace
    trans = translator_llm.complete(_initial_prompt(src, numbered), system=TRANSLATOR_SYSTEM,
                                    temperature=translator_temperature)[0].strip()
    trace.stop_reason = "max_rounds"
    for _ in range(max_rounds):
        crit = _critique(student_llm, src, trans, student_temperature)
        trace.rounds.append(crit)
        if crit.approve:
            trace.consensus, trace.stop_reason = True, "consensus"
            break
        # Revising without feedback just spends a call to get the same text back.
        if not crit.parsed:
            trace.stop_reason = "critique_unparseable"
            break
        if not crit.hard_words and not crit.too_english:
            trace.stop_reason = "no_actionable_feedback"
            break
        revised = translator_llm.complete(_revision_prompt(src, trans, crit, numbered), system=TRANSLATOR_SYSTEM,
                                          temperature=translator_temperature)[0].strip()
        if not revised:
            trace.stop_reason = "translator_stalled"  # empty revision: keep the last real draft
            break
        if revised == trans:
            trace.stop_reason = "translator_stalled"
            break
        trans = revised
    trace.final = trans
    return trace


_NUM = re.compile(r"^\s*(\d+)[.)]\s*(.*)$")


def _split_numbered(text: str, n: int) -> list[str]:
    out = [""] * n
    for line in text.splitlines():
        m = _NUM.match(line)
        if m and 1 <= int(m.group(1)) <= n:
            out[int(m.group(1)) - 1] = m.group(2).strip()
    return out


def debate_translate(
    sentences: list[str],
    translator_llm: LLM,
    student_llm: LLM | None = None,
    *,
    batch_size: int = 1,
    **kw,
) -> tuple[list[str], list[DebateTrace]]:
    """Translate ``sentences`` by debate, one sentence (or ``batch_size`` lines) per debate."""
    outs: list[str] = []
    traces: list[DebateTrace] = []
    for i in range(0, len(sentences), batch_size):
        batch = sentences[i : i + batch_size]
        if batch_size == 1:
            tr = debate(batch[0], translator_llm, student_llm, **kw)
            outs.append(tr.final)
        else:
            src = "\n".join(f"{j + 1}. {s}" for j, s in enumerate(batch))
            tr = debate(src, translator_llm, student_llm, numbered=True, **kw)
            outs.extend(_split_numbered(tr.final, len(batch)))
        traces.append(tr)
    return outs, traces


def debate_stats(traces: list[DebateTrace]) -> dict:
    rounds = [len(t.rounds) for t in traces]
    return {
        "mean_rounds": sum(rounds) / max(1, len(rounds)),
        "consensus_rate": sum(t.consensus for t in traces) / max(1, len(traces)),
        # Persona collapse: the student approves the very first draft.
        "first_round_approval": sum(bool(t.rounds) and t.rounds[0].approve for t in traces) / max(1, len(traces)),
        "unparseable_critiques": sum(not r.parsed for t in traces for r in t.rounds),
        "stalled": sum(t.stop_reason == "translator_stalled" for t in traces),
    }
