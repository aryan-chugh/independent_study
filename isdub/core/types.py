"""Plain data types shared by every problem space."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Iterable


@dataclass
class Word:
    """A recognised word with timestamps in seconds (e.g. from faster-whisper)."""

    text: str
    start: float
    end: float
    prob: float = 1.0

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class Segment:
    """A timed span of speech: a sentence, a chunk or a dubbed line."""

    start: float
    end: float
    text: str = ""
    translation: str = ""
    words: list[Word] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Segment":
        words = [Word(**w) for w in d.get("words", [])]
        return cls(
            start=d["start"],
            end=d["end"],
            text=d.get("text", ""),
            translation=d.get("translation", ""),
            words=words,
            meta=d.get("meta", {}),
        )


def words_text(words: Iterable[Word]) -> str:
    return " ".join(w.text.strip() for w in words).strip()


def load_words_json(path: str) -> list[Word]:
    """Load word timestamps from JSON.

    Accepts either a flat list of ``{"text"|"word", "start", "end"}`` objects or a
    faster-whisper / whisper-timestamped style ``{"segments": [{"words": [...]}]}``.
    """
    import json

    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    raw: list[dict] = []
    if isinstance(data, dict) and "segments" in data:
        for seg in data["segments"]:
            raw.extend(seg.get("words", []))
    elif isinstance(data, list):
        raw = data
    else:
        raise ValueError(f"Unrecognised word-timestamp format in {path}")
    out = []
    for w in raw:
        text = w.get("text", w.get("word", ""))
        out.append(Word(text=text.strip(), start=float(w["start"]), end=float(w["end"]),
                        prob=float(w.get("probability", w.get("prob", 1.0)))))
    return out
