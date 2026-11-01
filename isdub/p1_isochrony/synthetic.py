"""Synthetic inputs for P1: a test clip, overflowing segments and a scripted translator.

Numbers produced from these inputs only prove that the plumbing works; the
scripted "LLM" is a lookup table, not a model.
"""
from __future__ import annotations

import os

from ..core.llm import ScriptedLLM
from ..core.text import estimate_duration
from ..core.types import Segment
from ..core.video import synthetic_lecture_video

# English sentence -> (short, normal, long) Hindi renderings.
SENTENCES: dict[str, tuple[str, str, str]] = {
    "Gradient descent updates the parameters in the direction of the negative gradient.": (
        "Gradient descent, parameters को negative gradient की ओर बदलता है।",
        "Gradient descent हर step में parameters को negative gradient की दिशा में update करता है।",
        "Gradient descent एक ऐसी विधि है जो हर step में parameters को negative gradient की दिशा में थोड़ा-थोड़ा update करती है।",
    ),
    "The learning rate controls how big each step is.": (
        "Learning rate step का आकार तय करता है।",
        "Learning rate यह तय करता है कि हर step कितना बड़ा होगा।",
        "Learning rate ही यह निर्धारित करता है कि हम हर एक step में कितनी बड़ी छलांग लगाएंगे।",
    ),
    "If the learning rate is too large, the algorithm may diverge.": (
        "Learning rate बहुत बड़ा हो, तो algorithm diverge कर सकता है।",
        "अगर learning rate बहुत बड़ा है, तो algorithm diverge भी कर सकता है।",
        "अगर हमारा learning rate ज़रूरत से बहुत ज़्यादा बड़ा हो जाए, तो यह algorithm converge होने की बजाय diverge कर सकता है।",
    ),
}


def scripted_translator() -> ScriptedLLM:
    """Mimics a compliant LLM: verbose by default, shorter/longer when asked."""
    sample_counter = {"i": 0}

    def respond(prompt: str, _system: str | None) -> str:
        src = next((e for e in SENTENCES if e in prompt), None)
        if src is None:
            return ""
        short, normal, long = SENTENCES[src]
        if "Rewrite" in prompt:
            return short if "shorter" in prompt else long
        if "Be concise" in prompt:
            return short
        if "Be explicit" in prompt:
            return long
        if "syllables" in prompt:
            i = sample_counter["i"]
            sample_counter["i"] += 1
            return (normal, short, normal, long)[i % 4]
        return long  # unconstrained translation: the verbose one that causes P1

    return ScriptedLLM(respond)


def synthetic_inputs(out_dir: str, overflow: tuple[float, ...] = (1.35, 1.45, 1.40)) -> tuple[str, list[Segment]]:
    """A 6 s clip with static spans at 1.5-3.0 s and 4.5-5.2 s, plus three segments.

    The overflows sit in the long tail (35-45 %) on purpose: typical 15-30 %
    overflows are mostly absorbed by the audio-side budget, and the video
    paths only matter for what is left.
    """
    os.makedirs(out_dir, exist_ok=True)
    video = synthetic_lecture_video(os.path.join(out_dir, "synthetic_src.mp4"))
    spans = [(0.2, 1.9), (2.0, 3.5), (3.6, 5.8)]
    segs = []
    for (a, b), ov, (en, hi) in zip(spans, overflow, SENTENCES.items()):
        segs.append(Segment(a, b, text=en, translation=hi[2], meta={"dubbed_duration": round((b - a) * ov, 3)}))
    return video, segs


def english_targets(segs: list[Segment]) -> list[float]:
    """Target speaking time per sentence = how long the English took (estimated)."""
    return [estimate_duration(s.text, "en") for s in segs]
