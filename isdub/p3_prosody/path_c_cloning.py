"""P3 Path C - latent-space voice cloning.

Zero-shot cross-lingual cloning models (XTTS-v2) condition on a few seconds of
the source speaker and carry speaker identity *and* some speaking style into
the target language without any explicit markup. Indic Parler-TTS is included
as the description-conditioned alternative (it pairs with Path B's
descriptions rather than a reference clip).

Both are heavy optional dependencies, imported lazily. What is cheap and always
available is :func:`select_reference`: the choice of reference clip matters a
lot for cloning quality (the BTP found OpenVoice copied the muffled lecture
microphone), so it picks the most *expressive* and *clean* window instead of
the first N seconds.
"""
from __future__ import annotations

import importlib.util
from dataclasses import dataclass

import numpy as np

from ..core.audio import save_audio
from .analysis import ProsodyTrack, extract_prosody

XTTS_MODEL = "tts_models/multilingual/multi-dataset/xtts_v2"
PARLER_MODEL = "ai4bharat/indic-parler-tts"


def available_backends() -> dict[str, bool]:
    return {
        "xtts": importlib.util.find_spec("TTS") is not None,
        "indic-parler": importlib.util.find_spec("parler_tts") is not None,
    }


@dataclass
class ReferenceChoice:
    start: float
    end: float
    score: float
    pitch_std_st: float
    snr_db: float
    voiced_frac: float

    @property
    def duration(self) -> float:
        return self.end - self.start


def select_reference(
    y: np.ndarray,
    sr: int,
    *,
    track: ProsodyTrack | None = None,
    min_s: float = 6.0,
    max_s: float = 10.0,
    hop_s: float = 0.5,
) -> ReferenceChoice:
    """Pick the best ``min_s``-``max_s`` second window as a cloning reference.

    Score = expressiveness (robust semitone spread of F0) + continuity (voiced
    fraction) + cleanliness (local SNR: median voiced energy over the window's
    own pause floor) - penalties for long pauses and clipping. Every term is
    z-scored across candidate windows so no weight tuning is needed.

    The SNR is measured *inside* each window: against a file-wide floor, speech
    buried in babble looks louder, hence "cleaner", than the same speech alone.
    The pitch spread is an interquantile range because octave errors in noisy
    passages inflate a plain std and would make noise look expressive.
    """
    track = track or extract_prosody(y, sr, method="fastyin")
    total = len(y) / sr
    win = min(max_s, max(min_s, total))
    if total <= win:
        starts = [0.0]
        win = total
    else:
        starts = list(np.arange(0.0, total - win + 1e-9, hop_s))
    st = track.semitones()
    feats = []
    for a in starts:
        sl = track.frames(a, a + win)
        seg, en = st[sl], track.energy_db[sl]
        voiced = seg[np.isfinite(seg)]
        n = max(sl.stop - sl.start, 1)
        clip = float(np.mean(np.abs(y[int(a * sr) : int((a + win) * sr)]) > 0.99))
        floor = float(np.percentile(en, 10)) if en.size else 0.0
        feats.append((
            float(np.subtract(*np.percentile(voiced, [90, 10])) / 2.56) if voiced.size > 10 else 0.0,
            float(np.median(en[np.isfinite(seg)]) - floor) if voiced.size else 0.0,
            voiced.size / n,
            clip,
        ))
    f = np.array(feats)

    def z(c: np.ndarray) -> np.ndarray:
        return (c - c.mean()) / (c.std() + 1e-9) if len(c) > 1 else np.zeros_like(c)

    # Lecture speech is ~50-60% voiced; much less means long pauses.
    pause_pen = np.maximum(0.0, 0.45 - f[:, 2]) * 10
    score = z(f[:, 0]) + z(f[:, 1]) + z(f[:, 2]) - pause_pen - 50 * f[:, 3]
    k = int(np.argmax(score))
    a = float(starts[k])
    return ReferenceChoice(a, a + win, float(score[k]), f[k, 0], f[k, 1], f[k, 2])


def write_reference(y: np.ndarray, sr: int, choice: ReferenceChoice, path: str) -> str:
    save_audio(path, y[int(choice.start * sr) : int(choice.end * sr)], sr)
    return path


class XTTSCloner:
    """Coqui XTTS-v2 zero-shot cross-lingual cloning (``pip install coqui-tts``)."""

    def __init__(self, model: str = XTTS_MODEL, device: str | None = None):
        try:
            from TTS.api import TTS
        except ImportError as e:  # pragma: no cover - optional dependency
            raise ImportError("XTTS needs `pip install coqui-tts` (or the older `TTS` package)") from e
        import torch

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tts = TTS(model).to(self.device)

    def synthesize(self, text: str, speaker_wav: str, out_path: str, language: str = "hi") -> str:
        self.tts.tts_to_file(text=text, speaker_wav=speaker_wav, language=language, file_path=out_path)
        return out_path


class IndicParlerTTS:
    """ai4bharat Indic Parler-TTS: description-conditioned, pairs with Path B descriptions."""

    def __init__(self, model: str = PARLER_MODEL, device: str | None = None):
        try:
            from parler_tts import ParlerTTSForConditionalGeneration
        except ImportError as e:  # pragma: no cover - optional dependency
            raise ImportError("Indic Parler-TTS needs `pip install git+https://github.com/huggingface/parler-tts`") from e
        import torch
        from transformers import AutoTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = ParlerTTSForConditionalGeneration.from_pretrained(model).to(self.device)
        self.tok = AutoTokenizer.from_pretrained(model)
        self.desc_tok = AutoTokenizer.from_pretrained(self.model.config.text_encoder._name_or_path)

    def synthesize(self, text: str, description: str, out_path: str) -> str:
        d = self.desc_tok(description, return_tensors="pt").to(self.device)
        p = self.tok(text, return_tensors="pt").to(self.device)
        audio = self.model.generate(input_ids=d.input_ids, attention_mask=d.attention_mask,
                                    prompt_input_ids=p.input_ids, prompt_attention_mask=p.attention_mask)
        save_audio(out_path, audio.cpu().numpy().squeeze(), self.model.config.sampling_rate)
        return out_path
