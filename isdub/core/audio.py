"""Audio I/O and lightweight voice-activity detection.

Everything here works with NumPy float32 arrays in [-1, 1] and plain sample
rates, so solution paths can be benchmarked without a GPU.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile

import numpy as np

from .types import Segment


def ffmpeg_bin() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg not found on PATH")
    return exe


def load_audio(path: str, sr: int | None = 16000, mono: bool = True) -> tuple[np.ndarray, int]:
    """Load any audio/video file. Resamples with ffmpeg when ``sr`` is given."""
    ext = os.path.splitext(path)[1].lower()
    if sr is None and ext in (".wav", ".flac", ".ogg"):
        import soundfile as sf

        y, file_sr = sf.read(path, dtype="float32", always_2d=True)
        y = y.mean(axis=1) if mono else y.T
        return y, file_sr
    cmd = [ffmpeg_bin(), "-v", "error", "-i", path, "-f", "f32le", "-acodec", "pcm_f32le"]
    if mono:
        cmd += ["-ac", "1"]
    if sr:
        cmd += ["-ar", str(sr)]
    cmd += ["-"]
    # stdin=DEVNULL: ffmpeg otherwise reads the caller's stdin (it ate a shell loop's input on ADA).
    raw = subprocess.run(cmd, capture_output=True, check=True, stdin=subprocess.DEVNULL).stdout
    y = np.frombuffer(raw, dtype=np.float32).copy()
    if sr is None:
        sr = probe_sample_rate(path)
    return y, sr


def probe_sample_rate(path: str) -> int:
    out = subprocess.run(
        [shutil.which("ffprobe") or "ffprobe", "-v", "error", "-select_streams", "a:0",
         "-show_entries", "stream=sample_rate", "-of", "csv=p=0", path],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return int(out.splitlines()[0])


def save_audio(path: str, y: np.ndarray, sr: int) -> None:
    import soundfile as sf

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    sf.write(path, np.clip(y, -1, 1).astype(np.float32), sr, subtype="PCM_16" if path.endswith(".wav") else None)


def frame_rms(y: np.ndarray, sr: int, frame_ms: float = 20.0, hop_ms: float | None = None) -> tuple[np.ndarray, float]:
    """RMS per frame and the hop in seconds."""
    frame = max(1, int(sr * frame_ms / 1000))
    hop = max(1, int(sr * (hop_ms or frame_ms) / 1000))
    if len(y) < frame:
        y = np.pad(y, (0, frame - len(y)))
    n = 1 + (len(y) - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    rms = np.sqrt(np.mean(y[idx] ** 2, axis=1) + 1e-12)
    return rms, hop / sr


def energy_vad(
    y: np.ndarray,
    sr: int,
    frame_ms: float = 20.0,
    min_speech_s: float = 0.15,
    min_silence_s: float = 0.15,
    margin_db: float = 12.0,
) -> list[Segment]:
    """Adaptive-threshold energy VAD.

    The threshold sits ``margin_db`` above the 10th-percentile frame energy (the
    noise floor), which is robust to the varying room tone of lecture recordings.
    Short gaps are bridged and short blips dropped.
    """
    rms, hop = frame_rms(y, sr, frame_ms)
    db = 20 * np.log10(rms)
    floor = np.percentile(db, 10)
    speech = db > floor + margin_db
    return _mask_to_segments(speech, hop, min_speech_s, min_silence_s)


def webrtc_vad(y: np.ndarray, sr: int, aggressiveness: int = 2, frame_ms: int = 30,
               min_speech_s: float = 0.15, min_silence_s: float = 0.15) -> list[Segment]:
    """WebRTC GMM VAD (``webrtcvad`` / ``webrtcvad-wheels``). Needs 8/16/32/48 kHz."""
    import webrtcvad

    if sr not in (8000, 16000, 32000, 48000):
        raise ValueError("webrtcvad needs 8/16/32/48 kHz audio")
    vad = webrtcvad.Vad(aggressiveness)
    pcm = (np.clip(y, -1, 1) * 32767).astype(np.int16).tobytes()
    step = int(sr * frame_ms / 1000) * 2
    flags = np.array([vad.is_speech(pcm[i : i + step], sr) for i in range(0, len(pcm) - step + 1, step)])
    return _mask_to_segments(flags, frame_ms / 1000, min_speech_s, min_silence_s)


def vad(y: np.ndarray, sr: int, backend: str = "auto", **kw) -> list[Segment]:
    if backend in ("auto", "webrtc"):
        try:
            return webrtc_vad(y, sr, **kw)
        except (ImportError, ValueError):
            if backend == "webrtc":
                raise
    return energy_vad(y, sr, **{k: v for k, v in kw.items() if k in ("min_speech_s", "min_silence_s")})


def _mask_to_segments(mask: np.ndarray, hop: float, min_speech_s: float, min_silence_s: float) -> list[Segment]:
    segs: list[list[float]] = []
    start = None
    for i, s in enumerate(mask):
        if s and start is None:
            start = i
        elif not s and start is not None:
            segs.append([start * hop, i * hop])
            start = None
    if start is not None:
        segs.append([start * hop, len(mask) * hop])
    merged: list[list[float]] = []
    for s in segs:
        if merged and s[0] - merged[-1][1] < min_silence_s:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    return [Segment(a, b) for a, b in merged if b - a >= min_speech_s]


def silences_between(speech: list[Segment], total: float) -> list[Segment]:
    """Complement of speech segments within [0, total]."""
    out, t = [], 0.0
    for s in speech:
        if s.start > t:
            out.append(Segment(t, s.start))
        t = max(t, s.end)
    if total > t:
        out.append(Segment(t, total))
    return out


def tmp_wav() -> str:
    fd, p = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    return p
