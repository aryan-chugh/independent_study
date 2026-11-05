"""Open native-speech corpora -> :class:`ClipRecord` lists (features only; audio never enters the repo).

Sources that work with the current Hugging Face stack (probed 2026-11; script-based
loaders no longer exist, so files are read directly):

* **FLEURS** (``google/fleurs``, CC-BY-4.0): read Wikipedia sentences, phone/laptop
  microphones, ~400 validation clips per language, *no speaker ids* (gender only).
  Fetched from the ``refs/convert/parquet`` branch; speakers are approximated by
  clustering (see :func:`pseudo_speakers`).
* **IITM IndicTTS** (``SPRINGLab/IndicTTS_*``, studio read speech): two professional
  speakers per language (one female, one male; ids are the ``gender`` column).
  Read as 100-row row groups over HTTP range requests, so only the slices asked for
  are downloaded.

Gated corpora (IndicVoices, Vaani, Kathbath, Shrutilipi) are deliberately not used.
Decoded features are cached under ``~/.cache/isdub/p7`` (or ``$ISDUB_P7_CACHE``).
"""
from __future__ import annotations

import io
import os
import pickle
from dataclasses import dataclass

import numpy as np

from .features import FEATURE_VERSION, analyse_clip, resample, to_mono
from .fingerprint import ClipRecord

CACHE_DIR = os.environ.get("ISDUB_P7_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "isdub", "p7"))

# language -> (FLEURS config, IndicTTS dataset, IndicTTS shard count)
LANGS = {
    "hi": {"fleurs": "hi_in", "indictts": ("SPRINGLab/IndicTTS-Hindi", 10), "name": "Hindi"},
    "bn": {"fleurs": "bn_in", "indictts": ("SPRINGLab/IndicTTS_Bengali", 16), "name": "Bengali"},
    "te": {"fleurs": "te_in", "indictts": ("SPRINGLab/IndicTTS_Telugu", 4), "name": "Telugu"},
    "or": {"fleurs": "or_in", "indictts": ("SPRINGLab/IndicTTS_Odia", 3), "name": "Odia"},
    "ta": {"fleurs": "ta_in", "indictts": ("SPRINGLab/IndicTTS_Tamil", 17), "name": "Tamil"},
    "kn": {"fleurs": "kn_in", "indictts": ("SPRINGLab/IndicTTS_Kannada", 6), "name": "Kannada"},
    "ml": {"fleurs": "ml_in", "indictts": ("SPRINGLab/IndicTTS_Malayalam", 4), "name": "Malayalam"},
    "mr": {"fleurs": "mr_in", "indictts": ("SPRINGLab/IndicTTS_Marathi", 4), "name": "Marathi"},
    "gu": {"fleurs": "gu_in", "indictts": ("SPRINGLab/IndicTTS_Gujarati", 29), "name": "Gujarati"},
    "pa": {"fleurs": "pa_in", "indictts": ("SPRINGLab/IndicTTS_Punjabi", 3), "name": "Punjabi"},
    "as": {"fleurs": "as_in", "indictts": ("SPRINGLab/IndicTTS_Assamese", 4), "name": "Assamese"},
}


@dataclass
class RawClip:
    clip_id: str
    y: np.ndarray
    sr: int
    gender: str
    text: str = ""


def _decode(audio: dict) -> tuple[np.ndarray, int]:
    import soundfile as sf

    y, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32", always_2d=False)
    return to_mono(y).astype(np.float32), int(sr)


def _cache_path(*parts: str) -> str:
    os.makedirs(CACHE_DIR, exist_ok=True)
    return os.path.join(CACHE_DIR, "_".join(p.replace("/", "-") for p in parts))


# --------------------------------------------------------------------------- FLEURS


def iter_fleurs(lang: str, split: str = "validation", n_max: int | None = None, seed: int = 0):
    """Yield :class:`RawClip` from the FLEURS parquet shard (downloaded once into the HF cache)."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    cfg = LANGS[lang]["fleurs"]
    path = hf_hub_download("google/fleurs", f"{cfg}/{split}/0000.parquet", repo_type="dataset", revision="refs/convert/parquet")
    pf = pq.ParquetFile(path)
    rng = np.random.default_rng(seed)
    groups = list(range(pf.num_row_groups))
    emitted = 0
    for g in groups:
        tbl = pf.read_row_group(g, columns=["id", "audio", "gender", "transcription"]).to_pylist()
        order = rng.permutation(len(tbl))
        for i in order:
            row = tbl[i]
            y, sr = _decode(row["audio"])
            yield RawClip(f"fleurs-{cfg}-{row['id']}", y, sr, str(row["gender"]).lower(), row.get("transcription", ""))
            emitted += 1
            if n_max and emitted >= n_max:
                return


# --------------------------------------------------------------------------- IndicTTS


def _indictts_speaker(row: dict, uid: str) -> str:
    """Speaker label for an IndicTTS row.

    The ``gender`` column is not reliable (Bengali says "male" for every row, Hindi/Telugu/Odia use
    0/1 codes), so prefer what the utterance id encodes ("...bengalifemale_00123"), then the code.
    """
    low = str(uid).lower()
    if "female" in low:
        return "female"
    if "male" in low:
        return "male"
    g = row.get("gender")
    return f"spk{g}" if g is not None else "spk?"


def iter_indictts(lang: str, n_max: int = 200, seed: int = 0, groups_per_shard: int = 3):
    """Yield clips from spread-out 100-row groups of the IndicTTS shards (range requests, no full download)."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    ds, n_shards = LANGS[lang]["indictts"]
    fs = HfFileSystem()
    rng = np.random.default_rng(seed)
    shards = sorted(set(np.linspace(0, n_shards - 1, min(n_shards, 4)).astype(int).tolist()))
    # IndicTTS shards are ordered by speaker, so draw an equal share from each shard rather than
    # exhausting the first one (which would give a single-speaker sample)
    per_shard = int(np.ceil(n_max / len(shards)))
    emitted = 0
    for s in shards:
        shard_start = emitted
        path = f"datasets/{ds}/data/train-{s:05d}-of-{n_shards:05d}.parquet"
        with fs.open(path, "rb") as f:
            pf = pq.ParquetFile(f)
            n_g = pf.num_row_groups
            picks = sorted(set(np.linspace(0, n_g - 1, min(groups_per_shard, n_g)).astype(int).tolist()))
            for g in picks:
                tbl = pf.read_row_group(g).to_pylist()
                for i in rng.permutation(len(tbl)):
                    row = tbl[i]
                    y, sr = _decode(row["audio"])
                    uid = row.get("utterance_id") or f"{s}-{g}-{i}"
                    yield RawClip(f"indictts-{lang}-{uid}", y, sr, _indictts_speaker(row, uid), row.get("text", ""))
                    emitted += 1
                    if emitted >= n_max or emitted - shard_start >= per_shard:
                        break
                if emitted >= n_max:
                    return
                if emitted - shard_start >= per_shard:
                    break


# --------------------------------------------------------------------------- records


def _mfcc_mean(y: np.ndarray, sr: int) -> np.ndarray:
    import librosa

    y16 = resample(y, sr, 16000)
    m = librosa.feature.mfcc(y=y16.astype(np.float32), sr=16000, n_mfcc=13, n_fft=512, hop_length=256)
    return m[1:].mean(axis=1)


def pseudo_speakers(records: list[ClipRecord], per_cluster: int = 25, k_range: tuple[int, int] = (3, 12), seed: int = 0) -> str:
    """Assign proxy speaker ids when a corpus has none: k-means on [log median F0, mean MFCC 1-12] per gender.

    This *approximates* speakers (it can merge similar voices or split one speaker's
    recording sessions), so confidence intervals taken over these proxies are
    indicative, not exact. The returned string records the method for the fingerprint.
    """
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler

    for g in sorted({r.gender for r in records}):
        sel = [r for r in records if r.gender == g and r.mfcc_mean is not None]
        if len(sel) < 6:
            for r in sel:
                r.speaker = f"{r.language}_{g}_0"
            continue
        f0 = np.log([max(r.features.get("_median_f0", 120.0), 50.0) for r in sel])
        X = np.column_stack([f0, np.vstack([r.mfcc_mean for r in sel])])
        X = StandardScaler().fit_transform(X)
        k = int(np.clip(len(sel) // per_cluster, k_range[0], k_range[1]))
        lab = KMeans(n_clusters=min(k, len(sel)), n_init=5, random_state=seed).fit_predict(X)
        for r, l in zip(sel, lab):
            r.speaker = f"{r.language}_{g}_{l}"
    return f"k-means proxy on [log median F0, mean MFCC1-12] per gender, ~{per_cluster} clips per cluster"


def records_from_raw(raw_iter, language: str, corpus: str, n_max: int, min_s: float = 1.5, max_s: float = 25.0,
                     min_snr_db: float = 8.0, with_mfcc: bool = True) -> tuple[list[ClipRecord], dict]:
    """Analyse clips and keep those that pass quality gates. Returns (records, rejection counts)."""
    out: list[ClipRecord] = []
    rejected = {"duration": 0, "snr": 0, "unusable": 0}
    for rc in raw_iter:
        dur = len(rc.y) / rc.sr
        if not (min_s <= dur <= max_s):
            rejected["duration"] += 1
            continue
        cp = analyse_clip(rc.y, rc.sr)
        if not cp.quality.get("usable"):
            rejected["unusable"] += 1
            continue
        snr = cp.quality.get("snr_db", np.nan)
        if np.isfinite(snr) and snr < min_snr_db:
            rejected["snr"] += 1
            continue
        rec = ClipRecord.from_prosody(cp, rc.clip_id, language, speaker=f"{language}_{rc.gender or 'x'}", gender=rc.gender,
                                      corpus=corpus)
        rec.features["_median_f0"] = float(cp.median_f0)
        if with_mfcc:
            rec.mfcc_mean = _mfcc_mean(rc.y, rc.sr)
        out.append(rec)
        if len(out) >= n_max:
            break
    return out, rejected


def load_records(language: str, corpus: str = "fleurs", n_clips: int = 200, seed: int = 0, refresh: bool = False) -> tuple[list[ClipRecord], dict]:
    """Cached analysis of ``n_clips`` clips of ``language`` from ``corpus`` ('fleurs' or 'indictts')."""
    path = _cache_path("records", f"v{FEATURE_VERSION}", corpus, language, str(n_clips), str(seed)) + ".pkl"
    if os.path.exists(path) and not refresh:
        with open(path, "rb") as f:
            return pickle.load(f)
    if corpus == "fleurs":
        raw = iter_fleurs(language, "validation", n_max=int(n_clips * 1.6), seed=seed)
        meta = {"name": "google/fleurs", "revision": "refs/convert/parquet", "split": "validation", "license": "CC-BY-4.0",
                "config": LANGS[language]["fleurs"]}
    elif corpus == "indictts":
        raw = iter_indictts(language, n_max=int(n_clips * 1.6), seed=seed)
        meta = {"name": LANGS[language]["indictts"][0], "split": "train (row groups spread over shards)",
                "license": "see dataset card (cc-by-4.0 where stated)"}
    else:
        raise ValueError(f"unknown corpus {corpus!r}")
    records, rejected = records_from_raw(raw, language, corpus, n_clips)
    if corpus == "fleurs":
        meta["speaker_proxy"] = pseudo_speakers(records, seed=seed)
    else:
        meta["speaker_proxy"] = "two professional speakers per language (the gender column is the speaker id)"
    meta.update({"n_clips": len(records), "rejected": rejected, "seed": seed})
    with open(path, "wb") as f:
        pickle.dump((records, meta), f)
    return records, meta
