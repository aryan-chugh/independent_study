"""Build, save and load fingerprint sets (the small JSON files that ship with the repo)."""
from __future__ import annotations

import json
import os

import numpy as np

from .fingerprint import (ClipRecord, Fingerprint, TemplateLibrary, build_fingerprint, fit_template_library)

DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "fingerprints")


def fit_library(records: list[ClipRecord], k: int = 8, seed: int = 0, source: str = "") -> TemplateLibrary:
    shapes = np.vstack([r.shapes for r in records if len(r.shapes)])
    return fit_template_library(shapes, k=k, seed=seed, source=source or f"k-means k={k} over {len(shapes)} phrase contours from {len({r.language for r in records})} languages")


def build_set(records: list[ClipRecord], languages: list[str], corpus_meta: dict[str, dict], k: int = 8, n_boot: int = 500,
              seed: int = 0) -> tuple[TemplateLibrary, dict[str, Fingerprint]]:
    """One shared template library over all ``languages`` and one fingerprint each."""
    sel = [r for r in records if r.language in languages and r.quality.get("usable", True)]
    lib = fit_library(sel, k=k, seed=seed)
    fps = {}
    for lang in languages:
        meta = corpus_meta.get(lang, {})
        fps[lang] = build_fingerprint(sel, lib, lang, corpus=meta, speaker_proxy=meta.get("speaker_proxy", "corpus speaker ids"),
                                      n_boot=n_boot, seed=seed)
    return lib, fps


def save_set(name: str, lib: TemplateLibrary, fps: dict[str, Fingerprint], directory: str | None = None) -> str:
    d = directory or DATA_DIR
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{name}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"name": name, "library": lib.to_json(), "fingerprints": {k: v.to_json() for k, v in fps.items()}},
                  f, ensure_ascii=False, indent=1)
    return path


def load_set(name: str, directory: str | None = None) -> tuple[TemplateLibrary, dict[str, Fingerprint]]:
    path = os.path.join(directory or DATA_DIR, f"{name}.json")
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return TemplateLibrary.from_json(d["library"]), {k: Fingerprint.from_json(v) for k, v in d["fingerprints"].items()}


def available_sets(directory: str | None = None) -> list[str]:
    d = directory or DATA_DIR
    return sorted(f[:-5] for f in os.listdir(d) if f.endswith(".json")) if os.path.isdir(d) else []
