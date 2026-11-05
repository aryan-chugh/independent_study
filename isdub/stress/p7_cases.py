"""P7 stress cases: inputs and targets built to break regional-prosody measurement and transplant.

Audio cases keep their ground truth (base F0, articulation rate, protected spans) so the
runner can check guarantees, not just "no crash":

whispered / creaky / very low and very high voices, an octave-error trap, 0 and 10 dB noise,
clipping, 8/16/22.05/44.1 kHz inputs, stereo, silence-only, DC-only, NaN samples, 0.25 s and
0.5 s clips, a 0.2-20 s duration sweep, English terms embedded in a sentence (protected spans),
and spans that are inverted, NaN, outside the clip or cover the whole clip.

Profile cases: absurd target profiles (extremes) and corrupted fingerprints.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from math import gcd

import numpy as np
from scipy.signal import resample_poly

from ..p7_regional.fingerprint import Fingerprint
from ..p7_regional.profile import Profile
from ..p7_regional.synthetic import FLAT_TTS, SYNTH_LANGS, SynthProfile, synth_clip


@dataclass
class P7Case:
    name: str
    tags: tuple
    y: np.ndarray                    # may be 2-D (stereo)
    sr: int
    base_f0: float | None = None     # true median F0 (Hz), when known
    art_rate: float | None = None    # true articulation rate (syll/s), when known
    protect_spans: list | None = None
    expect: dict = field(default_factory=dict)


def _resample(y: np.ndarray, a: int, b: int) -> np.ndarray:
    if a == b:
        return y
    g = gcd(a, b)
    return resample_poly(np.asarray(y, np.float64), b // g, a // g).astype(np.float32)


def _flat(seed=0, base_f0=130.0, **kw):
    return synth_clip(FLAT_TTS, base_f0=base_f0, seed=seed, **kw)


def audio_cases(quick: bool = False) -> list[P7Case]:
    c = _flat(1)
    ref = P7Case("reference", ("reference",), c.y, c.sr, c.truth["median_f0_hz"], c.truth["art_rate"])
    out = [ref]

    def add(name, tags, clip, **kw):
        if hasattr(clip, "truth") and kw.get("base_f0"):
            kw["base_f0"] = clip.truth["median_f0_hz"]
        out.append(P7Case(name, tags, clip.y if hasattr(clip, "y") else clip, getattr(clip, "sr", kw.pop("sr", 16000)),
                          **kw))

    # voice quality / register
    whisper = _flat(2, voicing=0.0)
    add("whispered", ("voice",), whisper, expect={"voiceless": True})
    add("breathy", ("voice",), _flat(3, voicing=0.3), base_f0=130.0)
    add("creaky-low-70Hz", ("voice",), _flat(4, base_f0=70.0), base_f0=70.0)
    add("very-low-55Hz", ("voice", "range"), _flat(5, base_f0=55.0), base_f0=55.0, expect={"below_floor": True})
    add("very-high-380Hz", ("voice", "range"), _flat(6, base_f0=380.0), base_f0=380.0)
    add("octave-trap", ("f0",), _flat(7, h2_boost=6.0), base_f0=130.0, expect={"f0_trap": True})
    # noise and clipping
    add("noise-10dB", ("noise",), _flat(8, noise_db=10.0), base_f0=130.0)
    add("noise-0dB", ("noise",), _flat(9, noise_db=0.0), base_f0=130.0, expect={"hard": True})
    cl = _flat(10)
    add("clipped", ("level",), np.clip(cl.y * 8.0, -1, 1).astype(np.float32), sr=cl.sr, base_f0=cl.truth["median_f0_hz"])
    # sample rates and layout
    base = _flat(11)
    for sr in (8000, 22050, 44100):
        add(f"sr-{sr}", ("rate",), _resample(base.y, 16000, sr), sr=sr, base_f0=base.truth["median_f0_hz"], art_rate=base.truth["art_rate"])
    st = np.stack([base.y, 0.6 * np.roll(base.y, 40)], axis=1)
    add("stereo", ("layout",), st, sr=16000, base_f0=base.truth["median_f0_hz"])
    # degenerate input
    add("silence-2s", ("degenerate",), np.zeros(32000, np.float32), sr=16000, expect={"skip_ok": True})
    add("dc-only", ("degenerate",), np.full(32000, 0.3, np.float32), sr=16000, expect={"skip_ok": True})
    nan_clip = base.y.copy()
    nan_clip[8000:8100] = np.nan
    add("nan-samples", ("degenerate",), nan_clip, sr=16000, base_f0=base.truth["median_f0_hz"])
    add("short-0.25s", ("short",), base.y[:4000], sr=16000, expect={"skip_ok": True})
    add("short-0.5s", ("short",), base.y[2400:10400], sr=16000, expect={"skip_ok": True})
    # duration sweep (duration-neutrality must hold at every length)
    sweep = [(0.2, (1, 1), (2, 2)), (1.0, (1, 1), (5, 6)), (5.0, (2, 3), (6, 10)), (20.0, (6, 8), (9, 12))]
    for want, nph, syl in sweep[: (3 if quick else 4)]:
        prof = SynthProfile("sweep", n_phrases=nph, syll_per_phrase=syl)
        cc = synth_clip(prof, base_f0=140.0, seed=int(want * 10))
        add(f"len-{want:g}s", ("duration",), cc, base_f0=140.0, art_rate=cc.truth["art_rate"])
    # English term inside a Bengali/Odia/Telugu-style sentence: protected spans
    cp3 = synth_clip(SynthProfile("terms", n_phrases=(1, 1), syll_per_phrase=(18, 18)), base_f0=130.0, seed=12)
    dur = len(cp3.y) / cp3.sr
    spans = [(0.35 * dur, 0.55 * dur)]
    add("english-term-protected", ("protect",), cp3, base_f0=130.0, protect_spans=spans, expect={"protect": True})
    add("protect-whole-clip", ("protect",), cp3, base_f0=130.0, protect_spans=[(0.0, dur)], expect={"protect": True})
    add("protect-bad-spans", ("protect",), cp3, base_f0=130.0,
        protect_spans=[(0.5 * dur, 0.4 * dur), (float("nan"), 1.0), (dur + 5, dur + 6), (-3.0, -1.0)])
    return out


# --------------------------------------------------------------------------- profiles


def extreme_profiles() -> dict[str, Profile]:
    """Absurd but finite targets: the limits, not the profile, must keep alpha=1 intelligible."""
    nan = float("nan")
    return {
        "huge-span": Profile("huge-span", phrase_span_st=60.0, declination_st_s=0.0, npvi_v=40.0, final_lengthening=1.0),
        "steep-decline": Profile("steep-decline", phrase_span_st=6.0, declination_st_s=-40.0, npvi_v=40.0),
        "rise-only": Profile("rise-only", phrase_span_st=6.0, declination_st_s=3.0, final_shares=(1.0, 0.0, 0.0),
                             final_deltas=(30.0, -30.0, 0.0)),
        "wild-rhythm": Profile("wild-rhythm", phrase_span_st=6.0, declination_st_s=-1.0, npvi_v=300.0, final_lengthening=9.0),
        "no-rhythm": Profile("no-rhythm", phrase_span_st=6.0, declination_st_s=-1.0, npvi_v=0.0, final_lengthening=0.1),
        "tiny-span": Profile("tiny-span", phrase_span_st=0.01, declination_st_s=0.0, npvi_v=40.0),
        "fast-rate": Profile("fast-rate", phrase_span_st=6.0, declination_st_s=-1.0, art_rate=50.0),
        "empty": Profile("empty", phrase_span_st=nan, declination_st_s=nan, npvi_v=nan, final_lengthening=nan),
    }


def corrupted_fingerprints(base: Fingerprint) -> dict[str, tuple[object, bool]]:
    """name -> (corrupted object, must_be_rejected). Objects are Fingerprints or raw dicts for from_json."""
    cases: dict[str, tuple[object, bool]] = {}

    def mutate(fn):
        d = copy.deepcopy(base.to_json())
        fn(d)
        return d

    cases["nan-art-rate"] = (mutate(lambda d: d["features"]["art_rate"].update(mean=float("nan"))), True)
    cases["art-rate-400"] = (mutate(lambda d: d["features"]["art_rate"].update(mean=400.0)), True)
    cases["bad-template-hist"] = (mutate(lambda d: d.update(template_hist=[0.9, 0.9, 0.9])), True)
    cases["empty-template-hist"] = (mutate(lambda d: d.update(template_hist=[])), True)
    cases["negative-share"] = (mutate(lambda d: d["final_tone"]["rise"].update(share=-0.4)), True)
    cases["share-over-1"] = (mutate(lambda d: d["final_tone"]["fall"].update(share=3.0)), True)
    cases["two-clips"] = (mutate(lambda d: d.update(n_clips=2)), True)
    cases["schema-7"] = (mutate(lambda d: d.update(schema=7)), True)
    cases["f0-std-100st"] = (mutate(lambda d: d["features"]["f0_std_st"].update(mean=100.0)), True)
    cases["missing-key"] = (mutate(lambda d: d.pop("template_hist")), True)
    cases["extra-key"] = (mutate(lambda d: d.update(surprise=1)), True)
    cases["unmodified"] = (copy.deepcopy(base.to_json()), False)
    return cases


def duration_sweep_lengths(quick: bool) -> list[float]:
    return [0.2, 1.0, 5.0] if quick else [0.2, 1.0, 5.0, 20.0]


SYNTH_NAMES = tuple(SYNTH_LANGS)
