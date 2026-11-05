"""P7 - regional tonality: make dubbed speech carry the prosodic character of each language community.

Training-free. Fingerprints are *measured* from open native-speech corpora (never asserted),
then used three ways, benchmarked head to head against the unmodified TTS and a generic
falling-intonation baseline:

* ``path_a_transplant`` - move a TTS clip's pitch span/declination and rhythm toward a profile with
  WORLD analysis-resynthesis (small, duration-neutral, English terms protectable);
* ``path_b_reference``  - retrieve a typical native clip as the prompt for a zero-shot TTS (IndicF5,
  Parler-TTS description control), timbre conversion last behind a prosody-preservation gate;
* ``path_c_rules``      - a rule pack derived from the fingerprints, emitted as SSML / Parler descriptions.

See ``docs/p7_regional.md`` for what is measured versus assumed and the limitations.
"""
from .build import build_set, load_set, save_set  # noqa: F401
from .features import ClipProsody, analyse_clip  # noqa: F401
from .fingerprint import (ClipRecord, Fingerprint, TemplateLibrary, build_fingerprint, fingerprint_distance,  # noqa: F401
                          fit_template_library, validate_fingerprint)
from .metrics import NativenessClassifier, preservation, record_from_audio  # noqa: F401
from .path_a_transplant import Limits, generic_ramp, transplant  # noqa: F401
from .path_c_rules import build_rules, parler_description, to_ssml  # noqa: F401
from .profile import Profile, ProfileError  # noqa: F401
