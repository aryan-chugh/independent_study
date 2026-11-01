"""P6 - Continuous audio flow and background-noise disruption.

A clean TTS track sounds "dead" next to a live classroom recording. The IS
document marks this solved (documentation phase); these are compact, working
reference implementations of both paths so the claim can be measured:

* Path A :mod:`.path_a_stems`     - ambient stem: Demucs (optional) or a
                                    speech-gated residual with granular in-fill
* Path B :mod:`.path_b_room_tone` - noise-floor PSD -> shaped room tone; blind
                                    RT60 -> synthetic IR reverb on the dry dub
* :mod:`.common`  - ducked mixing at the lecture's own speech-to-ambience ratio
* :mod:`.metrics` - log-spectral distance, voice leakage, mix SNR, RT60 error
"""
from .common import mix_under, source_snr_db  # noqa: F401
from .metrics import evaluate_bed, log_spectral_distance  # noqa: F401
from .path_a_stems import AmbienceResult, demucs_ambience, extract_ambience, gated_ambience  # noqa: F401
from .path_b_room_tone import (  # noqa: F401
    add_reverb,
    estimate_rt60,
    noise_profile,
    room_tone_ambience,
    synth_ir,
    synth_room_tone,
)
