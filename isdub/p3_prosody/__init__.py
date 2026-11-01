"""P3 - Prosody and pedagogical emphasis loss.

Standard TTS reads a dubbed lecture in a flat voice and loses the professor's
stress on key concepts. The IS document rates this LOW feasibility; these are
lightweight, measurable attempts at each proposed path:

* :mod:`.analysis`        - pYIN F0 + energy, per-word emphasis scores, sentence prosody
* Path A :mod:`.path_a_ssml`     - acoustic features -> SSML (prosody, emphasis, breaks),
                                   cross-lingual emphasis alignment
* Path B :mod:`.path_b_semantic` - batched LLM style labels -> audio tags,
                                   Indic Parler-TTS descriptions or SSML; acoustic fusion
* Path C :mod:`.path_c_cloning`  - XTTS-v2 / Indic Parler-TTS wrappers and
                                   expressive reference-clip selection
* :mod:`.metrics`         - F0/energy contour correlation (time-normalised and DTW),
                            range ratio, flatness, emphasis recall
"""
from .analysis import (  # noqa: F401
    ProsodyTrack,
    SentenceProsody,
    SpeakerBaseline,
    WordProsody,
    analyse,
    extract_prosody,
    sentence_prosody,
    word_prosody,
)
from .metrics import evaluate_dub, selection_scores  # noqa: F401
from .path_a_ssml import LLMAligner, SSMLConfig, align_emphasis, build_ssml, validate_ssml  # noqa: F401
from .path_b_semantic import (  # noqa: F401
    SemanticProsodyTagger,
    SentenceStyle,
    fuse,
    render_description,
    render_ssml,
    render_tags,
    rule_style,
)
from .path_c_cloning import available_backends, select_reference  # noqa: F401
