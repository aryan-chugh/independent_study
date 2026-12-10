"""P4 - Sub-optimal syntactic chunking.

A 50-minute lecture must be cut into ~30 s chunks for translation without
splitting a clause. Input: word-level timestamps (faster-whisper), optional audio.

* Baseline  :mod:`baseline`       production "closest to 30 s of whole sentences",
                                  plus fixed-interval and silence-only references
* Path A    :mod:`path_a_hybrid`  pauses (+VAD) x dependency-arc crossing, solved by DP
* Path B    :mod:`path_b_causal`  tiny causal LM P(sentence end | prefix) on the
                                  unpunctuated stream; threshold or DP decoding
* Path C    :mod:`path_c_sat`     Segment-any-Text (wtpsplit) boundary probabilities, DP decoding
"""
from .baseline import fixed_interval, sentence_greedy, silence_greedy  # noqa: F401
from .common import syntax_features, to_segments  # noqa: F401
from .dp import segment_dp  # noqa: F401
from .metrics import evaluate  # noqa: F401
from .path_a_hybrid import HybridConfig, hybrid_chunk  # noqa: F401
from .path_b_causal import (  # noqa: F401
    CausalBoundaryLM,
    fuse_with_pauses,
    heuristic_boundary_probs,
    lm_dp_chunk,
    threshold_chunk,
)
from .path_c_sat import SaTBoundary, char_to_word_probs  # noqa: F401
