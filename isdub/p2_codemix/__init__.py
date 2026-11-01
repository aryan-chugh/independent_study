"""P2 - The code-mixing dilemma.

How much of a STEM lecture should stay in English when dubbing into Hindi?
Every path below produces a per-sentence *keep-list* of English spans; the
shared :func:`translate_constrained` then enforces it on any MT backend.

* Path A  :mod:`path_a_debate`    Translator vs 1st-year-Student LLM debate
* Path B  :mod:`path_b_pos`       spaCy POS rules (B1) + common-word filter (B2)
* Path C  :mod:`path_c_frequency` wordfreq / corpus familiarity thresholds + G2 keyness
* Hybrid  :mod:`hybrid`           the BTP four-tier production reference
"""
from .constrained import ConstrainedOutput, translate_constrained, verify_terms  # noqa: F401
from .hybrid import hybrid_translate  # noqa: F401
from .metrics import cmi, evaluate  # noqa: F401
from .path_a_debate import debate, debate_translate  # noqa: F401
from .path_b_pos import pos_keep_terms, pos_keep_terms_filtered  # noqa: F401
from .path_c_frequency import CorpusFrequency, FrequencySelector, keyness_terms  # noqa: F401
from .terms import TermMatcher, glossary_terms, load_eval_set, mask_terms, unmask_terms  # noqa: F401
