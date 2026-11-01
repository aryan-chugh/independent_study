"""Path B - deterministic POS heuristics.

Rule (B1, as pitched in the IS document): keep nouns, proper nouns and
adjectives/participles that modify a noun in English; everything else is
translated. Contiguous kept tokens form one multiword term ("supported beam"),
which is then enforced through :mod:`constrained` (masking), so the Hindi
grammar around the term comes from the MT model rather than from word
substitution. That sidesteps the "grammatical incoherence" failure the BTP
report found when English nouns are pasted into Hindi word slots.

B2 adds the fix for the over-inclusion failure ("student", "professor"):
a span is dropped when it is a common English word or phrase (wordfreq
Zipf >= tau), since common words have common Hindi equivalents. Phrases are
scored as a whole, so "neural network" survives although "network" alone is
common.
"""
from __future__ import annotations

from functools import lru_cache

KEEP_POS = {"NOUN", "PROPN"}
_MOD_DEPS = {"amod", "compound", "nmod", "npadvmod"}


@lru_cache(maxsize=2)
def load_spacy(name: str = "en_core_web_sm"):
    try:
        import spacy
    except ImportError as e:  # pragma: no cover
        raise ImportError("Path B needs spaCy: pip install 'isdub[nlp]' && python -m spacy download en_core_web_sm") from e
    return spacy.load(name, disable=["ner", "lemmatizer"])


def _kept(tok) -> bool:
    if not tok.is_alpha or tok.is_stop:
        return False
    if tok.pos_ in KEEP_POS:
        return True
    # Technical adjective/participle only when it pre-modifies a noun: "symmetric matrix".
    return tok.pos_ in ("ADJ", "VERB") and tok.dep_ in _MOD_DEPS and tok.head.pos_ in KEEP_POS and tok.i < tok.head.i


def pos_keep_terms(text: str, *, nlp=None) -> list[str]:
    """B1: contiguous runs of kept tokens become keep terms."""
    doc = (nlp or load_spacy())(text)
    terms, run = [], []
    for tok in doc:
        possessive = bool(run) and tok.dep_ == "case" and tok.text in ("'s", "’s")
        if _kept(tok) or possessive:
            run.append(tok)
            continue
        if run:
            terms.append(doc[run[0].i : run[-1].i + 1].text)
        run = []
    if run:
        terms.append(doc[run[0].i : run[-1].i + 1].text)
    return _dedupe(terms)


def pos_keep_terms_filtered(text: str, *, tau: float = 4.5, nlp=None) -> list[str]:
    """B2: B1 minus spans whose English Zipf frequency is >= ``tau`` (everyday words)."""
    from wordfreq import zipf_frequency

    return [t for t in pos_keep_terms(text, nlp=nlp) if zipf_frequency(t, "en") < tau]


def _dedupe(terms: list[str]) -> list[str]:
    seen, out = set(), []
    for t in terms:
        k = t.lower()
        if k not in seen:
            seen.add(k)
            out.append(t)
    return out
