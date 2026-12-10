"""How do speakers of each Indian language pronounce English technical words? Measured from how human translators
*spell* them (sounding native, part 2; see docs/RESEARCH_DIRECTIONS.md).

Indic scripts are close to phonemic, so a translator's spelling of an English term in Bengali, Tamil or Hindi
records the local pronunciation:
- "vector" -> Bengali ভেক্টর (bh-), Hindi वेक्टर (v-);
- "matrix" -> मैट्रिक्स (retroflex ट for English alveolar t).

Over thousands of mined renderings (P2), these spellings give each language's **loanword adaptation profile**:
- which Indic consonant renders each English phone;
- how /æ/ and other English vowels are rendered;
- where vowels are inserted (prothesis before s+C clusters, anaptyxis inside clusters, a final vowel after a
  word-final consonant).

The profiles serve two purposes:
- a research finding: per-language English accents, compared across 8 languages and two families. Prior bilingual
  TTS work maps English to one shared Indian phone set;
- a practical one: a per-language pronunciation lexicon (term -> native spelling) that the dub's TTS reads instead
  of Latin script, so a Bengali voice says "vector" the way Bengali teachers do.

Caveat: spelling is a proxy for pronunciation. Bengali স is usually /ʃ/, and Tamil writes final consonants with
pulli while speakers often add a vowel. Such cases are named in the report, not hidden.
"""
from __future__ import annotations

import unicodedata
from collections import Counter, defaultdict

from .term_propensity import fold_char

# --------------------------------------------------------------------------- phones

# coarse consonant labels shared by both sides: place + manner (+ voicing, aspiration where the script marks it)
EN_CONS = {"P": "p", "B": "b", "T": "t_alv", "D": "d_alv", "K": "k", "G": "g", "CH": "c", "JH": "j", "F": "f", "V": "v",
           "TH": "th_fric", "DH": "dh_fric", "S": "s", "Z": "z", "SH": "sh", "ZH": "zh", "HH": "h", "M": "m", "N": "n",
           "NG": "ng", "L": "l", "R": "r", "W": "w", "Y": "y"}
EN_VOW = {"AA": "a:", "AE": "ae", "AH": "schwa", "AO": "o_open", "AW": "au", "AY": "ai", "EH": "e", "ER": "er", "EY": "ei",
          "IH": "i", "IY": "i:", "OW": "ou", "OY": "oi", "UH": "u", "UW": "u:"}

DEV_CONS = {"क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ng", "च": "c", "छ": "ch", "ज": "j", "झ": "jh", "ञ": "ny",
            "ट": "t_retro", "ठ": "th_retro", "ड": "d_retro", "ढ": "dh_retro", "ण": "n_retro", "त": "t_dent", "थ": "th_dent",
            "द": "d_dent", "ध": "dh_dent", "न": "n", "ऩ": "n", "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
            "य": "y", "र": "r", "ऱ": "r", "ल": "l", "ळ": "l_retro", "ऴ": "zh_tamil", "व": "v", "श": "sh", "ष": "sh_retro",
            "स": "s", "ह": "h"}
NUKTA = {"क": "q", "ख": "x", "ग": "gh_fric", "ज": "z", "ड": "r_flap", "ढ": "r_flap", "फ": "f"}
DEV_VOWEL_LETTER = {"अ": "a", "आ": "a:", "इ": "i", "ई": "i:", "उ": "u", "ऊ": "u:", "ऋ": "ri", "ऍ": "ae", "ऎ": "e", "ए": "e",
                    "ऐ": "ai", "ऑ": "o_open", "ऒ": "o", "ओ": "o", "औ": "au"}
DEV_MATRA = {"ा": "a:", "ि": "i", "ी": "i:", "ु": "u", "ू": "u:", "ृ": "ri", "ॅ": "ae", "ॆ": "e", "े": "e", "ै": "ai",
             "ॉ": "o_open", "ॊ": "o", "ो": "o", "ौ": "au"}
VIRAMA, NUKTA_SIGN, ANUSVARA = "्", "़", "ं"
CHILLU = {"ൺ": "n_retro", "ൻ": "n", "ർ": "r", "ൽ": "l", "ൾ": "l_retro", "ൿ": "k"}
INDO_ARYAN = {"hin", "ben", "mar", "guj", "ori", "pan", "asm"}
DRAVIDIAN = {"tam", "tel", "kan", "mal"}


def english_phones(term: str, cmu: dict) -> list[tuple[str, str]] | None:
    """[(type, label)] from CMUdict's first pronunciation (stress removed); None if the word is not in it."""
    pr = cmu.get(term.lower())
    if not pr:
        return None
    out = []
    for ph in pr[0]:
        base = "".join(ch for ch in ph if ch.isalpha())
        if base in EN_VOW:
            out.append(("V", EN_VOW[base]))
        elif base in EN_CONS:
            out.append(("C", EN_CONS[base]))
    return out


def indic_phones(word: str, lang: str) -> list[tuple[str, str]]:
    """Coarse phones of a native-script spelling (any ISCII-layout script, folded to Devanagari).

    Inherent vowels: kept inside a word; dropped word-finally in Indo-Aryan languages (schwa deletion) and kept
    in Dravidian ones. Bengali ``C + ্য + া`` / ``অ্যা`` is read as /æ/. Malayalam word-final virama is the
    half-vowel ŭ.
    """
    # NFC, not NFD: NFD splits two-part vowel signs (Bengali ো = ে + া, Tamil ோ, Malayalam ോ, Kannada ೋ) and only
    # the first half would be read ("o" -> "e"). Nukta letters (क़, ড়, য়) are composition exclusions, so NFC still
    # yields base + nukta. Bengali khanda ta ৎ is a final dental t.
    word = unicodedata.normalize("NFC", word).replace("ৎ", "ত্")
    s = [c if c in CHILLU else fold_char(c) for c in word]
    out: list[tuple[str, str]] = []
    i, n = 0, len(s)
    while i < n:
        ch = s[i]
        if ch in CHILLU:
            out.append(("C", CHILLU[ch]))
            i += 1
            continue
        if ch in DEV_VOWEL_LETTER:
            if lang == "ben" and ch == "अ" and s[i + 1: i + 4] == [VIRAMA, "य", "ा"]:
                out.append(("V", "ae"))
                i += 4
                continue
            out.append(("V", DEV_VOWEL_LETTER[ch]))
            i += 1
            continue
        if ch == ANUSVARA:
            out.append(("C", "n"))
            i += 1
            continue
        if lang == "mal" and ch == "ऱ" and s[i + 1: i + 3] == [VIRAMA, "ऱ"]:  # റ്റ: Malayalam's alveolar /t/
            ch, s = "ट", s[: i] + ["ट"] + s[i + 3:]
            n = len(s)
            base = "t_alv"
        else:
            base = DEV_CONS.get(ch)
        if base is None:
            i += 1
            continue
        j = i + 1
        if j < n and s[j] == NUKTA_SIGN:
            base = NUKTA.get(ch, base)
            j += 1
        out.append(("C", base))
        if j < n and s[j] == VIRAMA:
            if lang == "ben" and s[j + 1: j + 3] == ["य", "ा"]:  # ya-phala + aa: /æ/
                out.append(("V", "ae"))
                i = j + 3
                continue
            if lang == "mal" and j == n - 1:  # samvruthokaram
                out.append(("V", "u_half"))
            i = j + 1
            continue
        if j < n and s[j] in DEV_MATRA:
            out.append(("V", DEV_MATRA[s[j]]))
            i = j + 1
            continue
        final = all(c not in DEV_CONS and c not in DEV_VOWEL_LETTER and c not in CHILLU for c in s[j:])
        if not (final and lang in INDO_ARYAN):
            out.append(("V", "a"))
        i = j
    return out


# --------------------------------------------------------------------------- alignment

_PLACE = {"p": "lab", "b": "lab", "ph": "lab", "bh": "lab", "m": "lab", "f": "lab", "v": "lab", "w": "lab",
          "t_alv": "cor", "d_alv": "cor", "t_retro": "cor", "d_retro": "cor", "th_retro": "cor", "dh_retro": "cor",
          "t_dent": "cor", "d_dent": "cor", "th_dent": "cor", "dh_dent": "cor", "th_fric": "cor", "dh_fric": "cor",
          "n": "cor", "n_retro": "cor", "s": "cor", "z": "cor", "sh": "pal", "sh_retro": "pal", "zh": "pal", "l": "cor",
          "l_retro": "cor", "r": "cor", "r_flap": "cor", "zh_tamil": "cor", "c": "pal", "ch": "pal", "j": "pal",
          "jh": "pal", "ny": "pal", "y": "pal", "k": "vel", "kh": "vel", "g": "vel", "gh": "vel", "ng": "vel", "q": "vel",
          "x": "vel", "gh_fric": "vel", "h": "glot"}


def _cost(a, b) -> float:
    if a[0] != b[0]:
        return 3.0
    if a[1] == b[1]:
        return 0.0
    if a[0] == "V":
        return 0.6
    return 0.5 if _PLACE.get(a[1]) == _PLACE.get(b[1]) else 1.4


def align(en: list, ind: list, gap: float = 1.0) -> list[tuple]:
    """Needleman-Wunsch alignment; returns [(en_phone|None, indic_phone|None)]."""
    n, m = len(en), len(ind)
    D = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        D[i][0] = i * gap
    for j in range(1, m + 1):
        D[0][j] = j * gap
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j - 1] + _cost(en[i - 1], ind[j - 1]), D[i - 1][j] + gap, D[i][j - 1] + gap)
    out, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and abs(D[i][j] - (D[i - 1][j - 1] + _cost(en[i - 1], ind[j - 1]))) < 1e-9:
            out.append((en[i - 1], ind[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and abs(D[i][j] - (D[i - 1][j] + gap)) < 1e-9:
            out.append((en[i - 1], None))
            i -= 1
        else:
            out.append((None, ind[j - 1]))
            j -= 1
    return out[::-1]


# --------------------------------------------------------------------------- profiles

FOCUS_CONS = ("t_alv", "d_alv", "v", "w", "f", "z", "th_fric", "dh_fric", "sh", "s", "r")
FOCUS_VOW = ("ae", "schwa", "o_open", "er", "ei", "ou")
_ALIGN_CACHE: dict = {}


def adaptation_profile(pairs: list[tuple[str, str]], lang: str, cmu: dict) -> dict:
    """Aggregate adaptation statistics for (English term, native spelling) pairs of one language."""
    cons = defaultdict(Counter)
    vow = defaultdict(Counter)
    ep = Counter()
    used = skipped = 0
    for term, word in pairs:
        if " " in term:
            continue
        ck = (term, word, lang)
        if ck not in _ALIGN_CACHE:  # bootstraps re-profile the same pairs many times
            e0, x0 = english_phones(term, cmu), indic_phones(word, lang)
            _ALIGN_CACHE[ck] = (e0, align(e0, x0)) if e0 and x0 else (None, None)
        e, al = _ALIGN_CACHE[ck]
        if not e:
            skipped += 1
            continue
        used += 1
        for a, b in al:
            if a and b and a[0] == b[0] == "C" and a[1] in FOCUS_CONS:
                cons[a[1]][b[1]] += 1
            if a and b and a[0] == b[0] == "V" and a[1] in FOCUS_VOW:
                vow[a[1]][b[1]] += 1
        # vowel insertion: an Indic vowel aligned to nothing, by position relative to English consonants
        e_types = [a[0] if a else None for a, _ in al]
        s_cluster = len(e) >= 2 and e[0] == ("C", "s") and e[1][0] == "C"
        for k, (a, b) in enumerate(al):
            if a is None and b is not None and b[0] == "V":
                prev_e = next((e_types[q] for q in range(k - 1, -1, -1) if e_types[q]), None)
                next_e = next((e_types[q] for q in range(k + 1, len(al)) if e_types[q]), None)
                if prev_e is None and next_e == "C":
                    if s_cluster:  # prothesis is defined (and its rate normalised) on s+C-initial words only
                        ep["prothesis"] += 1
                    else:
                        ep["initial_insert_other"] += 1
                elif next_e is None and prev_e == "C":
                    ep["final"] += 1
                elif prev_e == "C" and next_e == "C":
                    ep["anaptyxis"] += 1
        if e[-1][0] == "C":
            ep["en_final_consonant"] += 1
        if len(e) >= 2 and e[0] == ("C", "s") and e[1][0] == "C":
            ep["en_initial_sC"] += 1
        ep["en_internal_CC"] += sum(1 for p, q in zip(e, e[1:]) if p[0] == q[0] == "C")

    def dist(c: Counter, top=5):
        tot = sum(c.values())
        return {"n": tot, "top": [(k, round(v / tot, 3)) for k, v in c.most_common(top)]} if tot else {"n": 0, "top": []}

    rates = {"final_vowel_rate": ep["final"] / max(1, ep["en_final_consonant"]),
             "prothesis_rate": ep["prothesis"] / max(1, ep["en_initial_sC"]),
             "anaptyxis_per_cluster": ep["anaptyxis"] / max(1, ep["en_internal_CC"])}

    def share(c: Counter, keys) -> float:
        tot = sum(c.values())
        return sum(c[k] for k in keys) / tot if tot else float("nan")

    vector = {"retroflex_t_d": share(cons["t_alv"] + cons["d_alv"], ("t_retro", "d_retro", "th_retro", "dh_retro")),
              "v_as_bh_b": share(cons["v"], ("bh", "b")), "f_as_ph_p": share(cons["f"], ("ph", "p")),
              "z_as_j": share(cons["z"], ("j", "jh")), "th_as_aspirated": share(cons["th_fric"], ("th_dent", "th_retro")),
              "ae_as_ae": share(vow["ae"], ("ae",)), "ae_as_e_ai": share(vow["ae"], ("e", "ai")), **rates}
    return {"lang": lang, "n_pairs_used": used, "n_skipped": skipped,
            "consonants": {k: dist(v) for k, v in cons.items()}, "vowels": {k: dist(v) for k, v in vow.items()},
            "insertion_counts": dict(ep), "profile_vector": vector}


def family_separation(profiles: dict[str, dict]) -> dict:
    """Do adaptation profiles group by language family? Mean within- vs between-family distance of profile vectors."""
    import numpy as np

    langs = [l for l in profiles if profiles[l]["n_pairs_used"] >= 20]
    keys = sorted({k for l in langs for k in profiles[l]["profile_vector"]})
    X = np.array([[profiles[l]["profile_vector"].get(k, np.nan) for k in keys] for l in langs], float)
    col_mean = np.nanmean(X, 0)
    X = np.where(np.isfinite(X), X, col_mean)
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    fam = np.array([l in DRAVIDIAN for l in langs])
    n = len(langs)
    Dm = np.array([[float(np.linalg.norm(X[i] - X[j])) for j in range(n)] for i in range(n)])
    iu = np.triu_indices(n, 1)

    def gap(lab):
        same = lab[iu[0]] == lab[iu[1]]
        if same.all() or not same.any():
            return float("nan"), float("nan"), float("nan")
        w, b = Dm[iu][same].mean(), Dm[iu][~same].mean()
        return float(w), float(b), float(b - w)

    w, b, obs = gap(fam)
    # exact permutation test: every relabelling with the same family sizes
    from itertools import combinations

    k = int(fam.sum())
    null = []
    for c in combinations(range(n), k):
        lab = np.zeros(n, bool)
        lab[list(c)] = True
        null.append(gap(lab)[2])
    null = np.array(null)
    p = float(np.mean(null >= obs - 1e-12)) if np.isfinite(obs) else float("nan")
    return {"languages": langs, "mean_within_family": w, "mean_between_family": b, "between_minus_within": obs,
            "perm_p": p, "n_relabellings": int(len(null))}
