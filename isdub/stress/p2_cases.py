"""P2 stress cases: inputs and MT behaviour designed to break each code-mixing path.

Two kinds of case:

* **policy cases** - hand-labelled sentences. ``keep`` lists the English spans a
  student knows in English (must survive in Latin script); ``translate`` lists
  English words used in their *everyday* sense that a good policy must not
  protect ("the tree near the bus stop"). Both are surfaces exactly as they
  appear in the source.
* **adversarial-MT cases** - the same sentences, translated by an MT that
  mangles placeholders the way real LLM translators do (drops, duplicates,
  reorders, re-brackets, transliterates them, echoes English back, wraps the
  answer in chat commentary). They test enforcement and Tier-4 detection.

Debate cases give the Path A personas pathological behaviour (a student who
never approves, malformed JSON, a translator that ignores feedback).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from isdub.p2_codemix.synthetic import fake_translate, synthetic_responder


@dataclass
class P2Case:
    name: str
    tags: list[str]
    sources: list[str]
    keep: list[list[str]]
    translate: list[list[str]] = field(default_factory=list)
    adversary: str = "none"          # AdversarialTranslator mode
    debate: str | None = None        # debate persona pathology (debate cases only)
    notes: str = ""

    def __post_init__(self):
        if not self.translate:
            self.translate = [[] for _ in self.sources]
        assert len(self.keep) == len(self.sources) == len(self.translate), self.name
        for s, k, t in zip(self.sources, self.keep, self.translate):
            for w in k + t:
                assert w in s, f"{self.name}: gold span {w!r} not in source"


# --------------------------------------------------------------------------- policy cases

ACRONYM = (
    ["We launch the kernel on the GPU using CUDA and then compute an FFT of the signal.",
     "NPTEL lectures explain how the CPU cache works."],
    [["kernel", "GPU", "CUDA", "FFT"], ["NPTEL", "CPU", "cache"]],
)
MORPHOLOGY = (
    ["The eigen-values of a symmetric matrix are real and its eigenvectors are orthogonal.",
     "The Fourier transform's output is complex, and the biases of the estimator are small.",
     "Bellman-Ford's algorithm handles negative edges, unlike Dijkstra's algorithm."],
    [["eigen-values", "matrix", "eigenvectors", "orthogonal"], ["Fourier transform", "biases", "estimator"],
     ["Bellman-Ford", "algorithm", "Dijkstra"]],
)
POLYSEMY_EVERYDAY = (
    ["My grandfather planted a tree near the bus stop.",
     "There is a lot of stress before exams, and the mean teacher gave us a moment to relax.",
     "Please stack the chairs and switch your phone to silent mode.",
     "Draw a graph of your daily expenses."],
    [[], [], [], []],
    [["tree", "bus"], ["stress", "mean", "moment", "teacher"], ["stack", "mode"], []],
)
POLYSEMY_TECHNICAL = (
    ["Insert the node into the binary tree and then push it on the stack.",
     "The bending moment and the shear stress are maximum at the support.",
     "The mean and the mode of the distribution are equal.",
     "The data bus connects the CPU to the memory."],
    [["node", "binary tree", "stack"], ["bending moment", "shear stress"], ["mean", "mode", "distribution"],
     ["data bus", "CPU", "memory"]],
)
NAMED = (
    ["PageRank ranks web pages, while Dijkstra finds shortest paths in a weighted graph."],
    [["PageRank", "Dijkstra", "shortest paths", "weighted graph"]],
)
CODE = (
    ["Call numpy.array on the list and store the result in x_i.",
     "Merge sort runs in O(n log n) time in the worst case.",
     "Check `torch.cuda.is_available()` before you move the tensor to the device."],
    [["numpy.array", "x_i"], ["Merge sort", "O(n log n)"], ["`torch.cuda.is_available()`", "tensor"]],
)
UNITS = (
    ["The beam carries 5 kN/m over a span of 3.14 m, and the strain is about 10^-3."],
    [["beam", "kN/m", "10^-3", "strain"]],
)
ACCENTED = (
    ["Schrödinger's equation and the Fréchet derivative both appear in Poincaré's work."],
    [["Schrödinger", "Fréchet derivative", "Poincaré"]],
)
HINDI_INPUT = (
    ["यह matrix का determinant है।", "अब हम gradient descent को apply करेंगे और loss कम होगा।"],
    [["matrix", "determinant"], ["gradient descent"]],
)
LONG = (
    ["In today's lecture we will first revise how a convolutional neural network applies a kernel across "
     "the input image, then we will see why the stride and the padding change the size of the feature map, "
     "after that we will derive the gradient of the loss with respect to every weight using backpropagation, "
     "and finally we will discuss how batch normalization and dropout reduce overfitting when the training "
     "data is small and the model has many parameters."],
    [["convolutional neural network", "kernel", "stride", "padding", "feature map", "gradient", "loss",
      "backpropagation", "batch normalization", "dropout", "overfitting"]],
)
EMPTY = (["", "   "], [[], []])


def policy_cases() -> list[P2Case]:
    def c(name, tags, data, notes=""):
        src, keep, *rest = data
        return P2Case(name, tags, list(src), [list(k) for k in keep], [list(t) for t in rest[0]] if rest else [],
                      notes=notes)

    return [
        c("acronyms", ["policy", "acronym"], ACRONYM),
        c("morphology", ["policy", "plural", "possessive", "hyphen"], MORPHOLOGY),
        c("polysemy-everyday", ["policy", "polysemy", "over-retention"], POLYSEMY_EVERYDAY,
          "everyday senses: nothing should be kept"),
        c("polysemy-technical", ["policy", "polysemy"], POLYSEMY_TECHNICAL),
        c("named-algorithms", ["policy", "proper-noun"], NAMED),
        c("code-identifiers", ["policy", "code"], CODE),
        c("units-numbers", ["policy", "units", "numbers"], UNITS),
        c("accented-latin", ["policy", "unicode"], ACCENTED),
        c("hindi-input", ["policy", "hinglish"], HINDI_INPUT, "already code-mixed: keep Latin, never keep Hindi"),
        c("long-sentence", ["policy", "long"], LONG),
        c("empty-input", ["policy", "empty"], EMPTY),
    ]


# --------------------------------------------------------------------------- adversarial MT

ADVERSARIES = {
    "drop": "drops the first placeholder",
    "flaky-drop": "drops the first placeholder on the first attempt only",
    "dup": "repeats the first placeholder",
    "reorder": "reverses placeholder order",
    "ascii-brackets": "⟦T1⟧ -> [T1]",
    "spaced": "⟦T1⟧ -> ⟦T 1⟧",
    "bare": "⟦T1⟧ -> T1",
    "angle": "⟦T1⟧ -> <T1>",
    "fullwidth": "⟦T1⟧ -> ⟦T１⟧",
    "translit": "⟦T1⟧ -> टी1",
    "echo": "returns the input unchanged (English)",
    "commentary": "wraps the answer in chat commentary",
}
_SENT = re.compile(r"⟦T(\d+)⟧")
_FW = str.maketrans("0123456789", "０１２３４５６７８９")


class AdversarialTranslator:
    """Wraps an MT (default: the offline fake) and misbehaves in one specific way."""

    def __init__(self, mode: str, base=None):
        if mode != "none" and mode not in ADVERSARIES:
            raise ValueError(mode)
        self.mode, self.base = mode, base
        self.name = f"adversarial[{mode}]"
        self.calls = 0
        self._masked_calls = 0

    def _base(self, text, src, tgt, mode, keep_terms, extra):
        if self.base is None:
            return fake_translate(text, keep_terms, strict=False) if keep_terms else fake_translate(text)
        from isdub.p2_codemix.constrained import _call

        return _call(self.base, text, tgt=tgt, mode=mode, keep_terms=keep_terms, extra=extra)

    def translate(self, text, *, src="en", tgt="hi", mode="code-mixed", keep_terms=None, extra=None):
        self.calls += 1
        if self.mode == "echo":
            return text
        out = self._base(text, src, tgt, mode, keep_terms, extra)
        if self.mode == "commentary":
            return f"Here is the translation:\n{out}\nNote: technical terms are kept in English."
        if not _SENT.search(out):
            return out
        self._masked_calls += 1
        m = self.mode
        if m == "drop" or (m == "flaky-drop" and self._masked_calls == 1):
            return _SENT.sub("", out, count=1)
        if m == "dup":
            first = _SENT.search(out).group(0)
            return out.replace(first, f"{first} {first}", 1)
        if m == "reorder":
            toks = _SENT.findall(out)[::-1]
            it = iter(toks)
            return _SENT.sub(lambda _: f"⟦T{next(it)}⟧", out)
        repl = {"ascii-brackets": r"[T\1]", "spaced": r"⟦T \1⟧", "bare": r"T\1", "angle": r"<T\1>",
                "translit": r"टी\1"}.get(m)
        if repl:
            return _SENT.sub(repl, out)
        if m == "fullwidth":
            return _SENT.sub(lambda g: "⟦T" + g.group(1).translate(_FW) + "⟧", out)
        return out


def adversarial_cases() -> list[P2Case]:
    src = ACRONYM[0] + MORPHOLOGY[0][:2] + CODE[0][:1]
    keep = ACRONYM[1] + MORPHOLOGY[1][:2] + CODE[1][:1]
    return [P2Case(f"mt-{m}", ["adversarial-mt", m], list(src), [list(k) for k in keep], adversary=m, notes=d)
            for m, d in ADVERSARIES.items()]


# --------------------------------------------------------------------------- debate pathologies

DEBATE_PATHOLOGIES = {
    "never-approves": "student always disapproves with fresh complaints",
    "malformed-json": "student replies with prose, never JSON",
    "string-fields": "student returns comma strings instead of lists",
    "ignores-feedback": "translator returns the same draft on every revision",
    "empty-revision": "translator returns an empty revision",
}


def debate_responder(kind: str):
    """A ScriptedLLM responder that wraps the synthetic personas with one pathology."""
    state = {"n": 0}

    def respond(prompt: str, system: str | None) -> str:
        sys_l = (system or "").lower()
        student = "first-year undergraduate" in sys_l
        if student:
            state["n"] += 1
            if kind == "never-approves":
                return json.dumps({"approve": False, "hard_words": [f"word{state['n']}"], "too_english": [],
                                   "comment": "still hard"})
            if kind == "malformed-json":
                return "I think it is mostly fine but a few words are hard."
            if kind == "string-fields":
                d = json.loads(synthetic_responder(prompt, system))
                return json.dumps({"approve": "false" if d["hard_words"] else "true",
                                   "hard_words": ", ".join(d["hard_words"]), "too_english": None,
                                   "comment": d["comment"]}, ensure_ascii=False)
        if "Student feedback" in prompt:
            if kind == "ignores-feedback":
                return prompt.split("Previous translation:\n", 1)[1].split("\n\n", 1)[0]
            if kind == "empty-revision":
                return ""
        return synthetic_responder(prompt, system)

    return respond


def debate_cases() -> list[P2Case]:
    src = ACRONYM[0] + MORPHOLOGY[0][:1]
    keep = ACRONYM[1] + MORPHOLOGY[1][:1]
    return [P2Case(f"debate-{k}", ["debate", k], list(src), [list(x) for x in keep], debate=k, notes=d)
            for k, d in DEBATE_PATHOLOGIES.items()]


def all_cases(quick: bool = False) -> list[P2Case]:
    cases = policy_cases() + adversarial_cases() + debate_cases()
    if quick:
        keepn = {"acronyms", "polysemy-everyday", "code-identifiers", "hindi-input", "empty-input", "mt-drop",
                 "mt-bare", "mt-echo", "mt-dup", "debate-never-approves", "debate-malformed-json"}
        cases = [c for c in cases if c.name in keepn]
    return cases


# --------------------------------------------------------------------------- scoring

_DEVA = re.compile(r"[ऀ-ॣ०-ॿ]")  # Devanagari letters and signs, not the danda (।, ॥)


def collapse(s: str) -> str:
    """Case-, space- and punctuation-free form: the oracle's notion of "the same surface"."""
    return re.sub(r"[\W_]+", "", s.lower())


def _spans(src: str, surface: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in re.finditer(re.escape(surface), src)]


def policy_scores(case: P2Case, keep_lists: list[list[str]]) -> dict:
    """Did the keep-list protect gold spans, and leave everyday-sense words alone? MT-independent."""
    from isdub.p2_codemix.terms import TermMatcher, code_spans

    hit = tot = fk = ftot = non_latin = 0
    for src, gold, trans, keep in zip(case.sources, case.keep, case.translate, keep_lists):
        prot = [(m.start, m.end) for m in TermMatcher(keep).find(src)] if keep else []
        prot += code_spans(src)  # protected by the enforcement layer whatever the policy
        non_latin += sum(bool(_DEVA.search(k)) for k in keep)

        def covered(a, b):
            # Every letter/digit of the gold span must be inside some protected span:
            # protecting "derivative" does not protect "Fréchet derivative".
            return all(any(s <= i < e for s, e in prot) for i in range(a, b) if src[i].isalnum())

        for g in gold:
            tot += 1
            hit += any(covered(a, b) for a, b in _spans(src, g))
        for t in trans:
            for a, b in _spans(src, t)[:1]:
                ftot += 1
                fk += covered(a, b)
    return {"policy_recall": round(hit / tot, 3) if tot else 1.0,
            "policy_false_keep": round(fk / ftot, 3) if ftot else 0.0,
            "non_latin_keeps": non_latin,
            "mean_keep_terms": round(sum(map(len, keep_lists)) / max(1, len(keep_lists)), 2)}


def truth_problems(src: str, out: str, gold: list[str]) -> list[str]:
    """Oracle view of what is wrong with one output (independent of the code under test)."""
    if not src.strip():
        return ["nonempty-output"] if out.strip() else []
    probs = []
    co, cs = collapse(out), collapse(src)
    for g in gold:
        cg = collapse(g)
        if cg not in co:
            probs.append(f"missing:{g}")
        elif co.count(cg) > cs.count(cg):
            probs.append(f"duplicated:{g}")
    if not _DEVA.search(out):
        rest = src
        for g in sorted(gold, key=len, reverse=True):
            rest = rest.replace(g, " ")
        # Two or more ordinary words left in English with no Hindi at all: an English dub.
        if len(re.findall(r"[A-Za-zÀ-ÖØ-öø-ɏ]{2,}", rest)) >= 2:
            probs.append("untranslated")
    return probs


def protected_surfaces(src: str, keep: list[str]) -> list[str]:
    """Surfaces a constrained translation promised to preserve: keep-term matches plus code spans."""
    from isdub.p2_codemix.terms import TermMatcher, code_spans

    out = [m.surface for m in TermMatcher(keep).find(src)] if keep else []
    return out + [src[a:b] for a, b in code_spans(src)]


def output_scores(case: P2Case, outputs: list[str], results=None) -> dict:
    from isdub.p2_codemix.metrics import cmi

    hit = tot = nums_ok = nums_tot = 0
    bad = flagged = tp = 0
    for i, (src, gold, out) in enumerate(zip(case.sources, case.keep, outputs)):
        co = collapse(out)
        for g in gold:
            tot += 1
            hit += collapse(g) in co
        for n in re.findall(r"\d+(?:\.\d+)?", src):
            nums_tot += 1
            nums_ok += n in out
        if results is not None:
            r = results[i]
            # Tier-4 can only vouch for what this path protected; policy misses are scored separately.
            truth = bool(truth_problems(src, out, protected_surfaces(src, r.keep_terms)))
            flag = bool(r.missing_terms or r.untranslated)
            bad += truth
            flagged += flag
            tp += truth and flag
    m = {"out_term_recall": round(hit / tot, 3) if tot else 1.0,
         "numbers_preserved": round(nums_ok / nums_tot, 3) if nums_tot else 1.0,
         "cmi": round(sum(cmi(o) for o in outputs) / max(1, len(outputs)), 2),
         "empty_outputs": sum(1 for s, o in zip(case.sources, outputs) if s.strip() and not o.strip()),
         "bad_outputs": sum(bool(truth_problems(s, o, g)) for s, o, g in zip(case.sources, outputs, case.keep))}
    if results is not None:
        m["flag_precision"] = round(tp / flagged, 3) if flagged else 1.0
        m["flag_recall"] = round(tp / bad, 3) if bad else 1.0
        tot_s = sum(r.sentinel_total for r in results)
        ok_s = sum(r.sentinel_total for r in results if not r.fell_back)
        m.update({"sentinel_recovery": round(ok_s / tot_s, 3) if tot_s else 1.0,
                  "sentinels_repaired": sum(r.sentinel_repaired for r in results),
                  "fallbacks": sum(r.fell_back for r in results),
                  "retries": sum(r.retries for r in results),
                  "untranslated_flagged": sum(r.untranslated for r in results)})
    return m
