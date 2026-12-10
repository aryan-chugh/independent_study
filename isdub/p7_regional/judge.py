"""Independent prosody-only language judges for P7 (research direction in docs/RESEARCH_DIRECTIONS.md).

Problem with the earlier evidence: the transplant moves a clip toward a language *fingerprint*, and both
the specificity test and :class:`~isdub.p7_regional.metrics.NativenessClassifier` measure success with that
same fingerprint. That is circular: a transform can win by matching the statistics that define the score.

The judges here never see the fingerprint. Each is trained on natural speech from the FLEURS **train**
split. The fingerprints are built from the validation split, and transplants are evaluated on the test
split. All three use only F0 (in semitones relative to the clip's median, so voice pitch and gender are
removed), energy relative to the clip's peak, and timing. None sees spectral or timbre information.

* :class:`TokenJudge`: Rouas-style prosodic "words". Each syllable nucleus becomes a symbol for
  (F0 movement, energy movement, duration class), plus phrase-boundary symbols. A bag of uni-, bi- and
  tri-grams then feeds a logistic regression. It captures local sequential patterns, not the global
  statistics the transplant sets.
* :class:`FPCAJudge`: functional PCA of the time-normalised phrase F0 contours (Gubian et al.). Each
  clip's distribution of PC scores feeds a logistic regression. The phrase shapes are the same objects
  the fingerprint's template histogram is built from, so this judge is only *partly* independent. It is
  reported for interpretability: the PCs are curve shapes.
* :class:`CNNJudge`: a small dilated 1-D CNN over the frame sequence (F0, voicing, energy, ΔF0).
  It learns its own cues. This makes it the most independent of the three.

A judge is valid only if it identifies the language of natural held-out speakers above chance
(:func:`validate`). A transplant is judged by the change in the target-language posterior against a
resynthesis control, because every transformed clip passes through the same vocoder.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from .features import HOP_S, ClipProsody

FRAME_STRIDE = 2  # judges read every 2nd 5 ms analysis frame: a 10 ms grid


# --------------------------------------------------------------------------- representations


def frame_track(cp: ClipProsody) -> np.ndarray:
    """(T, 4) float32 per 10 ms: F0 (st re median / 6, 0 if unvoiced), voiced flag, energy, ΔF0 (st, clipped)."""
    st = cp.semitones()[::FRAME_STRIDE]
    e = np.asarray(cp.energy_db, float)[::FRAME_STRIDE]
    n = min(len(st), len(e))
    st, e = st[:n], e[:n]
    v = np.isfinite(st)
    stz = np.where(v, np.clip(np.nan_to_num(st), -12.0, 12.0), 0.0) / 6.0
    ref = np.percentile(e, 98) if n else 0.0
    en = (np.clip(e - ref, -40.0, 0.0) + 20.0) / 20.0
    d = np.zeros(n)
    if n > 1:
        both = v[1:] & v[:-1]
        d[1:][both] = np.clip(np.diff(np.nan_to_num(st))[both], -2.0, 2.0)
    return np.stack([stz, v.astype(float), en, d], 1).astype(np.float32)


def _local_st(st: np.ndarray, i: int, r: int = 4) -> float:
    w = st[max(0, i - r): i + r + 1]
    w = w[np.isfinite(w)]
    return float(np.median(w)) if len(w) else float("nan")


def prosodic_tokens(cp: ClipProsody, f0_step: float = 1.0, e_step: float = 3.0) -> list[str]:
    """One symbol per syllable nucleus, ``<f0 move><energy move><duration class>``, and pause symbols.

    F0 move: u/d/l (up, down or level by more than ``f0_step`` st since the previous nucleus), x when
    unmeasurable. Energy move: U/D/L at ``e_step`` dB. Duration: the interval to the next nucleus against
    the phrase median, S(hort) < 0.8 <= M <= 1.25 < G; F for the phrase-final nucleus. A phrase ends with
    ``#p`` (pause < 0.3 s), ``#P`` (longer) or ``#E`` (end of clip).
    """
    st = cp.semitones()
    e = np.asarray(cp.energy_db, float)
    nuclei = np.asarray(cp.nuclei, int)
    out: list[str] = []
    for k, (a, b) in enumerate(cp.phrases):
        nuc = nuclei[(nuclei >= a) & (nuclei < b)]
        if len(nuc) == 0:
            continue
        gaps = np.diff(nuc).astype(float)
        med = float(np.median(gaps)) if len(gaps) else 1.0
        pf = pe = None
        for j, n in enumerate(nuc):
            f = _local_st(st, int(n))
            en = float(e[min(int(n), len(e) - 1)])
            if pf is None or not (np.isfinite(f) and np.isfinite(pf)):
                fm = "x" if not np.isfinite(f) else "l"
            else:
                fm = "u" if f - pf > f0_step else "d" if f - pf < -f0_step else "l"
            em = "L" if pe is None else "U" if en - pe > e_step else "D" if en - pe < -e_step else "L"
            if j == len(nuc) - 1:
                dc = "F"
            else:
                r = gaps[j] / max(med, 1e-6)
                dc = "S" if r < 0.8 else "G" if r > 1.25 else "M"
            out.append(fm + em + dc)
            pf = f if np.isfinite(f) else pf
            pe = en
        if k + 1 < len(cp.phrases):
            pause = (cp.phrases[k + 1][0] - b) * HOP_S
            out.append("#p" if pause < 0.3 else "#P")
        else:
            out.append("#E")
    return out


def token_ngrams(tokens: list[str], n_max: int = 3) -> dict[str, float]:
    """Relative frequencies of 1..n_max-grams (so clip length does not matter)."""
    c: Counter = Counter()
    for n in range(1, n_max + 1):
        for i in range(len(tokens) - n + 1):
            c[" ".join(tokens[i: i + n])] += 1
    tot = max(1, len(tokens))
    return {k: v / tot for k, v in c.items()}


# --------------------------------------------------------------------------- judges


class _SkJudge:
    name = "base"
    languages: list[str]

    def _pipe(self):
        raise NotImplementedError

    def _X(self, cps):
        raise NotImplementedError

    def fit(self, cps: list[ClipProsody], langs: list[str]) -> "_SkJudge":
        self.languages = sorted(set(langs))
        self.model = self._fit_model(self._X(cps, fit=True), np.asarray(langs))
        return self

    def _fit_model(self, X, y):
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(C=self.C, max_iter=4000, class_weight="balanced").fit(X, y)

    def posteriors(self, cps: list[ClipProsody]) -> list[dict[str, float]]:
        P = self.model.predict_proba(self._X(cps))
        return [dict(zip(self.model.classes_, p.tolist())) for p in P]


class TokenJudge(_SkJudge):
    name = "tokens"

    def __init__(self, n_max: int = 3, C: float = 1.0, min_df: int = 3):
        self.n_max, self.C, self.min_df = n_max, C, min_df

    def _X(self, cps, fit: bool = False):
        from sklearn.feature_extraction import DictVectorizer
        from sklearn.feature_extraction.text import TfidfTransformer

        dicts = [token_ngrams(prosodic_tokens(cp), self.n_max) for cp in cps]
        if fit:
            df = Counter(k for d in dicts for k in d)
            self.vocab = {k for k, v in df.items() if v >= self.min_df}
            self.vec = DictVectorizer().fit([{k: 1.0 for k in self.vocab}])
            self.tfidf = TfidfTransformer(sublinear_tf=True).fit(self.vec.transform(
                [{k: v for k, v in d.items() if k in self.vocab} for d in dicts]))
        X = self.vec.transform([{k: v for k, v in d.items() if k in self.vocab} for d in dicts])
        return self.tfidf.transform(X)


class FPCAJudge(_SkJudge):
    """Functional PCA of phrase contours (discretised curves, so FPCA = PCA on the resampled points)."""

    name = "fpca"

    def __init__(self, n_pc: int = 6, C: float = 0.5):
        self.n_pc, self.C = n_pc, C

    @staticmethod
    def _shapes(cp):
        return [np.asarray(s, float) for s in cp.phrase_shapes if s is not None and np.all(np.isfinite(s))]

    def _X(self, cps, fit: bool = False):
        if fit:
            allS = np.vstack([s for cp in cps for s in self._shapes(cp)])
            self.mean_ = allS.mean(0)
            _, sv, vt = np.linalg.svd(allS - self.mean_, full_matrices=False)
            self.components_ = vt[: self.n_pc]
            self.explained_ = (sv[: self.n_pc] ** 2 / np.sum(sv ** 2)).tolist()
        rows = []
        for cp in cps:
            S = self._shapes(cp)
            if not S:
                rows.append(np.full(2 * self.n_pc + 1, np.nan))
                continue
            sc = (np.vstack(S) - self.mean_) @ self.components_.T
            rows.append(np.concatenate([sc.mean(0), sc.std(0) if len(S) > 1 else np.zeros(self.n_pc), [len(S)]]))
        X = np.vstack(rows)
        if fit:
            self.fill_ = np.nanmedian(X, 0)
            self.mu_, self.sd_ = np.nanmean(X, 0), np.nanstd(X, 0) + 1e-6
        X = np.where(np.isfinite(X), X, self.fill_)
        return (X - self.mu_) / self.sd_

    def language_means(self, cps, langs) -> dict[str, list[float]]:
        """Mean PC scores per language (interpretation: which contour modes separate the languages)."""
        out = {}
        for l in sorted(set(langs)):
            S = [s for cp, lg in zip(cps, langs) if lg == l for s in self._shapes(cp)]
            if S:
                out[l] = ((np.vstack(S) - self.mean_) @ self.components_.T).mean(0).round(3).tolist()
        return out


class CNNJudge:
    """Dilated 1-D CNN over :func:`frame_track` sequences; masked mean+max pooling over speech frames."""

    name = "cnn"

    def __init__(self, epochs: int = 30, crop: int = 400, batch: int = 64, lr: float = 2e-3, seed: int = 0,
                 channels: int = 64):
        self.epochs, self.crop, self.batch, self.lr, self.seed, self.channels = epochs, crop, batch, lr, seed, channels

    def _net(self, n_out: int):
        import torch.nn as nn

        c = self.channels

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                layers, cin = [], 4
                for d in (1, 2, 4, 8):
                    layers += [nn.Conv1d(cin, c, 5, padding=2 * d, dilation=d), nn.BatchNorm1d(c), nn.ReLU()]
                    cin = c
                self.body = nn.Sequential(*layers)
                self.drop = nn.Dropout(0.3)
                self.head = nn.Linear(2 * c, n_out)

            def forward(self, x, mask):  # x (B, 4, T), mask (B, T) float
                import torch

                h = self.body(x)
                m = mask.unsqueeze(1)
                mean = (h * m).sum(-1) / m.sum(-1).clamp(min=1.0)
                mx = (h + (m - 1.0) * 1e4).max(-1).values
                return self.head(self.drop(torch.cat([mean, mx], 1)))

        return Net()

    def __getstate__(self):  # the network class is local to _net, so pickle its weights, not the module
        st = dict(self.__dict__)
        net = st.pop("net", None)
        if net is not None:
            st["_net_state"] = {k: v.cpu() for k, v in net.state_dict().items()}
        return st

    def __setstate__(self, st):
        state = st.pop("_net_state", None)
        self.__dict__.update(st)
        if state is not None:
            self.net = self._net(len(self.languages))
            self.net.load_state_dict(state)
            self.net.eval()

    @staticmethod
    def _speech_mask(tr: np.ndarray) -> np.ndarray:
        return (tr[:, 2] > 0.0).astype(np.float32)  # energy within 20 dB of the clip peak

    def fit(self, cps: list[ClipProsody], langs: list[str]) -> "CNNJudge":
        import os

        import torch

        if os.environ.get("ISDUB_TORCH_THREADS"):
            torch.set_num_threads(int(os.environ["ISDUB_TORCH_THREADS"]))
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.languages = sorted(set(langs))
        y = np.array([self.languages.index(l) for l in langs])
        tracks = [frame_track(cp) for cp in cps]
        self.net = self._net(len(self.languages))
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, self.lr, total_steps=self.epochs * int(np.ceil(len(y) / self.batch)))
        counts = np.bincount(y, minlength=len(self.languages)).astype(float)
        wt = torch.tensor(counts.sum() / (len(counts) * np.maximum(counts, 1)), dtype=torch.float32)
        lossf = torch.nn.CrossEntropyLoss(weight=wt)
        self.net.train()
        for _ in range(self.epochs):
            order = rng.permutation(len(y))
            for s in range(0, len(order), self.batch):
                idx = order[s: s + self.batch]
                X = np.zeros((len(idx), 4, self.crop), np.float32)
                M = np.zeros((len(idx), self.crop), np.float32)
                for r, i in enumerate(idx):
                    t = tracks[i]
                    a = int(rng.integers(0, max(1, len(t) - self.crop + 1)))
                    seg = t[a: a + self.crop]
                    X[r, :, : len(seg)] = seg.T
                    M[r, : len(seg)] = self._speech_mask(seg)
                logits = self.net(torch.from_numpy(X), torch.from_numpy(M))
                loss = lossf(logits, torch.from_numpy(y[idx]))
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
        self.net.eval()
        return self

    def posteriors(self, cps: list[ClipProsody]) -> list[dict[str, float]]:
        import torch

        out = []
        with torch.no_grad():
            for cp in cps:
                t = frame_track(cp)
                if len(t) < 8:
                    out.append({l: 1.0 / len(self.languages) for l in self.languages})
                    continue
                x = torch.from_numpy(t.T[None].copy())
                m = torch.from_numpy(self._speech_mask(t)[None])
                p = torch.softmax(self.net(x, m), -1)[0].numpy()
                out.append(dict(zip(self.languages, p.tolist())))
        return out


JUDGES = {"tokens": TokenJudge, "fpca": FPCAJudge, "cnn": CNNJudge}


def fit_judges(cps: list[ClipProsody], langs: list[str], which=("tokens", "fpca", "cnn"), **kw) -> dict:
    return {name: JUDGES[name](**kw.get(name, {})).fit(cps, langs) for name in which}


# --------------------------------------------------------------------------- validity


@dataclass
class JudgeValidity:
    judge: str
    accuracy: float
    chance: float
    macro_f1: float
    per_language_recall: dict
    confusion: list
    n: int

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def validate(judge, cps: list[ClipProsody], langs: list[str]) -> JudgeValidity:
    """Language identification on natural speech from speakers the judge never heard."""
    from sklearn.metrics import f1_score

    post = judge.posteriors(cps)
    pred = np.array([max(p, key=p.get) for p in post])
    y = np.asarray(langs)
    L = sorted(set(y) | set(judge.languages))
    conf = np.zeros((len(L), len(L)), int)
    for t, p in zip(y, pred):
        conf[L.index(t), L.index(p)] += 1
    rec = {l: float(conf[i, i] / max(conf[i].sum(), 1)) for i, l in enumerate(L) if conf[i].sum()}
    chance = float(np.bincount([L.index(v) for v in y]).max() / len(y))
    return JudgeValidity(judge.name, float((pred == y).mean()), chance, float(f1_score(y, pred, average="macro")),
                         rec, conf.tolist(), len(y))


# --------------------------------------------------------------------------- judged specificity


def paired_gain(a, b) -> dict:
    """Mean of a - b with a bootstrap CI and a one-sided Wilcoxon p (H1: a > b)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[np.isfinite(d)]
    out = {"mean": float(d.mean()) if len(d) else float("nan"), "n": int(len(d)), "ci95": [float("nan")] * 2,
           "p_wilcoxon": float("nan")}
    if len(d) >= 2:
        rng = np.random.default_rng(0)
        bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
        out["ci95"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    if len(d) >= 6 and np.any(d != 0):
        from scipy.stats import wilcoxon

        out["p_wilcoxon"] = float(wilcoxon(d, alternative="greater", zero_method="wilcox").pvalue)
    return out


def judged_tables(rows: list[dict], judges: list[str]) -> dict:
    """Aggregate per-clip judge posteriors into the H7 tests.

    ``rows``: one per clip with ``lang`` and ``post[condition][judge] -> {language: p}`` for the conditions
    ``orig``, ``flat``, ``resynth``, ``matched``, ``generic`` and ``to:<lang>`` (transplant toward another
    language's profile).

    *Target* tests (clip of language X, posterior of X):
    matched vs resynth, matched vs generic, matched vs the mean over the other languages' transplants.
    *Steering* test: transplanting toward Y raises P(Y) relative to the resynth control, pooled over all
    X != Y. This asks whether the profile carries Y-ness that a judge recognises.
    """
    langs = sorted({r["lang"] for r in rows})
    out: dict = {}
    for j in judges:
        res: dict = {}
        for scope in langs + ["ALL"]:
            sel = [r for r in rows if scope == "ALL" or r["lang"] == scope]
            if not sel:
                continue

            def p(r, cond, lang=None):
                return r["post"].get(cond, {}).get(j, {}).get(lang or r["lang"], np.nan)

            m = [p(r, "matched") for r in sel]
            mm = [np.nanmean([p(r, c) for c in r["post"] if c.startswith("to:")]) for r in sel]
            res[scope] = {
                "mean_posterior": {c: float(np.nanmean([p(r, c) for r in sel])) for c in ("orig", "flat", "resynth", "matched", "generic")},
                "matched_vs_resynth": paired_gain(m, [p(r, "resynth") for r in sel]),
                "matched_vs_generic": paired_gain(m, [p(r, "generic") for r in sel]),
                "matched_vs_mismatched": paired_gain(m, mm),
            }
        steer_a, steer_b = [], []
        for r in rows:
            for c in r["post"]:
                if c.startswith("to:"):
                    yl = c[3:]
                    steer_a.append(r["post"][c].get(j, {}).get(yl, np.nan))
                    steer_b.append(r["post"].get("resynth", {}).get(j, {}).get(yl, np.nan))
        res["steering"] = paired_gain(steer_a, steer_b)
        for comp in ("matched_vs_resynth", "matched_vs_generic", "matched_vs_mismatched"):
            holm([res[l][comp] for l in langs if l in res])  # family = the per-language tests of one comparison
        out[j] = res
    return out


def holm(entries: list[dict], key: str = "p_wilcoxon") -> None:
    """Holm-Bonferroni over a family of tests; writes ``p_holm`` into each entry."""
    ps = [(e[key], i) for i, e in enumerate(entries) if np.isfinite(e.get(key, np.nan))]
    ps.sort()
    m, running = len(ps), 0.0
    for rank, (p, i) in enumerate(ps):
        running = max(running, min(1.0, (m - rank) * p))
        entries[i]["p_holm"] = running
    for e in entries:
        e.setdefault("p_holm", float("nan"))


FAMILIES = {"hi": "indo-aryan", "bn": "indo-aryan", "mr": "indo-aryan", "gu": "indo-aryan", "or": "indo-aryan",
            "pa": "indo-aryan", "as": "indo-aryan", "ta": "dravidian", "te": "dravidian", "kn": "dravidian",
            "ml": "dravidian"}


def family_confusion(validity: JudgeValidity, languages: list[str]) -> dict:
    """Share of errors that stay inside the language family (Reddy et al. 2013: within-family is the hard case).

    The baseline is the share expected if an error went to a uniformly random other language.
    """
    conf = np.asarray(validity.confusion)
    L = languages
    within = across = 0
    exp_w = []
    for i, a in enumerate(L):
        others = [b for b in L if b != a]
        if others:
            exp_w.append(sum(FAMILIES.get(b) == FAMILIES.get(a) for b in others) / len(others))
        for j, b in enumerate(L):
            if i != j:
                if FAMILIES.get(a) == FAMILIES.get(b):
                    within += conf[i, j]
                else:
                    across += conf[i, j]
    tot = within + across
    return {"errors": int(tot), "within_family_share": float(within / tot) if tot else float("nan"),
            "expected_if_random": float(np.mean(exp_w)) if exp_w else float("nan")}


def format_judged(tables: dict) -> str:
    def cell(e):
        lo, hi = e["ci95"]
        s = f"{e['mean']:+.3f} [{lo:+.3f}, {hi:+.3f}]" if np.isfinite(lo) else f"{e['mean']:+.3f}"
        s += f" p={e['p_wilcoxon']:.3g}" if np.isfinite(e["p_wilcoxon"]) else ""
        return s + (f" (Holm {e['p_holm']:.3g})" if np.isfinite(e.get("p_holm", np.nan)) else "")

    lines = []
    for j, res in tables.items():
        lines += [f"#### judge: {j}", "",
                  "| scope | n | P(orig) | P(flat) | P(resynth) | P(matched) | matched - resynth | matched - generic | matched - mismatched |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for scope, e in res.items():
            if scope == "steering":
                continue
            mp = e["mean_posterior"]
            lines.append(f"| {scope} | {e['matched_vs_resynth']['n']} | {mp['orig']:.3f} | {mp['flat']:.3f} | {mp['resynth']:.3f} | "
                         f"{mp['matched']:.3f} | {cell(e['matched_vs_resynth'])} | {cell(e['matched_vs_generic'])} | "
                         f"{cell(e['matched_vs_mismatched'])} |")
        lines += ["", f"Steering (transplant toward Y raises P(Y) vs resynth, all X != Y pairs): {cell(res['steering'])}", ""]
    return "\n".join(lines)
