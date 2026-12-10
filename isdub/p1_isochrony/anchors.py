"""P1 research question: does a lecture dub need line-level isochrony, or only *referential* synchrony?

Film dubbing fits every line into its source slot because lips are visible. In a lecture the lips are small or
absent. What a learner needs is that the voice talks about a thing while that thing is on screen: the slide
it refers to, the formula being written, the spot the pointer marks. This module states both requirements as
constraints on one lecture-wide timeline and solves for the least video manipulation that meets them.

Timeline model
--------------
* The output video is the source video plus **holds** (repeated frames), placed on a grid of source times
  ``p_j``. ``W(t) = t + sum_{p_j <= t} h_j`` maps source time to output time.
* Dubbed line ``i`` starts at output time ``o_i`` and lasts ``l_i``, between ``d_i / max_rate`` and its
  natural length ``d_i``. Lines do not overlap.
* A **window** constraint says that a fraction ``phi`` of line ``i`` (0 = start, 1 = end) must fall inside
  ``[W(a) - tau, W(b) + tau]``.
  - Isochrony is a window per line around its own source slot.
  - Referential synchrony uses the *visual state* that each line belongs to: the slide interval or
    writing state from :func:`isdub.p5_onscreen.keyframes.detect_slides`. It adds point windows at
    deictic words ("this", "here") that coincide with pointer motion.
* Objective: hold seconds weighted by how visible a freeze is (motion energy), plus a cost on speed-up.
  It is a linear program (HiGHS), so the optimum is global, not greedy.

The ladder (:mod:`.ladder`) is the per-line greedy special case of the isochrony condition.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

DEICTIC = {"this", "these", "here", "that", "those", "there", "see", "look", "now", "such"}

# The P1 operating point, shared by the study (experiments/p1_anchors.py) and every consumer (the demo):
MAX_RATE = 1.10               # at most 10% faster speech (the BTP baseline plan_timing allowed 1.15)
TAU = 0.5                     # a line may spill 0.5 s past the visual state it belongs to
SPEED_FIRST_RATE_COST = 0.05  # "speed-first": speed-up is spent before any hold (default cost 1.0 never uses it)


@dataclass
class Window:
    line: int
    a: float            # source time (s)
    b: float
    phi_lo: float = 0.0  # this fraction of the line must be >= W(a) - tau
    phi_hi: float = 1.0  # and this fraction <= W(b) + tau
    kind: str = "line"


@dataclass
class Problem:
    starts: list[float]
    ends: list[float]
    dubs: list[float]
    total_s: float
    windows: list[Window]
    hold_grid: np.ndarray            # source times where holds may be inserted
    hold_cost: np.ndarray            # cost per held second at each grid point
    max_rate: float = MAX_RATE
    rate_cost: float = 1.0           # cost per second removed by speaking faster
    tau: float = 0.0
    max_hold: float = 3.0            # per grid point (s)
    min_gap: float = 0.05
    max_drift: float | None = None   # |o_i - W(s_i)| bound, if any
    drift_cost: float = 0.01         # per second of |o_i - W(s_i)|: picks the least-drift optimum, too small to buy holds


@dataclass
class Solution:
    status: str
    starts_out: np.ndarray = field(default_factory=lambda: np.zeros(0))
    lengths: np.ndarray = field(default_factory=lambda: np.zeros(0))
    holds: np.ndarray = field(default_factory=lambda: np.zeros(0))
    objective: float = float("nan")

    def summary(self, prob: Problem) -> dict:
        if self.status != "optimal":
            return {"status": self.status}
        H = float(self.holds.sum())
        W = lambda t: t + float(self.holds[prob.hold_grid <= t].sum())  # noqa: E731
        drift = np.array([o - W(s) for o, s in zip(self.starts_out, prob.starts)])
        removed = np.array(prob.dubs) - self.lengths
        speed = np.array(prob.dubs) / np.maximum(self.lengths, 1e-6)
        return {"status": "optimal", "video_hold_s": round(H, 2), "video_pct_runtime": round(100 * H / prob.total_s, 2),
                "n_holds": int((self.holds > 0.01).sum()), "rate_removed_s": round(float(removed.sum()), 2),
                "max_speed": round(float(speed.max()) if len(speed) else 1.0, 3),
                "mean_abs_drift_s": round(float(np.abs(drift).mean()), 2) if len(drift) else 0.0,
                "max_abs_drift_s": round(float(np.abs(drift).max()), 2) if len(drift) else 0.0,
                "runtime_out_s": round(prob.total_s + H, 1)}


def solve(prob: Problem) -> Solution:
    """Minimise weighted holds + speed-up subject to order, non-overlap and windows (scipy HiGHS LP)."""
    from scipy.optimize import linprog
    from scipy.sparse import lil_matrix

    n, m = len(prob.starts), len(prob.hold_grid)
    if n == 0:
        return Solution("optimal", np.zeros(0), np.zeros(0), np.zeros(m), 0.0)
    nv = 3 * n + m
    O = lambda i: i  # noqa: E731
    L = lambda i: n + i  # noqa: E731
    Hj = lambda j: 2 * n + j  # noqa: E731
    U = lambda i: 2 * n + m + i  # noqa: E731  (|drift| of line i)
    c = np.zeros(nv)
    c[n: 2 * n] = -prob.rate_cost              # longer lines are cheaper (less speed-up)
    c[2 * n: 2 * n + m] = prob.hold_cost
    c[2 * n + m:] = prob.drift_cost
    rows, rhs = [], []

    def add(coefs: dict[int, float], b: float):  # sum coefs * x <= b
        rows.append(coefs)
        rhs.append(b)

    def W_terms(t: float, sign: float) -> dict[int, float]:
        return {Hj(j): sign for j in np.where(prob.hold_grid <= t)[0]}

    order = np.argsort(prob.starts)
    for k in range(len(order) - 1):            # o_i + l_i + gap <= o_next
        i, nx = order[k], order[k + 1]
        add({O(i): 1.0, L(i): 1.0, O(nx): -1.0}, -prob.min_gap)
    for w in prob.windows:
        # o + phi_lo*l >= W(a) - tau   ->  -o - phi_lo*l + sum_{p<=a} h <= tau - a
        co = {O(w.line): -1.0, L(w.line): -w.phi_lo}
        for kk, v in W_terms(w.a, 1.0).items():
            co[kk] = co.get(kk, 0.0) + v
        add(co, prob.tau - w.a)
        # o + phi_hi*l <= W(b) + tau    ->  o + phi_hi*l - sum_{p<=b} h <= b + tau
        co = {O(w.line): 1.0, L(w.line): w.phi_hi}
        for kk, v in W_terms(w.b, -1.0).items():
            co[kk] = co.get(kk, 0.0) + v
        add(co, w.b + prob.tau)
    for i in range(n):  # u_i >= +-(o_i - W(s_i))
        add({O(i): 1.0, U(i): -1.0, **W_terms(prob.starts[i], -1.0)}, prob.starts[i])
        add({O(i): -1.0, U(i): -1.0, **W_terms(prob.starts[i], 1.0)}, -prob.starts[i])
    if prob.max_drift is not None:
        for i in range(n):
            co = {O(i): 1.0, **W_terms(prob.starts[i], -1.0)}
            add(co, prob.starts[i] + prob.max_drift)
            co = {O(i): -1.0, **W_terms(prob.starts[i], 1.0)}
            add(co, prob.max_drift - prob.starts[i])
    A = lil_matrix((len(rows), nv))
    for r, co in enumerate(rows):
        for k, v in co.items():
            A[r, k] = v
    bounds = ([(0.0, None)] * n + [(d / prob.max_rate, d) for d in prob.dubs] + [(0.0, prob.max_hold)] * m
              + [(0.0, None)] * n)
    res = linprog(c, A_ub=A.tocsr(), b_ub=np.array(rhs), bounds=bounds, method="highs")
    if res.status != 0:
        return Solution({2: "infeasible", 3: "unbounded"}.get(res.status, f"failed({res.status})"))
    x = res.x
    return Solution("optimal", x[:n], x[n: 2 * n], x[2 * n: 2 * n + m], float(res.fun + prob.rate_cost * sum(prob.dubs)))


# --------------------------------------------------------------------------- windows


def isochrony_windows(starts, ends, max_lead: float = 0.3) -> list[Window]:
    """Each line inside its own source slot, which may extend into the silence before the next line (as the ladder)."""
    order = np.argsort(starts)
    out = []
    for k, i in enumerate(order):
        nxt = starts[order[k + 1]] if k + 1 < len(order) else ends[i] + 1.0
        out.append(Window(int(i), max(0.0, starts[i] - max_lead), max(ends[i], nxt), kind="slot"))
    return out


def state_windows(starts, ends, states: list[tuple[float, float]]) -> list[Window]:
    """Each line inside the visual states it overlaps in the source (start of first .. end of last)."""
    out = []
    st = sorted(states)
    for i, (s, e) in enumerate(zip(starts, ends)):
        cover = [(a, b) for a, b in st if b > s and a < e] or [min(st, key=lambda ab: abs(ab[0] - s))]
        out.append(Window(i, min(a for a, _ in cover), max(b for _, b in cover), kind="state"))
    return out


def deictic_windows(starts, ends, words: list[dict], motion: np.ndarray, fps: float, *, radius: float = 0.6,
                    motion_q: float = 0.75) -> list[Window]:
    """A deictic word spoken while something moves on screen: its share of the dubbed line must stay near it.

    The dubbed position is approximated by the word's relative position in the source line (no word
    alignment yet; a P4 alignment can replace this). The window is ``radius`` seconds around the word.
    """
    if not len(motion):
        return []
    thr = float(np.quantile(motion, motion_q))
    out = []
    for w in words:
        tok = re.sub(r"[^a-z]", "", str(w.get("text", w.get("word", ""))).lower())
        if tok not in DEICTIC:
            continue
        t = 0.5 * (float(w["start"]) + float(w["end"]))
        a, b = int(max(0, (t - radius) * fps)), int(min(len(motion), (t + radius) * fps))
        if b <= a or motion[a:b].max() < thr:
            continue
        for i, (s, e) in enumerate(zip(starts, ends)):
            if s - 0.05 <= t <= e + 0.05:
                phi = float(np.clip((t - s) / max(e - s, 1e-3), 0.0, 1.0))
                out.append(Window(i, t - radius, t + radius, phi, phi, kind="deictic"))
                break
    return out


def hold_grid_from_motion(motion: np.ndarray, fps: float, total_s: float, step: float = 0.5,
                          runtime_cost: float = 0.2, motion_cost: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Grid of hold points and their cost: every held second lengthens the lecture (``runtime_cost``),
    plus how visible the freeze is (motion energy relative to the lecture's 95th percentile)."""
    grid = np.arange(step / 2, total_s, step)
    if not len(motion):
        return grid, np.full(len(grid), runtime_cost + motion_cost)
    scale = max(float(np.percentile(motion, 95)), 1e-3)
    cost = []
    for g in grid:
        a, b = int(max(0, (g - step / 2) * fps)), int(min(len(motion), (g + step / 2) * fps))
        mv = float(motion[a:b].mean()) if b > a else scale
        cost.append(runtime_cost + motion_cost * min(mv / scale, 3.0))
    return grid, np.asarray(cost)


def violations(sol: Solution, prob: Problem, windows: list[Window], tol: float = 0.05) -> dict:
    """How many of ``windows`` (possibly from another condition) a solution breaks, and by how much."""
    if sol.status != "optimal":
        return {"n": len(windows), "violated": None}
    W = lambda t: t + float(sol.holds[prob.hold_grid <= t].sum())  # noqa: E731
    errs = []
    for w in windows:
        lo = sol.starts_out[w.line] + w.phi_lo * sol.lengths[w.line] - (W(w.a) - prob.tau)
        hi = W(w.b) + prob.tau - (sol.starts_out[w.line] + w.phi_hi * sol.lengths[w.line])
        errs.append(max(0.0, -lo, -hi))
    errs = np.array(errs)
    return {"n": len(windows), "violated": int((errs > tol).sum()), "mean_violation_s": round(float(errs.mean()), 3) if len(errs) else 0.0,
            "max_violation_s": round(float(errs.max()), 3) if len(errs) else 0.0}


# --------------------------------------------------------------------------- the measured operating point


def plan_referential(starts, ends, dubs, states: list[tuple[float, float]], motion: np.ndarray, fps: float,
                     total_s: float, *, words: list[dict] | None = None, max_rate: float = MAX_RATE,
                     tau: float = TAU, speed_first: bool = True,
                     max_drift: float | None = None) -> tuple[Solution, Problem]:
    """P1's best condition (job 77608, "state+deictic, speed-first"): each line stays inside the visual state it
    belongs to (+-``tau``), deictic words stay near their on-screen motion, speech is sped up to ``max_rate``
    before any hold, and holds go where a freeze is least visible. Same windows and costs as the study."""
    grid, cost = hold_grid_from_motion(motion, fps, total_s)
    wins = state_windows(starts, ends, states)
    if words:
        wins += deictic_windows(starts, ends, words, motion, fps)
    prob = Problem(starts=list(starts), ends=list(ends), dubs=list(dubs), total_s=total_s, windows=wins,
                   hold_grid=grid, hold_cost=cost, max_rate=max_rate, tau=tau, max_drift=max_drift,
                   rate_cost=SPEED_FIRST_RATE_COST if speed_first else Problem.rate_cost)
    return solve(prob), prob


def plan_isochrony(starts, ends, dubs, motion: np.ndarray, fps: float, total_s: float, *,
                   max_rate: float = MAX_RATE, speed_first: bool = True) -> tuple[Solution, Problem]:
    """The line-by-line baseline on the same LP and costs ("iso, speed-first"), for comparison."""
    grid, cost = hold_grid_from_motion(motion, fps, total_s)
    prob = Problem(starts=list(starts), ends=list(ends), dubs=list(dubs), total_s=total_s,
                   windows=isochrony_windows(starts, ends), hold_grid=grid, hold_cost=cost, max_rate=max_rate,
                   rate_cost=SPEED_FIRST_RATE_COST if speed_first else Problem.rate_cost)
    return solve(prob), prob


def holds_of(sol: Solution, prob: Problem, min_s: float = 0.01) -> list[tuple[float, float]]:
    """(source time, seconds) of every hold the solution inserts."""
    return [(float(t), float(h)) for t, h in zip(prob.hold_grid, sol.holds) if h > min_s]
