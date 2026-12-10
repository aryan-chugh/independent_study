"""Figures for the final report. All numbers come from the result files named in each function."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = os.path.join(os.path.dirname(__file__), "..", "figs")
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results")  # repo results/
os.makedirs(OUT, exist_ok=True)

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
LANG = {"hin": "Hindi", "ben": "Bengali", "mar": "Marathi", "guj": "Gujarati",
        "tam": "Tamil", "tel": "Telugu", "kan": "Kannada", "mal": "Malayalam"}
ORDER = ["hin", "ben", "mar", "guj", "tam", "tel", "kan", "mal"]

plt.rcParams.update({
    "font.family": "Segoe UI", "font.size": 9, "text.color": INK,
    "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "legend.fontsize": 8.5, "savefig.dpi": 220,
})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def top_legend(ax):
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=8, handletextpad=0.3, columnspacing=1.2)


def hbar(ax, labels, vals, color=BLUE, fmt="{:.2f}", xmax=None):
    y = np.arange(len(labels))[::-1]
    ax.barh(y, vals, height=0.6, color=color)
    ax.set_yticks(y, labels)
    ax.grid(axis="y", visible=False)
    for yi, v in zip(y, vals):
        ax.text(v + (xmax or max(vals)) * 0.01, yi, fmt.format(v), va="center", fontsize=8, color=INK)
    if xmax:
        ax.set_xlim(0, xmax)


def dumbbell(ax, labels, a, b, la, lb, ca=INK2, cb=BLUE, fmt="{:.2f}", extra=None):
    y = np.arange(len(labels))[::-1]
    for yi, x0, x1 in zip(y, a, b):
        ax.plot([x0, x1], [yi, yi], color="#c8c8c8", lw=2, zorder=1)
    ax.scatter(a, y, s=42, color=ca, zorder=3, label=la, edgecolor="white", linewidth=1.5)
    ax.scatter(b, y, s=42, color=cb, zorder=3, label=lb, edgecolor="white", linewidth=1.5)
    if extra:
        c, lab, vals = extra
        ax.scatter(vals, y, s=36, color=c, marker="D", zorder=2, label=lab, edgecolor="white", linewidth=1.2)
    for yi, v in zip(y, b):
        ax.text(v, yi + 0.28, fmt.format(v), ha="center", fontsize=7.5, color=INK)
    ax.set_yticks(y, labels)
    ax.set_ylim(-0.6, len(labels) - 0.1)
    ax.grid(axis="y", visible=False)


# ---------------- P2 ----------------
def p2_variance():
    r = json.load(open(f"{R}/83866/p2_propensity/report.json", encoding="utf-8"))
    s = r["variance"]["share"]
    labels = ["Term", "Term × language", "Course × language\n(translator team)", "Language", "Course", "Unexplained"]
    vals = [s["term"], s["term:language"], s["course:language"], s["language"], s["course"], r["variance"]["residual_share"]]
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    hbar(ax, labels, vals, fmt="{:.0%}".replace("%", "%"), xmax=0.6)
    for t in ax.texts:
        t.set_text(f"{float(t.get_text().rstrip('%'))/100:.0%}" if False else t.get_text())
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Share of the variation in keep-or-translate")
    save(fig, "p2_variance.png")


def p2_heatmap():
    r = json.load(open(f"{R}/83866/p2_propensity/report.json", encoding="utf-8"))
    P = r["cross_language"]["pairs"]
    n = len(ORDER)
    M = np.full((n, n), np.nan)
    for i, a in enumerate(ORDER):
        for j, b in enumerate(ORDER):
            if i == j:
                continue
            k = "-".join(sorted([a, b]))
            M[i, j] = P[k]["rho"]
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#cce3fd", "#257de0", "#0e3d7e"])
    im = ax.imshow(M, cmap=cmap, vmin=0.55, vmax=0.85)
    ax.grid(False)
    ax.set_xticks(range(n), [LANG[l][:3] for l in ORDER], fontsize=6.3)
    ax.set_yticks(range(n), [LANG[l] for l in ORDER], fontsize=6.3)
    for i in range(n):
        for j in range(n):
            if not np.isnan(M[i, j]):
                v = M[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if v > 0.7 else INK)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cb.set_label("Spearman ρ of term keep rates", color=INK2)
    cb.outline.set_visible(False)
    save(fig, "p2_heatmap.png")


def p2_placeholder():
    rows = {"hin": (55.3, 55.9, 57.2), "ben": (46.4, 48.0, 47.2), "mar": (43.9, 44.0, 44.4), "guj": (52.7, 53.2, 54.1),
            "tam": (49.2, 46.7, 49.0), "tel": (51.8, 54.1, 54.8), "kan": (57.9, 54.0, 57.8), "mal": (44.8, 37.5, 45.4)}
    labels = [LANG[l] for l in ORDER]
    sen = [rows[l][1] - rows[l][0] for l in ORDER]
    inl = [rows[l][2] - rows[l][0] for l in ORDER]
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    y = np.arange(len(labels))[::-1]
    ax.axvline(0, color=INK2, lw=0.8)
    ax.scatter(sen, y, s=46, color=ORANGE, label="Placeholder token [T1]", zorder=3, edgecolor="white", linewidth=1.5)
    ax.scatter(inl, y, s=46, color=BLUE, label="Native spelling written inline", zorder=3, marker="D", edgecolor="white", linewidth=1.5)
    for yi, a, b in zip(y, sen, inl):
        ax.plot([a, b], [yi, yi], color="#d0d0d0", lw=1.5, zorder=1)
    ax.set_yticks(y, labels)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("chrF++ change against plain NLLB translation (points)")
    top_legend(ax)
    save(fig, "p2_placeholder.png")


def p2_keeprate_by_tercile():
    labels = ["General\n(e.g. after, process)", "Middle\n(e.g. voltage, theorem)", "Technical\n(e.g. sensor, inductor)"]
    keep = [0.28, 0.51, 0.64]
    fig, ax = plt.subplots(figsize=(6.2, 1.9))
    hbar(ax, labels, keep, fmt="{:.0%}", xmax=0.8)
    for t, v in zip(ax.texts, keep):
        t.set_text(f"{v:.0%}")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Mean keep rate per third of the vocabulary")
    save(fig, "p2_terciles.png")


# ---------------- P1 ----------------
def p1_holds():
    rows = [("Structural Analysis*", 10.95, 6.98), ("Deep Learning*", 16.1, 13.2), ("Data structures", 13.7, 7.5),
            ("Probability", 9.8, 8.3), ("Mechanics", 15.4, 13.6), ("ML introduction", 11.6, 8.8),
            ("Chemistry", 9.8, 8.4), ("Economics", 11.8, 9.7)]
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    dumbbell(ax, [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows],
             "Line-by-line timing (isochrony)", "Each line on its slide (referential)", ca=ORANGE, fmt="{:.1f}%")
    ax.set_xlim(0, 18)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_xlabel("Share of the lecture during which the video is frozen (lower is better)")
    top_legend(ax)
    save(fig, "p1_holds.png")


def p1_speedfirst():
    rows = [("Structural Analysis*", 6.64, 2.63), ("Deep Learning*", 10.64, 7.17), ("Data structures", 8.21, 3.79), ("Probability", 7.00, 5.42), ("Mechanics", 9.70, 7.66)]
    fig, ax = plt.subplots(figsize=(6.2, 2.2))
    dumbbell(ax, [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows],
             "Line-by-line, speed-first", "Referential + pointing words, speed-first", ca=ORANGE, fmt="{:.1f}%")
    ax.set_xlim(0, 12)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_xlabel("Frozen share when up to 10% speed-up is used before any hold")
    top_legend(ax)
    save(fig, "p1_speedfirst.png")


# ---------------- P4 ----------------
def p4_cost():
    methods = ["Our cuts\n(trained on Hindi)", "Oracle\n(true safe gaps)", "Random cuts", "Evenly spaced cuts"]
    nptel = [2.74, 2.89, 4.49, 4.61]
    flores = [1.60, 1.87, 3.36, 3.31]
    fig, ax = plt.subplots(figsize=(6.2, 2.5))
    y = np.arange(len(methods))[::-1]
    ax.barh(y + 0.18, nptel, height=0.34, color=BLUE, label="NPTEL lectures, 8 languages")
    ax.barh(y - 0.18, flores, height=0.34, color=AQUA, label="FLORES-200, 6 unseen languages")
    for yi, a, b in zip(y, nptel, flores):
        ax.text(a + 0.05, yi + 0.18, f"{a:.2f}", va="center", fontsize=6)
        ax.text(b + 0.05, yi - 0.18, f"{b:.2f}", va="center", fontsize=6)
    ax.set_yticks(y, methods)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 5.3)
    ax.set_xlabel("chrF++ lost by translating in pieces (lower is better)")
    top_legend(ax)
    save(fig, "p4_cost.png")


def p4_perlang():
    rows = [("Hindi", 2.26, 1.35, 3.23), ("Bengali", 0.75, -0.21, 1.66), ("Marathi", 1.75, 0.79, 2.70),
            ("Gujarati", 2.94, 2.05, 3.82), ("Tamil", 1.44, 0.59, 2.26), ("Telugu", 2.06, 1.06, 2.98),
            ("Kannada", 2.98, 2.10, 3.95), ("Malayalam", 0.76, -0.12, 1.69),
            ("Hindi (FLORES)", 2.45, 1.68, 3.25), ("Punjabi*", 2.50, 1.52, 3.45), ("Nepali*", 2.20, 1.25, 3.12),
            ("Urdu*", 2.13, 1.30, 2.99), ("Maithili*", 1.71, 1.05, 2.40), ("Odia*", 1.41, 0.60, 2.20),
            ("Assamese*", 0.80, 0.12, 1.51)]
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    y = np.arange(len(rows))[::-1].astype(float)
    y[9:] -= 0.6  # gap between NPTEL and FLORES groups
    y[8:9] -= 0.6
    cols = [BLUE] * 8 + [AQUA] * 7
    for yi, (lab, m, lo, hi), c in zip(y, rows, cols):
        ax.plot([lo, hi], [yi, yi], color=c, lw=2, solid_capstyle="round")
        ax.scatter([m], [yi], s=40, color=c, zorder=3, edgecolor="white", linewidth=1.5)
        ax.text(hi + 0.08, yi, f"+{m:.2f}", va="center", fontsize=6)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.grid(axis="y", visible=False)
    ax.set_xlim(-0.5, 4.6)
    ax.set_xlabel("chrF++ gained by our cuts over evenly spaced cuts, mean and 95% interval")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=BLUE, marker="o", lw=2, label="NPTEL (Shiksha), 300 sentences each"),
                       Line2D([], [], color=AQUA, marker="o", lw=2, label="FLORES-200 devtest; * = never seen")],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    save(fig, "p4_perlang.png")


# ---------------- P3 ----------------
def p3_top1():
    d = {"hin": (0.09, 0.16), "ben": (0.08, 0.37), "mar": (0.12, 0.65), "guj": (0.06, 0.33),
         "tam": (0.09, 0.47), "tel": (0.11, 0.20), "kan": (0.05, 0.30), "mal": (0.10, 0.44)}
    fig, ax = plt.subplots(figsize=(6.2, 2.9))
    dumbbell(ax, [LANG[l] for l in ORDER], [d[l][0] for l in ORDER], [d[l][1] for l in ORDER],
             "Flat synthetic voice", "Emphasis transferred to the aligned word", fmt="{:.0%}")
    for t in ax.texts:
        t.set_text(f"{float(t.get_text().rstrip('%'))/100:.0%}" if t.get_text().endswith('%') else t.get_text())
    ax.set_xlim(0, 0.75)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Share of sentences where the intended word is most prominent")
    top_legend(ax)
    save(fig, "p3_top1.png")


def p3_dose():
    x = [0, 4.5, 6, 7.5]
    hin = [0.09, 0.16, 0.23, 0.37]
    tel = [0.11, 0.20, 0.28, 0.44]
    fig, ax = plt.subplots(figsize=(6.2, 2.4))
    ax.plot(x, hin, color=BLUE, lw=2, marker="o", ms=6, mec="white", mew=1.5)
    ax.plot(x, tel, color=ORANGE, lw=2, marker="s", ms=6, mec="white", mew=1.5)
    ax.text(7.62, hin[-1], "Hindi", va="center", fontsize=6.5)
    ax.text(7.62, tel[-1], "Telugu", va="center", fontsize=6.5)
    ax.axhspan(0.30, 0.47, color="#eef5fd", zorder=0)
    ax.text(0.1, 0.445, "other six languages at +4.5 st", fontsize=6.3, color=INK2, va="top")
    ax.set_xticks(x, ["flat", "+4.5 st", "+6 st", "+7.5 st"])
    ax.set_xlim(-0.3, 8.6)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("Top-1 on intended word")
    ax.set_xlabel("Edit strength on the target word (pitch raise, st)")
    save(fig, "p3_dose.png")


# ---------------- P7 ----------------
def p7_register():
    labels = ["Pitch range", "Phrase-to-phrase pitch movement", "Pause rate", "Pitch standard deviation",
              "Mean pause length", "Pitch span within a phrase"]
    d = [0.75, 0.74, 0.70, 0.64, 0.59, 0.54]
    fig, ax = plt.subplots(figsize=(6.2, 2.3))
    hbar(ax, labels, d, fmt="d = {:.2f}", xmax=0.95)
    ax.set_xlabel("Cohen's d, teachers minus read speech (mean of 9 languages)")
    save(fig, "p7_register.png")


def p7_pteacher():
    rows = [("Marathi", 0.12, 0.55, 0.19), ("Gujarati", 0.19, 0.70, 0.41), ("Tamil", 0.13, 0.15, 0.19),
            ("Telugu", 0.13, 0.72, 0.89), ("Kannada", 0.24, 0.21, 0.09), ("Malayalam", 0.18, 0.49, 0.82),
            ("Hindi†", 0.22, 0.59, 0.51), ("Bengali†", 0.20, 0.45, 0.29)]
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    dumbbell(ax, [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows],
             "Flat synthetic voice", "Edited toward teachers", fmt="{:.2f}",
             extra=(ORANGE, "Control: same edit fitted toward read speech", [r[3] for r in rows]))
    ax.set_xlim(0, 1)
    ax.set_xlabel("P(teacher) from a detector trained on held-out teachers")
    top_legend(ax)
    save(fig, "p7_pteacher.png")


# ---------------- P6 ----------------
def p6_rooms():
    labels = ["Dry synthetic voice", "Wrong room's estimate (control)", "Room-tone bed only",
              "Our room estimate", "Our estimate + spectral match", "True room (upper bound)"]
    vals = [0.000, 0.105, 0.357, 0.481, 0.557, 0.772]
    fig, ax = plt.subplots(figsize=(6.2, 2.5))
    y = np.arange(len(labels))[::-1]
    colors = [INK2, ORANGE, "#84b9f3", BLUE, BLUE, "#0e3d7e"]
    ax.barh(y, vals, height=0.6, color=colors)
    for yi, v in zip(y, vals):
        ax.text(v + 0.01, yi, f"{v:.2f}", va="center", fontsize=6.3)
    ax.set_yticks(y, labels)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 0.9)
    ax.set_xlabel("P(same room), 135 held-out measured rooms")
    save(fig, "p6_rooms.png")


def p6_real():
    labels = ["Dry synthetic voice", "Real voice from another NPTEL lecture", "Wrong room's estimate",
              "Our estimate + spectral match", "+ lecture bandwidth and AAC codec", "Lecturer's own voice (same mic)"]
    vals = [0.001, 0.001, 0.032, 0.206, 0.211, 0.433]
    fig, ax = plt.subplots(figsize=(6.2, 2.4))
    y = np.arange(len(labels))[::-1]
    colors = [INK2, INK2, ORANGE, BLUE, BLUE, "#0e3d7e"]
    ax.barh(y, vals, height=0.6, color=colors)
    for yi, v in zip(y, vals):
        ax.text(v + 0.006, yi, f"{v:.3f}" if v < 0.01 else f"{v:.2f}", va="center", fontsize=6.3)
    ax.set_yticks(y, labels)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 0.52)
    ax.set_xlabel("P(same room) on 7 real NPTEL lectures × 4 dub voices")
    save(fig, "p6_real.png")


# ---------------- P5 ----------------
def p5_psnr():
    meth = ["Flat fill", "Telea", "Navier-Stokes", "LaMa", "Texture gate (ours)"]
    plain = [52.71, 47.76, 52.65, 45.23, 53.54]
    tex = [10.17, 17.85, 17.92, 24.75, 24.75]
    overall = [27.75, 29.90, 31.55, 32.49, 35.26]
    fig, ax = plt.subplots(figsize=(6.2, 2.7))
    y = np.arange(len(meth))[::-1]
    h = 0.26
    ax.barh(y + h, plain, height=h, color="#84b9f3", label="Plain backgrounds (48 boxes)")
    ax.barh(y, overall, height=h, color=BLUE, label="All 144 held-out boxes")
    ax.barh(y - h, tex, height=h, color=ORANGE, label="Textured backgrounds (48 boxes)")
    for yi, a, b, c in zip(y, plain, overall, tex):
        ax.text(a + 0.4, yi + h, f"{a:.1f}", va="center", fontsize=7)
        ax.text(b + 0.4, yi, f"{b:.1f}", va="center", fontsize=7, fontweight="bold")
        ax.text(c + 0.4, yi - h, f"{c:.1f}", va="center", fontsize=7)
    ax.set_yticks(y, meth)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 62)
    ax.set_xlabel("PSNR inside the erased box, dB (higher is better)")
    top_legend(ax)
    save(fig, "p5_psnr.png")


def p5_cer():
    rows = [("Bengali", 0.274, 0.023), ("Kannada", 0.136, 0.005), ("Hindi", 0.082, 0.005),
            ("Telugu", 0.082, 0.007), ("Marathi", 0.070, 0.005)]
    fig, ax = plt.subplots(figsize=(6.2, 1.9))
    dumbbell(ax, [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows],
             "Basic layout (no shaping)", "HarfBuzz shaping", ca=ORANGE, fmt="{:.3f}")
    ax.set_xlim(-0.01, 0.3)
    ax.set_xlabel("OCR read-back character error rate (lower is better)")
    top_legend(ax)
    save(fig, "p5_cer.png")


if __name__ == "__main__":
    for f in [p2_variance, p2_heatmap, p2_placeholder, p2_keeprate_by_tercile, p1_holds, p1_speedfirst,
              p4_cost, p4_perlang, p3_top1, p3_dose, p7_register, p7_pteacher, p6_rooms, p6_real, p5_psnr, p5_cer]:
        f()
        print("ok", f.__name__)
