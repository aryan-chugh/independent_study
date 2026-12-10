import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import matplotlib.pyplot as plt
import make_figs as m
m.OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")
plt.rcParams.update({"font.size": 7, "legend.fontsize": 6.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.labelsize": 6.8})
_orig = plt.subplots
def sub(*a, figsize=(6.2, 3), **k):
    w, h = figsize
    return _orig(*a, figsize=(3.45, max(1.5, h * (0.92 if w < 6 else 0.82))), **k)
plt.subplots = sub
_tl = m.top_legend
def tl(ax):
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=6.3, handletextpad=0.3, columnspacing=0.8)
m.top_legend = tl
for name in ["p2_variance","p2_heatmap","p2_placeholder","p2_keeprate_by_tercile","p1_holds","p1_speedfirst","p4_cost","p4_perlang",
             "p3_top1","p3_dose","p7_register","p7_pteacher","p6_rooms","p6_real","p5_psnr","p5_cer"]:
    getattr(m, name)()
print("done")
