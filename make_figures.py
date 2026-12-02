"""
Figures for the pitch. Run after run_path_a.py.
  python make_figures.py        ->  fig1_models.png, fig2_loops.png
Numbers are pasted from results_path_a.txt so the figure can never drift from the run.
"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans",
                     "axes.edgecolor": GRID, "axes.linewidth": 1,
                     "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2})

# ---------------- Figure 1: binder detection, held-out design families ----------------
proteins = ["PP7", "MS2", "Qb"]
models = [("Generic baseline",            [0.629, 0.441, 0.538], BLUE),
          ("+ biology (shape rule, position)", [0.661, 0.574, 0.563], ORANGE),
          ("+ thermodynamic ensemble",    [0.648, 0.534, 0.556], AQUA)]

fig, ax = plt.subplots(figsize=(8.2, 4.4))
x = np.arange(len(proteins)); w = 0.26
for i, (name, vals, col) in enumerate(models):
    off = (i - 1) * w
    ax.bar(x + off, vals, w * 0.92, label=name, color=col, zorder=3)
    for xi, v in zip(x + off, vals):
        ax.text(xi, v + 0.006, f"{v:.3f}", ha="center", va="bottom",
                fontsize=9.5, color=INK, zorder=4)

ax.axhline(0.5, ls="--", lw=1.4, color=INK2, zorder=2)
ax.set_xlim(-0.55, 2.78)
ax.text(2.76, 0.504, "chance", fontsize=9.5, color=INK2, va="bottom", ha="right")
ax.set_xticks(x); ax.set_xticklabels(proteins, fontsize=12, color=INK)
ax.set_ylim(0.40, 0.70); ax.set_ylabel("AUROC — binders vs non-binders")
ax.set_title("Calling binders on design families the model never saw",
             fontsize=13, color=INK, pad=14, loc="left")
ax.yaxis.grid(True, color=GRID, lw=1, zorder=0); ax.set_axisbelow(True)
for s in ("top", "right", "bottom"): ax.spines[s].set_visible(False)
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.01, -0.12), ncol=3, fontsize=10,
          handlelength=1.1, handleheight=1.1, columnspacing=1.6)
ax.text(-0.01, -0.30, "The generic model is below chance for MS2. Published recognition rules fix it.",
        transform=ax.transAxes, fontsize=9.5, color=INK2)
ax.text(-0.01, -0.38, "Thermodynamic ensemble features make it worse again (−0.040, 95% CI [−0.074, −0.011]).",
        transform=ax.transAxes, fontsize=9.5, color=INK2)
fig.savefig("fig1_models.png", dpi=220, bbox_inches="tight", facecolor="white")
print("fig1_models.png")

# ---------------- Figure 2: same fold, different loop sequence ----------------
loops   = ["AUCA", "AAUA", "ACUA", "AUUA\n(wild type)", "AGUA"]
rate    = [0.505, 0.339, 0.259, 0.209, 0.156]
n       = [91, 62, 54, 383, 45]
p_fold  = [0.914, 0.890, 0.890, 0.919, 0.900]
BASE    = 0.080

fig, ax = plt.subplots(figsize=(9.0, 4.4))
yy = np.arange(len(loops))[::-1]
ax.barh(yy, rate, 0.60, color=ORANGE, zorder=3)
for y, r, nn, pf in zip(yy, rate, n, p_fold):
    ax.text(r + 0.012, y, f"{r:.0%}", va="center", fontsize=11.5, color=INK, zorder=4)
    ax.text(0.64, y, f"n = {nn:>3d}     P(fold) = {pf:.2f}", va="center",
            fontsize=10, color=INK2, family="DejaVu Sans Mono")

ax.axvline(BASE, ls="--", lw=1.4, color=INK2, zorder=2)
ax.text(BASE + 0.008, 4.42, "base rate 8%", fontsize=9.5, color=INK2, va="center")
ax.set_yticks(yy); ax.set_yticklabels(loops, fontsize=12, color=INK)
ax.set_ylim(-0.6, 4.75)
ax.set_xlim(0, 1.02); ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
ax.xaxis.set_major_formatter(lambda v, p: f"{v:.0%}")
ax.set_xlabel("fraction that bind MS2  (rscore > 3.5)")
ax.text(0, 1.20, "Same fold, same stability \u2014 3.2\u00d7 spread in binding",
        transform=ax.transAxes, fontsize=13.5, color=INK)
ax.text(0, 1.08, "MS2 hairpins with a 4-nt loop, all folding to  (((((.((....)))))))",
        transform=ax.transAxes, fontsize=10.5, color=INK2)
ax.xaxis.grid(True, color=GRID, lw=1, zorder=0); ax.set_axisbelow(True)
for s_ in ("top", "right", "left"): ax.spines[s_].set_visible(False)
ax.text(0, -0.24, "Structure and fold probability are held constant; only the loop bases differ.",
        transform=ax.transAxes, fontsize=9.5, color=INK2)
ax.text(0, -0.32, "The residual is base identity at contact positions, not thermodynamics.",
        transform=ax.transAxes, fontsize=9.5, color=INK2)
fig.savefig("fig2_loops.png", dpi=220, bbox_inches="tight", facecolor="white")
print("fig2_loops.png")
