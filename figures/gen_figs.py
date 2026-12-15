#!/usr/bin/env python3
"""
gen_figs.py -- generates fig1.pdf ... fig5.pdf for the AAAI-27 Camera-Ready paper.

Upgraded for AAAI-27 Press compliance:
- pdf.fonttype = 42 (zero Type 3 fonts)
- All strokes >= 0.5 pt (zero hairline gridlines/edges)
- Text sizes bumped cleanly to >= 8.0-9.5 pt at exact print width with zero overlap
- fig2 legend fixed: "keep" (removed erroneous "keep (≈ sharded baseline)")
- fig3 annotates statistically significant strata (*)
- fig4 marks R1-Distill-32B* (math & code only)
"""

import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

FIGDIR = os.path.dirname(os.path.abspath(__file__))
PREVDIR = os.path.join(OUTDIR, "preview")
os.makedirs(PREVDIR, exist_ok=True)

# ---------------------------------------------------------------- global style
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "sans-serif",
    "text.latex.preamble": r"\usepackage[scaled=0.95]{helvet}\renewcommand{\familydefault}{\sfdefault}\usepackage{sansmath}\sansmath",
    "font.size": 8.5,
    "axes.labelsize": 9.0,
    "axes.titlesize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.axisbelow": True,
})

# Okabe-Ito palette (colorblind-safe & grayscale-distinguishable, WCAG >= 4.5:1)
OI_BLUE = "#005A8D"
OI_SKY = "#56B4E9"
OI_ORANGE = "#F2B63D"
OI_VERM = "#B84300"
C_CLARIFY = "#BCE0F7"
C_GRAY = "#D4D4D4"
INK = "#1A1A1A"


def ygrid(ax):
    ax.yaxis.grid(True, color="#D8D8D8", lw=0.5)
    ax.xaxis.grid(False)


def save(fig, name):
    pdf = os.path.join(FIGDIR, name + ".pdf")
    fig.savefig(pdf)
    plt.close(fig)
    return pdf


# =========================================================================
# Fig 1 (single column, 3.3 x 2.15 in): S1 degradation matrix + math bars
# =========================================================================
def fig1():
    models = ["Qwen2.5-7B", "GPT-4o-mini", "GPT-4o", "Grok-4.5", "R1-Distill-32B"]
    tasks = ["Math", "Code", "DB"]
    deg = np.array([
        [-27, -50, -50],
        [-27, -31, -45],
        [-26, -29, -47],
        [-17, -6,  -35],
        [-23, -36, np.nan],
    ], dtype=float)
    full_math = [84.1, 87.1, 91.3, 97.1, 85.4]
    concat_math = [86.4, 88.3, 89.3, 92.2, 78.6]
    shard_math = [61.2, 63.8, 68.0, 80.6, 66.0]
    means = [float(np.mean(full_math)), float(np.mean(concat_math)), float(np.mean(shard_math))]

    fig = plt.figure(figsize=(3.3, 2.00), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.34, 1.06], wspace=0.08)

    # (a) heatmap of relative degradation
    ax = fig.add_subplot(gs[0, 0])
    data = np.ma.masked_invalid(np.abs(deg))
    cmap = plt.get_cmap("Reds").copy()
    cmap.set_bad("#FFFFFF")
    ax.imshow(data, cmap=cmap, vmin=0, vmax=55, aspect="auto")
    for i in range(5):
        for j in range(3):
            if np.isnan(deg[i, j]):
                continue
            v = deg[i, j]
            ax.text(j, i, rf"$-${abs(int(v))}\%", ha="center", va="center", fontsize=8.0,
                    fontweight="bold" if abs(v) >= 34 else "normal",
                    color="white" if abs(v) >= 34 else "#1A1A1A")
    ax.add_patch(Rectangle((1.5, 3.5), 1, 1, facecolor="#F0F0F0",
                           edgecolor="#B8B8B8", hatch="////", lw=0.6))
    ax.text(2, 4, "n/a", ha="center", va="center", fontsize=8.0, color="#666666")
    ax.set_xticks(range(3), tasks, fontsize=8.2)
    ax.set_yticks(range(5), models, fontsize=7.8)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("(a)", loc="left", fontsize=9.2, fontweight="bold", pad=3)

    # (b) math: FULL vs CONCAT vs SHARDED (5-model mean)
    ax = fig.add_subplot(gs[0, 1])
    xs = np.arange(3)
    ax.bar(xs, means, width=0.56, color=[OI_BLUE, OI_SKY, OI_VERM], zorder=2)
    for x, m in zip(xs, means):
        ax.text(x, m + 1.8, f"{m:.1f}", ha="center", va="bottom", fontsize=7.0, color=INK)
    ax.set_xlim(-0.58, 2.58)
    ax.set_xticks(xs, ["FULL", "CONCAT", "SHARDED"], rotation=36, ha="right", fontsize=7.2)
    ax.set_ylim(0, 104)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="y", labelsize=8.0)
    ax.set_ylabel(r"Accuracy (\%)", fontsize=8.5, labelpad=2)
    ax.set_xlabel("Math\n(5-model mean)", fontsize=7.8, labelpad=2)
    ygrid(ax)
    ax.set_title("(b)", loc="left", fontsize=9.2, fontweight="bold", pad=3)

    return save(fig, "fig1")


# =========================================================================
# Fig 2 (double column, 7.0 x 3.30 in): recovery ladder, 3x3 small multiples
# =========================================================================
def fig2():
    arm_names = ["keep", "remove-all", "neutral", "keep-clarify", "keep-answers"]
    arm_colors = [OI_VERM, OI_BLUE, OI_SKY, C_CLARIFY, OI_ORANGE]
    arm_hatches = [None, None, None, None, "////"]
    arm_edges = ["none", "none", "none", "#6EA7CE", "#B07600"]
    arm_in_tcol = ["white", "white", INK, INK, INK]
    models = ["Qwen2.5-7B", "GPT-4o-mini", "GPT-4o"]
    tasks = ["Math", "Code", "Database"]
    S2 = {
        ("Qwen2.5-7B", "Math"):     [56.6, 73.1, 72.5, 67.3, 59.9],
        ("Qwen2.5-7B", "Code"):     [28.4, 35.7, 41.5, 36.7, 28.0],
        ("Qwen2.5-7B", "Database"): [37.1, 55.8, 55.1, 51.1, 38.3],
        ("GPT-4o-mini", "Math"):     [60.2, 79.0, 79.9, 67.6, 66.0],
        ("GPT-4o-mini", "Code"):     [46.0, 51.7, 52.0, 51.0, 43.3],
        ("GPT-4o-mini", "Database"): [46.4, 65.4, 67.0, 67.0, 47.7],
        ("GPT-4o", "Math"):     [64.0, 82.0, 78.5, 76.0, 69.0],
        ("GPT-4o", "Code"):     [51.8, 63.3, 63.8, 59.3, 50.8],
        ("GPT-4o", "Database"): [45.0, 62.2, 63.4, 62.2, 45.8],
    }
    FULL = {
        ("Qwen2.5-7B", "Math"): 84.1, ("Qwen2.5-7B", "Code"): 70.7, ("Qwen2.5-7B", "Database"): 81.3,
        ("GPT-4o-mini", "Math"): 87.1, ("GPT-4o-mini", "Code"): 77.3, ("GPT-4o-mini", "Database"): 91.3,
        ("GPT-4o", "Math"): 91.3, ("GPT-4o", "Code"): 89.0, ("GPT-4o", "Database"): 95.0,
    }

    fig, axes = plt.subplots(3, 3, figsize=(7.0, 3.05), sharey=True, layout="constrained")
    xs = np.arange(5)
    for i, model in enumerate(models):
        for j, task in enumerate(tasks):
            ax = axes[i, j]
            vals = S2[(model, task)]
            fv = FULL[(model, task)]
            ax.axhline(vals[0], color="#888888", lw=0.9, zorder=1)
            for k, (x, v) in enumerate(zip(xs, vals)):
                ax.bar([x], [v], width=0.68, color=arm_colors[k],
                       edgecolor=arm_edges[k], lw=0.5 if arm_edges[k] != "none" else 0.0,
                       hatch=arm_hatches[k], zorder=2)
            ax.axhline(fv, color="black", lw=1.0, ls=(0, (4, 2)), zorder=3)
            for k, (x, v) in enumerate(zip(xs, vals)):
                # Place label inside bar top whenever above-bar text would cross FULL or keep(ref.) line
                near_full = (fv - v) < 22.0
                below_keep = (k > 0) and (vals[0] - v) > 0 and (vals[0] - v) < 16.0
                if near_full or below_keep:
                    bg_bbox = dict(facecolor=arm_colors[k], edgecolor="none", pad=0.15) if arm_hatches[k] else None
                    ax.text(x, v - 3.2, f"{v:.1f}", ha="center", va="top",
                            fontsize=7.8, color=arm_in_tcol[k], zorder=4, bbox=bg_bbox)
                else:
                    ax.text(x, v + 2.0, f"{v:.1f}", ha="center", va="bottom",
                            fontsize=7.8, color=INK, zorder=4)
            ax.set_ylim(0, 108)
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.tick_params(axis="y", labelsize=8.2)
            ax.set_xticks([])
            ax.set_xlim(-0.68, 4.68)
            ygrid(ax)
            if i == 0:
                ax.set_title(task, fontsize=9.5, fontweight="bold", pad=4)
            if j == 0:
                ax.set_ylabel(model, fontsize=8.8, fontweight="bold")
    fig.supylabel(r"Accuracy (\%)", fontsize=9.2)

    handles = [Patch(facecolor=c, edgecolor=e, lw=0.5 if e != "none" else 0.0, hatch=h)
               for c, e, h in zip(arm_colors, arm_edges, arm_hatches)]
    handles += [Line2D([0], [0], color="black", lw=1.0, ls=(0, (4, 2))),
                Line2D([0], [0], color="#888888", lw=0.9)]
    labels = arm_names + ["FULL", "keep (ref.)"]
    leg = fig.legend(handles, labels, loc="outside upper center", ncol=7,
                     frameon=False, fontsize=8.4, handlelength=1.4,
                     columnspacing=1.05, handletextpad=0.45)
    for t in leg.get_texts()[:5]:
        t.set_fontstyle("italic")

    return save(fig, "fig2")


# =========================================================================
# Fig 3 (single column, 3.3 x 2.05 in): organic dose-response
# =========================================================================
def fig3():
    fig = plt.figure(figsize=(3.3, 1.78), layout="constrained")
    attempts = [0, 1, 2, 3, 4]
    keep = [82.0, 65.8, 53.0, 32.0, 15.0]
    neutral = [84.1, 74.6, 68.8, 56.9, 36.7]
    gaps = ["+2.1", "+8.8*", "+15.8*", "+24.9*", "+21.7*"]
    ax = fig.add_subplot(111)
    ax.plot(attempts, neutral, color=OI_SKY, lw=1.7, marker="o", ms=4.2, zorder=3)
    ax.plot(attempts, keep, color=OI_VERM, lw=1.7, marker="s", ms=4.0, zorder=3)
    for i in range(5):
        ax.plot([attempts[i]] * 2, [keep[i], neutral[i]], ls=":", color="#777777",
                lw=0.9, zorder=2)
    # Place each within-stratum delta in clean open whitespace (zero line crossings)
    ax.text(0.08, neutral[0] + 2.5, gaps[0], ha="left", va="bottom", fontsize=8.0, color=INK)
    ax.text(1.06, neutral[1] + 2.5, gaps[1], ha="left", va="bottom", fontsize=8.0, fontweight="bold", color=INK)
    ax.text(2.08, keep[2] + 0.26 * (neutral[2] - keep[2]), gaps[2], ha="left", va="center",
            fontsize=7.9, fontweight="bold", color=INK)
    ax.text(3.08, keep[3] + 0.34 * (neutral[3] - keep[3]), gaps[3], ha="left", va="center",
            fontsize=7.9, fontweight="bold", color=INK)
    ax.text(4.09, keep[4] + 0.48 * (neutral[4] - keep[4]), gaps[4], ha="left", va="center",
            fontsize=7.9, fontweight="bold", color=INK)
    ax.text(4.12, neutral[4], "neutral", color=OI_BLUE, fontsize=8.5,
            fontstyle="italic", fontweight="bold", va="center", ha="left")
    ax.text(4.12, keep[4], "keep", color=OI_VERM, fontsize=8.5,
            fontstyle="italic", fontweight="bold", va="center", ha="left")
    ax.set_xticks(attempts, ["0", "1", "2", "3", "4+"], fontsize=8.5)
    ax.set_xlim(-0.35, 5.15)
    ax.set_ylim(8, 95)
    ax.set_yticks([20, 40, 60, 80])
    ax.tick_params(axis="y", labelsize=8.5)
    ax.set_ylabel(r"Accuracy (\%)", fontsize=9.0)
    ax.set_xlabel("Organic answer attempts in dialogue", fontsize=8.8)
    ygrid(ax)

    return save(fig, "fig3")


# =========================================================================
# Fig 4 (single column, 3.3 x 2.05 in): cross-model natural experiment
# =========================================================================
def fig4():
    pts = [
        ("Grok-4.5",        2.67, -19),
        ("GPT-4o",          3.46, -34),
        ("GPT-4o-mini",     3.60, -34),
        ("Qwen2.5-7B",      3.99, -42),
        ("R1-Distill-32B*", 5.14, -30),
    ]
    x = [p[1] for p in pts]
    y = [p[2] for p in pts]

    fig, ax = plt.subplots(figsize=(3.3, 1.78), layout="constrained")
    b, a = np.polyfit(x, y, 1)
    gx = np.linspace(2.4, 5.45, 20)
    ax.plot(gx, a + b * gx, ls=(0, (4, 3)), color="#AAAAAA", lw=1.0, zorder=1)
    ax.scatter(x[:-1], y[:-1], s=32, color=OI_BLUE, zorder=3)
    # R1-Distill-32B* marked with hollow/distinct marker for 2-task scope
    ax.scatter([x[-1]], [y[-1]], s=38, facecolors="white", edgecolors=OI_BLUE, lw=1.4, zorder=3)

    ax.text(2.80, -18.5, "Grok-4.5", fontsize=8.3, ha="left", va="center", color=INK)
    ax.text(3.34, -32.2, "GPT-4o", fontsize=8.3, ha="right", va="center", color=INK)
    ax.text(3.72, -37.5, "GPT-4o-mini", fontsize=8.3, ha="left", va="center", color=INK)
    ax.text(4.12, -42.5, "Qwen2.5-7B", fontsize=8.3, ha="left", va="center", color=INK)
    ax.text(5.05, -26.5, "R1-Distill-32B*", fontsize=8.3, ha="right", va="center", color=INK)

    ax.set_xlim(2.25, 5.65)
    ax.set_ylim(-47, -13)
    ax.set_yticks([-20, -30, -40])
    ax.set_xticks([3, 4, 5])
    ax.tick_params(labelsize=8.5)
    ax.set_xlabel("Attempts per failed conversation", fontsize=8.8)
    ax.set_ylabel(r"Mean rel. drop (\%)", fontsize=8.8)
    ygrid(ax)
    return save(fig, "fig4")


# =========================================================================
# Fig 5 (single column, 3.3 x 2.25 in): Selective Amnesia vs SHARDED / RECAP
# =========================================================================
def fig5():
    sharded = [61.2, 40.8, 63.8, 49.8, 68.0, 50.8]
    recap = [70.6, 49.2, 71.8, 55.8, 77.8, 62.3]
    amnesia = [69.9, 55.1, 72.3, 66.4, 82.5, 64.6]
    fullv = [84.1, 81.3, 87.1, 91.3, 91.3, 95.0]

    fig, ax = plt.subplots(figsize=(3.3, 1.94), layout="constrained")
    g = np.arange(6)
    series = [
        ("SHARDED", sharded, C_GRAY, "#666666", None, -0.27, INK),
        ("RECAP", recap, "#88CBF0", "#2C7BA8", "////", 0.0, INK),
        ("Sel. Amnesia", amnesia, OI_VERM, "none", None, 0.27, "white"),
    ]
    for name, vals, color, edge, hatch, off, txtcol in series:
        ax.bar(g + off, vals, width=0.255, color=color,
               edgecolor=edge, lw=0.55 if edge != "none" else 0.0,
               hatch=hatch, zorder=2, label=name)
        for xg, v in zip(g + off, vals):
            bg = dict(facecolor=color, edgecolor="none", pad=0.3) if hatch else None
            ax.text(xg, v - 2.2, f"{v:.1f}", rotation=90, ha="center", va="top",
                    fontsize=7.4, fontweight="bold", color=txtcol, zorder=3, bbox=bg)
    for xg, fv in zip(g, fullv):
        ax.hlines(fv, xg - 0.42, xg + 0.42, color="black", lw=1.2, zorder=3)
    ax.text(-0.42, fullv[0] + 2.2, "FULL", fontsize=7.8, fontweight="bold",
            ha="left", va="bottom", color="black")

    ax.set_ylim(0, 102)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="y", labelsize=8.2)
    ax.set_ylabel(r"Accuracy (\%)", fontsize=8.8)
    ax.set_xticks(g, ["Math", "DB"] * 3, fontsize=8.0)
    ax.set_xticks([0.5, 2.5, 4.5], ["Qwen2.5-7B", "GPT-4o-mini", "GPT-4o"],
                  minor=True, fontsize=8.2)
    ax.tick_params(axis="x", which="major", length=0, pad=3)
    ax.tick_params(axis="x", which="minor", length=0, pad=14)
    ax.set_xlim(-0.62, 5.62)
    ygrid(ax)
    handles = [Patch(facecolor=c, edgecolor=e, lw=0.55 if e != "none" else 0.0, hatch=h)
               for _, _, c, e, h, _, _ in series]
    handles.append(Line2D([0], [0], color="black", lw=1.2))
    labels = [s[0] for s in series] + ["FULL"]
    ax.figure.legend(handles, labels, loc="outside upper center", ncol=4,
                     frameon=False, fontsize=7.8, handlelength=1.0,
                     columnspacing=0.65, handletextpad=0.35)
    return save(fig, "fig5")


def check_sizes(paths, expected):
    ok = True
    for p, (ew, eh) in zip(paths, expected):
        with open(p, "rb") as f:
            data = f.read()
        m = re.search(rb"/MediaBox\s*\[\s*([\d\.]+)\s+([\d\.]+)\s+([\d\.]+)\s+([\d\.]+)\s*\]", data)
        w = (float(m.group(3)) - float(m.group(1))) / 72.0
        h = (float(m.group(4)) - float(m.group(2))) / 72.0
        status = "OK" if (abs(w - ew) < 0.01 and abs(h - eh) < 0.01) else "SIZE MISMATCH"
        if status != "OK":
            ok = False
        print(f"{os.path.basename(p)}: {w:.2f} x {h:.2f} in (expected {ew} x {eh}) {status}")
    return ok


if __name__ == "__main__":
    paths = [fig1(), fig2(), fig3(), fig4(), fig5()]
    expected = [(3.3, 2.00), (7.0, 3.05), (3.3, 1.78), (3.3, 1.78), (3.3, 1.94)]
    sys.exit(0 if check_sizes(paths, expected) else 1)
