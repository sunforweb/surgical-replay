#!/usr/bin/env python3
"""fig0.pdf -- surgical replay protocol schematic (double column, 7.0 x 1.40 in).

AAAI-27 Camera-Ready compliant:
- TeX Type 1 Helvetica (zero Type 3, zero CID/Identity-H fonts)
- All strokes >= 0.7 pt (zero hairline widths)
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

plt.rcParams.update({
    "text.usetex": True,
    "font.family": "sans-serif",
    "text.latex.preamble": r"\usepackage[scaled=0.95]{helvet}\renewcommand{\familydefault}{\sfdefault}\usepackage{sansmath}\sansmath",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

FIGDIR = os.path.dirname(os.path.abspath(__file__))
PREVDIR = os.path.join(OUTDIR, "preview")
os.makedirs(PREVDIR, exist_ok=True)

C_USER = "#005A8D"
C_ATT = "#B84300"
C_CL = "#7CC7F0"
C_NEU = "#C6C6C6"
INK = "#1A1A1A"

fig = plt.figure(figsize=(7.0, 1.38))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")

ROWS = ["U", "att", "U", "cl", "U", "att", "U"]
Y0, DY, CH = 0.785, 0.090, 0.074

def chip(xc, y, w, kind):
    if kind == "none":
        ax.add_patch(Rectangle((xc - w/2, y), w, CH, fill=False, ls=(0, (2.2, 1.8)),
                               ec="#888888", lw=0.75))
        return
    col = {"U": C_USER, "att": C_ATT, "cl": C_CL, "neu": C_NEU}[kind]
    tcol = {"U": "white", "att": "white", "cl": INK, "neu": INK}[kind]
    txt = {"U": "U", "att": "A", "cl": "A", "neu": r"$\cdot\cdot$"}[kind]
    ax.add_patch(FancyBboxPatch((xc - w/2, y), w, CH,
                 boxstyle="round,pad=0.002,rounding_size=0.01",
                 fc=col, ec="none"))
    ax.text(xc, y + CH/2, txt, ha="center", va="center", fontsize=8.0,
            color=tcol, fontweight="bold")
    if kind == "cl":
        ax.text(xc + 0.0056, y + CH/2, "?", ha="left", va="center", fontsize=8.0,
                color=tcol, fontweight="bold")

def stack(xc, w, assistant, label=None, label_color=INK):
    ai = 0
    for r, kind in enumerate(ROWS):
        y = Y0 - r * DY
        if kind == "U":
            chip(xc, y, w, "U")
        else:
            chip(xc, y, w, assistant[ai])
            ai += 1
    if label:
        ax.text(xc, Y0 - (len(ROWS)-1)*DY - 0.042, label, ha="center", va="top",
                fontsize=8.0, style="italic", color=label_color)

# ---- Zone A: logged conversation ------------------------------------------
ax.text(0.088, 0.975, "Logged dialogue", ha="center", va="top",
        fontsize=8.8, fontweight="bold", color=INK)
stack(0.072, 0.080, ["att", "cl", "att"])
# compact inline chip decode directly under Zone A
ax.text(0.082, 0.165, r"U: user\ \ A: attempt", ha="center", va="top",
        fontsize=7.3, color="#333333")
ax.text(0.082, 0.078, r"A?: clarify\ \ $\cdot\cdot$: neutral", ha="center", va="top",
        fontsize=7.3, color="#333333")

# ---- Zone B: five surgery arms --------------------------------------------
ax.text(0.462, 0.975, "Assistant-side surgery (user turns frozen verbatim)",
        ha="center", va="top", fontsize=9.0, fontweight="bold", color=INK)
arms = [
    ("keep",         ["att", "cl", "att"]),
    ("remove-all",   ["none", "none", "none"]),
    ("neutral",      ["neu", "neu", "neu"]),
    ("keep-clarify", ["none", "cl", "none"]),
    ("keep-answers", ["att", "none", "att"]),
]
xs = [0.236, 0.344, 0.452, 0.562, 0.680]
for (name, a), xc in zip(arms, xs):
    stack(xc, 0.064, a, label=name)

ax.add_patch(FancyArrowPatch((0.128, 0.53), (0.188, 0.53),
             arrowstyle="-|>", mutation_scale=10, color=INK, lw=1.0))

# ---- Zone C: regenerate + grade -------------------------------------------
ax.add_patch(FancyArrowPatch((0.724, 0.53), (0.768, 0.53),
             arrowstyle="-|>", mutation_scale=10, color=INK, lw=1.0))

def box(y, h, text, fc="#F3F4F6"):
    ax.add_patch(FancyBboxPatch((0.778, y), 0.212, h,
                 boxstyle="round,pad=0.004,rounding_size=0.014",
                 fc=fc, ec="#888888", lw=0.75))
    ax.text(0.884, y + h/2, text, ha="center", va="center", fontsize=8.3,
            color=INK, linespacing=1.18)

box(0.58, 0.25, "Regenerate final turn\n(uniform nudge rule)")
ax.add_patch(FancyArrowPatch((0.884, 0.565), (0.884, 0.465),
             arrowstyle="-|>", mutation_scale=9, color=INK, lw=0.95))
box(0.22, 0.23, "Programmatic grader\n(numeric / tests / SQL)")
ax.text(0.884, 0.105, r"\textbf{effect = arm $-$ keep}", ha="center", va="center",
        fontsize=8.8, color=INK)

fig.savefig(os.path.join(FIGDIR, "fig0.pdf"))
plt.close(fig)
print("fig0 done")
