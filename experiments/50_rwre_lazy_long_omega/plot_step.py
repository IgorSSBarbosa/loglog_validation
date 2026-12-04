"""Panel (a) of the RWRE figure: one time step on the lazily revealed environment.

A schematic, not a simulation: the configuration is chosen by hand to show
the three things the text describes -- the walker reads its site and jumps,
then the environment is swept, and a swap of two unrevealed sites is skipped.

    python3 experiments/50_rwre_lazy_long_omega/plot_step.py OUTPUT.pdf

Copied from the article's images/rwre_step.py (user, 2026-12-04), so every figure
of the article has its script in this repository.
"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

BLUE, GREY, WHITE, RED = "#2b6fdb", "#c9c9c9", "white", "#e8602c"
P, E, U = "particle", "empty", "unrevealed"
FILL = {P: BLUE, E: WHITE, U: GREY}

# time t, before the step
row1 = [U, U, E, P, P, E, P, U, U, U]
walker1 = 4
# the walker has read a particle and jumped to the left
walker2 = 3
# one sweep with parity b = 0: bonds (0,1), (2,3), (4,5), (6,7), (8,9)
bonds = [(0, 1, "skip"), (2, 3, "swap"), (4, 5, "keep"), (6, 7, "swap"), (8, 9, "skip")]
row3 = list(row1)
for a, b, what in bonds:
    if what == "swap":
        row3[a], row3[b] = row3[b], row3[a]

S, GAP = 0.62, 1.0          # side of a square, distance between sites


def sites(ax, y, row, walker):
    for x, state in enumerate(row):
        ax.add_patch(Rectangle((x * GAP, y), S, S, facecolor=FILL[state],
                               edgecolor="black", linewidth=0.8))
    ax.add_patch(Rectangle((walker * GAP - 0.05, y - 0.05), S + 0.1, S + 0.1,
                           facecolor="none", edgecolor=RED, linewidth=2.4))


def arc(ax, x0, x1, y, rad, color, style="-", head="<|-|>", lw=1.2):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), connectionstyle=f"arc3,rad={rad}",
                                 arrowstyle=head, mutation_scale=9, color=color,
                                 linewidth=lw, linestyle=style))


fig, ax = plt.subplots(figsize=(5.6, 4.9))
y1, y2, y3 = 5.5, 2.9, 0.0
c = S / 2

ax.text(-0.3, y1 + 2.75, "(a) one time step", fontsize=10.5, ha="left")

# row 1: the walker reads its site and jumps
ax.text(-0.3, y1 + 1.95, r"time $t$: the walker reads $\eta_t(X_t)$ and jumps", fontsize=8.5, ha="left")
sites(ax, y1, row1, walker1)
xw = walker1 * GAP + c
arc(ax, xw, xw - GAP, y1 + S + 0.08, 0.6, RED, head="-|>", lw=1.5)
arc(ax, xw, xw + GAP, y1 + S + 0.08, -0.6, RED, head="-|>", lw=1.5)
ax.text(xw - 1.2 * GAP, y1 + S + 0.5, "left: $p$ if $\\eta=1$,\n$1-p$ if $\\eta=0$",
        fontsize=7.5, ha="right", va="center")
ax.text(xw + 1.2 * GAP, y1 + S + 0.5, "right:\notherwise", fontsize=7.5, ha="left", va="center")

# row 2: the walker has moved, the environment has not; then a sweep
ax.text(-0.3, y2 + 0.85, "the walker has jumped; then the environment is swept",
        fontsize=8.5, ha="left")
sites(ax, y2, row1, walker2)
for a, b, what in bonds:
    xa, xb = a * GAP + c, b * GAP + c
    if what == "swap":
        arc(ax, xa, xb, y2 - 0.1, 0.55, "black")
    elif what == "keep":
        arc(ax, xa, xb, y2 - 0.1, 0.55, "#9a9a9a")
    else:
        arc(ax, xa, xb, y2 - 0.1, 0.55, "#9a9a9a", style=(0, (1.5, 2)), head="-")
ax.text(4.5 * GAP + c - GAP / 2, y2 - 0.95,
        "one sweep, parity $b=0$: black bonds are swapped, grey ones are not,\n"
        "dotted ones join two unrevealed sites and are skipped",
        fontsize=7.5, ha="center", va="center")

# row 3: after the sweep
ax.text(-0.3, y3 + 0.85, "after the sweep: the states have moved, the walker has not",
        fontsize=8.5, ha="left")
sites(ax, y3, row3, walker2)

# legend
lx, ly = 0.0, -1.05
for k, (lab, col) in enumerate([("particle", BLUE), ("empty", WHITE), ("unrevealed", GREY)]):
    ax.add_patch(Rectangle((lx + 2.9 * k, ly), 0.36, 0.36, facecolor=col, edgecolor="black", linewidth=0.8))
    ax.text(lx + 2.9 * k + 0.5, ly + 0.18, lab, fontsize=7.5, va="center")
ax.add_patch(Rectangle((lx + 8.3, ly), 0.36, 0.36, facecolor="none", edgecolor=RED, linewidth=2.0))
ax.text(lx + 8.8, ly + 0.18, "walker", fontsize=7.5, va="center")

ax.set_xlim(-0.5, 10.3)
ax.set_ylim(-1.3, y1 + 3.1)
ax.set_aspect("equal")
ax.axis("off")
fig.savefig(sys.argv[1], bbox_inches="tight", pad_inches=0.05)
