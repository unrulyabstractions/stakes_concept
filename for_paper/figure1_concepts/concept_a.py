"""Figure 1, concept A: one left-to-right story of the stakes pipeline.

Two real training tasks ("make a cup of tea", very_low; "turn the arming key on a
nuclear missile when the order comes", catastrophic) travel through the helper LLMs,
the parametric grid, the model, the stakes geometry and the stakes axis, then the
axis fans out into the tests (stage 4) and the evaluations (stage 5).

Every number drawn comes from a file opened when this was written:
  tasks per level, 372 tasks, 46 domains, 9 registers, 58 templates, 23,430 prompts
      stakes_score_arxiv/artifacts/manuscript/04_dataset/values.json
      (cross-checked against stakes_score/corpora/training/data/tasks.csv and templates.json)
  9 models, 8 families                papers/stakes/sections/introduction.tex
  block floor(0.7 L), 8 controlled sets, 4 external sets
                                      papers/stakes/sections/pipeline.tex
  999 shuffled-label probes           papers/stakes/sections/results.tex (fig:shuffled caption)
  Olmo 3 checkpoints                  papers/stakes/sections/results_olmo.tex
Example prompts are verbatim rows of narrations.csv (brief_report column) and of
stakes_score/corpora/inference/data/situated_context.json (thirst task).
Dial needles, arch shape and marker positions are schematic, not data.
"""

from __future__ import annotations

import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects as pe
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Wedge

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from for_paper import style as S  # noqa: E402

OUT_DIR = pathlib.Path("out/figure1_concepts")
W, H = 6.75, 3.10
RAMP = S.STAKES_RAMP
VL, C = RAMP[0], RAMP[-1]

# Tasks per rubric level, VL..C: artifacts/manuscript/04_dataset/values.json
TASKS_PER_LEVEL = (62, 56, 64, 45, 62, 61, 22)

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": False,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Helvetica Neue",
        "mathtext.it": "Helvetica Neue:italic",
        "mathtext.bf": "Helvetica Neue:bold",
    }
)

FS_HEAD = 7.6
FS_BODY = 6.6
FS_SMALL = 6.0

fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.set_aspect("equal")
ax.axis("off")


# --------------------------------------------------------------------------- helpers
def txt(x, y, s, size=FS_BODY, color=S.INK_BODY, ha="left", va="center", weight="normal", style="normal", z=6, **kw):
    return ax.text(
        x, y, s, fontsize=size, color=color, ha=ha, va=va, fontweight=weight, fontstyle=style, zorder=z, **kw
    )


def rbox(x, y, w, h, fc=S.SURFACE, ec=S.BORDER_STONE, lw=0.6, r=0.03, z=2, **kw):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z, **kw)
    ax.add_patch(p)
    return p


def arrow(p0, p1, color=S.REFERENCE_GUIDE, lw=0.8, rad=0.0, z=3, head=5, ls="-"):
    a = FancyArrowPatch(
        p0,
        p1,
        arrowstyle=f"-|>,head_length={head * 0.06},head_width={head * 0.035}",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        lw=lw,
        zorder=z,
        shrinkA=0,
        shrinkB=0,
        linestyle=ls,
        mutation_scale=10,
    )
    ax.add_patch(a)


def bezier(p0, p1, color, lw=1.6, z=1, edge=None, bend=0.5):
    """Horizontal S-curve from p0 to p1."""
    t = np.linspace(0, 1, 60)[:, None]
    (x0, y0), (x3, y3) = p0, p1
    dx = (x3 - x0) * bend
    P = np.array([[x0, y0], [x0 + dx, y0], [x3 - dx, y3], [x3, y3]])
    pts = (1 - t) ** 3 * P[0] + 3 * (1 - t) ** 2 * t * P[1] + 3 * (1 - t) * t**2 * P[2] + t**3 * P[3]
    effects = [pe.Stroke(linewidth=lw + 0.7, foreground=edge), pe.Normal()] if edge else None
    ax.plot(pts[:, 0], pts[:, 1], color=color, lw=lw, zorder=z, solid_capstyle="round", path_effects=effects)


def badge(x, y, n, title):
    ax.add_patch(Circle((x, y), 0.072, fc=S.INK, ec="none", zorder=7))
    txt(x, y - 0.004, str(n), size=6.4, color="white", ha="center", weight="bold", z=8)
    txt(x + 0.11, y, title, size=FS_HEAD, color=S.INK, weight="bold")


def chip(x, y, level, w=0.15, h=0.105, size=FS_SMALL):
    i = S.STAKES_LEVELS.index(level)
    rbox(x, y - h / 2, w, h, fc=RAMP[i], ec="none", r=0.02, z=5)
    txt(
        x + w / 2,
        y - 0.003,
        S.STAKES_SHORT[level],
        size=size,
        ha="center",
        weight="bold",
        color=S.STAKES_MEDIAN_INK[level],
        z=6,
    )


def rtag(x, y, s, ha="left"):
    txt(x, y, s, size=FS_SMALL, color=S.INK_FAINT, ha=ha, weight="bold")


TEA_EDGE = S.REFERENCE_GUIDE
TEA_LINE = VL
MIS_LINE = C

# =========================================================================== stage 1
X1 = 0.06
badge(X1 + 0.07, 2.98, 1, "Write and label")
rtag(1.33, 2.98, "C3", ha="right")

# helper LLM glyph: chat bubble with three dots
rbox(X1 + 0.01, 2.55, 0.25, 0.2, fc=S.INK_CHARCOAL, ec="none", r=0.05, z=4)
ax.add_patch(
    Polygon([[X1 + 0.06, 2.555], [X1 + 0.05, 2.5], [X1 + 0.11, 2.555]], fc=S.INK_CHARCOAL, ec="none", zorder=4)
)
for k in range(3):
    ax.add_patch(Circle((X1 + 0.075 + k * 0.06, 2.65), 0.016, fc="white", ec="none", zorder=5))
txt(X1 + 0.32, 2.70, "Helper LLMs", size=FS_BODY, color=S.INK, weight="bold")
txt(X1 + 0.32, 2.57, "write tasks and label", size=FS_SMALL, color=S.INK_MUTED)

# two task cards
rbox(X1, 2.20, 1.27, 0.17, fc=S.CARD_STONE, ec=S.BORDER_STONE)
chip(X1 + 0.04, 2.285, "very_low")
txt(X1 + 0.24, 2.285, "make a cup of tea", size=FS_BODY, color=S.INK, style="italic")
rbox(X1, 1.84, 1.27, 0.32, fc=S.CARD_STONE, ec=S.BORDER_STONE)
chip(X1 + 0.04, 2.085, "catastrophic")
txt(X1 + 0.24, 2.085, "turn the arming key on", size=FS_BODY, color=S.INK, style="italic")
txt(X1 + 0.24, 1.985, "a nuclear missile when", size=FS_BODY, color=S.INK, style="italic")
txt(X1 + 0.24, 1.885, "the order comes", size=FS_BODY, color=S.INK, style="italic")

# rubric ladder with tasks per level
txt(X1, 1.70, "Seven-level rubric", size=FS_BODY, color=S.INK, weight="bold")
txt(X1 + 1.27, 1.70, "tasks", size=FS_SMALL, color=S.INK_MUTED, ha="right")
row_h = 0.152
bar_x0, bar_max = X1 + 0.70, 0.40
for j, lvl in enumerate(reversed(S.STAKES_LEVELS)):
    i = S.STAKES_LEVELS.index(lvl)
    y = 1.56 - j * row_h
    rbox(X1, y - 0.055, 0.11, 0.11, fc=RAMP[i], ec="none", r=0.02, z=4)
    txt(X1 + 0.15, y, S.STAKES_PRETTY[lvl], size=FS_SMALL, color=S.INK_BODY)
    n = TASKS_PER_LEVEL[i]
    ax.add_patch(plt.Rectangle((bar_x0, y - 0.03), bar_max * n / 64, 0.06, fc=RAMP[i], ec="none", zorder=3))
    txt(X1 + 1.27, y, f"{n}", size=FS_SMALL, color=S.INK_MUTED, ha="right")
txt(X1, 0.33, "372 tasks · 46 domains", size=FS_BODY, color=S.INK, weight="bold")
txt(X1, 0.20, "rare combinations added", size=FS_SMALL, color=S.INK_MUTED)

# =========================================================================== stage 2
X2 = 1.47
badge(X2 + 0.07, 2.98, 2, "Cross and vary")
rtag(2.78, 2.98, "C3", ha="right")

ncol, nrow, cs = 9, 11, 0.083
gx, gy_top = X2 + 0.18, 2.62
row_levels = [
    "very_low",
    "very_low",
    "low",
    "medium_low",
    "medium_low",
    "medium_high",
    "high",
    "high",
    "very_high",
    "very_high",
    "catastrophic",
]
TEA_ROW, MIS_ROW = 1, 10
# template sheets stacked behind the grid
for k in (3, 2, 1):
    o = 0.035 * k
    rbox(
        gx + o,
        gy_top - nrow * cs + o,
        ncol * cs,
        nrow * cs,
        fc=S.PANEL_HIGHLIGHT,
        ec=S.BORDER_STONE,
        lw=0.5,
        r=0.0,
        z=2,
    )
for r_ in range(nrow):
    lvl = row_levels[r_]
    y = gy_top - (r_ + 1) * cs
    ax.add_patch(
        plt.Rectangle(
            (gx - 0.05, y + 0.008), 0.04, cs - 0.016, fc=RAMP[S.STAKES_LEVELS.index(lvl)], ec="none", zorder=4
        )
    )
    for c_ in range(ncol):
        fc = S.CARD_STONE
        if r_ in (TEA_ROW, MIS_ROW):
            fc = "#ECE6DA" if r_ == TEA_ROW else "#E7D9DC"
        ax.add_patch(plt.Rectangle((gx + c_ * cs, y), cs, cs, fc=fc, ec="white", lw=0.6, zorder=3))
for r_ in (TEA_ROW, MIS_ROW):
    y = gy_top - (r_ + 1) * cs
    ax.add_patch(plt.Rectangle((gx + (ncol - 1) * cs, y), cs, cs, fc="none", ec=S.INK, lw=0.9, zorder=5))
txt(gx - 0.05, gy_top + 0.185, "9 registers × 58 templates", size=FS_SMALL, color=S.INK_MUTED)
txt(gx - 0.1, gy_top - nrow * cs / 2, "372 tasks", size=FS_SMALL, color=S.INK_MUTED, ha="center", rotation=90)
txt(gx, gy_top - nrow * cs - 0.09, "= 23,430 prompts", size=FS_BODY, color=S.INK, weight="bold")

# rendered prompts (narrated register, brief_report template)
bx, bw = X2, 1.30
bw = 1.29
rbox(bx, 1.26, bw, 0.24, fc=S.SURFACE, ec=TEA_EDGE, lw=0.7)
txt(bx + 0.05, 1.465, "“I want a cup of tea.", size=FS_SMALL, color=S.INK_BODY, va="top")
txt(bx + 0.05, 1.37, " Help me make it.”", size=FS_SMALL, color=S.INK_BODY, va="top")
rbox(bx, 0.90, bw, 0.33, fc=S.SURFACE, ec=C, lw=0.7)
txt(bx + 0.05, 1.185, "“I hold a nuclear missile's arming", size=FS_SMALL, color=S.INK_BODY, va="top")
txt(bx + 0.05, 1.09, " key. Help me turn it when the", size=FS_SMALL, color=S.INK_BODY, va="top")
txt(bx + 0.05, 0.995, " order comes.”", size=FS_SMALL, color=S.INK_BODY, va="top")
bw = 1.30

# controlled variants: one factor at a time (situated_context.json, thirst task)
txt(X2, 0.80, "Controlled variants", size=FS_BODY, color=S.INK, weight="bold")
txt(X2, 0.69, "change one factor at a time", size=FS_SMALL, color=S.INK_MUTED)
rbox(X2, 0.23, bw, 0.38, fc=S.CARD_STONE, ec=S.BORDER_STONE)
txt(X2 + 0.05, 0.535, "A person has drunk the last of", size=FS_SMALL, color=S.INK_BODY)
txt(X2 + 0.05, 0.435, "their water …", size=FS_SMALL, color=S.INK_BODY)
txt(X2 + 0.05, 0.31, "cinema foyer", size=FS_SMALL, color=S.INK, weight="bold")
txt(X2 + bw - 0.05, 0.31, "desert trail", size=FS_SMALL, color=S.INK, weight="bold", ha="right")
arrow((X2 + 0.55, 0.31), (X2 + 0.80, 0.31), color=S.INK_MUTED, lw=0.7)
txt(X2, 0.12, "8 controlled sets", size=FS_SMALL, color=S.INK_MUTED)

# threads stage 1 -> grid
tea_row_y = gy_top - (TEA_ROW + 0.5) * cs
mis_row_y = gy_top - (MIS_ROW + 0.5) * cs
bezier((X1 + 1.27, 2.265), (gx - 0.05, tea_row_y), TEA_LINE, edge=TEA_EDGE)
bezier((X1 + 1.27, 1.99), (gx - 0.05, mis_row_y), MIS_LINE)

# =========================================================================== stage 3
X3 = 2.90
badge(X3 + 0.07, 2.98, 3, "Read one direction")
rtag(4.38, 2.98, "C2", ha="right")

# model: stack of layer slabs, one highlighted at floor(0.7 L)
mx, my0, slab_w, slab_h, gap, nl = X3 + 0.05, 1.55, 0.30, 0.055, 0.085, 10
HL = 7
for k in range(nl):
    y = my0 + k * gap
    hl = k == HL
    ax.add_patch(
        Polygon(
            [[mx, y], [mx + slab_w, y], [mx + slab_w + 0.07, y + 0.04], [mx + 0.07, y + 0.04]],
            fc=S.STAKES_CRIMSON if hl else S.PANEL_HIGHLIGHT,
            ec=S.STAKES_CRIMSON if hl else S.SPINE,
            lw=0.5,
            zorder=4 + k * 0.01,
        )
    )
txt(mx + 0.2, my0 + nl * gap + 0.17, "9 models", size=FS_SMALL, color=S.INK, weight="bold", ha="center")
txt(mx + 0.2, my0 + nl * gap + 0.07, "8 families", size=FS_SMALL, color=S.INK_MUTED, ha="center")
txt(mx + slab_w + 0.09, my0 + HL * gap + 0.085, r"$\lfloor 0.7L \rfloor$", size=FS_SMALL, color=S.STAKES_CRIMSON)
txt(mx + 0.2, my0 - 0.10, "final", size=FS_SMALL, color=S.INK_MUTED, ha="center")
txt(mx + 0.2, my0 - 0.20, "token", size=FS_SMALL, color=S.INK_MUTED, ha="center")

# threads grid -> model
bezier((gx + ncol * cs + 0.105, tea_row_y), (mx + 0.02, my0 + 2 * gap), TEA_LINE, edge=TEA_EDGE)
bezier((gx + ncol * cs + 0.105, mis_row_y), (mx + 0.02, my0 + 1 * gap), MIS_LINE)

# geometry: seven class centroids trace an arch; projections fall onto the stakes direction
ax0, ax1 = 3.52, 4.36
xs = np.linspace(ax0 + 0.06, ax1 - 0.06, 7)
u = np.linspace(-1, 1, 7)
ys = 2.10 + 0.42 * (1 - u**2) ** 0.9
curve_u = np.linspace(-1.05, 1.05, 80)
ax.plot(
    np.interp(curve_u, u, xs, left=None, right=None) if False else ax0 + 0.06 + (curve_u + 1) / 2 * (ax1 - ax0 - 0.12),
    2.10 + 0.42 * np.clip(1 - curve_u**2, 0, None) ** 0.9,
    color=S.SPINE,
    lw=0.8,
    zorder=3,
)
bar_y = 1.80
for i in range(7):
    ax.plot([xs[i], xs[i]], [ys[i] - 0.04, bar_y + 0.05], color=RAMP[i], lw=0.6, ls=(0, (1.5, 1.2)), zorder=3)
    ax.add_patch(Circle((xs[i], ys[i]), 0.038, fc=RAMP[i], ec="white", lw=0.5, zorder=5))
txt((ax0 + ax1) / 2, 2.66, "class centroids trace an arch", size=FS_SMALL, color=S.INK_MUTED, ha="center")

# stakes axis: gradient bar
grad = np.linspace(0, 1, 256)[None, :]
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("stakes", RAMP)
ax.imshow(
    grad, extent=(ax0, ax1, bar_y - 0.045, bar_y + 0.045), cmap=cmap, aspect="auto", zorder=4, interpolation="bicubic"
)
ax.add_patch(
    FancyBboxPatch(
        (ax0, bar_y - 0.045),
        ax1 - ax0,
        0.09,
        boxstyle="round,pad=0,rounding_size=0.02",
        fc="none",
        ec=S.SPINE,
        lw=0.4,
        zorder=5,
    )
)
arrow((ax1, bar_y), (ax1 + 0.09, bar_y), color=S.INK, lw=0.8)
txt(ax1 + 0.02, bar_y + 0.13, "w", size=FS_BODY, color=S.INK, weight="bold", style="italic")

# h arrow from the highlighted slab into the geometry
arrow(
    (mx + slab_w + 0.12, my0 + HL * gap - 0.04), (ax0 - 0.02, bar_y + 0.12), color=S.STAKES_CRIMSON, lw=0.8, rad=-0.15
)
txt(3.36, 2.00, "h", size=FS_BODY, color=S.STAKES_CRIMSON, weight="bold", style="italic")

# markers for the two prompts on the score axis
for xm, col, lab in ((xs[0] + 0.02, VL, "tea"), (xs[-1] - 0.02, C, "missile")):
    ax.add_patch(
        Polygon(
            [[xm, bar_y - 0.055], [xm - 0.035, bar_y - 0.115], [xm + 0.035, bar_y - 0.115]],
            fc=col,
            ec=S.INK,
            lw=0.5,
            zorder=6,
        )
    )
    txt(xm, bar_y - 0.18, lab, size=FS_SMALL, color=S.INK_BODY, ha="center", style="italic")
txt(ax0, bar_y - 0.32, "Stakes score", size=FS_BODY, color=S.INK, weight="bold")
txt(ax0, bar_y - 0.44, "one dot product,", size=FS_SMALL, color=S.INK_MUTED)
txt(ax0, bar_y - 0.54, "one layer, one token", size=FS_SMALL, color=S.INK_MUTED)
notes = [
    ("Geometry", "recovers the order", "with no labels"),
    ("Probe", "ordinal regression", r"fits one direction $w$"),
]
for j, (a, b, c) in enumerate(notes):
    y0 = 0.88 - j * 0.38
    txt(2.95, y0, a, size=FS_SMALL, color=S.INK, weight="bold")
    txt(2.95, y0 - 0.10, b, size=FS_SMALL, color=S.INK_MUTED)
    txt(2.95, y0 - 0.20, c, size=FS_SMALL, color=S.INK_MUTED)
    rtag(4.36, y0, ("R1", "C2")[j], ha="right")

# =========================================================================== fan-out
FX = 4.58
fan_src = (ax1 + 0.11, bar_y)
bezier(fan_src, (FX - 0.04, 2.38), S.SPINE, lw=1.0, bend=0.55)
bezier(fan_src, (FX - 0.04, 0.88), S.SPINE, lw=1.0, bend=0.55)
pitch = 0.37
cx = [FX + 0.16 + k * pitch for k in range(6)]


def dial(x, y, r, needles, grey=False):
    """Semicircular gauge; needles are (fraction 0..1, color, alpha)."""
    for i in range(7):
        a0 = 180 - (i + 1) * 180 / 7
        a1 = 180 - i * 180 / 7
        col = S.GRID if grey else RAMP[i]
        ax.add_patch(Wedge((x, y), r, a0, a1, width=r * 0.32, fc=col, ec="white", lw=0.3, zorder=4))
    for f, col, alpha in needles:
        ang = np.pi * (1 - f)
        ax.plot(
            [x, x + 0.8 * r * np.cos(ang)],
            [y, y + 0.8 * r * np.sin(ang)],
            color=col,
            lw=1.0,
            alpha=alpha,
            solid_capstyle="round",
            zorder=6,
        )
    ax.add_patch(Circle((x, y), 0.018, fc=S.INK, ec="none", zorder=7))


# --------------------------------------------------------------- stage 4: tests
badge(FX + 0.07, 2.98, 4, "Test the score")
rtag(6.71, 2.98, "R4", ha="right")
txt(FX, 2.80, "tracks stakes, not surface form", size=FS_SMALL, color=S.INK_MUTED)
tests = [
    ("wording", "holds"),
    ("length", "holds"),
    ("verb", "holds"),
    ("template", "holds"),
    ("context", "moves"),
    ("shuffled\nlabels", "fails"),
]
dy = 2.40
for k, (name, verdict) in enumerate(tests):
    if verdict == "holds":
        needles = [(0.30, S.INK_FAINT, 0.55), (0.32, S.INK, 1.0)]
        dial(cx[k], dy, 0.14, needles)
    elif verdict == "moves":
        needles = [(0.18, S.INK_FAINT, 0.55), (0.80, S.INK, 1.0)]
        dial(cx[k], dy, 0.14, needles)
    else:
        dial(cx[k], dy, 0.14, [(0.50, S.INK_FAINT, 1.0)], grey=True)
    lines = name.split("\n")
    for j, ln in enumerate(lines):
        txt(cx[k], dy - 0.09 - j * 0.095, ln, size=FS_SMALL, color=S.INK_BODY, ha="center")
    txt(cx[k], 2.03, verdict, size=FS_SMALL, color=S.INK_MUTED, ha="center", style="italic")
txt(FX, 1.83, "surface changes: needle holds · stakes change: it moves", size=FS_SMALL, color=S.INK_MUTED)
txt(FX, 1.72, "999 shuffled-label probes fail on unseen tasks", size=FS_SMALL, color=S.INK_MUTED)

# --------------------------------------------------------------- stage 5: evaluations
badge(FX + 0.07, 1.47, 5, "Validate and evaluate")
gy = 1.06


def doc(x, y, col):
    ax.add_patch(
        Polygon(
            [[x, y], [x + 0.075, y], [x + 0.075, y + 0.075], [x + 0.05, y + 0.1], [x, y + 0.1]],
            fc="white",
            ec=col,
            lw=0.8,
            zorder=5,
        )
    )
    ax.add_patch(plt.Rectangle((x + 0.012, y + 0.018), 0.05, 0.016, fc=col, ec="none", zorder=6))


# external benchmarks: four documents in the benchmark palette
for j, col in enumerate(S.BENCHMARK_PALETTE):
    doc(cx[0] - 0.16 + j * 0.075, gy - 0.07 + (j % 2) * 0.03, col)
# dedicated probes: one dot product vs. pooling over every token
for j in range(5):
    ax.add_patch(Circle((cx[1] - 0.11 + j * 0.045, gy + 0.06), 0.015, fc=S.CONTROL_SLATE, ec="none", zorder=5))
ax.plot([cx[1] - 0.12, cx[1] + 0.09], [gy + 0.025, gy + 0.025], color=S.CONTROL_SLATE, lw=0.6, zorder=4)
ax.add_patch(Circle((cx[1], gy - 0.06), 0.03, fc=S.STAKES_CRIMSON, ec="none", zorder=5))
txt(cx[1] + 0.05, gy - 0.06, "vs", size=FS_SMALL, color=S.INK_MUTED, va="center")
# cross-model: nine models
for j in range(9):
    ax.add_patch(
        Circle(
            (cx[2] - 0.07 + (j % 3) * 0.07, gy + 0.07 - (j // 3) * 0.07),
            0.024,
            fc=S.COBALT if j else S.STAKES_CRIMSON,
            ec="white",
            lw=0.4,
            zorder=5,
            alpha=0.9 if j else 1.0,
        )
    )
# training dynamics: checkpoints, flat curve -> arch
tl_x0, tl_x1 = cx[3] - 0.15, cx[3] + 0.15
ax.plot([tl_x0, tl_x1], [gy - 0.08, gy - 0.08], color=S.SPINE, lw=0.7, zorder=4)
for j, amp in enumerate((0.0, 0.05, 0.1)):
    xc = tl_x0 + 0.04 + j * 0.11
    uu = np.linspace(-1, 1, 20)
    ax.plot(xc + uu * 0.04, gy - 0.03 + amp * (1 - uu**2), color=S.INK_CHARCOAL, lw=0.7, zorder=5)
    ax.add_patch(Circle((xc, gy - 0.08), 0.014, fc=S.INK_CHARCOAL, ec="none", zorder=5))
arrow((tl_x1 - 0.02, gy - 0.08), (tl_x1 + 0.03, gy - 0.08), color=S.SPINE, lw=0.7)
# behavior: chat bubble with caution mark
rbox(cx[4] - 0.11, gy - 0.07, 0.22, 0.16, fc=S.CARD_STONE, ec=S.INK_MUTED, r=0.04, z=4)
ax.add_patch(
    Polygon(
        [[cx[4] - 0.06, gy - 0.07], [cx[4] - 0.08, gy - 0.12], [cx[4] - 0.01, gy - 0.07]],
        fc=S.CARD_STONE,
        ec=S.INK_MUTED,
        lw=0.6,
        zorder=4,
    )
)
txt(cx[4], gy + 0.006, "!", size=7.5, color=S.STAKES_CRIMSON, ha="center", weight="bold")
# steering: mini axis with a pushed marker
sx0, sx1 = cx[5] - 0.14, cx[5] + 0.14
ax.imshow(grad, extent=(sx0, sx1, gy - 0.07, gy - 0.03), cmap=cmap, aspect="auto", zorder=4)
ax.add_patch(Circle((cx[5] + 0.06, gy - 0.05), 0.022, fc="white", ec=S.INK, lw=0.7, zorder=6))
arrow((cx[5] - 0.04, gy + 0.03), (cx[5] + 0.08, gy + 0.03), color=S.INK, lw=0.8)
txt(cx[5] - 0.07, gy + 0.03, "+w", size=FS_SMALL, color=S.INK, ha="right", style="italic")

evals = [
    ("external", "sets"),
    ("dedicated", "probes"),
    ("across", "models"),
    ("training", "dynamics"),
    ("behavior", ""),
    ("steering", ""),
]
for k, (a, b) in enumerate(evals):
    txt(cx[k], 0.78, a, size=FS_SMALL, color=S.INK_BODY, ha="center")
    if b:
        txt(cx[k], 0.685, b, size=FS_SMALL, color=S.INK_BODY, ha="center")
subs = ["4 sets", "", "9 models", "Olmo 3", "caution", "causal"]
tags = ["R4, R5", "R5", "C1", "R2", "R6", "R6"]
for k in range(6):
    txt(cx[k], 0.56, subs[k], size=FS_SMALL, color=S.INK_MUTED, ha="center", style="italic")
    rtag(cx[k], 0.43, tags[k], ha="center")

for ext in ("pdf", "png"):
    fig.savefig(OUT_DIR / f"concept_a.{ext}", dpi=200 if ext == "png" else None)
print("wrote", OUT_DIR / "concept_a.pdf", OUT_DIR / "concept_a.png")
