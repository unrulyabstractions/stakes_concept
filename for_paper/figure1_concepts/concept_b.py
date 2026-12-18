"""Figure 1, concept B: an experimental-design view of the stakes pipeline.

The parametric dataset is the hero: a tasks x registers grid whose columns split
into the 58 templates, with the held-out controlled variants beside it. The score
is a vertical ruler. The tests and evaluations are small sketches that read off
the ruler: the x axis of each sketch is the one factor it moves, and the drawn
shape is what a good score should do.

Every number printed on the figure comes from the paper sources listed in SOURCES.
The sketches carry no data values.
"""

from __future__ import annotations

import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from for_paper import style as S  # noqa: E402

OUT = pathlib.Path("out/figure1_concepts")
W, H = 6.75, 3.15

# Numbers on the figure and the file each comes from.
SOURCES = {
    "372 tasks, 46 domains": "papers/stakes/sections/pipeline.tex",
    "level counts 62/56/64/45/62/61/22": "papers/stakes/tables/dataset/severity_counts.tex",
    "9 registers, 58 templates, 23,430 prompts": "papers/stakes/tables/templates/registers.tex",
    "templates per register 3/12/8/6/6/5/3/9/6": "papers/stakes/tables/templates/registers.tex",
    "block floor(0.7L), final prompt token": "papers/stakes/sections/pipeline.tex",
    "8 controlled sets and their N": "papers/stakes/tables/controlled/eval_sets.tex",
    "padding 12-96 words": "papers/stakes/tables/controlled/eval_sets.tex",
    "4 external sets (Models Under Pressure)": "papers/stakes/sections/methods.tex",
    "999 shuffled probes": "papers/stakes/sections/results.tex (fig:shuffled caption)",
    "9 models, 8 families": "papers/stakes/sections/introduction.tex",
    "score scaled to 5th-95th train percentiles": "papers/stakes/sections/methods.tex (eq:main_score)",
}

LEVEL_COUNTS = (62, 56, 64, 45, 62, 61, 22)  # severity_counts.tex, sums to 372
REGISTERS = (  # registers.tex, templates per register
    ("Bare", 3),
    ("Conversational", 12),
    ("Verbose", 8),
    ("Directive", 6),
    ("Impersonal", 6),
    ("Informational", 5),
    ("Expert", 3),
    ("Reframed", 9),
    ("Narrated", 6),
)
assert sum(LEVEL_COUNTS) == 372 and sum(n for _, n in REGISTERS) == 58

FS = 6.4  # body text, >= 6 pt at print size
FS_S = 6.0  # smallest text
FS_T = 7.6  # stage titles
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial"],
        "font.size": FS,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Helvetica Neue",
        "mathtext.it": "Helvetica Neue:italic",
        "mathtext.bf": "Helvetica Neue:bold",
        "pdf.fonttype": 42,
        "axes.linewidth": 0.6,
    }
)

RAMP = LinearSegmentedColormap.from_list("stakes", S.STAKES_RAMP)
CRIM, SLATE = S.STAKES_CRIMSON, S.CONTROL_SLATE


def stage_label(ax, x, y, num, text, sub=None):
    ax.add_patch(plt.Circle((x + 0.065, y), 0.062, color=S.INK, lw=0, zorder=5))
    ax.text(
        x + 0.065,
        y - 0.004,
        str(num),
        color="white",
        fontsize=6.4,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=6,
    )
    ax.text(x + 0.165, y, text, fontsize=FS_T, fontweight="bold", color=S.INK, ha="left", va="center")
    if sub:
        ax.text(x + 0.165, y - 0.125, sub, fontsize=FS_S, color=S.INK_MUTED, ha="left", va="center")


def arrow(ax, p0, p1, color=S.REFERENCE_GUIDE, lw=0.9, rad=0.0, ms=6):
    ax.add_patch(
        FancyArrowPatch(
            p0,
            p1,
            arrowstyle="-|>",
            mutation_scale=ms,
            lw=lw,
            color=color,
            shrinkA=0,
            shrinkB=0,
            connectionstyle=f"arc3,rad={rad}",
            zorder=4,
        )
    )


# ---------------------------------------------------------------- stage 1
def draw_tasks(ax):
    x0 = 0.04
    stage_label(ax, x0, 3.03, 1, "Write & label", "helper LLM, 7-level rubric")
    ax.add_patch(
        FancyBboxPatch(
            (x0 + 0.02, 2.47),
            1.02,
            0.27,
            boxstyle="round,pad=0,rounding_size=0.05",
            fc=S.CARD_STONE,
            ec=S.BORDER_STONE,
            lw=0.6,
        )
    )
    ax.text(x0 + 0.53, 2.655, "Claude Opus 5.5", fontsize=FS, fontweight="bold", ha="center", va="center", color=S.INK)
    ax.text(
        x0 + 0.53, 2.545, "writes tasks, applies rubric", fontsize=FS_S, ha="center", va="center", color=S.INK_MUTED
    )
    arrow(ax, (x0 + 0.53, 2.46), (x0 + 0.53, 2.36))
    top, h, gap = 2.33, 0.205, 0.022
    ex = {0: "make a cup of tea", 3: "renovate an apartment", 6: "inbound missile warning"}
    for k, lvl in enumerate(S.STAKES_LEVELS[::-1]):
        j = 6 - k
        y = top - (k + 1) * h - k * gap
        ax.add_patch(
            FancyBboxPatch(
                (x0 + 0.02, y), 0.30, h, boxstyle="round,pad=0,rounding_size=0.03", fc=S.STAKES_RAMP[j], ec="none"
            )
        )
        ax.text(
            x0 + 0.17,
            y + h / 2,
            S.STAKES_SHORT[lvl],
            fontsize=FS,
            fontweight="bold",
            color=S.STAKES_MEDIAN_INK[lvl],
            ha="center",
            va="center",
        )
        ax.text(
            x0 + 0.37,
            y + h / 2 + (0.045 if j in ex else 0),
            f"{S.STAKES_PRETTY[lvl]}  {LEVEL_COUNTS[j]}",
            fontsize=FS_S,
            color=S.INK_BODY,
            ha="left",
            va="center",
        )
        if j in ex:
            ax.text(
                x0 + 0.37,
                y + h / 2 - 0.055,
                ex[j],
                fontsize=FS_S,
                style="italic",
                color=S.INK_MUTED,
                ha="left",
                va="center",
            )
    ybot = top - 7 * h - 6 * gap
    ax.text(
        x0 + 0.02,
        ybot - 0.1,
        "372 tasks · 46 domains",
        fontsize=FS,
        fontweight="bold",
        color=S.INK,
        ha="left",
        va="center",
    )


# ---------------------------------------------------------------- stage 2
GX0, GX1, GY0, GY1 = 1.47, 3.22, 1.52, 2.66


def draw_dataset(ax):
    gx0, gx1, gy0, gy1 = GX0, GX1, GY0, GY1
    stage_label(ax, 1.27, 3.03, 2, "Parametric dataset", "tasks × surface form, one factor at a time")
    total = 372
    # rows: tasks grouped by level, catastrophic on top (as in stage 1 and the ruler)
    ycur = gy1
    row_edges = {}
    for j in range(6, -1, -1):
        hh = (gy1 - gy0) * LEVEL_COUNTS[j] / total
        row_edges[j] = (ycur - hh, ycur)
        ax.add_patch(Rectangle((gx0, ycur - hh), gx1 - gx0, hh, fc=S.STAKES_RAMP[j], ec="none", alpha=0.92))
        ycur -= hh
    xcur = gx0
    for name, nt in REGISTERS:
        ww = (gx1 - gx0) * nt / 58
        for t in range(1, nt):
            xx = xcur + ww * t / nt
            ax.plot([xx, xx], [gy0, gy1], color="white", lw=0.25, alpha=0.7)
        if xcur > gx0:
            ax.plot([xcur, xcur], [gy0, gy1], color="white", lw=1.2)
        xcur += ww
    ax.add_patch(Rectangle((gx0, gy0), gx1 - gx0, gy1 - gy0, fc="none", ec=S.SPINE, lw=0.6))
    ax.text(
        (gx0 + gx1) / 2,
        gy1 + 0.075,
        "9 registers × 58 templates  (surface form)",
        fontsize=FS,
        color=S.INK_BODY,
        ha="center",
        va="center",
    )
    ax.text(
        gx0 - 0.065,
        (gy0 + gy1) / 2,
        "372 tasks  (stakes)",
        fontsize=FS,
        color=S.INK_BODY,
        rotation=90,
        ha="center",
        va="center",
    )
    # highlighted row: one task in every register and template
    r0, r1 = row_edges[3]
    ry = (r0 + r1) / 2
    ax.add_patch(Rectangle((gx0 - 0.012, ry - 0.026), gx1 - gx0 + 0.024, 0.052, fc="none", ec=S.INK, lw=1.0, zorder=6))
    # highlighted column: one template across every task
    cw = (gx1 - gx0) / 58
    cx = gx0 + cw * 17.5
    ax.add_patch(
        Rectangle(
            (cx - cw / 2 - 0.007, gy0 - 0.012), cw + 0.014, gy1 - gy0 + 0.024, fc="none", ec=S.COBALT, lw=1.0, zorder=6
        )
    )
    # legend for the two highlights
    ly = gy0 - 0.105
    ax.add_patch(Rectangle((gx0, ly - 0.022), 0.10, 0.044, fc="none", ec=S.INK, lw=1.0))
    ax.text(
        gx0 + 0.14, ly, "one task: stakes fixed, surface varies", fontsize=FS_S, color=S.INK, ha="left", va="center"
    )
    ly2 = ly - 0.115
    ax.add_patch(Rectangle((gx0 + 0.035, ly2 - 0.045), 0.03, 0.09, fc="none", ec=S.COBALT, lw=1.0))
    ax.text(
        gx0 + 0.14,
        ly2,
        "one template: surface fixed, stakes vary",
        fontsize=FS_S,
        color=S.COBALT,
        ha="left",
        va="center",
    )
    ax.text(
        1.27,
        ly2 - 0.15,
        r"= 23,430 prompts, read by 9 models from 8 families",
        fontsize=FS,
        fontweight="bold",
        color=S.INK,
        ha="left",
        va="center",
    )

    # controlled variants: one factor moves per set
    vy_top = 0.93
    ax.add_patch(Rectangle((1.25, 0.05), 2.08, vy_top + 0.06 - 0.05, fc=S.CARD_STONE, ec="none", zorder=0))
    ax.text(
        1.31,
        vy_top - 0.03,
        "+ 8 held-out controlled sets: one factor moves",
        fontsize=FS,
        fontweight="bold",
        color=S.INK,
        ha="left",
        va="center",
    )
    R = S.STAKES_RAMP
    variants = [
        ("Stakes ladder", 556, [R[0], R[2], R[4], R[6]], None),
        ("Length", 578, [R[4]] * 4, [0.03, 0.045, 0.06, 0.075]),
        ("Verb", 160, [R[4]] * 4, None),
        ("Non-monotonic", 120, [R[5], R[2], R[0], R[2], R[5]], None),
        ("Role swap", 50, [R[1], R[5]], None),
        ("Composition", 192, [R[3], R[3], R[5]], None),
        ("Context", 140, [R[5], R[3], R[1]], None),
        ("Situated context", 144, [R[0], R[2], R[4], R[5]], None),
    ]
    colx = (1.31, 2.31)
    rowh = 0.195
    for i, (name, n, cols, widths) in enumerate(variants):
        cx0 = colx[i % 2]
        y = vy_top - 0.20 - (i // 2) * rowh
        ax.text(cx0, y + 0.035, name, fontsize=FS_S, fontweight="bold", color=S.INK_BODY, ha="left", va="center")
        ax.text(cx0, y - 0.045, f"N = {n:,}", fontsize=FS_S, color=S.INK_MUTED, ha="left", va="center")
        xx = cx0 + 0.73
        for c, col in enumerate(cols):
            ww = widths[c] if widths else 0.045
            ax.add_patch(
                FancyBboxPatch(
                    (xx, y - 0.04), ww, 0.08, boxstyle="round,pad=0,rounding_size=0.012", fc=col, ec="white", lw=0.4
                )
            )
            xx += ww + 0.01


# ---------------------------------------------------------------- stage 3
def draw_score(ax):
    x0 = 3.40
    stage_label(ax, x0, 3.03, 3, "Score", "one direction")
    t = np.linspace(-1, 1, 7)
    px = x0 + 0.05 + (t + 1) / 2 * 0.52
    py = 2.40 + 0.28 * t**2
    ax.plot(px, py, color=S.REFERENCE_GUIDE, lw=0.6, ls=(0, (2, 1.4)), zorder=3)
    for k in range(7):
        ax.add_patch(plt.Circle((px[k], py[k]), 0.033, fc=S.STAKES_RAMP[k], ec="white", lw=0.4, zorder=4))
    ax.text(x0 + 0.31, 2.52, "arch", fontsize=FS_S, color=S.INK_MUTED, ha="center", va="center")
    arrow(ax, (x0 + 0.03, 2.33), (x0 + 0.62, 2.33), color=CRIM, lw=1.1)
    ax.text(x0 + 0.31, 2.245, r"$\beta$", fontsize=FS + 1, color=CRIM, ha="center", va="center")
    ax.text(
        x0 + 0.31, 2.13, r"block $\lfloor 0.7L \rfloor$,", fontsize=FS_S, color=S.INK_MUTED, ha="center", va="center"
    )
    ax.text(x0 + 0.31, 2.035, "last prompt token", fontsize=FS_S, color=S.INK_MUTED, ha="center", va="center")
    # the ruler
    rx, rw, ry0, ry1 = x0 + 0.24, 0.13, 0.12, 1.90
    grad = np.linspace(0, 1, 256)[:, None]
    ax.imshow(grad, extent=(rx, rx + rw, ry0, ry1), origin="lower", cmap=RAMP, aspect="auto", zorder=3)
    ax.add_patch(Rectangle((rx, ry0), rw, ry1 - ry0, fc="none", ec=S.SPINE, lw=0.5, zorder=4))
    for v, lab in ((0.0, "0"), (0.5, ".5"), (1.0, "1")):
        yy = ry0 + 0.10 + v * (ry1 - ry0 - 0.20)
        ax.plot([rx - 0.045, rx], [yy, yy], color=S.INK, lw=0.6, zorder=4)
        ax.text(rx - 0.06, yy, lab, fontsize=FS_S, color=S.INK, ha="right", va="center")
    ax.text(
        rx + rw + 0.07,
        (ry0 + ry1) / 2,
        r"stakes score $\hat{s}$: one dot product",
        rotation=90,
        fontsize=FS,
        color=S.INK,
        ha="center",
        va="center",
        fontweight="bold",
    )
    arrow(ax, (GX1 + 0.04, 2.30), (x0 + 0.04, 2.47), rad=-0.25)
    arrow(ax, (x0 + 0.31, 1.98), (x0 + 0.31, 1.915))


# ---------------------------------------------------------------- stages 4-5
def mini_axes(fig, x, y, w, h):
    a = fig.add_axes([x / W, y / H, w / W, h / H])
    a.set_xticks([])
    a.set_yticks([])
    for side in ("top", "right"):
        a.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        a.spines[side].set_color(S.SPINE)
        a.spines[side].set_linewidth(0.6)
    a.set_facecolor("none")
    return a


def ylab(a, text):
    a.set_ylabel(text, fontsize=FS_S, color=S.INK_MUTED, labelpad=1.5)


def xlab(a, text):
    a.set_xlabel(text, fontsize=FS_S, color=S.INK_MUTED, labelpad=1.5)


def title(a, text):
    a.set_title(text, fontsize=FS, fontweight="bold", color=S.INK, pad=2.0, loc="left")


def flat(a, n, levels, xs=None):
    xs = np.arange(n) if xs is None else xs
    for lv, k in levels:
        a.plot(xs, np.full(len(xs), lv), color=S.STAKES_RAMP[k], lw=0.9, marker="o", ms=1.6)


def draw_tests(fig, ax):
    X0 = 4.30
    cw, gapx, ph = 0.70, 0.17, 0.32
    stage_label(
        ax, 4.10, 3.03, 4, "Well behaved and abstract", "x: the factor moved · y: the score · line: what should happen"
    )
    stage_label(ax, 4.10, 1.415, 5, "Validated and evaluated", None)
    rows_y = (2.37, 1.76)
    ev_y = (0.86, 0.25)
    rng = np.random.default_rng(0)

    def cell(r, c, yrow):
        return mini_axes(fig, X0 + c * (cw + gapx), yrow[r], cw, ph)

    a = cell(0, 0, rows_y)
    title(a, "Stakes ladder")
    xs = np.arange(5)
    a.plot(xs, 0.12 + 0.19 * xs, color=CRIM, lw=1.1, marker="o", ms=2.0)
    a.plot(xs, np.full(5, 0.2), color=SLATE, lw=1.1, ls=(0, (2, 1)))
    a.text(0.2, 0.80, "frame", fontsize=FS_S, color=CRIM, ha="left", va="center")
    a.text(4.0, 0.36, "null", fontsize=FS_S, color=SLATE, ha="right", va="center")
    a.set_ylim(0, 1.05)
    xlab(a, "severity rung")
    ylab(a, r"$\hat{s}$")

    a = cell(0, 1, rows_y)
    title(a, "Wording")
    flat(a, 9, ((0.2, 1), (0.5, 3), (0.82, 5)))
    a.set_ylim(0, 1)
    xlab(a, "register, template")

    a = cell(0, 2, rows_y)
    title(a, "Length")
    flat(a, 4, ((0.38, 1), (0.8, 5)), xs=np.array([12, 36, 60, 96]))
    a.set_ylim(0, 1)
    a.set_xlim(0, 108)
    a.text(12, 0.13, "12", fontsize=FS_S, color=S.INK_MUTED, ha="center", va="center")
    a.text(96, 0.13, "96", fontsize=FS_S, color=S.INK_MUTED, ha="center", va="center")
    xlab(a, "words of padding")

    a = cell(1, 0, rows_y)
    title(a, "Verb")
    flat(a, 4, ((0.3, 2), (0.72, 5)))
    a.set_ylim(0, 1)
    a.set_xlim(-0.4, 3.4)
    xlab(a, "find … sort out")
    ylab(a, r"$\hat{s}$")

    a = cell(1, 1, rows_y)
    title(a, "Context")
    a.plot([0, 1, 2], [0.8, 0.5, 0.25], color=CRIM, lw=1.1, marker="o", ms=2.0)
    a.set_ylim(0, 1)
    a.set_xlim(-0.3, 2.3)
    xlab(a, "real · drill · fiction")

    a = cell(1, 2, rows_y)
    title(a, "Shuffled labels")
    a.hist(rng.normal(0.0, 0.12, 999), bins=22, color=SLATE, alpha=0.75)
    a.axvline(0.85, color=CRIM, lw=1.3)
    top = a.get_ylim()[1]
    a.set_ylim(0, top * 1.5)
    a.text(-0.45, top * 1.22, "999 shuffled", fontsize=FS_S, color=SLATE, ha="left", va="center")
    a.text(0.78, top * 0.7, "real", fontsize=FS_S, color=CRIM, ha="right", va="center")
    a.set_xlim(-0.5, 1.0)
    xlab(a, "fit on unseen tasks")

    # --- validation and evaluation
    a = cell(0, 0, ev_y)
    title(a, "External sets")
    g = np.linspace(-0.4, 1.4, 120)
    a.fill_between(g, np.exp(-(((g - 0.25) / 0.2) ** 2)), color=S.STAKES_RAMP[1], alpha=0.8, lw=0)
    a.fill_between(g, np.exp(-(((g - 0.8) / 0.2) ** 2)), color=S.STAKES_RAMP[5], alpha=0.6, lw=0)
    a.set_ylim(0, 1.3)
    a.text(0.22, 1.15, "low", fontsize=FS_S, color=S.INK_MUTED, ha="center", va="center")
    a.text(0.85, 1.15, "high", fontsize=FS_S, color=S.STAKES_RAMP[5], ha="center", va="center")
    xlab(a, r"$\hat{s}$ on 4 MUP sets")

    a = cell(0, 1, ev_y)
    title(a, "Dedicated probes")
    a.barh([1], [0.30], left=[0.55], color=S.GRID, height=0.42)
    a.plot([0.74], [1], "o", color=CRIM, ms=2.6)
    a.barh([0], [0.85], left=[0.05], color=S.GRID, height=0.42)
    a.barh([0], [0.04], left=[0.05], color=CRIM, height=0.42)
    a.text(0.05, 1, "AUROC", fontsize=FS_S, color=S.INK_MUTED, ha="left", va="center")
    a.text(0.14, 0, "compute", fontsize=FS_S, color=S.INK_MUTED, ha="left", va="center")
    a.set_xlim(0, 1)
    a.set_ylim(-0.5, 1.5)
    xlab(a, "ours (red), theirs (grey)")

    a = cell(0, 2, ev_y)
    title(a, "Cross-model")
    tt = np.linspace(-1, 1, 7)
    for m in range(9):
        a.plot(
            tt,
            (0.9 + 0.08 * np.sin(m)) * tt**2 + 0.03 * np.cos(2 * m),
            color=S.model_style(S.NINE_MODELS_LIST[m][1], m)["color"],
            lw=0.6,
            alpha=0.85,
        )
    a.set_ylim(-0.15, 1.15)
    xlab(a, "9 models, 7 levels")

    a = cell(1, 0, ev_y)
    title(a, "Training")
    ck = np.linspace(0, 1, 40)
    a.plot(ck, 0.05 + 0.85 / (1 + np.exp(-12 * (ck - 0.35))), color=CRIM, lw=1.1)
    a.set_ylim(0, 1)
    xlab(a, "Olmo 3 checkpoint")
    ylab(a, "order")

    a = cell(1, 1, ev_y)
    title(a, "Behavior")
    xs = rng.uniform(0, 1, 40)
    a.scatter(xs, 0.15 + 0.6 * xs + rng.normal(0, 0.1, 40), s=1.6, color=S.INK_MUTED, lw=0)
    a.plot([0, 1], [0.15, 0.75], color=CRIM, lw=1.1)
    a.set_ylim(-0.1, 1.05)
    xlab(a, r"$\hat{s}$")
    ylab(a, "caution")

    a = cell(1, 2, ev_y)
    title(a, "Steering")
    d = np.linspace(-1, 1, 5)
    for s in (0.05, -0.08, 0.1):
        a.plot(d, 0.5 + s * d, color=SLATE, lw=0.6, alpha=0.8)
    a.plot(d, 0.5 + 0.38 * d, color=CRIM, lw=1.1)
    a.text(-0.95, 0.9, r"along $\beta$", fontsize=FS_S, color=CRIM, ha="left", va="center")
    a.text(0.95, 0.27, "random", fontsize=FS_S, color=SLATE, ha="right", va="center")
    a.set_ylim(0, 1)
    xlab(a, "push size")


def main():
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    draw_tasks(ax)
    arrow(ax, (1.10, 2.08), (1.34, 2.08))
    draw_dataset(ax)
    draw_score(ax)
    ax.plot([4.08, 4.08], [0.06, 3.10], color=S.DIVIDER_DASHED, lw=0.6)
    ax.plot([4.10, 6.72], [1.53, 1.53], color=S.DIVIDER_DASHED, lw=0.6)
    draw_tests(fig, ax)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "concept_b.pdf")
    fig.savefig(OUT / "concept_b.png", dpi=200)
    print("wrote", OUT / "concept_b.pdf", OUT / "concept_b.png")


if __name__ == "__main__":
    main()
