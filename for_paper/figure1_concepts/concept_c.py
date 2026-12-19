"""Figure 1, concept C: a claims map.

The stakes score sits in the centre as a gauge. Spokes carry the test or
evaluation that supports each finding R1-R6 of the introduction. The tests of
the score itself (is it well behaved and abstract?) sit above the hub; the
validations against the outside world sit below it. The generation pipeline
that produces the score is a compact strip on the left.

Every number drawn comes from the paper source:
  sections/introduction.tex : 9 models, 8 families, 7-level rubric, R1-R6
  sections/pipeline.tex     : 372 tasks, 46 domains, 9 registers, 58 templates,
                              23,430 prompts, block floor(0.7L), final prompt token,
                              eight controlled sets, four external sets
  sections/results.tex      : two to five stakes levels (fig:robustness Description)
The gauge needle position is decorative and encodes no value.
"""

from __future__ import annotations

import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Wedge, FancyArrowPatch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from for_paper import style as S  # noqa: E402

OUT = pathlib.Path("out/figure1_concepts")
W, H = 6.75, 3.1

plt.rcParams.update(
    {
        "font.family": ["Helvetica Neue", "Helvetica", "Arial"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "text.color": S.INK_BODY,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Helvetica Neue",
        "mathtext.it": "Helvetica Neue:italic",
    }
)

TEST_INK = S.COBALT  # tests of the score itself
EVAL_INK = S.FOREST  # validation and evaluation
TEST_FILL = S.BLUE_FILL
EVAL_FILL = S.GREEN_FILL


def rbox(ax, x, y, w, h, fc, ec, lw=0.7, r=0.06, z=1):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z)
    ax.add_patch(p)
    return p


def badge(ax, x, y, text, color, r=0.085, fs=6.6):
    ax.add_patch(Circle((x, y), r, fc=color, ec="none", zorder=6))
    ax.text(x, y - 0.003, text, ha="center", va="center", fontsize=fs, color="white", fontweight="bold", zorder=7)


# ---------------------------------------------------------------------------
# Left strip: how the score is made
# ---------------------------------------------------------------------------
STRIP_X0, STRIP_X1 = 0.04, 1.98


def stage_frame(ax, y0, y1, num, title):
    rbox(ax, STRIP_X0, y0, STRIP_X1 - STRIP_X0, y1 - y0, S.CARD_STONE, S.BORDER_STONE, lw=0.6)
    badge(ax, STRIP_X0 + 0.13, y1 - 0.13, num, S.INK_CHARCOAL, r=0.075, fs=6.4)
    ax.text(STRIP_X0 + 0.25, y1 - 0.13, title, ha="left", va="center", fontsize=7.3, fontweight="bold", color=S.INK)


def stage_generate(ax, y0, y1):
    stage_frame(ax, y0, y1, "1", "Helper LLMs write and label")
    # seven-level rubric as a ladder of chips
    n = 7
    cw, gap = 0.215, 0.035
    x = STRIP_X0 + 0.12
    yb = y0 + 0.36
    for i, (lvl, col) in enumerate(zip(S.STAKES_LEVELS, S.STAKES_RAMP)):
        xi = x + i * (cw + gap)
        rbox(ax, xi, yb, cw, 0.26, col, "none", r=0.03, z=3)
        ax.text(
            xi + cw / 2,
            yb + 0.13,
            S.STAKES_SHORT[lvl],
            ha="center",
            va="center",
            fontsize=6.0,
            fontweight="bold",
            color=S.contrast_ink(col, S.INK),
            zorder=4,
        )
    ax.annotate(
        "",
        xy=(x + n * (cw + gap) - gap, yb - 0.05),
        xytext=(x, yb - 0.05),
        arrowprops=dict(arrowstyle="-|>", lw=0.6, color=S.INK_FAINT, mutation_scale=5, shrinkA=0, shrinkB=0),
    )
    ax.text(
        STRIP_X0 + 0.12,
        y0 + 0.13,
        "372 tasks · 46 domains · 7-level rubric",
        ha="left",
        va="center",
        fontsize=6.2,
        color=S.INK_MUTED,
    )


def stage_dataset(ax, y0, y1):
    stage_frame(ax, y0, y1, "2", "Parametric dataset")
    # tasks x registers x templates as a small grid
    gx, gy = STRIP_X0 + 0.12, y0 + 0.12
    cols, rows, c = 7, 6, 0.082
    for i in range(cols):
        for j in range(rows):
            ax.add_patch(
                plt.Rectangle(
                    (gx + i * c, gy + j * c),
                    c * 0.86,
                    c * 0.86,
                    fc=S.STAKES_RAMP[i],
                    ec="none",
                    alpha=0.3 + 0.14 * j,
                    zorder=3,
                )
            )
    tx = gx + cols * c + 0.1
    ax.text(tx, y0 + 0.47, "9 registers × 58 templates", ha="left", va="center", fontsize=6.2, color=S.INK_BODY)
    ax.text(tx, y0 + 0.33, "→ 23,430 prompts", ha="left", va="center", fontsize=6.2, color=S.INK_BODY)
    ax.text(tx, y0 + 0.16, "+ 8 one-factor variant sets", ha="left", va="center", fontsize=6.2, color=S.INK_MUTED)


def stage_geometry(ax, y0, y1):
    stage_frame(ax, y0, y1, "3", "Geometry → one direction")
    # arch of class centroids with a straight probe direction under it
    cx, cy, rx, ry = STRIP_X0 + 0.37, y0 + 0.22, 0.27, 0.36
    t = np.linspace(np.pi * 0.95, np.pi * 0.05, 7)
    xs, ys = cx + rx * np.cos(t), cy + ry * np.sin(t)
    tt = np.linspace(np.pi * 0.95, np.pi * 0.05, 60)
    ax.plot(cx + rx * np.cos(tt), cy + ry * np.sin(tt), color=S.INK_FAINT, lw=0.6, zorder=3)
    for xi, yi, col in zip(xs, ys, S.STAKES_RAMP):
        ax.add_patch(Circle((xi, yi), 0.032, fc=col, ec="white", lw=0.4, zorder=4))
    ax.annotate(
        "",
        xy=(xs[-1] + 0.03, cy - 0.06),
        xytext=(xs[0] - 0.03, cy - 0.06),
        arrowprops=dict(arrowstyle="-|>", lw=1.1, color=S.STAKES_CRIMSON, mutation_scale=6, shrinkA=0, shrinkB=0),
        zorder=5,
    )
    tx = cx + rx + 0.13
    ax.text(tx, y0 + 0.47, "Arch orders the levels;", ha="left", va="center", fontsize=6.2)
    ax.text(tx, y0 + 0.33, "ordinal fit gives one", ha="left", va="center", fontsize=6.2)
    ax.text(tx, y0 + 0.19, r"direction at block $\lfloor 0.7L \rfloor$", ha="left", va="center", fontsize=6.2)


# ---------------------------------------------------------------------------
# Hub: the stakes score as a gauge
# ---------------------------------------------------------------------------
HUB = (4.46, 1.55)
R_OUT, R_IN = 0.36, 0.22


def hub(ax):
    cx, cy = HUB
    rbox(ax, cx - 0.78, cy - 0.42, 1.56, 0.88, "white", S.STAKES_CRIMSON, lw=1.2, r=0.1, z=4)
    gy = cy - 0.17
    for i, col in enumerate(S.STAKES_RAMP):
        a0 = 180 - (i + 1) * 180 / 7
        a1 = 180 - i * 180 / 7
        ax.add_patch(Wedge((cx, gy), R_OUT, a0 + 0.8, a1 - 0.8, width=R_OUT - R_IN, fc=col, ec="none", zorder=5))
    ang = np.deg2rad(180 - 0.71 * 180)
    ax.plot(
        [cx, cx + 0.33 * np.cos(ang)],
        [gy, gy + 0.33 * np.sin(ang)],
        color=S.INK,
        lw=1.3,
        solid_capstyle="round",
        zorder=6,
    )
    ax.add_patch(Circle((cx, gy), 0.035, fc=S.INK, ec="none", zorder=7))
    ax.text(
        cx, cy + 0.32, "Stakes score", ha="center", va="center", fontsize=8.6, fontweight="bold", color=S.INK, zorder=7
    )
    ax.text(
        cx,
        cy - 0.31,
        "one dot product · one layer · one token",
        ha="center",
        va="center",
        fontsize=6.0,
        color=S.INK_MUTED,
        zorder=7,
    )


# ---------------------------------------------------------------------------
# Claim cards and spokes
# ---------------------------------------------------------------------------
CARD_W, CARD_H = 1.46, 0.60


def card(ax, x, y, tag, claim, color, fill, chips=None):
    rbox(ax, x, y, CARD_W, CARD_H, fill, color, lw=0.8, r=0.06, z=4)
    badge(ax, x + 0.14, y + CARD_H - 0.14, tag, color)
    ax.text(
        x + 0.27,
        y + CARD_H - 0.14,
        claim[0],
        ha="left",
        va="center",
        fontsize=7.2,
        fontweight="bold",
        color=S.INK,
        zorder=7,
    )
    for k, line in enumerate(claim[1:]):
        ax.text(
            x + 0.27,
            y + CARD_H - 0.30 - 0.13 * k,
            line,
            ha="left",
            va="center",
            fontsize=6.3,
            color=S.INK_BODY,
            zorder=7,
        )
    if chips:
        cx = x + 0.07
        cy = y + CARD_H - 0.39
        for c in chips:
            w = 0.035 * len(c) + 0.07
            if cx + w > x + CARD_W - 0.05:
                cx = x + 0.07
                cy -= 0.16
            rbox(ax, cx, cy, w, 0.12, "white", color, lw=0.45, r=0.04, z=5)
            ax.text(cx + w / 2, cy + 0.058, c, ha="center", va="center", fontsize=6.0, color=color, zorder=7)
            cx += w + 0.04


def spoke(ax, p_card, label, color, label_at=0.5, side="right"):
    cx, cy = HUB
    x1, y1 = p_card
    a = FancyArrowPatch((cx, cy), (x1, y1), arrowstyle="-", lw=1.0, color=color, zorder=2, shrinkA=0, shrinkB=0)
    ax.add_patch(a)
    dy = -0.11 if y1 > cy else 0.11
    my = y1 + dy
    mx = cx + (x1 - cx) * (my - cy) / (y1 - cy)
    ax.text(
        mx,
        my,
        label,
        ha="center",
        va="center",
        fontsize=6.1,
        color=color,
        fontstyle="italic",
        zorder=8,
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none"),
    )


def main():
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")

    # left strip
    gap = 0.06
    h = (H - 0.08 - 2 * gap) / 3
    ys = [H - 0.04 - h, H - 0.04 - 2 * h - gap, 0.04]
    stage_generate(ax, ys[0], ys[0] + h)
    stage_dataset(ax, ys[1], ys[1] + h)
    stage_geometry(ax, ys[2], ys[2] + h)
    for k in range(2):
        ax.annotate(
            "",
            xy=(STRIP_X0 + 0.13, ys[k + 1] + h - 0.005),
            xytext=(STRIP_X0 + 0.13, ys[k] + 0.005),
            arrowprops=dict(arrowstyle="-|>", lw=0.7, color=S.INK_FAINT, mutation_scale=6, shrinkA=0, shrinkB=0),
            zorder=6,
        )
    # strip feeds the hub
    bx = STRIP_X1 + 0.06
    ax.plot(
        [bx - 0.03, bx, bx, bx - 0.03],
        [H - 0.06, H - 0.06, 0.06, 0.06],
        color=S.STAKES_CRIMSON,
        lw=1.0,
        zorder=3,
        solid_capstyle="butt",
    )
    ax.annotate(
        "",
        xy=(HUB[0] - 0.78, HUB[1]),
        xytext=(bx, HUB[1]),
        arrowprops=dict(arrowstyle="-|>", lw=1.3, color=S.STAKES_CRIMSON, mutation_scale=9, shrinkA=0, shrinkB=0),
        zorder=3,
    )

    # claim cards: tests above, evaluations below
    xs = [2.16, 3.73, 5.27]
    top_y, bot_y = H - 0.04 - CARD_H, 0.04

    tests = [
        ("R1", ["One-dimensional order", "shared across 9 models", "from 8 families"], "geometry, cross-model", None),
        ("R3", ["Coarse labels suffice", "other writers, labelers,", "2 to 5 levels"], "helper and label swaps", None),
        (
            "R4",
            ["Stakes, not surface"],
            "controlled variants",
            ["wording", "length", "verb", "template", "context", "shuffled labels"],
        ),
    ]
    evals = [
        ("R2", ["Order emerges in", "pretraining (Olmo 3)", ""], "training checkpoints", None),
        ("R5", ["Matches dedicated", "probes off-distribution,", "suits triage"], "4 external sets", None),
        ("R6", ["Modulates caution", "and stake-awareness", ""], "behavior, steering", None),
    ]
    for (tag, claim, lab, chips), x in zip(tests, xs):
        card(ax, x, top_y, tag, claim, TEST_INK, TEST_FILL, chips)
        spoke(ax, (x + CARD_W / 2, top_y), lab, TEST_INK)
    for (tag, claim, lab, chips), x in zip(evals, xs):
        card(ax, x, bot_y, tag, [c for c in claim if c], EVAL_INK, EVAL_FILL, chips)
        spoke(ax, (x + CARD_W / 2, bot_y + CARD_H), lab, EVAL_INK)

    hub(ax)

    # group keys at the right edge of the hub row
    ax.text(
        W - 0.04,
        HUB[1] + 0.2,
        "Tests of the score",
        ha="right",
        va="center",
        fontsize=6.6,
        fontweight="bold",
        color=TEST_INK,
    )
    ax.text(W - 0.04, HUB[1] + 0.07, "well behaved, abstract", ha="right", va="center", fontsize=6.2, color=TEST_INK)
    ax.text(
        W - 0.04, HUB[1] - 0.12, "Validation", ha="right", va="center", fontsize=6.6, fontweight="bold", color=EVAL_INK
    )
    ax.text(W - 0.04, HUB[1] - 0.25, "outside our prompts", ha="right", va="center", fontsize=6.2, color=EVAL_INK)

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "concept_c.pdf")
    fig.savefig(OUT / "concept_c.png", dpi=200)


if __name__ == "__main__":
    main()
