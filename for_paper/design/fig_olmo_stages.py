"""Fig. fig:olmo_stages in the paper's visual language: how the stakes probe forms across Olmo 3 32B training.

Reads the same table as the previous builder (out/olmo_stages/table.csv) and plots the same values:
per checkpoint ladder rho, MUP AUROC and cosine to the released Instruct probe; for rho and AUROC the
range over the six layer/position choices (main site plus five robustness sites) up to Base.

Usage: python fig_olmo_stages.py [csv] [out_stem] [--values]
"""
from __future__ import annotations

import math
import os
import sys
import tempfile

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import theme as T  # noqa: E402

T.use()
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.transforms as mtrans  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
CSV = args[0] if len(args) > 0 else os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "out", "olmo_stages", "table.csv")
STEM = args[1] if len(args) > 1 else os.path.join(os.environ.get("DESIGN_FIGS", os.path.join(tempfile.gettempdir(), "stakes_design", "figs")), "olmo_stages")

df = pd.read_csv(CSV).drop_duplicates("checkpoint").set_index("checkpoint")

# ---------------------------------------------------------------- checkpoints and x positions
PRE = "Olmo-3-1125-32B-stage1-step"
STEPS = [0, 1000, 5000, 16000, 64000, 160000, 320000, 656000]
INIT_X = 0.0


def pre_x(step):  # one decade = 1 unit, 1k at x = 0.9
    return 0.9 + (math.log10(step) - 3)


MID_X, BASE_X = 4.6, 5.55
POST = [6.85, 7.8, 8.75, 9.7]
XL, XR = -0.35, 10.1

trunk = [(PRE + str(s), INIT_X if s == 0 else pre_x(s)) for s in STEPS]
trunk += [("Olmo-3-1125-32B-stage2-ingredient1-2-step23842", MID_X), ("Olmo-3-1125-32B", BASE_X)]
REF = "Olmo-3.1-32B-Instruct"
instruct = [("Olmo-3-1125-32B", BASE_X)] + list(zip(
    ["Olmo-3.1-32B-Instruct-SFT", "Olmo-3.1-32B-Instruct-DPO", REF], POST))
think = [("Olmo-3-1125-32B", BASE_X)] + list(zip(
    ["Olmo-3-32B-Think-SFT", "Olmo-3-32B-Think-DPO", "Olmo-3-32B-Think", "Olmo-3.1-32B-Think"], POST))
for name, _ in trunk + instruct + think:
    assert name in df.index, name
assert abs(df.loc[REF, "cosine_to_instruct"] - 1.0) < 1e-6
ROBUST = {c: [k for k in df.columns if k.startswith(c + "@")] for c in ("ladder_rho", "mup_auroc")}
assert all(len(v) == 5 for v in ROBUST.values()), ROBUST

C_TRUNK, C_INSTRUCT, C_THINK = T.INK_2, T.ACCENT, T.SERIES[2]  # blue against ochre: validated, CVD dE 25.9
POST_FIELD = T.BAND_LIGHT  # warm neutral, lighter than BAND, so it leans to neither branch
MS = 3.2  # a little under T.MS so the close late-pretraining checkpoints keep their rings apart
NOTE = T.INK_2  # one step darker than INK_3
FS_NOTE = FS_TICK = 7.0  # half a point over the theme minimum: this figure prints at one column

PANELS = [
    # column, letter, takeaway, y label, ylim, chance value, chance name, yticks
    ("ladder_rho", "a", "The ordering emerges during pretraining", "Ladder ρ",
     (-0.22, 1.05), 0.0, "no order", [0, 0.5, 1]),
    ("mup_auroc", "b", "Detection saturates by midtraining", "AUROC",
     (0.45, 0.96), 0.5, "chance", [0.5, 0.7, 0.9]),
    ("cosine_to_instruct", "c", "Instruct's final direction is set by SFT and DPO", "Cosine",
     (-0.12, 1.1), 0.0, "orthogonal", [0, 0.5, 1]),
]


def plotted_values():
    """Every value the figure draws, keyed by (column, series, checkpoint)."""
    rows = []
    for col, *_ in PANELS:
        for series, seq in (("trunk", trunk), ("instruct", instruct[1:]), ("think", think[1:])):
            for n, _ in seq:
                rows.append((col, series, n, float(df.loc[n, col])))
        if col in ROBUST:
            for n, _ in trunk:
                v = df.loc[n, [col] + ROBUST[col]]
                rows.append((col, "band_lo", n, float(v.min())))
                rows.append((col, "band_hi", n, float(v.max())))
    return pd.DataFrame(rows, columns=["column", "series", "checkpoint", "value"])


# ---------------------------------------------------------------- figure
W, H = T.COL, 3.4
fig = plt.figure(figsize=(W, H), layout="none")
L_IN, R_IN = 0.40, 0.16  # left room for y labels; branch names sit inside panel c
TOP_IN, BOT_IN = 0.17, 0.42
GAP_IN = 0.26  # room for each panel title (a and b carry no x axis)
SHARE = (1.0, 1.0, 1.4)  # panel c, the one dramatic turn, gets more height
unit = (H - TOP_IN - BOT_IN - 2 * GAP_IN) / sum(SHARE)
axes, PH = [], []
top = H - TOP_IN
for i, k in enumerate(SHARE):
    ph = k * unit
    axes.append(fig.add_axes([L_IN / W, (top - ph) / H, (W - L_IN - R_IN) / W, ph / H]))
    PH.append(ph)
    top -= ph + GAP_IN


def axis_break(ax, x, ph):
    """Two slashes across the baseline: the gap from Init to 1k is not to scale.

    Drawn in axes fractions sized from the fixed axes box, so they stay put under a tight crop."""
    from matplotlib.lines import Line2D
    aw, ah = W - L_IN - R_IN, ph  # axes size, inches
    cx = (x - XL) / (XR - XL)
    g, w, h = 1.3 / 72 / aw, 1.3 / 72 / aw, 2.8 / 72 / ah  # half gap, slash half width, half height
    ax.add_line(Line2D([cx - g, cx + g], [0, 0], transform=ax.transAxes, color="white", lw=1.4,
                       solid_capstyle="butt", clip_on=False, zorder=10))
    for sx in (cx - g, cx + g):
        ax.add_line(Line2D([sx - w, sx + w], [-h, h], transform=ax.transAxes, color=T.CONTEXT_DARK,
                           lw=0.6, solid_capstyle="butt", clip_on=False, zorder=11))


for ax, ph_i, (col, letter, title, ylab, ylim, chance, cname, yt) in zip(axes, PH, PANELS):
    T.axes_style(ax, grid="y")
    ax.set_xlim(XL, XR)
    ax.set_ylim(*ylim)
    ax.set_yticks(yt, [f"{v:g}" for v in yt])
    ax.set_ylabel(ylab, size=T.FS_LABEL, color=T.INK_2)
    ax.yaxis.set_label_coords(-0.1, 0.5)  # one shared x for all three one-line labels
    # post-training: one light field behind the two branches
    ax.axvspan((BASE_X + POST[0]) / 2, XR, color=POST_FIELD, lw=0, zorder=0)
    # chance line, named at its right end, where no line runs near it
    ax.axhline(chance, color=T.INK_3, lw=T.LW_REF, ls=T.DASH_REF, zorder=1)
    ax.annotate(cname, (XR, chance), xytext=(-1, 1.5), textcoords="offset points",
                ha="right", va="bottom", size=FS_NOTE, color=NOTE)

    # robustness range on the shared trunk, up to Base; init, a lone checkpoint, gets a short
    # block of the same band, as wide as a marker, so it reads as a range and not a stray mark
    if col in ROBUST:
        for seq in (trunk[1:8], trunk[8:]):  # broken where the x axis is broken
            v = df.loc[[n for n, _ in seq], [col] + ROBUST[col]]
            ax.fill_between([x for _, x in seq], v.min(axis=1), v.max(axis=1), color=T.BAND, lw=0,
                            zorder=1.5, gid="data")
        v0 = df.loc[trunk[0][0], [col] + ROBUST[col]]
        ax.fill_between([INIT_X - 0.13, INIT_X + 0.13], [v0.min()] * 2, [v0.max()] * 2, color=T.BAND,
                        lw=0, zorder=1.5, gid="data")

    def draw(seq, color, z, lw=T.LW_DATA):
        xs = [x for _, x in seq]
        ys = [df.loc[n, col] for n, _ in seq]
        ax.plot(xs, ys, color=color, lw=lw, zorder=z, gid="data")
        ax.plot(xs, ys, ls="none", marker="o", ms=MS, mew=T.RING, mec="white", color=color, zorder=z + 0.1,
                gid="data")
        return xs[-1], ys[-1]

    # dotted bridges across the two axis breaks: init to 1k, last pretraining step to Mid
    for a, b in ((0, 1), (7, 8)):
        ax.plot([trunk[a][1], trunk[b][1]], [df.loc[trunk[a][0], col], df.loc[trunk[b][0], col]],
                color=C_TRUNK, lw=0.8, ls=(0, (1, 1.6)), zorder=2, gid="data")
    draw(trunk[:1], C_TRUNK, 3)
    xt, yth = draw(think, C_THINK, 3.4)
    xi, yi = draw(instruct, C_INSTRUCT, 3.6)
    draw(trunk[1:8], C_TRUNK, 3.8)
    draw(trunk[8:], C_TRUNK, 3.8)  # the shared trunk sits on top where the branches leave Base
    if col == "ladder_rho":  # key for the band, beside the band itself
        kx, ky = 3.0, 0.22
        ax.plot([kx, kx + 0.32], [ky, ky], color=T.BAND, lw=4.5, solid_capstyle="butt", zorder=1.5)
        ax.annotate("range over 6\nprobe choices", (kx + 0.32, ky), xytext=(3, 0), textcoords="offset points",
                    ha="left", va="center", size=FS_NOTE, color=NOTE, linespacing=1.0)
    if col == "cosine_to_instruct":
        ax.plot([xi], [yi], ls="none", marker="o", ms=4.6, mew=1.0, mec=C_INSTRUCT, color="white", zorder=5, gid="data")
        # the branches are named here only, where they separate: each name at its own line end
        ax.annotate("Instruct", (xi, yi), xytext=(5, 0), textcoords="offset points", ha="left",
                    va="center", size=T.FS_LABEL, color=T.INK, annotation_clip=False)
        ax.annotate("reference", (xi, yi), xytext=(5, -7.5), textcoords="offset points", ha="left",
                    va="center", size=FS_NOTE, color=NOTE, annotation_clip=False)
        think_post = [float(df.loc[n, col]) for n, _ in think[1:]]
        assert max(abs(v - 0.35) for v in think_post) <= 0.025, think_post  # the label's claim
        ax.annotate("Think stays\nnear 0.35", (xt, yth), xytext=(2, 4), textcoords="offset points",
                    ha="right", va="bottom", size=T.FS_LABEL, color=T.INK, linespacing=1.05,
                    multialignment="right", annotation_clip=False)
        # the climb, valued: each number just outside the curve, above-left of its own point;
        # Base's sits below-left, under the trunk, which runs in from the upper left
        for (n, x), off, ha, va in zip(instruct[:3], ((-3, -3), (-3.5, 2), (-3.5, 2)),
                                       ("right", "right", "right"), ("top", "bottom", "bottom")):
            ax.annotate(f"{df.loc[n, col]:.2f}", (x, df.loc[n, col]), xytext=off, textcoords="offset points",
                        ha=ha, va=va, size=FS_NOTE, color=T.INK)
    T.panel_title(ax, letter, title, pad_pt=4.5)

# one x axis, under panel c; a and b keep only the gaps in their lines at the breaks
for ax in axes[:-1]:
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", bottom=False, labelbottom=False)
axb = axes[-1]
axis_break(axb, (INIT_X + pre_x(1000)) / 2, PH[-1])
axis_break(axb, (pre_x(656000) + MID_X) / 2, PH[-1])

ticks = [(INIT_X, "Init"), (pre_x(1000), "1k"), (pre_x(10000), "10k"), (pre_x(100000), "100k"),
         (MID_X, "Mid"), (BASE_X, "Base"),
         (POST[0], "SFT"), (POST[1], "DPO"), (POST[2], "RL"), (POST[3], "RL+")]
axb.set_xticks([t for t, _ in ticks], [l for _, l in ticks])
axb.tick_params(axis="x", length=2.2, width=0.5, color=T.BASELINE, direction="out", colors=T.INK_2,
                labelsize=FS_TICK)
axb.tick_params(axis="x", color=T.BASELINE)
for ax in axes:
    ax.tick_params(axis="y", labelsize=FS_TICK, colors=T.INK_2)


# stage brackets under the tick labels: a hairline spanning the stage, its name below
def bracket(ax, a, b, text):
    tr = mtrans.blended_transform_factory(ax.transData, ax.transAxes)
    off = mtrans.ScaledTranslation(0, -13 / 72, fig.dpi_scale_trans)
    ax.plot([a, b], [0, 0], transform=tr + off, color=T.BASELINE, lw=0.6, clip_on=False,
            solid_capstyle="butt")
    for x in (a, b):
        ax.plot([x, x], [0, 2.0 / 72 * fig.dpi / ax.bbox.height], transform=tr + off, color=T.BASELINE,
                lw=0.6, clip_on=False, solid_capstyle="butt")
    ax.annotate(text, ((a + b) / 2, 0), xycoords=tr, xytext=(0, -15.5), textcoords="offset points",
                ha="center", va="top", size=T.FS_LABEL, color=T.INK_2, annotation_clip=False)


bracket(axes[-1], pre_x(1000) - 0.25, BASE_X + 0.3, "Base-model training")
bracket(axes[-1], POST[0] - 0.35, POST[3] + 0.4, "Post-training")

if "--values" in sys.argv:
    pd.set_option("display.max_rows", 500, "display.width", 200)
    print(plotted_values().to_string())

os.makedirs(os.path.dirname(STEM), exist_ok=True)
pdf, png = T.save(fig, STEM, expect_width=T.COL)
print(pdf, png)
