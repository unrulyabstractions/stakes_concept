"""The three Olmo 3 32B training figures of the paper, in the paper's visual language.

  olmo_stages    fig:olmo_stages    (a) ladder rho, (b) MUP AUROC of each checkpoint's own probe, with the
                                    range over the six layer/position choices up to Base
  olmo_transfer  fig:olmo_transfer  (a) cosine of each probe with the released Instruct probe, (b) ladder rho
                                    of the Instruct probe applied unchanged to each checkpoint, beside the
                                    checkpoint's own probe
  olmo_shape     fig:olmo_shape     the curve through the level centroids: (a) whether it places the levels
                                    in order, (b) bend, (c) length over chord, (d) end gaps over middle gaps
                                    (from 1k steps), against the range of the nine paper models

Reads out/olmo_stages/table.csv (scripts/olmo_stages_table.py) and out/olmo_stages/curve_shape/
{shape_by_checkpoint.csv, paper_models.csv} (scripts/olmo_curve_shape.py). Nothing is recomputed.

Usage: python fig_olmo_stages.py [out_dir] [--values]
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
from matplotlib.lines import Line2D  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STAGES = os.path.join(REPO, "out", "olmo_stages")
args = [a for a in sys.argv[1:] if not a.startswith("--")]
OUT = args[0] if args else os.environ.get("DESIGN_FIGS", os.path.join(tempfile.gettempdir(), "stakes_design", "figs"))

df = pd.read_csv(os.path.join(STAGES, "table.csv")).drop_duplicates("checkpoint").set_index("checkpoint")
shp = pd.read_csv(os.path.join(STAGES, "curve_shape", "shape_by_checkpoint.csv")).drop_duplicates("checkpoint")
shp = shp.set_index("checkpoint")
nine = pd.read_csv(os.path.join(STAGES, "curve_shape", "paper_models.csv")).set_index("model")
assert len(nine) == 9, nine.index

# ---------------------------------------------------------------- checkpoints and x positions
PRE = "Olmo-3-1125-32B-stage1-step"
STEPS = [0, 1000, 5000, 16000, 64000, 160000, 320000, 656000]
INIT_X = -0.3  # left of 0 so the two-line "Random init" clears "1k"


def pre_x(step):  # one decade = 1 unit, 1k at x = 0.9
    return 0.9 + (math.log10(step) - 3)


MID_X, BASE_X = 4.45, 5.55  # room for the two-line "Midtraining"
POST = [6.75, 7.65, 8.55, 9.6]  # last gap wider for "Longer RL"
XL, XR = -0.65, 10.1

trunk = [(PRE + str(s), INIT_X if s == 0 else pre_x(s)) for s in STEPS]
trunk += [("Olmo-3-1125-32B-stage2-ingredient1-2-step23842", MID_X), ("Olmo-3-1125-32B", BASE_X)]
REF = "Olmo-3.1-32B-Instruct"
STEP320 = PRE + "320000"
instruct = [("Olmo-3-1125-32B", BASE_X)] + list(
    zip(["Olmo-3.1-32B-Instruct-SFT", "Olmo-3.1-32B-Instruct-DPO", REF], POST)
)
think = [("Olmo-3-1125-32B", BASE_X)] + list(
    zip(["Olmo-3-32B-Think-SFT", "Olmo-3-32B-Think-DPO", "Olmo-3-32B-Think", "Olmo-3.1-32B-Think"], POST)
)
for name, _ in trunk + instruct + think:
    assert name in df.index and name in shp.index, name
assert abs(df.loc[REF, "cosine_to_instruct"] - 1.0) < 1e-6
assert abs(df.loc[REF, "instruct_probe_ladder_rho"] - df.loc[REF, "ladder_rho"]) < 1e-9  # its own probe
ROBUST = {c: [k for k in df.columns if k.startswith(c + "@")] for c in ("ladder_rho", "mup_auroc")}
assert all(len(v) == 5 for v in ROBUST.values()), ROBUST
# the only checkpoint whose curve is out of order is init; REVERSED are in order but read from catastrophic down
assert [n for n, _ in trunk + instruct + think if not shp.loc[n, "in_order_either_direction"]] == [trunk[0][0]]
REVERSED = [n for n, _ in trunk + instruct[1:] + think[1:] if shp.loc[n, "arc_reversed"]]
assert REVERSED == [PRE + s for s in ("64000", "320000", "656000")], REVERSED

C_TRUNK, C_INSTRUCT, C_THINK = T.INK_2, T.ACCENT, T.SERIES[2]  # blue against ochre: validated, CVD dE 25.9
C_OWN = T.CONTEXT  # a checkpoint's own probe, drawn behind the Instruct probe in olmo_transfer
POST_FIELD = T.BAND_LIGHT  # warm neutral, lighter than BAND, so it leans to neither branch
MS = 3.2  # a little under T.MS so the close late-pretraining checkpoints keep their rings apart
NOTE = T.INK_2  # one step darker than INK_3
FS_NOTE = FS_TICK = 7.0  # half a point over the theme minimum: this figure prints at one column
W = T.COL
L_IN = 0.40
TOP_IN, BOT_IN = 0.17, 0.53  # two-line tick labels, then the stage brackets
TICK_DROP = 8.5  # points the stage brackets sit below a one-line tick row
GAP_IN = 0.26  # room for each panel title (only the last panel has an x axis)
VALUES = []  # every value drawn: (figure, panel, series, checkpoint, value)


def axis_break(fig, ax, x, ph, aw):
    """Two slashes across the baseline: the gaps from Init to 1k and from 656k to Mid are not to scale."""
    ah = ph
    cx = (x - XL) / (XR - XL)
    g, w, h = 1.3 / 72 / aw, 1.3 / 72 / aw, 2.8 / 72 / ah
    ax.add_line(
        Line2D(
            [cx - g, cx + g],
            [0, 0],
            transform=ax.transAxes,
            color="white",
            lw=1.4,
            solid_capstyle="butt",
            clip_on=False,
            zorder=10,
        )
    )
    for sx in (cx - g, cx + g):
        ax.add_line(
            Line2D(
                [sx - w, sx + w],
                [-h, h],
                transform=ax.transAxes,
                color=T.CONTEXT_DARK,
                lw=0.6,
                solid_capstyle="butt",
                clip_on=False,
                zorder=11,
            )
        )


def bracket(fig, ax, a, b, text):
    """Stage bracket under the tick labels: a hairline spanning the stage, its name below."""
    tr = mtrans.blended_transform_factory(ax.transData, ax.transAxes)
    off = mtrans.ScaledTranslation(0, -(13 + TICK_DROP) / 72, fig.dpi_scale_trans)
    ax.plot([a, b], [0, 0], transform=tr + off, color=T.BASELINE, lw=0.6, clip_on=False, solid_capstyle="butt")
    for x in (a, b):
        ax.plot(
            [x, x],
            [0, 2.0 / 72 * fig.dpi / ax.bbox.height],
            transform=tr + off,
            color=T.BASELINE,
            lw=0.6,
            clip_on=False,
            solid_capstyle="butt",
        )
    ax.annotate(
        text,
        ((a + b) / 2, 0),
        xycoords=tr,
        xytext=(0, -15.5 - TICK_DROP),
        textcoords="offset points",
        ha="center",
        va="top",
        size=T.FS_LABEL,
        color=T.INK_2,
        annotation_clip=False,
    )


def stack(H, share, r_in, l_in=L_IN):
    """A column-wide figure of stacked panels on the shared training axis.

    r_in: right margin, sized so that the tight crop, labels included, prints at exactly one column."""
    fig = plt.figure(figsize=(W, H), layout="none")
    unit = (H - TOP_IN - BOT_IN - (len(share) - 1) * GAP_IN) / sum(share)
    axes, ph, top = [], [], H - TOP_IN
    for k in share:
        h = k * unit
        axes.append(fig.add_axes([l_in / W, (top - h) / H, (W - l_in - r_in) / W, h / H]))
        ph.append(h)
        top -= h + GAP_IN
    for ax in axes:
        T.axes_style(ax, grid="y")
        ax.set_xlim(XL, XR)
        ax.axvspan((BASE_X + POST[0]) / 2, XR, color=POST_FIELD, lw=0, zorder=0)
        ax.tick_params(axis="y", labelsize=FS_TICK, colors=T.INK_2)
    for ax in axes[:-1]:
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="x", bottom=False, labelbottom=False)
    axb = axes[-1]
    axis_break(fig, axb, (INIT_X + pre_x(1000)) / 2, ph[-1], W - l_in - r_in)
    axis_break(fig, axb, (pre_x(656000) + MID_X) / 2, ph[-1], W - l_in - r_in)
    ticks = [
        (INIT_X, "Random\ninit"),
        (pre_x(1000), "1k"),
        (pre_x(10000), "10k"),
        (pre_x(100000), "100k"),
        (MID_X, "Mid-\ntraining"),
        (BASE_X, "Base"),
        (POST[0], "SFT"),
        (POST[1], "DPO"),
        (POST[2], "RL"),
        (POST[3], "Longer\nRL"),
    ]  # Longer RL: Olmo 3.1 Think
    axb.set_xticks([t for t, _ in ticks], [lab for _, lab in ticks])
    for lab in axb.get_xticklabels():
        lab.set_linespacing(0.95)
    axb.tick_params(
        axis="x", length=2.2, width=0.5, color=T.BASELINE, direction="out", colors=T.INK_2, labelsize=FS_TICK
    )
    bracket(fig, axb, pre_x(1000) - 0.25, BASE_X + 0.3, "Base-model training")
    bracket(fig, axb, POST[0] - 0.35, POST[3] + 0.4, "Post-training")
    return fig, axes, ph


def frame(ax, ylab, ylim, yticks, chance=None, cname=None, fmt="{:g}"):
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks, [fmt.format(v) for v in yticks])
    ax.set_ylabel(ylab, size=T.FS_LABEL, color=T.INK_2)
    ax.yaxis.set_label_coords(-0.1, 0.5)
    if chance is not None:
        ax.axhline(chance, color=T.INK_3, lw=T.LW_REF, ls=T.DASH_REF, zorder=1)
    if chance is not None and cname:
        ax.annotate(
            cname,
            (XR, chance),
            xytext=(-1, 1.5),
            textcoords="offset points",
            ha="right",
            va="bottom",
            size=FS_NOTE,
            color=NOTE,
        )


def lines(ax, tag, get, colors=(C_TRUNK, C_INSTRUCT, C_THINK), z0=3.0, from_init=True, ms=MS, lw=T.LW_DATA):
    """Trunk, Instruct and Think series of get(checkpoint); returns the two branch end points."""
    c_trunk, c_inst, c_think = colors
    tr = trunk if from_init else trunk[1:]

    def draw(seq, color, z, series):
        xs = [x for _, x in seq]
        ys = [float(get(n)) for n, _ in seq]
        VALUES.extend((tag, series, n, y) for (n, _), y in zip(seq, ys))
        ax.plot(xs, ys, color=color, lw=lw, zorder=z, gid="data")
        ax.plot(xs, ys, ls="none", marker="o", ms=ms, mew=T.RING, mec="white", color=color, zorder=z + 0.1, gid="data")
        return xs[-1], ys[-1]

    bridges = ((0, 1), (7, 8)) if from_init else ((7, 8),)  # dotted across the two axis breaks
    for a, b in bridges:
        ax.plot(
            [trunk[a][1], trunk[b][1]],
            [get(trunk[a][0]), get(trunk[b][0])],
            color=c_trunk,
            lw=0.8,
            ls=(0, (1, 1.6)),
            zorder=z0 - 1,
            gid="data",
        )
    if from_init:
        draw(trunk[:1], c_trunk, z0, "trunk")
    end_think = draw(think[1:], c_think, z0 + 0.4, "think")
    end_inst = draw(instruct[1:], c_inst, z0 + 0.6, "instruct")
    ax.plot([BASE_X, think[1][1]], [get(think[0][0]), get(think[1][0])], color=c_think, lw=lw, zorder=z0 + 0.4)
    ax.plot([BASE_X, instruct[1][1]], [get(instruct[0][0]), get(instruct[1][0])], color=c_inst, lw=lw, zorder=z0 + 0.6)
    draw([p for p in tr if p[1] < MID_X - 1e-9 and p[1] > INIT_X + 1e-9], c_trunk, z0 + 0.8, "trunk")
    draw(trunk[8:], c_trunk, z0 + 0.8, "trunk")  # the shared trunk sits on top where the branches leave Base
    return end_inst, end_think


def band(ax, tag, lo_hi_by_ckpt):
    """Range over the six probe choices, on the trunk up to Base, broken where the x axis is broken."""
    for seq in (trunk[1:8], trunk[8:]):
        lo = [lo_hi_by_ckpt(n)[0] for n, _ in seq]
        hi = [lo_hi_by_ckpt(n)[1] for n, _ in seq]
        ax.fill_between([x for _, x in seq], lo, hi, color=T.BAND, lw=0, zorder=1.5, gid="data")
    lo0, hi0 = lo_hi_by_ckpt(trunk[0][0])
    ax.fill_between([INIT_X - 0.13, INIT_X + 0.13], [lo0] * 2, [hi0] * 2, color=T.BAND, lw=0, zorder=1.5, gid="data")
    for n, _ in trunk:
        lo, hi = lo_hi_by_ckpt(n)
        VALUES.extend([(tag, "band_lo", n, lo), (tag, "band_hi", n, hi)])


def branch_names(ax, end_inst, end_think, inst_off=(0, 4.5), think_off=(0, -4.5)):
    (xi, yi), (xt, yt) = end_inst, end_think
    ax.annotate(
        "Instruct",
        (xi, yi),
        xytext=inst_off,
        textcoords="offset points",
        ha="center",
        va="bottom" if inst_off[1] > 0 else "top",
        size=T.FS_LABEL,
        color=T.INK,
        annotation_clip=False,
    )
    ax.annotate(
        "Think",
        (xt, yt),
        xytext=think_off,
        textcoords="offset points",
        ha="center",
        va="bottom" if think_off[1] > 0 else "top",
        size=T.FS_LABEL,
        color=T.INK,
        annotation_clip=False,
    )


def robust(col):
    return lambda n: (float(df.loc[n, [col] + ROBUST[col]].min()), float(df.loc[n, [col] + ROBUST[col]].max()))


# ================================================================ figure 1: order and detection
def fig_stages():
    fig, (a, b), ph = stack(2.45, (1.0, 1.0), 0.04, l_in=L_IN + 0.16)  # two-line y label
    # the band, the dashed no-order and chance lines are named in the caption, not in the figure
    frame(a, "Order\ncorrelation", (-0.22, 1.17), [0, 0.5, 1], 0.0)
    band(a, "ladder_rho", robust("ladder_rho"))
    ei, et = lines(a, "ladder_rho", lambda n: df.loc[n, "ladder_rho"])
    branch_names(a, ei, et)
    T.panel_title(a, "a", "Ordering appears during pretraining", pad_pt=4.5)

    frame(b, "AUROC", (0.45, 0.96), [0.5, 0.7, 0.9], 0.5)
    band(b, "mup_auroc", robust("mup_auroc"))
    lines(b, "mup_auroc", lambda n: df.loc[n, "mup_auroc"])
    T.panel_title(b, "b", "AUROC stops improving by midtraining", pad_pt=4.5)
    return fig


# ================================================================ figure 2: probe direction and transfer
def fig_transfer():
    fig, (a, b), ph = stack(2.75, (1.0, 1.15), 0.18, l_in=L_IN + 0.16)
    frame(a, "Cosine with final\nInstruct probe", (-0.12, 1.12), [0, 0.5, 1], 0.0, "orthogonal")
    ei, et = lines(a, "cosine_to_instruct", lambda n: df.loc[n, "cosine_to_instruct"])
    xi, yi = ei
    a.plot([xi], [yi], ls="none", marker="o", ms=4.6, mew=1.0, mec=C_INSTRUCT, color="white", zorder=5)
    a.annotate(
        "Instruct\n(reference)",
        (xi, yi),
        xytext=(5, -1),
        textcoords="offset points",
        ha="left",
        va="center",
        size=FS_NOTE,
        color=T.INK,
        linespacing=1.0,
        annotation_clip=False,
    )
    a.annotate(
        "Think",
        et,
        xytext=(0, 4.5),
        textcoords="offset points",
        ha="center",
        va="bottom",
        size=T.FS_LABEL,
        color=T.INK,
        annotation_clip=False,
    )
    T.panel_title(a, "a", "Probe directions differ", pad_pt=4.5)

    frame(b, "Order\ncorrelation", (-0.22, 1.12), [0, 0.5, 1], 0.0, "no order")
    # each checkpoint's own probe, in grey behind; the Instruct probe in the series colours on top
    lines(b, "own_ladder_rho", lambda n: df.loc[n, "ladder_rho"], colors=(C_OWN,) * 3, z0=2.0, ms=2.6, lw=0.9)
    ei, et = lines(b, "instruct_probe_ladder_rho", lambda n: df.loc[n, "instruct_probe_ladder_rho"], z0=3.0)
    branch_names(b, ei, et)
    x64 = pre_x(64000)
    b.annotate(
        "own probe",
        (x64, df.loc[PRE + "64000", "ladder_rho"]),
        xytext=(-3, 3),
        textcoords="offset points",
        ha="right",
        va="bottom",
        size=FS_NOTE,
        color=T.CONTEXT_DARK,
    )
    b.annotate(
        "Instruct probe",
        (pre_x(320000), df.loc[STEP320, "instruct_probe_ladder_rho"]),
        xytext=(4, -1),
        textcoords="offset points",
        ha="left",
        va="center",
        size=FS_NOTE,
        color=T.INK,
    )
    T.panel_title(b, "b", "The Instruct probe transfers to later checkpoints", pad_pt=4.5)
    return fig


# ================================================================ figure 3: shape of the curve
def fig_shape():
    fig, (o, b, c, d), ph = stack(4.3, (0.42, 1.0, 1.0, 1.0), 0.04, l_in=L_IN + 0.27)  # three-line y label

    # (a) order strip: filled = the curve places the seven levels in order (either direction), cross = not
    o.set_ylim(-1.1, 0.8)
    o.set_yticks([])
    o.grid(False)
    o.spines["bottom"].set_visible(False)
    for n, x in trunk + instruct[1:] + think[1:]:
        ok = bool(shp.loc[n, "in_order_either_direction"])
        y = 0.0
        if n in dict(instruct[1:]) and n not in dict(think[1:]):
            y = 0.45
        if n in dict(think[1:]):
            y = -0.45
        VALUES.append(("in_order", "strip", n, float(ok)))
        if not ok:
            o.plot([x], [y], ls="none", marker="x", ms=3.6, mew=0.9, mec=C_TRUNK, color=C_TRUNK, zorder=4)
        elif n in REVERSED:
            o.plot([x], [y], ls="none", marker="o", ms=MS + 0.4, mew=0.8, mec=C_TRUNK, color="white", zorder=4)
        else:
            col = C_INSTRUCT if y > 0 else C_THINK if y < 0 else C_TRUNK
            o.plot([x], [y], ls="none", marker="o", ms=MS, mew=T.RING, mec="white", color=col, zorder=4)
    # key, drawn under the pretraining marks: the cross, the filled dots, the open circle
    for x, text, dy in (
        (INIT_X, "not ordered", -4.0),
        (pre_x(10000), "ordered", 3.0),
        (pre_x(320000), "reversed", -4.0),
    ):
        o.annotate(
            text,
            (x, 0.0),
            xytext=(0, dy),
            textcoords="offset points",
            ha="center",
            va="top" if dy < 0 else "bottom",
            size=FS_NOTE,
            color=NOTE,
            annotation_clip=False,
        )
    T.panel_title(o, "a", "The levels lie in order from 1k steps", pad_pt=3.0)

    def nine_band(ax, col):
        lo, hi = float(nine[col].min()), float(nine[col].max())
        ax.axhspan(lo, hi, color=T.BAND, lw=0, zorder=1)
        VALUES.extend([(col, "nine_lo", "", lo), (col, "nine_hi", "", hi)])

    frame(b, "Bend off the\nstraight line", (0.2, 0.72), [0.2, 0.4, 0.6], fmt="{:.1f}")
    nine_band(b, "bend")
    ei, et = lines(b, "bend", lambda n: shp.loc[n, "bend"])
    branch_names(b, ei, et, inst_off=(0, -4.5), think_off=(0, 4.5))
    b.annotate(
        "range of the nine models",
        (pre_x(1000), float(nine["bend"].mean())),
        xytext=(0, 0),
        textcoords="offset points",
        ha="left",
        va="center",
        size=FS_NOTE,
        color=NOTE,
    )
    T.panel_title(b, "b", "Post-training lowers the bend", pad_pt=4.5)

    frame(c, "Curve length\nover end-to-end\ndistance", (1.3, 2.2), [1.4, 1.8, 2.2], fmt="{:.1f}")
    nine_band(c, "len_over_chord")
    lines(c, "len_over_chord", lambda n: shp.loc[n, "len_over_chord"])
    T.panel_title(c, "c", "Post-training shortens the curve", pad_pt=4.5)

    frame(d, "End gaps over\nmiddle gaps", (0.8, 2.2), [1, 1.5, 2], fmt="{:g}")
    nine_band(d, "end_crowding")
    lines(d, "end_crowding", lambda n: shp.loc[n, "end_crowding"], from_init=False)
    T.panel_title(d, "d", "The end levels spread out after 1k steps", pad_pt=4.5)
    for ax, col in ((b, "bend"), (c, "len_over_chord"), (d, "end_crowding")):
        v = [float(shp.loc[n, col]) for n, _ in (trunk if ax is not d else trunk[1:]) + instruct + think]
        assert all(ax.get_ylim()[0] <= x <= ax.get_ylim()[1] for x in v), (col, v)
    return fig


for name, build in (("olmo_stages", fig_stages), ("olmo_transfer", fig_transfer), ("olmo_shape", fig_shape)):
    VALUES.clear()
    fig = build()
    pdf, png = T.save(fig, os.path.join(OUT, name), expect_width=T.COL)
    print(pdf, png)
    if "--values" in sys.argv:
        pd.set_option("display.max_rows", 500, "display.width", 200)
        print(pd.DataFrame(VALUES, columns=["panel", "series", "checkpoint", "value"]).to_string())
    plt.close(fig)
