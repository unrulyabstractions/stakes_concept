"""Fig. bcpc_geometry in the paper's design language (for_paper/design/theme.py, DESIGN.md).

Same data as for_paper/paper_figs/intro_and_geometry.py::build_bcpc_geometry run on the nine
models: each model's BCPC class centroids (load_training_geometry(...)[1].centroids).

Scaling. The centroids have mean zero over the seven levels, so dividing a score by its RMS
over the levels puts it in SD units without pinning any level to a fixed value.
  a  the arch: every model's raw centroids in BCPC1-BCPC2 (the old row 1), both axes divided
     by ONE factor per model (the SD of its BCPC1 scores) and drawn at equal aspect, so the
     arch's depth against its width is the real one. BCPC2's sign is flipped (a PC's sign is
     arbitrary) so the curve is drawn as the arch it is named for.
  b  the three components as functions of level (the old rows 2-4), each divided by its own
     SD over the levels; BCPC2 flipped as in a.
  c  each component's share of between-level (centroid) variance, one stacked bar per model;
     BCPC1's share inside its bar, the BCPC2 and BCPC3 shares just past the bar (the old badges).
Nine thin lines per panel, one per model; the per-level median of the nine is the bold line,
drawn in the level ramp. The medians are the only values not in the old figure; they
summarise the same nine lines. Component names are mnemonics for 1, 2 and 3 sign changes.

Run:  PYTHONPATH=$PWD python -m for_paper.design.fig_bcpc_geometry [out_stem] [--print]
"""

from __future__ import annotations

import os
import pathlib
import sys
import tempfile

import matplotlib.lines as mlines
import matplotlib.patheffects as pe
import matplotlib.transforms as mtrans
import numpy as np
from matplotlib.collections import LineCollection

from for_paper.design import theme as T
from for_paper.paper_figs.data import core_model_dirs, load_training_geometry
from for_paper.style import CACHE_DIR, NINE_MODELS_LIST

OUT = os.path.join(
    os.environ.get("DESIGN_FIGS", os.path.join(tempfile.gettempdir(), "stakes_design", "figs")), "bcpc_geometry"
)
SHORT = {full: short for short, full in T.MODEL_FULL.items()}
COMP_NAMES = ("linear", "arch", "zigzag")
SIGN = np.array([1.0, -1.0, 1.0])  # BCPC2 flipped so the arch is drawn as an arch
COMP_COLORS = (T.ACCENT, T.tint(T.ACCENT, 0.62), T.tint(T.ACCENT, 0.34))
TICK_INK = T.INK_2  # one step darker than the theme's tick grey; reads at print
HALO = [pe.withStroke(linewidth=2.4, foreground=T.SURFACE)]


def load(cache_dir: pathlib.Path = CACHE_DIR) -> dict:
    """{short name: (centroids, shares)} in the fixed MODELS order."""
    out = {}
    for full, mdir in core_model_dirs(cache_dir, NINE_MODELS_LIST):
        C = load_training_geometry(mdir)[1].centroids
        out[SHORT[full]] = (C, (C**2).sum(axis=0) / (C**2).sum())
    return {m: out[m] for m in T.MODELS if m in out}


def rms(x, axis=0):
    return np.sqrt((np.asarray(x) ** 2).mean(axis=axis))


def values(data: dict) -> dict:
    """Every plotted value. arch_x/arch_y are the raw centroids (old row 1); panel a plots them
    divided by `arch_scale` (the SD of BCPC1), BCPC2 sign-flipped; `prof` is panel b."""
    v = {}
    for m, (C, sh) in data.items():
        C3 = C[:, :3]
        s = rms(C[:, 0])
        v[m] = dict(
            arch_x=C[:, 0],
            arch_y=C[:, 1],
            arch_scale=s,
            a_x=C[:, 0] / s,
            a_y=SIGN[1] * C[:, 1] / s,
            prof=SIGN * C3 / rms(C3),
            shares=sh[:3],
            total=sh[:3].sum(),
        )
    return v


def _mix(c0, c1, t):
    a = np.array([int(c0[k : k + 2], 16) for k in (1, 3, 5)], float)
    b = np.array([int(c1[k : k + 2], 16) for k in (1, 3, 5)], float)
    return "#" + "".join("%02X" % round(x) for x in a + (b - a) * t)


def ramp_line(ax, xy, lw, zorder, sub=10):
    """The median as one line whose colour walks the level ramp (as in the cross-model figure)."""
    segs, cols = [], []
    for i in range(len(xy) - 1):
        for j in range(sub):
            t0, t1 = j / sub, (j + 1) / sub
            segs.append([xy[i] + (xy[i + 1] - xy[i]) * t0, xy[i] + (xy[i + 1] - xy[i]) * t1])
            cols.append(_mix(T.LEVELS[i], T.LEVELS[i + 1], (t0 + t1) / 2))
    lc = LineCollection(
        segs, colors=cols, linewidths=lw, zorder=zorder, capstyle="round", joinstyle="round", gid="median_line"
    )
    ax.add_collection(lc)
    return lc


def build(data: dict, stem: str = OUT):
    T.use()
    v = values(data)
    models = list(v)
    W, H = T.FULL, 2.26
    fig = T.figure("full", H, layout="none")

    def box(x, y, w, h):  # inches from the bottom-left corner
        return fig.add_axes((x / W, y / H, w / W, h / H))

    BOT, TOP = 0.40, 2.00  # plot band shared by a, b and c
    TITLE_Y = 2.15  # baseline of every title (first line)
    LINE = 0.125  # title line pitch
    XLAB_Y = 0.06  # baseline of every x-axis title
    TICK_PAD = 2.5 + 2.5  # level_axis pads its ticks by the ramp strip; match it

    titles = []

    def title(x_in, letter, *lines):
        titles.append(
            fig.text(
                x_in / W, TITLE_Y / H, letter, size=T.FS_LETTER, weight="bold", color=T.INK, va="baseline", ha="left"
            )
        )
        for i, s in enumerate(lines):
            titles.append(
                fig.text(
                    (x_in + 0.115) / W,
                    (TITLE_Y - i * LINE) / H,
                    s,
                    size=T.FS_TITLE,
                    weight="bold",
                    color=T.INK,
                    va="baseline",
                    ha="left",
                )
            )

    def xlabel(ax, s):
        p = ax.get_position()
        fig.text((p.x0 + p.x1) / 2, XLAB_Y / H, s, ha="center", va="baseline", size=T.FS_LABEL, color=T.INK_2)

    def ticks(ax):
        ax.tick_params(labelcolor=TICK_INK)

    # ---------------------------------------------------------------- a: the arch
    XA, WA = 0.32, 2.60
    pts = np.stack([np.c_[v[m]["a_x"], v[m]["a_y"]] for m in models])  # 9 x 7 x 2
    med = np.median(pts, axis=0)  # 7 x 2
    XL = (pts[..., 0].min() - 0.11, pts[..., 0].max() + 0.11)
    # equal aspect, and the box fills the whole band: y range follows from the x range
    yr = (TOP - BOT) / WA * (XL[1] - XL[0])
    ytop = pts[..., 1].max() + 0.20  # room for MH above the peak
    YL = (ytop - yr, ytop)
    assert YL[0] < pts[..., 1].min() - 0.16, "no room for VL under the fan"
    ax_a = box(XA, BOT, WA, TOP - BOT)
    T.axes_style(ax_a, grid="none")
    ticks(ax_a)
    ax_a.spines["bottom"].set_visible(False)
    ax_a.axhline(0, color=T.GRID, lw=0.6, zorder=0)
    for m in models:
        ax_a.plot(
            v[m]["a_x"],
            v[m]["a_y"],
            color=T.CONTEXT,
            lw=T.LW_CONTEXT,
            zorder=2,
            gid=f"model:{m}",
            solid_capstyle="round",
        )
    # each model's two end points, so the fringe at VL and C reads as data
    ends = pts[:, [0, 6], :].reshape(-1, 2)
    ax_a.scatter(
        ends[:, 0],
        ends[:, 1],
        s=2.6**2,
        c=T.CONTEXT_DARK,
        edgecolors=T.SURFACE,
        linewidths=0.4,
        zorder=3,
        gid="model_ends",
    )
    ramp_line(ax_a, med, lw=2.2, zorder=4)
    ax_a.scatter(
        med[:, 0], med[:, 1], s=6.4**2, c=list(T.LEVELS), edgecolors=T.SURFACE, linewidths=1.1, zorder=5, gid="median"
    )
    ax_a.set_xlim(*XL)
    ax_a.set_ylim(*YL)
    ax_a.set_aspect("equal", adjustable="box")
    ax_a.set_anchor("S")  # keep its x axis on the shared bottom
    ax_a.set_xticks([-1, 0, 1], ["−1", "0", "1"])
    ax_a.set_yticks([-0.5, 0, 0.5], ["−0.5", "0", "0.5"])
    ax_a.tick_params(axis="x", pad=TICK_PAD)
    ax_a.set_ylabel("Class-mean axis 2 (arch)")
    # level labels: each just outside its own median dot, along the outward normal to the
    # curve; VL goes under the whole fan of model ends, centred on its median dot
    fig.canvas.draw()
    pa = ax_a.get_position()
    du_per_pt = (XL[1] - XL[0]) / (pa.width * W * 72)  # data units per point (equal aspect)
    centre = med.mean(axis=0) - np.array([0, 0.6])  # below the arch: "outside" is away from it
    for k in range(7):
        if k in (0, 6):  # the two ends go under their fans of model end points
            # Very low centred on its dot; Catastrophic ends at the fan's right edge
            x = med[0, 0] if k == 0 else pts[:, 6, 0].max()
            xy = (x, pts[:, k, 1].min() - 3.2 * du_per_pt)
            ha, va = ("center" if k == 0 else "right"), "top"
        else:
            t = med[min(k + 1, 6)] - med[max(k - 1, 0)]
            n = np.array([-t[1], t[0]]) / np.hypot(*t)
            if np.dot(n, med[k] - centre) < 0:
                n = -n
            if k == 2:  # outside the arch, Medium-low would hit the y tick labels
                n = -n
            xy = med[k] + n * (3.2 + 1.1 + 3.0) * du_per_pt  # dot radius, ring, gap
            ha = "left" if n[0] > 0.45 else "right" if n[0] < -0.45 else "center"
            va = "bottom" if n[1] > 0.45 else "top" if n[1] < -0.45 else "center"
        ax_a.annotate(
            T.LEVEL_NAMES[k],
            xy,
            ha=ha,
            va=va,
            size=T.FS_LABEL,
            color=T.INK,
            weight="bold",
            gid=f"level:{k}",
            zorder=6,
            path_effects=HALO,
        )
    # key in the empty space under the arch
    kx, ky, kw = -0.30, -0.42, 0.24
    ramp_line(ax_a, np.array([[kx, ky], [kx + kw / 2, ky], [kx + kw, ky]]), lw=2.2, zorder=4, sub=6).set_gid("key")
    ax_a.annotate(
        "Median of nine models",
        (kx + kw, ky),
        xytext=(4, 0),
        textcoords="offset points",
        ha="left",
        va="center",
        size=T.FS_NOTE,
        color=T.INK,
    )
    ax_a.plot([kx, kx + kw], [ky - 0.16, ky - 0.16], color=T.CONTEXT, lw=T.LW_CONTEXT, gid="key")
    ax_a.annotate(
        "Each model",
        (kx + kw, ky - 0.16),
        xytext=(4, 0),
        textcoords="offset points",
        ha="left",
        va="center",
        size=T.FS_NOTE,
        color=T.INK_2,
    )
    title(0.02, "a", "All nine models trace the same arch")

    # ---------------------------------------------------------------- b: components by level
    SH = -0.10  # b and c shift left to give c's header room
    XB0 = 3.12 + SH  # left edge of b's gutter (row names)
    xb, wb = 3.78 + SH, 1.16
    gap = 0.09
    hb = (TOP - BOT - 2 * gap) / 3
    ax_b = [box(xb, BOT + (2 - k) * (hb + gap), wb, hb) for k in range(3)]
    xs = np.arange(7)
    for k, ax in enumerate(ax_b):
        T.axes_style(ax, grid="y")
        ticks(ax)
        ax.axhline(0, color=T.BASELINE, lw=0.5, zorder=1)
        for m in models:
            ax.plot(
                xs,
                v[m]["prof"][:, k],
                color=T.CONTEXT,
                lw=T.LW_CONTEXT,
                zorder=2,
                gid=f"model:{m}",
                solid_capstyle="round",
            )
        mk = np.median([v[m]["prof"][:, k] for m in models], axis=0)
        ramp_line(ax, np.c_[xs, mk], lw=1.6, zorder=4)
        ax.scatter(xs, mk, s=4.6**2, c=list(T.LEVELS), edgecolors=T.SURFACE, linewidths=0.7, zorder=5, gid="median")
        ax.set_ylim(-2.0, 2.05)
        ax.set_yticks([-1, 0, 1], ["−1", "0", "1"])
        ax.set_xlim(-0.4, 6.4)
        # row name in the left gutter: c's swatch for this component, the name, the shape
        yc = BOT + (2 - k) * (hb + gap) + hb / 2
        fx = lambda x_in: x_in / W
        fig.add_artist(
            mlines.Line2D(
                [fx(XB0 + 0.03)],
                [(yc + 0.055) / H],
                marker="s",
                ms=5.0,
                mew=0,
                color=COMP_COLORS[k],
                transform=fig.transFigure,
            )
        )
        fig.text(
            fx(XB0 + 0.085),
            (yc + 0.055) / H,
            f"Axis {k + 1}",
            ha="left",
            va="center",
            size=T.FS_LABEL,
            weight="bold",
            color=T.INK,
            gid="rowname",
        )
        fig.text(
            fx(XB0 + 0.085),
            (yc - 0.065) / H,
            COMP_NAMES[k],
            ha="left",
            va="center",
            size=T.FS_LABEL,
            color=T.INK_2,
            gid="rowshape",
        )
        if k < 2:
            ax.set_xticks(xs, [""] * 7)
            ax.spines["bottom"].set_visible(False)
        else:
            T.level_axis(ax)
            # full names at the two ends; the ramp strip carries the levels between
            ax.set_xticks(xs, [""] * 7)
            for x, s, ha in ((-0.47, T.LEVEL_NAMES[0], "left"), (6.47, T.LEVEL_NAMES[6], "right")):
                ax.annotate(
                    s,
                    (x, 0),
                    xycoords=("data", "axes fraction"),
                    xytext=(0, -TICK_PAD),
                    textcoords="offset points",
                    ha=ha,
                    va="top",
                    size=T.FS_TICK,
                    color=TICK_INK,
                    annotation_clip=False,
                )
    title(XB0, "b", "Three shapes in every model")

    # ---------------------------------------------------------------- c: variance shares
    xc, wc = 5.56 + SH, 0.62
    TOPC = TOP - 2 * LINE  # c's title takes three lines
    ax_c = box(xc, BOT, wc, TOPC - BOT)
    T.axes_style(ax_c, grid="none")
    ticks(ax_c)
    n = len(models)
    ys = np.arange(n)[::-1]
    bar_h = 0.62
    lo, hi = -0.5, n - 0.5  # the bar rows; grid and the 100% line stop here
    ax_c.plot([0.5, 0.5], [lo, hi], color=T.GRID, lw=T.LW_GRID, zorder=0)
    ax_c.plot([1, 1], [lo, hi], color=T.BASELINE, lw=0.6, zorder=3)
    # axis 2 and axis 3 columns just past the 100% line (right-aligned numbers)
    COLS = (0.15, 0.60)
    to_x = lambda dx_in: 1.0 + dx_in / wc  # axes fraction -> data, since xlim is 0..1
    for y, m in zip(ys, models):
        left = 0.0
        for k in range(3):
            w = v[m]["shares"][k]
            ax_c.barh(y, w, left=left, height=bar_h, color=COMP_COLORS[k], zorder=2, edgecolor=T.SURFACE, linewidth=0.7)
            left += w
        ax_c.annotate(
            f"{v[m]['shares'][0] * 100:.0f}",
            (0, y),
            xytext=(2.5, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            size=T.FS_NOTE,
            color=T.SURFACE,
        )
        for k, dx in ((1, COLS[0]), (2, COLS[1])):
            ax_c.annotate(
                f"{v[m]['shares'][k] * 100:.0f}",
                (to_x(dx), y),
                ha="right",
                va="center",
                size=T.FS_NOTE,
                color=T.INK_2,
                annotation_clip=False,
            )
    ax_c.set_yticks(ys, models)
    ax_c.tick_params(axis="y", labelcolor=T.INK, labelsize=T.FS_LABEL)
    ax_c.tick_params(axis="x", pad=TICK_PAD)
    ax_c.set_xlim(0, 1.0)
    ax_c.set_xticks([0, 0.5, 1.0], ["0", "50", "100"])
    ax_c.set_ylim(-0.6, n - 0.5 + 0.85)
    # one header row: a swatch and the component's number above each place its share is printed
    top = ys[0] + bar_h / 2 + 0.55  # clear of the 50% and 100% lines
    ax_c.plot([0.0], [top], marker="s", ms=5.0, mew=0, color=COMP_COLORS[0], clip_on=False)
    head = [
        ax_c.annotate(
            "Axis 1",
            (0.0, top),
            xytext=(5.0, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            size=T.FS_NOTE,
            color=T.INK,
        )
    ]
    for k, dx in ((1, COLS[0]), (2, COLS[1])):
        head.append(
            ax_c.annotate(
                f"Axis {k + 1}",
                (to_x(dx), top),
                ha="right",
                va="center",
                size=T.FS_NOTE,
                color=T.INK,
                annotation_clip=False,
            )
        )
    fig.canvas.draw()
    for k, dx in ((1, COLS[0]), (2, COLS[1])):
        w_pt = head[k].get_window_extent(fig.canvas.get_renderer()).width * 72 / fig.dpi
        sw = ax_c.plot(
            [to_x(dx)],
            [top],
            marker="s",
            ms=5.0,
            mew=0,
            color=COMP_COLORS[k],
            clip_on=False,
            transform=ax_c.transData + mtrans.ScaledTranslation(-(w_pt + 4.5) / 72, 0, fig.dpi_scale_trans),
        )
        head.append(sw[0])
    ax_c.spines["bottom"].set_visible(True)
    tot = [v[m]["total"] for m in models]
    title(
        4.98 + SH, "c", "Class-mean axes 1–3 hold", f"{min(tot) * 100:.0f}–{max(tot):.0%} of between-level", "variance"
    )

    xlabel(ax_a, "Class-mean axis 1 (linear)")
    xlabel(ax_b[2], "Stakes level")
    xlabel(ax_c, "Share (%)")

    # layout checks: titles apart, panels apart, nothing past the right edge
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    ppi = fig.dpi / 72

    def ext(a):
        return a.get_window_extent(r)

    rows = [t for t in titles if abs(t.get_position()[1] - TITLE_Y / H) < 1e-9]
    spans = sorted((ext(rows[i]).x0, ext(rows[i + 1]).x1) for i in range(0, len(rows), 2))
    for (_, e0), (s1, _) in zip(spans, spans[1:]):
        assert s1 - e0 > 6 * ppi, f"panel titles collide: {(s1 - e0) / ppi:.1f} pt"
    # c's second title line clears c's header row
    assert ext(titles[-1]).y0 - ax_c.transData.transform((0, top + 0.45))[1] > 1 * ppi
    gutter_names = [t for t in fig.texts if t.get_gid() in ("rowname", "rowshape")]
    a_right = ax_a.get_tightbbox(r).x1
    b_left = min(min(ext(t).x0 for t in gutter_names), ax_b[1].get_tightbbox(r).x0)
    b_right = max(ax.get_tightbbox(r).x1 for ax in ax_b)
    c_left = ax_c.get_tightbbox(r).x0
    gaps = [(b_left - a_right) / ppi, (c_left - b_right) / ppi]
    assert min(gaps) > 6, f"panels too close: {gaps} pt"
    # gutter names stay left of b's tick labels
    tick_x0 = min(ax.get_tightbbox(r).x0 for ax in ax_b)
    assert max(ext(t).x1 for t in gutter_names) < tick_x0 - 2 * ppi, "row names hit b's ticks"
    # level labels in a: none overlaps another label or any median dot
    lab = {int(t.get_gid().split(":")[1]): ext(t) for t in ax_a.texts if str(t.get_gid()).startswith("level:")}
    dots = ax_a.transData.transform(med)
    ends_px = ax_a.transData.transform(ends)
    rad = (3.2 + 1.1) * ppi
    for k, bb in lab.items():
        for j, bb2 in lab.items():
            assert j <= k or not bb.overlaps(bb2), f"level labels {k} and {j} overlap"
        for j, (dx, dy) in enumerate(dots):
            near = bb.x0 - rad < dx < bb.x1 + rad and bb.y0 - rad < dy < bb.y1 + rad
            assert not near, f"label {T.LEVEL_SHORT[k]} touches dot {T.LEVEL_SHORT[j]}"
        for dx, dy in ends_px:
            assert not (bb.x0 - 1.5 * ppi < dx < bb.x1 + 1.5 * ppi and bb.y0 - 1.5 * ppi < dy < bb.y1 + 1.5 * ppi), (
                f"label {T.LEVEL_SHORT[k]} sits on a model's end dot"
            )
        ab = ax_a.get_window_extent(r)
        assert ab.x0 <= bb.x0 and bb.x1 <= ab.x1 and ab.y0 <= bb.y0 and bb.y1 <= ab.y1, (
            f"label {T.LEVEL_SHORT[k]} leaves panel a"
        )
    # every model point inside a's limits with at least a dot's room to the frame
    assert (pts[..., 0].min() - XL[0]) > 4 * du_per_pt and (XL[1] - pts[..., 0].max()) > 4 * du_per_pt
    right = max(fig.get_tightbbox(r).x1 * fig.dpi, max(ext(t).x1 for t in titles))
    assert right <= (W - 0.04) * fig.dpi, "content runs to the right edge"
    if "--gaps" in sys.argv:
        print("panel gaps (pt):", [round(g, 1) for g in gaps])
        print(
            "a limits:",
            np.round(XL, 3),
            np.round(YL, 3),
            "a box (in):",
            np.round(np.array(ax_a.get_position().bounds) * [W, H, W, H], 3),
        )
        print("title spans (in):", [(round(a / fig.dpi, 2), round(b / fig.dpi, 2)) for a, b in spans])
    return T.save(fig, stem, expect_width=T.FULL)


def build_col(data: dict, stem: str = OUT):
    """The same three panels at one column (COL, 3.25 in): a on top, b and c side by side below."""
    T.use()
    v = values(data)
    models = list(v)
    W = T.COL
    XLAB_Y = 0.06  # baseline of the lower x-axis titles
    BOT2, TOP2 = 0.42, 1.72  # band of b and c
    TITLE2 = TOP2 + 0.16
    BOT1 = TITLE2 + 0.50  # a's x axis title sits under it
    XA, WA = 0.36, 2.80
    pts = np.stack([np.c_[v[m]["a_x"], v[m]["a_y"]] for m in models])  # 9 x 7 x 2
    med = np.median(pts, axis=0)
    XL = (pts[..., 0].min() - 0.11, pts[..., 0].max() + 0.11)
    ytop = pts[..., 1].max() + 0.20
    ylo = pts[..., 1].min() - 0.30  # room for Very low under the fan
    HA = WA * (ytop - ylo) / (XL[1] - XL[0])  # equal aspect
    TOP1 = BOT1 + HA
    TITLE1 = TOP1 + 0.14
    H = TITLE1 + 0.10
    fig = T.figure(W, H, layout="none")
    YL = (ylo, ytop)
    TICK_PAD = 2.5 + 2.5

    def box(x, y, w, h):
        return fig.add_axes((x / W, y / H, w / W, h / H))

    titles = []

    def title(x_in, y_in, letter, text):
        titles.append(fig.text(x_in / W, y_in / H, letter, size=T.FS_LETTER, weight="bold", color=T.INK, va="baseline"))
        titles.append(
            fig.text((x_in + 0.115) / W, y_in / H, text, size=T.FS_TITLE, weight="bold", color=T.INK, va="baseline")
        )

    def ticks(ax):
        ax.tick_params(labelcolor=TICK_INK)

    # ---------------------------------------------------------------- a: the arch
    ax_a = box(XA, BOT1, WA, HA)
    T.axes_style(ax_a, grid="none")
    ticks(ax_a)
    ax_a.spines["bottom"].set_visible(False)
    ax_a.axhline(0, color=T.GRID, lw=0.6, zorder=0)
    for m in models:
        ax_a.plot(v[m]["a_x"], v[m]["a_y"], color=T.CONTEXT, lw=T.LW_CONTEXT, zorder=2, solid_capstyle="round")
    ends = pts[:, [0, 6], :].reshape(-1, 2)
    ax_a.scatter(ends[:, 0], ends[:, 1], s=2.6**2, c=T.CONTEXT_DARK, edgecolors=T.SURFACE, linewidths=0.4, zorder=3)
    ramp_line(ax_a, med, lw=2.0, zorder=4)
    ax_a.scatter(med[:, 0], med[:, 1], s=5.6**2, c=list(T.LEVELS), edgecolors=T.SURFACE, linewidths=1.0, zorder=5)
    ax_a.set_xlim(*XL)
    ax_a.set_ylim(*YL)
    ax_a.set_aspect("equal", adjustable="box")
    ax_a.set_anchor("S")
    ax_a.set_xticks([-1, 0, 1], ["−1", "0", "1"])
    ax_a.set_yticks([-0.5, 0, 0.5], ["−0.5", "0", "0.5"])
    ax_a.tick_params(axis="x", pad=TICK_PAD)
    ax_a.set_ylabel("Class-mean axis 2 (arch)", size=T.FS_LABEL)
    fig.canvas.draw()
    pa = ax_a.get_position()
    du_per_pt = (XL[1] - XL[0]) / (pa.width * W * 72)
    centre = med.mean(axis=0) - np.array([0, 0.6])
    for k in range(7):
        if k in (0, 6):
            x = med[0, 0] if k == 0 else pts[:, 6, 0].max()
            xy = (x, pts[:, k, 1].min() - 3.2 * du_per_pt)
            ha, va = ("center" if k == 0 else "right"), "top"
        else:
            t = med[min(k + 1, 6)] - med[max(k - 1, 0)]
            n = np.array([-t[1], t[0]]) / np.hypot(*t)
            if np.dot(n, med[k] - centre) < 0:
                n = -n
            if k == 2:
                n = -n
            xy = med[k] + n * (2.8 + 1.0 + 3.0) * du_per_pt
            ha = "left" if n[0] > 0.45 else "right" if n[0] < -0.45 else "center"
            va = "bottom" if n[1] > 0.45 else "top" if n[1] < -0.45 else "center"
        ax_a.annotate(
            T.LEVEL_NAMES[k], xy, ha=ha, va=va, size=T.FS_LABEL, color=T.INK, weight="bold", zorder=6, path_effects=HALO
        )
    kx, ky, kw = -0.30, -0.42, 0.24
    ramp_line(ax_a, np.array([[kx, ky], [kx + kw / 2, ky], [kx + kw, ky]]), lw=2.0, zorder=4, sub=6)
    ax_a.annotate("Median of nine models", (kx + kw, ky), xytext=(4, 0), textcoords="offset points", ha="left",
                  va="center", size=T.FS_NOTE, color=T.INK)
    ax_a.plot([kx, kx + kw], [ky - 0.16, ky - 0.16], color=T.CONTEXT, lw=T.LW_CONTEXT)
    ax_a.annotate("Each model", (kx + kw, ky - 0.16), xytext=(4, 0), textcoords="offset points", ha="left",
                  va="center", size=T.FS_NOTE, color=T.INK_2)
    fig.text((XA + WA / 2) / W, (BOT1 - 0.30) / H, "Class-mean axis 1 (linear)", ha="center", va="baseline",
             size=T.FS_LABEL, color=T.INK_2)
    title(0.02, TITLE1, "a", "All nine models trace the same arch")

    # ---------------------------------------------------------------- b: components by level
    XB0 = 0.02
    xb, wb = 0.70, 1.08
    gap = 0.08
    hb = (TOP2 - BOT2 - 2 * gap) / 3
    ax_b = [box(xb, BOT2 + (2 - k) * (hb + gap), wb, hb) for k in range(3)]
    xs = np.arange(7)
    for k, ax in enumerate(ax_b):
        T.axes_style(ax, grid="y")
        ticks(ax)
        ax.axhline(0, color=T.BASELINE, lw=0.5, zorder=1)
        for m in models:
            ax.plot(xs, v[m]["prof"][:, k], color=T.CONTEXT, lw=T.LW_CONTEXT, zorder=2, solid_capstyle="round")
        mk = np.median([v[m]["prof"][:, k] for m in models], axis=0)
        ramp_line(ax, np.c_[xs, mk], lw=1.4, zorder=4)
        ax.scatter(xs, mk, s=4.0**2, c=list(T.LEVELS), edgecolors=T.SURFACE, linewidths=0.6, zorder=5)
        ax.set_ylim(-2.0, 2.05)
        ax.set_yticks([-1, 0, 1], ["−1", "0", "1"])
        ax.set_xlim(-0.4, 6.4)
        yc = BOT2 + (2 - k) * (hb + gap) + hb / 2
        fig.add_artist(mlines.Line2D([(XB0 + 0.03) / W], [(yc + 0.055) / H], marker="s", ms=5.0, mew=0,
                                     color=COMP_COLORS[k], transform=fig.transFigure))
        fig.text((XB0 + 0.085) / W, (yc + 0.055) / H, f"Axis {k + 1}", ha="left", va="center", size=T.FS_LABEL,
                 weight="bold", color=T.INK)
        fig.text((XB0 + 0.085) / W, (yc - 0.065) / H, COMP_NAMES[k], ha="left", va="center", size=T.FS_LABEL,
                 color=T.INK_2)
        if k < 2:
            ax.set_xticks(xs, [""] * 7)
            ax.spines["bottom"].set_visible(False)
        else:
            T.level_axis(ax)
            ax.tick_params(axis="x", labelsize=T.FS_TICK, labelcolor=TICK_INK)
    title(XB0, TITLE2, "b", "Axes 1–3 in each model")
    fig.text((xb + wb / 2) / W, XLAB_Y / H, "Stakes level", ha="center", va="baseline", size=T.FS_LABEL,
             color=T.INK_2)

    # ---------------------------------------------------------------- c: variance shares
    xc, wc = 2.40, 0.42
    COLS = (0.14, 0.38)  # inches past the 100% line where the axis 2 and 3 shares end
    TOPC = TOP2 - 0.02
    ax_c = box(xc, BOT2, wc, TOPC - BOT2)
    T.axes_style(ax_c, grid="none")
    ticks(ax_c)
    n = len(models)
    ys = np.arange(n)[::-1]
    bar_h = 0.62
    lo, hi = -0.5, n - 0.5
    ax_c.plot([0.5, 0.5], [lo, hi], color=T.GRID, lw=T.LW_GRID, zorder=0)
    ax_c.plot([1, 1], [lo, hi], color=T.BASELINE, lw=0.6, zorder=3)
    to_x = lambda dx_in: 1.0 + dx_in / wc
    for y, m in zip(ys, models):
        left = 0.0
        for k in range(3):
            w = v[m]["shares"][k]
            ax_c.barh(y, w, left=left, height=bar_h, color=COMP_COLORS[k], zorder=2, edgecolor=T.SURFACE, linewidth=0.6)
            left += w
        ax_c.annotate(f"{v[m]['shares'][0] * 100:.0f}", (0, y), xytext=(2.0, 0), textcoords="offset points",
                      ha="left", va="center", size=T.FS_NOTE, color=T.SURFACE)
        for k, dx in ((1, COLS[0]), (2, COLS[1])):
            ax_c.annotate(f"{v[m]['shares'][k] * 100:.0f}", (to_x(dx), y), ha="right", va="center", size=T.FS_NOTE,
                          color=T.INK_2, annotation_clip=False)
    ax_c.set_yticks(ys, models)
    ax_c.tick_params(axis="y", labelcolor=T.INK, labelsize=T.FS_TICK)
    ax_c.tick_params(axis="x", pad=TICK_PAD)
    ax_c.set_xlim(0, 1.0)
    ax_c.set_xticks([0, 1.0], ["0", "100"])
    ax_c.set_ylim(-0.6, n - 0.5 + 0.85)
    top = ys[0] + bar_h / 2 + 0.55
    # header: a swatch and the axis number over each column of shares
    for k, xd, ha in ((0, 0.0, "left"), (1, to_x(COLS[0]), "right"), (2, to_x(COLS[1]), "right")):
        ax_c.annotate(str(k + 1), (xd, top), xytext=(5.0 if k == 0 else 0, 0), textcoords="offset points", ha=ha,
                      va="center", size=T.FS_NOTE, color=T.INK, annotation_clip=False)
        off = 0 if k == 0 else -(4.0 + 4.5)
        ax_c.plot([xd], [top], marker="s", ms=5.0, mew=0, color=COMP_COLORS[k], clip_on=False,
                  transform=ax_c.transData + mtrans.ScaledTranslation(off / 72, 0, fig.dpi_scale_trans))
    ax_c.spines["bottom"].set_visible(True)
    tot = [v[m]["total"] for m in models]
    title(1.78, TITLE2, "c", f"Axes 1–3 hold {min(tot) * 100:.0f}–{max(tot):.0%}")
    fig.text((xc + wc / 2) / W, XLAB_Y / H, "Share of variance (%)", ha="center", va="baseline",
             size=T.FS_LABEL, color=T.INK_2)

    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    ppi = fig.dpi / 72
    b_right = max(ax.get_tightbbox(r).x1 for ax in ax_b)
    c_left = ax_c.get_tightbbox(r).x0
    assert (c_left - b_right) / ppi > 6, f"b and c too close: {(c_left - b_right) / ppi:.1f} pt"
    tb = [t.get_window_extent(r) for t in titles]
    assert tb[3].x1 + 6 * ppi < tb[4].x0, "titles of b and c collide"
    right = max(fig.get_tightbbox(r).x1 * fig.dpi, max(t.x1 for t in tb))
    print(f"right edge {right / fig.dpi:.3f} in of {W}")
    assert right <= (W - 0.02) * fig.dpi or "--debug" in sys.argv, "content runs to the right edge"
    return T.save(fig, stem, expect_width=None if "--debug" in sys.argv else T.COL)


def main(argv):
    data = load()
    stem = next((a for a in argv if not a.startswith("--")), OUT)
    if "--print" in argv:
        import json

        print(
            json.dumps(
                {
                    m: {k: np.round(np.asarray(x, float), 6).tolist() for k, x in d.items()}
                    for m, d in values(data).items()
                }
            )
        )
        return
    print((build_col if "--col" in argv else build)(data, stem))


if __name__ == "__main__":
    main(sys.argv[1:])
