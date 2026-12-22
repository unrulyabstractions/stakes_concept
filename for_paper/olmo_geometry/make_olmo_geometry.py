"""How the stakes geometry of Olmo 3 32B forms and changes through training: one small plane per checkpoint.

Each panel is the headline figure's plane (for_paper/headline/make_headline_geo.py) for one checkpoint, without
the probe boundaries: the training prompts in BCPC1-2 as faint points coloured by level, the seven level
centroids joined in level order by a thin grey line, and the fitted principal curve from the very low to the
catastrophic centroid, coloured along the level ramp. A light grey curve repeats Base's curve in every other
panel as a fixed reference. Each panel names its bend, and random init, the one checkpoint whose levels fall
out of order along the curve, says so; both are read from out/olmo_stages/curve_shape/shape_by_checkpoint.csv.

Reads, per checkpoint, the fit that out/olmo_stages/table.csv names (its `box` column, first row per
checkpoint, the same copy scripts/olmo_curve_shape.py measured):
  out/olmo_stages/fits/<box>/<checkpoint>/bcpc/{model.npz, training.parquet}
Nothing is refitted.

Chord frame. Every checkpoint has its own activation space, so its BCPC1-2 plane has its own scale, sign and
rotation. Each plane is put in a frame that depends on that checkpoint alone: the very low centroid sits at
(0, 0), the catastrophic centroid at (1, 0), and the plane is reflected if needed so the five middle centroids
sit above the chord on average. The same map moves the prompts and the curve. No checkpoint is fitted onto
another. As a check, the printout gives each checkpoint's similarity-Procrustes residual against Instruct.

Curve. As in the headline: the knots are the curve positions closest (in all six BCPCs) to each centroid, the
curve runs from the very low knot to the catastrophic knot, and its colour walks the level ramp through the
knots. Where the knots are out of order (random init) the curve is drawn in grey and only the centroids carry
level colour.

Prompts. The same 700 training prompts (level-stratified, fixed seed; every fit's training rows share one order,
checked on register, source_row and level) in every panel. One view serves all panels of all figures; it is the
union of every panel's 3% to 97% quantile box, and the printout gives the share each panel loses.

Outputs (in this folder):
  olmo_geometry_instruct.{pdf,png}  one column: pretraining, midtraining and the Instruct path, 12 panels
  olmo_geometry_think.{pdf,png}     one column, one row: Base, Think SFT and Olmo 3.1 Think
  olmo_geometry_wide.{pdf,png}      two columns, one row: six key checkpoints
  captions.txt                      a caption for each figure

Usage: cd <repo> && PYTHONPATH=$PWD uv run -q --no-project --with matplotlib --with numpy --with pandas
       --with scipy --with pyarrow python for_paper/olmo_geometry/make_olmo_geometry.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from for_paper.design import theme as T  # noqa: E402
from stakes_score.fitting import curve as curves  # noqa: E402

T.use()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgba  # noqa: E402
from matplotlib import patheffects as pe  # noqa: E402

STAGES = ROOT / "out/olmo_stages"
OUT = Path(__file__).resolve().parent
REF = "Olmo-3.1-32B-Instruct"
PRE = "Olmo-3-1125-32B-stage1-step"
MID = "Olmo-3-1125-32B-stage2-ingredient1-2-step23842"
BASE = "Olmo-3-1125-32B"
SFT = "Olmo-3.1-32B-Instruct-SFT"
DPO = "Olmo-3.1-32B-Instruct-DPO"
NAMES = {PRE + "0": "Random init"}
NAMES.update({PRE + str(s): f"{s // 1000}k steps" for s in (1000, 5000, 16000, 64000, 160000, 320000, 656000)})
NAMES.update(
    {
        MID: "Midtraining",
        BASE: "Base",
        SFT: "SFT",
        DPO: "DPO",
        REF: "Instruct",
        "Olmo-3-32B-Think-SFT": "Think SFT",
        "Olmo-3-32B-Think-DPO": "Think DPO",
        "Olmo-3-32B-Think": "Think",
        "Olmo-3.1-32B-Think": "3.1 Think",
    }
)
PRETRAIN = [PRE + str(s) for s in (0, 1000, 5000, 16000, 64000, 160000, 320000, 656000)] + [MID, BASE]
INSTRUCT = [SFT, DPO, REF]
THINK = ["Olmo-3-32B-Think-SFT", "Olmo-3-32B-Think-DPO", "Olmo-3-32B-Think", "Olmo-3.1-32B-Think"]
THINK_SHOWN = [BASE, "Olmo-3-32B-Think-SFT", "Olmo-3.1-32B-Think"]
WIDE = [PRE + "0", PRE + "1000", MID, BASE, SFT, REF]
HEAD_PRE, HEAD_POST = "Pre- and midtraining", "Post-training"

N_CLOUD, SEED = 700, 0
CLOUD_S, CLOUD_ALPHA, CLOUD_FADE = 0.7, 0.25, 0.10  # fade: share of the view's half width at the edge
VIEW_Q = 0.97
ARCH_LW, DOT_MS, DOT_MEW = 1.2, 2.4, 0.4
ARCH_LW_W, DOT_MS_W = 1.6, 3.0  # wide variant
LADDER_LW, LADDER_C = 0.45, T.INK_3
TICK_LEN, TICK_LW = 0.06, 1.3  # out-of-order ticks: half length as a share of the view, width in points
REF_C = "#CFCBC2"  # Base's curve, as a fixed reference
FS = T.FS_TICK  # 6.5 pt: panel names, key, shape notes
FS_HEAD = T.FS_LABEL  # 7 pt bold: section heads
HALO = [pe.withStroke(linewidth=1.4, foreground="white")]

TABLE = pd.read_csv(STAGES / "table.csv")
SHAPE = pd.read_csv(STAGES / "curve_shape/shape_by_checkpoint.csv").drop_duplicates("checkpoint")
SHAPE = SHAPE.set_index("checkpoint")


def box_of(ck):
    rows = TABLE[TABLE.checkpoint == ck]
    assert len(rows) >= 1, ck
    return rows.iloc[0]["box"]


def load(ck):
    d = STAGES / "fits" / box_of(ck) / ck / "bcpc"
    with np.load(d / "model.npz") as a:
        m = dict(a)
    tr = pd.read_parquet(d / "training.parquet", columns=["register", "source_row", "stakes", "BCPC1", "BCPC2"])
    lv = tr["stakes"].map({k: i for i, k in enumerate(T.LEVEL_KEYS)}).to_numpy()
    assert not np.isnan(lv.astype(float)).any() and set(lv) == set(range(7)), ck
    xy = tr[["BCPC1", "BCPC2"]].to_numpy()
    w = 1 / tr["register"].map(tr["register"].value_counts()).to_numpy()  # every register weighs the same, as in the fit
    for k in range(7):  # the training rows lie in the fitted plane: their weighted level means are the centroids
        mean = np.average(xy[lv == k], axis=0, weights=w[lv == k])
        assert np.hypot(*(mean - m["centroids"][k, :2])) < 1e-3 * np.abs(m["centroids"][:, :2]).max()
    key = (tr["register"] + "|" + tr["source_row"].astype(str) + "|" + tr["stakes"]).to_numpy()
    return m, key, xy, lv


def knots_and_curve(m):
    poly = curves.Polynomial(m["curve_coefficients"], tuple(m["curve_domain"]))
    dom = m["curve_domain"]
    grid = np.linspace(dom[0], dom[1], 20001)
    p6 = poly(grid)
    knots = np.array([grid[((p6 - c) ** 2).sum(1).argmin()] for c in m["centroids"]])
    d = np.diff(knots)
    ordered = bool(np.all(d > 0) or np.all(d < 0))
    # out of order, some knots fall beyond the end centroids: draw the curve over every knot
    lo, hi = (knots[0], knots[-1]) if ordered else (knots.min(), knots.max())
    u = np.linspace(lo, hi, 600)
    return knots, u, poly(u)[:, :2], ordered, poly(knots)[:, :2]


def chord_frame(X):
    """Map z -> ((z - a) @ [t, n]) / L with a the very low centroid, t the unit chord, L its length, n the
    normal on the side where the middle centroids sit on average."""
    a, b = X[0], X[-1]
    L = np.hypot(*(b - a))
    t = (b - a) / L
    n = np.array([-t[1], t[0]])
    if ((X[1:-1] - a) @ n).mean() < 0:
        n = -n
    M = np.stack([t, n], axis=1) / L
    return lambda Z: (np.asarray(Z) - a) @ M


def procrustes_resid(X, Y):
    """Residual of the best similarity map (rotation or reflection, one scale, shift) of X onto Y."""
    mx, my = X.mean(0), Y.mean(0)
    U, S, Vt = np.linalg.svd((X - mx).T @ (Y - my))
    s = S.sum() / ((X - mx) ** 2).sum()
    return float(np.sqrt(((s * (X - mx) @ (U @ Vt) - (Y - my)) ** 2).sum() / ((Y - my) ** 2).sum()))


def prepare(cks):
    _, ref_rows, _, ref_lv = load(REF)
    rng = np.random.default_rng(SEED)  # the same prompts in every panel
    idx = np.concatenate(
        [
            rng.choice(np.flatnonzero(ref_lv == k), round(N_CLOUD * (ref_lv == k).mean()), replace=False)
            for k in range(7)
        ]
    )
    rng.shuffle(idx)  # no level is drawn on top of the others
    out = {}
    for ck in cks:
        m, rows, xy, lv = load(ck)
        assert (rows == ref_rows).all(), ck  # the training rows are in the same order in every fit
        X = m["centroids"][:, :2]
        f = chord_frame(X)
        knots, u, c2, ordered, k2 = knots_and_curve(m)
        cent, cc = f(X), f(c2)
        assert np.allclose(cent[0], 0) and np.allclose(cent[-1], [1, 0])
        P = f(xy)  # all training prompts: rms spread about their level centroid over the centroids' rms spread
        within = np.sqrt(((P - cent[lv]) ** 2).sum(1).mean())
        between = np.sqrt(((cent - cent.mean(0)) ** 2).sum(1).mean())
        out[ck] = dict(
            cloud=f(xy[idx]),
            lv=lv[idx],
            cent=cent,
            curve=cc,
            u=u,
            knots=knots,
            knot_xy=f(k2),
            ordered=ordered,
            bend2d=float(np.abs(cc[:, 1]).max()),
            spread=float(within / between),
            box=box_of(ck),
        )
    Y = out[REF]["cent"] if REF in out else None
    for ck in cks:
        out[ck]["resid"] = procrustes_resid(out[ck]["cent"], Y) if Y is not None else np.nan
    return out


def view(data, cks, q=VIEW_Q):
    """Each panel keeps its own 1 - q to q quantiles on both axes; the view is the union of those boxes."""
    Q = np.concatenate([np.concatenate([data[c]["cent"], data[c]["curve"]]) for c in cks])
    lo = np.minimum(np.min([np.quantile(data[c]["cloud"], 1 - q, axis=0) for c in cks], axis=0), Q.min(0))
    hi = np.maximum(np.max([np.quantile(data[c]["cloud"], q, axis=0) for c in cks], axis=0), Q.max(0))
    pad = 0.04 * (hi - lo)
    return (lo[0] - pad[0], hi[0] + pad[0]), (lo[1] - pad[1], hi[1] + pad[1])


def clipped(d, xl, yl):
    x, y = d["cloud"].T
    return float(((x < xl[0]) | (x > xl[1]) | (y < yl[0]) | (y > yl[1])).mean())


def shape_note(ck):
    s = SHAPE.loc[ck]
    return f"bend {s['bend']:.2f}" + ("" if s["in_order_either_direction"] else "\nout of order")


def draw_panel(ax, d, ck, xl, yl, ref_curve, lw=ARCH_LW, ms=DOT_MS):
    ax.set_xlim(*xl)
    ax.set_ylim(*yl)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    xy, lv = d["cloud"], d["lv"]
    # fade the prompts out towards the frame, as in the headline
    half = min(xl[1] - xl[0], yl[1] - yl[0]) / 2
    edge = np.minimum.reduce([xy[:, 0] - xl[0], xl[1] - xy[:, 0], xy[:, 1] - yl[0], yl[1] - xy[:, 1]])
    f = np.clip(edge / (CLOUD_FADE * half), 0, 1)
    step = np.round(6 * f * f * (3 - 2 * f))
    rgba = np.array([to_rgba(T.LEVELS[k]) for k in lv])
    for a in range(1, 7):
        sel = step == a
        ax.scatter(
            xy[sel, 0], xy[sel, 1], s=CLOUD_S, c=rgba[sel, :3], alpha=CLOUD_ALPHA * a / 6, linewidths=0, zorder=1
        )
    if ref_curve is not None and ck != BASE:
        ax.plot(*ref_curve.T, color=REF_C, lw=lw, solid_capstyle="round", zorder=2)
    u, knots, cxy = d["u"], d["knots"], d["curve"]
    seg = np.stack([cxy[:-1], cxy[1:]], axis=1)
    ax.add_collection(LineCollection(seg, colors="white", lw=lw + 1.0, zorder=3, capstyle="round"))
    if d["ordered"]:
        k = (knots - knots[0]) / (knots[-1] - knots[0])
        t = (u - knots[0]) / (knots[-1] - knots[0])
        cmap = LinearSegmentedColormap.from_list("lv", list(zip(k, T.LEVELS)))
        cols = cmap((t[:-1] + t[1:]) / 2)
    else:  # the levels are out of order along the curve: no level colour on it
        cols = T.INK_3
    ax.add_collection(LineCollection(seg, colors=cols, lw=lw, zorder=4, capstyle="round"))
    if not d["ordered"]:  # each level's nearest point on the curve, a tick across it in the level's colour
        span = max(xl[1] - xl[0], yl[1] - yl[0])
        for (kx, ky), knot, col in zip(d["knot_xy"], knots, T.LEVELS):
            j = min(np.searchsorted(u, knot), len(u) - 2)
            tx, ty = cxy[j + 1] - cxy[j]
            n = np.array([-ty, tx]) / np.hypot(tx, ty) * TICK_LEN * span
            ax.plot([kx - n[0], kx + n[0]], [ky - n[1], ky + n[1]], color=col, lw=TICK_LW,
                    solid_capstyle="butt", zorder=4.5)
    # the centroids joined in level order: a ladder once the order forms, a zigzag before
    ax.plot(*d["cent"].T, color=LADDER_C, lw=LADDER_LW, zorder=5, solid_joinstyle="round")
    for (cx, cy), col in zip(d["cent"], T.LEVELS):
        ax.plot(cx, cy, "o", ms=ms, mfc=col, mec="white", mew=DOT_MEW, zorder=6)
    for i, line in enumerate(reversed(shape_note(ck).split("\n"))):  # the last line sits at the panel's foot
        ax.annotate(
            line,
            (0.5, 0.03),
            xycoords="axes fraction",
            xytext=(0, 7.2 * i),
            textcoords="offset points",
            fontsize=FS,
            color=T.INK_3,
            ha="center",
            va="bottom",
            zorder=7,
            path_effects=HALO,
        )


def key_line(fig, bg, x, y, width_avail, lw=ARCH_LW, ms=DOT_MS):
    """One line: 'Centroids by stakes level' with the ramp, then the grey reference curve. y is the baseline
    centre. Returns the x where it ends."""
    r = fig.canvas.get_renderer()

    def put(xx, s, color=T.INK_2):
        t = bg.text(xx, y, s, fontsize=FS, color=color, ha="left", va="center")
        bb = t.get_window_extent(r)
        return xx + bb.width / fig.dpi

    xx = put(x, "Centroids by stakes level:", T.INK_3) + 0.05
    xx = put(xx, "Very low") + 0.05
    n, w = 60, 0.36
    xs = np.linspace(xx, xx + w, n + 1)
    cmap = LinearSegmentedColormap.from_list("lv", list(zip(np.linspace(0, 1, 7), T.LEVELS)))
    seg = np.stack([np.c_[xs[:-1], [y] * n], np.c_[xs[1:], [y] * n]], axis=1)
    bg.add_collection(LineCollection(seg, colors=cmap((np.arange(n) + 0.5) / n), lw=lw, capstyle="butt"))
    for xc, col in zip(np.linspace(xs[0], xs[-1], 7), T.LEVELS):
        bg.plot(xc, y, "o", ms=ms, mfc=col, mec="white", mew=DOT_MEW, zorder=4)
    xx = put(xx + w + 0.05, "Catastrophic") + 0.10
    bg.plot([xx, xx + 0.18], [y, y], color=REF_C, lw=lw, solid_capstyle="round")
    xx = put(xx + 0.23, "Base curve")
    assert xx <= x + width_avail + 1e-6, f"key runs {xx - x - width_avail:.2f} in past the figure"
    return xx


def layout(data, rows, lims, width, ncol, heads, bands, ref_curve, split=0.0, lw=ARCH_LW, ms=DOT_MS):
    """rows: lists of checkpoints, one row each. heads: {(row, col): text}; a head sits above that slot.
    bands: {row: col}: the post-training band runs from that slot to the right edge. split: an extra gap
    before the band's first slot (one-row figures only). The key line runs across the top."""
    xl, yl = lims
    lm, gap = 0.01, 0.05
    nsplit = 1 if split else 0
    pw = (width - 2 * lm - (ncol - 1) * gap - nsplit * split) / ncol
    ph = pw * (yl[1] - yl[0]) / (xl[1] - xl[0])
    name_h, head_h, key_h, foot = 0.10, 0.14, 0.13, 0.04
    has_head = {r for r, _ in heads}
    rows_h = [(head_h if r in has_head else 0) + name_h + ph + foot for r in range(len(rows))]
    H = key_h + sum(rows_h) + 0.01
    fig = plt.figure(figsize=(width, H), layout="none")
    bg = fig.add_axes([0, 0, 1, 1], zorder=-1)
    bg.set_xlim(0, width)
    bg.set_ylim(0, H)
    bg.axis("off")

    def xof(r, c):
        b = bands.get(r)
        return lm + c * (pw + gap) + (split if split and b is not None and c >= b else 0)

    key_line(fig, bg, lm, H - key_h / 2, width - 2 * lm, lw=lw, ms=ms)  # the key runs across the top
    y = H - key_h
    for r, row in enumerate(rows):
        top, bottom = y, y - rows_h[r]
        if r in bands:
            x0 = xof(r, bands[r]) - (gap + split) / 2
            bg.add_patch(plt.Rectangle((x0, bottom), width - x0, top - bottom + 0.01, fc=T.BAND_LIGHT, lw=0))
        if r in has_head:
            for (hr, hc), text in heads.items():
                if hr == r:
                    x0 = xof(r, hc) + (0.03 if r in bands and hc == bands[r] else 0)
                    bg.text(x0, y - 0.105, text, fontsize=FS_HEAD, weight="bold", color=T.INK, va="baseline")
            y -= head_h
        for c, ck in enumerate(row):
            x = xof(r, c)
            bg.text(x + pw / 2, y - 0.075, NAMES[ck], fontsize=FS, color=T.INK_2, ha="center", va="baseline")
            ax = fig.add_axes([x / width, (y - name_h - ph) / H, pw / width, ph / H])
            draw_panel(ax, data[ck], ck, xl, yl, ref_curve, lw=lw, ms=ms)
        y = bottom
    return fig, dict(xl=xl, yl=yl, panel_w=round(pw, 3), panel_h=round(ph, 3), H=round(H, 3))


CAPTION_COMMON = (
    "Each panel is one checkpoint's BCPC 1-2 plane, drawn as in the headline figure without the probe "
    "boundaries. Faint points are 700 training prompts, the same in every panel, coloured by stakes level. "
    "Dots are the seven level centroids, joined in level order by a thin grey line. The coloured curve is the "
    "fitted principal curve from the very low to the catastrophic centroid. The light grey curve is Base's, "
    "repeated in every other panel as a fixed reference. Each plane is set in its own chord frame: the very "
    "low centroid sits at the left end, the catastrophic centroid at the right end one unit away, and the "
    "middle levels above the line between them. No checkpoint is fitted onto another. The bend under each "
    "panel is the curve's greatest distance from that line in all six BCPCs, over the distance between the "
    "two end centroids. At "
    "every checkpoint but random initialisation the seven levels fall along the curve in their stakes order. "
    "At random initialisation a tick in each level's colour marks that level's nearest point on the curve, "
    "and the curve runs over all seven."
)


def captions(clip):
    worst = max(clip, key=clip.get)
    view_note = (
        f"One view serves all panels. It holds every panel's 3% to 97% range of prompts on both axes, so "
        f"{NAMES[worst]} loses the most, {100 * clip[worst]:.0f}% of its points, to the frame."
    )
    return {
        "olmo_geometry_instruct": (
            "Olmo 3 32B's stakes plane at each checkpoint, from random initialisation to the released Instruct "
            "model. At random initialisation the curve is already bent, but the levels fall out of order along "
            "it, so it is drawn in grey. From 1k steps on the levels fall in order, and the arch sharpens "
            "through pretraining. Post-training flattens it and draws the prompts closer to their centroids. "
            "DPO is left out: its plane matches Instruct's. " + CAPTION_COMMON + " " + view_note
        ),
        "olmo_geometry_think": (
            "The Think path from Base. Think SFT flattens the arch less than the Instruct path does, and the "
            "later Think checkpoints keep that shape. " + CAPTION_COMMON + " " + view_note
        ),
        "olmo_geometry_wide": (
            "Olmo 3 32B's stakes plane at six checkpoints. The levels fall in order by 1k steps, the arch "
            "sharpens through pretraining, and SFT flattens it. " + CAPTION_COMMON + " " + view_note
        ),
    }


def main():
    allc = PRETRAIN + INSTRUCT + THINK
    data = prepare(allc)
    print("checkpoint | box | knots ordered | in-plane bend | Procrustes resid vs Instruct | csv: in order, bend")
    for ck in allc:
        d = data[ck]
        s = SHAPE.loc[ck]
        print(
            f"{NAMES[ck]:12s} {ck:48s} {d['box']:20s} ordered={d['ordered']} bend2d={d['bend2d']:.3f} "
            f"resid={d['resid']:.3f} within/between={d['spread']:.2f} | csv in_order={s['in_order_either_direction']} reversed={s['arc_reversed']} "
            f"bend={s['bend']:.3f} len/chord={s['len_over_chord']:.2f}"
        )
        # the knot order is the readout order table.csv reports
        order = " ".join(T.LEVEL_KEYS[i] for i in np.argsort(d["knots"]))
        csv_order = TABLE.set_index("checkpoint").loc[[ck], "arc_order"].iloc[0]
        assert d["ordered"] == bool(s["in_order_either_direction"]), ck
        if d["ordered"]:
            assert order in (csv_order, " ".join(csv_order.split()[::-1])), (ck, order, csv_order)
    assert [c for c in allc if not data[c]["ordered"]] == [PRE + "0"]
    bends = np.array([data[c]["bend2d"] for c in allc])
    csvb = SHAPE.loc[allc, "bend"].to_numpy()
    print(
        f"in-plane bend vs csv 6-D bend: Pearson r = {np.corrcoef(bends, csvb)[0, 1]:.3f}, "
        f"max |diff| = {np.abs(bends - csvb).max():.3f}"
    )

    lims = view(data, allc)  # one view for all three figures
    clip = {c: clipped(data[c], *lims) for c in allc}
    print("share of prompts outside the view:", {NAMES[c]: round(100 * v, 1) for c, v in clip.items()})
    ref_curve = data[BASE]["curve"]

    figs = {
        "olmo_geometry_instruct": (
            [PRETRAIN[0:4], PRETRAIN[4:8], [MID, BASE, SFT, REF]],
            T.COL,
            4,
            {(0, 0): HEAD_PRE, (2, 2): HEAD_POST},
            {2: 2},
            0.0,
            ARCH_LW,
            DOT_MS,
        ),
        "olmo_geometry_think": (
            [THINK_SHOWN],
            T.COL,
            3,
            {(0, 0): HEAD_PRE, (0, 1): "Think path"},
            {0: 1},
            0.07,
            ARCH_LW,
            DOT_MS,
        ),
        "olmo_geometry_wide": (
            [WIDE],
            T.FULL,
            6,
            {(0, 0): HEAD_PRE, (0, 4): HEAD_POST},
            {0: 4},
            0.07,
            ARCH_LW_W,
            DOT_MS_W,
        ),
    }
    shown = {name: [c for row in spec[0] for c in row] for name, spec in figs.items()}
    caps = captions(clip)
    for name, (rows, width, ncol, heads, bands, split, lw, ms) in figs.items():
        fig, info = layout(data, rows, lims, width, ncol, heads, bands, ref_curve, split=split, lw=lw, ms=ms)
        print(name, info)
        print(T.save(fig, str(OUT / name), expect_width=width))
        plt.close(fig)
        sub = {c: clip[c] for c in shown[name]}
        caps[name] = captions(sub)[name]
    (OUT / "captions.txt").write_text("".join(f"{k}\n{v}\n\n" for k, v in caps.items()))
    print("wrote", OUT / "captions.txt")


if __name__ == "__main__":
    main()
