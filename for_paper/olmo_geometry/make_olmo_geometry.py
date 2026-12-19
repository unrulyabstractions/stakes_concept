"""How the stakes geometry of Olmo 3 32B forms and changes through training: one small plane per checkpoint.

Each panel is the headline figure's plane (for_paper/headline/make_headline_geo.py) for one checkpoint: the
training prompts in BCPC1-2 as faint points coloured by level, the seven level centroids, and the fitted
principal curve from the very low to the catastrophic centroid, coloured along the level ramp.

Reads, per checkpoint, the fit that out/olmo_stages/table.csv names (its `box` column, first row per
checkpoint, the same copy scripts/olmo_curve_shape.py measured):
  out/olmo_stages/fits/<box>/<checkpoint>/bcpc/{model.npz, training.parquet}
Nothing is refitted.

Common frame. Every checkpoint has its own activation space, so its BCPC1-2 plane has its own scale, sign and
rotation. Each checkpoint's plane is mapped into the released Instruct model's plane by the similarity
transform (rotation or reflection, one uniform scale, shift) that best fits its seven BCPC1-2 centroids onto
the Instruct centroids (orthogonal Procrustes). The same transform moves its prompts and its curve, so the
spread of the prompts against the spread of the centroids is the checkpoint's own. The Instruct plane is
drawn with BCPC1 signed so very low sits left and BCPC2 signed so the middle levels sit above the chord.

Curve. As in the headline: the knots are the curve positions closest (in all six BCPCs) to each centroid, the
curve runs from the very low knot to the catastrophic knot, and its colour walks the level ramp through the
knots. Where the knots are out of order (random init) the colour walks the ramp evenly from end to end.

Prompts. The same 700 training prompts (level-stratified, fixed seed; every fit's training rows share one order,
checked on register, source_row and level) in every panel.

Outputs (in this folder):
  olmo_geometry_instruct.{pdf,png}  one column: pretraining to Instruct, 13 panels
  olmo_geometry_think.{pdf,png}     one column, one row: Base, then the Think path to Olmo 3.1 Think
  olmo_geometry_wide.{pdf,png}      two columns, one row: six key checkpoints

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
NAMES = {PRE + "0": "Random init"}
NAMES.update({PRE + str(s): f"{s // 1000}k steps" for s in (1000, 5000, 16000, 64000, 160000, 320000, 656000)})
NAMES.update(
    {
        MID: "Midtraining",
        BASE: "Base",
        "Olmo-3.1-32B-Instruct-SFT": "SFT",
        "Olmo-3.1-32B-Instruct-DPO": "DPO",
        REF: "Instruct",
        "Olmo-3-32B-Think-SFT": "SFT",
        "Olmo-3-32B-Think-DPO": "DPO",
        "Olmo-3-32B-Think": "Think",
        "Olmo-3.1-32B-Think": "3.1 Think",
    }
)
PRETRAIN = [PRE + str(s) for s in (0, 1000, 5000, 16000, 64000, 160000, 320000, 656000)] + [MID, BASE]
INSTRUCT = ["Olmo-3.1-32B-Instruct-SFT", "Olmo-3.1-32B-Instruct-DPO", REF]
THINK = ["Olmo-3-32B-Think-SFT", "Olmo-3-32B-Think-DPO", "Olmo-3-32B-Think", "Olmo-3.1-32B-Think"]
WIDE = [PRE + "0", PRE + "1000", PRE + "16000", MID, BASE, REF]

N_CLOUD, SEED = 700, 0
CLOUD_S, CLOUD_ALPHA, CLOUD_FADE = 0.7, 0.38, 0.10  # fade: share of the view's half width at the edge
ARCH_LW, DOT_MS, DOT_MEW = 1.2, 2.4, 0.4
ARCH_LW_W, DOT_MS_W = 1.6, 3.0  # wide variant
FS = T.FS_TICK  # 6.5 pt: panel names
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
    for k in range(7):  # the training rows lie in the fitted plane: their level means are the centroids
        assert np.hypot(*(xy[lv == k].mean(0) - m["centroids"][k, :2])) < 0.05 * np.abs(m["centroids"][:, :2]).max()
    key = (tr["register"] + "|" + tr["source_row"].astype(str) + "|" + tr["stakes"]).to_numpy()
    return m, key, xy, lv


def knots_and_curve(m):
    poly = curves.Polynomial(m["curve_coefficients"], tuple(m["curve_domain"]))
    dom = m["curve_domain"]
    grid = np.linspace(dom[0], dom[1], 20001)
    p6 = poly(grid)
    knots = np.array([grid[((p6 - c) ** 2).sum(1).argmin()] for c in m["centroids"]])
    u = np.linspace(knots[0], knots[-1], 600)
    d = np.diff(knots)
    ordered = bool(np.all(d > 0) or np.all(d < 0))
    return knots, u, poly(u)[:, :2], ordered


def procrustes(X, Y):
    """Similarity map x -> s * (x - mx) @ R + my fitting X onto Y (rows matched)."""
    mx, my = X.mean(0), Y.mean(0)
    U, S, Vt = np.linalg.svd((X - mx).T @ (Y - my))
    R = U @ Vt
    s = S.sum() / ((X - mx) ** 2).sum()
    resid = np.sqrt(((s * (X - mx) @ R - (Y - my)) ** 2).sum() / ((Y - my) ** 2).sum())
    return (lambda Z: s * (np.asarray(Z) - mx) @ R + my), s, float(np.linalg.det(R)), resid


def prepare(cks):
    ref_m, ref_rows, _, _ = load(REF)
    # orient the Instruct plane: very low left, the middle levels above the chord
    C = ref_m["centroids"][:, :2].copy()
    flip = np.array([1.0, 1.0])
    if C[0, 0] > C[-1, 0]:
        flip[0] = -1
    Cf = C * flip
    chord = Cf[-1] - Cf[0]
    nrm = np.array([-chord[1], chord[0]])
    if (Cf[1:-1] - Cf[0]) @ nrm @ np.ones(5) < 0:
        flip[1] = -1
    Y = C * flip
    # the same prompts in every panel
    rng = np.random.default_rng(SEED)
    _, _, _, ref_lv = load(REF)
    idx = np.concatenate(
        [rng.choice(np.flatnonzero(ref_lv == k), round(N_CLOUD * (ref_lv == k).mean()), replace=False) for k in range(7)]
    )
    rng.shuffle(idx)  # no level is drawn on top of the others
    out = {}
    for ck in cks:
        m, rows, xy, lv = load(ck)
        assert (rows == ref_rows).all(), ck  # the training rows are in the same order in every fit
        X = m["centroids"][:, :2]
        f, s, det, resid = procrustes(X, Y)
        knots, u, c2, ordered = knots_and_curve(m)
        a, b = f(X[0]), f(X[-1])
        cc = f(c2)
        t = (b - a) / np.hypot(*(b - a))
        perp = np.abs((cc - a) @ np.array([-t[1], t[0]]))
        out[ck] = dict(
            cloud=f(xy[idx]),
            lv=lv[idx],
            cent=f(X),
            curve=cc,
            u=u,
            knots=knots,
            ordered=ordered,
            scale=s,
            det=det,
            resid=resid,
            bend2d=float(perp.max() / np.hypot(*(b - a))),
            box=box_of(ck),
        )
    return out


def view(data, cks, q=0.985):
    P = np.concatenate([data[c]["cloud"] for c in cks if c != PRE + "0"])
    Q = np.concatenate([np.concatenate([data[c]["cent"], data[c]["curve"]]) for c in cks])
    lo = np.minimum(np.quantile(P, 1 - q, axis=0), Q.min(0))
    hi = np.maximum(np.quantile(P, q, axis=0), Q.max(0))
    pad = 0.04 * (hi - lo)
    return (lo[0] - pad[0], hi[0] + pad[0]), (lo[1] - pad[1], hi[1] + pad[1])


def draw_panel(ax, d, xl, yl, lw=ARCH_LW, ms=DOT_MS):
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
        ax.scatter(xy[sel, 0], xy[sel, 1], s=CLOUD_S, c=rgba[sel, :3], alpha=CLOUD_ALPHA * a / 6, linewidths=0, zorder=1)
    u, knots, cxy = d["u"], d["knots"], d["curve"]
    if d["ordered"]:
        k = (knots - knots[0]) / (knots[-1] - knots[0])
        t = (u - knots[0]) / (knots[-1] - knots[0])
    else:
        k = np.linspace(0, 1, 7)
        t = np.linspace(0, 1, len(u))
    cmap = LinearSegmentedColormap.from_list("lv", list(zip(k, T.LEVELS)))
    seg = np.stack([cxy[:-1], cxy[1:]], axis=1)
    tm = (t[:-1] + t[1:]) / 2
    ax.add_collection(LineCollection(seg, colors="white", lw=lw + 1.0, zorder=2, capstyle="round"))
    ax.add_collection(LineCollection(seg, colors=cmap(tm), lw=lw, zorder=3, capstyle="round"))
    for (cx, cy), col in zip(d["cent"], T.LEVELS):
        ax.plot(cx, cy, "o", ms=ms, mfc=col, mec="white", mew=DOT_MEW, zorder=4)


def grid_figure(data, slots, lims, ncol, width, heads, band_rows=(), key_slot=None, row_gap=0.0):
    """slots: list of rows, each a list of checkpoint names or None. heads: {row index: section head}."""
    xl, yl = lims
    lm, gap = 0.01, 0.05
    pw = (width - 2 * lm - (ncol - 1) * gap) / ncol
    ph = pw * (yl[1] - yl[0]) / (xl[1] - xl[0])
    name_h, head_h = 0.10, 0.15
    rows_h = []
    for r in range(len(slots)):
        rows_h.append((head_h if r in heads else 0) + name_h + ph + 0.02)
    H = sum(rows_h) + 0.02 + row_gap * (len(slots) - 1)
    fig = plt.figure(figsize=(width, H), layout="none")
    bg = fig.add_axes([0, 0, 1, 1], zorder=-1)
    bg.set_xlim(0, width)
    bg.set_ylim(0, H)
    bg.axis("off")
    y = H - 0.01
    for r, row in enumerate(slots):
        top = y
        if r in heads:
            bg.text(lm, y - 0.11, heads[r], fontsize=FS_HEAD, weight="bold", color=T.INK, va="baseline", ha="left")
            y -= head_h
        if r in band_rows:
            bg.add_patch(
                plt.Rectangle((0, y - name_h - ph - 0.02), width, name_h + ph + 0.02 + (top - y), fc=T.BAND_LIGHT, lw=0)
            )
        for c, ck in enumerate(row):
            x = lm + c * (pw + gap)
            if ck is None:
                if key_slot == (r, c):
                    key(bg, x, y - name_h - ph, pw * 2 + gap, ph)
                continue
            bg.text(x + pw / 2, y - 0.075, NAMES[ck], fontsize=FS, color=T.INK_2, ha="center", va="baseline")
            ax = fig.add_axes([x / width, (y - name_h - ph) / H, pw / width, ph / H])
            draw_panel(ax, data[ck], xl, yl)
        y -= name_h + ph + 0.02 + row_gap
    return fig, (xl, yl, pw, ph, H)


def key(bg, x, y, w, h):
    """The level ramp with its two ends named, centred in an empty stretch of the grid."""
    yc = y + h * 0.55
    x0, x1 = x + 0.06, x + w - 0.06
    n = 60
    xs = np.linspace(x0 + 0.42, x1 - 0.55, n + 1)
    cmap = LinearSegmentedColormap.from_list("lv", list(zip(np.linspace(0, 1, 7), T.LEVELS)))
    seg = np.stack([np.c_[xs[:-1], [yc] * n], np.c_[xs[1:], [yc] * n]], axis=1)
    bg.add_collection(LineCollection(seg, colors=cmap((np.arange(n) + 0.5) / n), lw=ARCH_LW + 0.4, capstyle="butt"))
    for xx, col in zip(np.linspace(xs[0], xs[-1], 7), T.LEVELS):
        bg.plot(xx, yc, "o", ms=DOT_MS, mfc=col, mec="white", mew=DOT_MEW, zorder=4)
    bg.text(xs[0] - 0.04, yc, "Very low", fontsize=FS, color=T.INK_2, ha="right", va="center")
    bg.text(xs[-1] + 0.04, yc, "Catastrophic", fontsize=FS, color=T.INK_2, ha="left", va="center")
    bg.text(
        (xs[0] + xs[-1]) / 2, yc - 0.13, "level centroids and curve", fontsize=FS, color=T.INK_3, ha="center", va="top"
    )


def row_figure(data, lims, cks, width, n_pre, heads, lw=ARCH_LW, ms=DOT_MS):
    """One row of panels; the panels from index n_pre on sit on the post-training band, after a wider gap."""
    xl, yl = lims
    lm, gap, split = 0.01, 0.05, 0.12
    n = len(cks)
    pw = (width - 2 * lm - (n - 2) * gap - split) / n
    ph = pw * (yl[1] - yl[0]) / (xl[1] - xl[0])
    head_h, name_h = 0.16, 0.10
    H = head_h + name_h + ph + 0.02
    fig = plt.figure(figsize=(width, H), layout="none")
    bg = fig.add_axes([0, 0, 1, 1], zorder=-1)
    bg.set_xlim(0, width)
    bg.set_ylim(0, H)
    bg.axis("off")
    xs = [lm + i * (pw + gap) + (split - gap if i >= n_pre else 0) for i in range(n)]
    post_x0 = xs[n_pre] - split / 2
    bg.add_patch(plt.Rectangle((post_x0, 0), width - post_x0, H, fc=T.BAND_LIGHT, lw=0))
    bg.text(lm, H - 0.12, heads[0], fontsize=FS_HEAD, weight="bold", color=T.INK, va="baseline")
    bg.text(post_x0 + 0.04, H - 0.12, heads[1], fontsize=FS_HEAD, weight="bold", color=T.INK, va="baseline")
    y = H - head_h
    for x, ck in zip(xs, cks):
        bg.text(x + pw / 2, y - 0.075, NAMES[ck], fontsize=FS, color=T.INK_2, ha="center", va="baseline")
        ax = fig.add_axes([x / width, (y - name_h - ph) / H, pw / width, ph / H])
        draw_panel(ax, data[ck], xl, yl, lw=lw, ms=ms)
    return fig, (xl, yl, pw, ph, H)


def main():
    allc = PRETRAIN + INSTRUCT + THINK
    data = prepare(allc)
    print("checkpoint | box | Procrustes scale, det, residual | knots ordered | in-plane bend | csv: in order, bend")
    for ck in allc:
        d = data[ck]
        s = SHAPE.loc[ck]
        print(
            f"{NAMES[ck]:12s} {ck:48s} {d['box']:20s} s={d['scale']:.3g} det={d['det']:+.0f} "
            f"resid={d['resid']:.3f} ordered={d['ordered']} bend2d={d['bend2d']:.3f} | "
            f"csv in_order={s['in_order_either_direction']} reversed={s['arc_reversed']} bend={s['bend']:.3f} "
            f"len/chord={s['len_over_chord']:.2f}"
        )
        # the knot order is the readout order table.csv reports
        order = " ".join(T.LEVEL_KEYS[i] for i in np.argsort(d["knots"]))
        csv_order = TABLE.set_index("checkpoint").loc[[ck], "arc_order"].iloc[0]
        assert d["ordered"] == bool(s["in_order_either_direction"]), ck
        if d["ordered"]:
            assert order in (csv_order, " ".join(csv_order.split()[::-1])), (ck, order, csv_order)
    bends = np.array([data[c]["bend2d"] for c in allc])
    csvb = SHAPE.loc[allc, "bend"].to_numpy()
    print(f"in-plane bend vs csv 6-D bend: Pearson r = {np.corrcoef(bends, csvb)[0, 1]:.3f}")

    lims = view(data, allc)  # one view for all three figures

    # main: Instruct path, one column, 4 columns of panels
    slots = [PRETRAIN[0:4], PRETRAIN[4:8], [MID, BASE, None, None], INSTRUCT + [None]]
    fig, info = grid_figure(
        data, slots, lims, 4, T.COL, {0: "Pretraining", 3: "Post-training"}, band_rows=(3,), key_slot=(2, 2)
    )
    print("instruct view", info)
    print(T.save(fig, str(OUT / "olmo_geometry_instruct"), expect_width=T.COL))
    plt.close(fig)

    # Think path: one row
    fig, info = row_figure(data, lims, [BASE] + THINK, T.COL, 1, ("", "Think path"))
    print("think view", info)
    print(T.save(fig, str(OUT / "olmo_geometry_think"), expect_width=T.COL))
    plt.close(fig)

    fig, info = row_figure(data, lims, WIDE, T.FULL, 5, ("Pretraining", "Post-training"), ARCH_LW_W, DOT_MS_W)
    print("wide view", info)
    print(T.save(fig, str(OUT / "olmo_geometry_wide"), expect_width=T.FULL))
    plt.close(fig)


if __name__ == "__main__":
    main()
