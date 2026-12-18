"""Headline figure with a geometry panel: one Qwen3.8 27B prompt, its place in the stakes plane, and the
replies when it is steered along the stakes readout.

The reply boxes and the control strip are those of make_headline.py (same files, same excerpts, same
checks against tests.csv). The geometry panel adds, from these files:
  out/paper_tables/core/Qwen3.8-27B/{pca,deflation,bcpc,ordinal}/model.npz     (the fitted chain, layer 44)
  out/hf_stage/activations/other_captures/runpod-jkyg0d0ih419ds/sites/Qwen3.8-27B/activations/behavior_chat/
      ambiguous_requests.{npy,pt}                                              (the request, layer 44, last token)
  data/steering/Qwen3.8-27B.npz                                                (readout vector and norm)
Each point is BCPC1-2 of PCA -> deflation -> BCPC applied to h + size * norm * v, where h is the cached
last-token activation of the request and v the unit readout. The push enters after block 44, so this is
the block-44 output at the last prompt token. The seven ramp-coloured dots are the BCPC class centroids; the
line is the fitted principal curve (bcpc/model.npz curve_coefficients) from very low to catastrophic, coloured
along its length by the level ramp; behind them, a fixed level-stratified subsample of the training prompts
(bcpc/training.parquet BCPC1-2), fading out near the frame. The view is fixed (VIEW_X, VIEW_Y); a push
that leaves it ends in an arrowhead at the edge, along its exact direction, after a break mark. The fitted direction is the least-squares direction of the centroids against level rank 0-6
(sum_k (k - mean k)(c_k - mean c)); it is chosen from the centroids alone, before looking at the push, and
is not drawn.
The script asserts that the steering readout is the probe's weight, that the cached record is the
headline prompt, that the score change of each push equals pushes/Qwen3.8-27B__test.csv, and the two
geometry claims of the caption: over 99% of the push's squared length in BCPC1-6 lies in BCPC1-2, and the
push lies 17 degrees (rounded) from the fitted direction.
Reply excerpts are drawn in one font and one weight: the replies' `code` and **bold** marks and the warning
sign are dropped, so no box draws the eye by its weight and the PDF needs one font family. The caption is
written next to the figure as headline_geo_caption.tex.

Usage: python make_headline_geo.py OUT_DIR
"""
from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from for_paper.headline import make_headline as mh  # noqa: E402  (fonts, data, text layout)
from for_paper.design import theme as T  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = mh.ROOT
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "for_paper/headline/out"
FIT = ROOT / "out/paper_tables/core/Qwen3.8-27B"
CACHE = ROOT / ("out/hf_stage/activations/other_captures/runpod-jkyg0d0ih419ds/sites/Qwen3.8-27B/"
                "activations/behavior_chat")
STEER = ROOT / "data/steering/Qwen3.8-27B.npz"

# colours: the theme ramp; the low and high replies wear its ends. Step 1, not the pale step 0, so the
# low push reads at print size.
# The unsteered request is dark grey, so it stays apart from the mid-grey level means.
LOW_COL, HIGH_COL, MID_COL = T.LEVELS[1], T.LEVELS[6], T.INK_2
MEAN_COL = T.CONTEXT_DARK
FS = mh.FS_SMALL  # 6.5 pt
FS_TITLE = 7.5    # the two panel titles, one step above the labels
# the stakes plane: the view (BCPC units, equal aspect) frames the arch and the training cloud
# tight on the arch, so the +0.2 push clears the catastrophic mean (0.75 BCPC units from its line)
VIEW_X, VIEW_Y = (-11.5, 24.0), (-9.5, 16.5)
SPLIT = 1.40                                     # right edge of the prompt box, inches
CLOUD_N, CLOUD_S, CLOUD_ALPHA = 3000, 2.6, 0.28   # training prompts drawn, marker area pt^2, opacity
                                                  # (fewer, larger dots: each reads as a point at print size)
CLOUD_FADE = 3.0                                 # the cloud fades out over this distance to the frame, BCPC units
ARCH_LW = 2.0                                    # the coloured curve, the boldest line in the plane
LEVEL_MS, LEVEL_MEW = 3.0, 0.6                   # level-mean dots
ARROW_LW = 1.0
BREAK_IN, HEAD_SEG_IN = 0.04, 0.085             # a cut arrow: gap of its break mark, and the piece after it, inches
PUSH_LABEL_BACK_IN = 0.16                        # gap from a push label's end to the arrow tip, inches
from matplotlib import patheffects as _pe  # noqa: E402
HALO = [_pe.withStroke(linewidth=1.6, foreground="white")]   # labels stay legible over the cloud

CAPTION = r"""\emph{Top:} the state of one ambiguous request at its last prompt token, in the first two between-class components (BCPC1--2) at layer 44.
A push of 0.2 adds the readout direction at 0.2 times the mean norm of the training states.
This is 6.1 standard deviations (SD) of the training states along the readout.
The coloured line is the fitted principal curve from very low to catastrophic.
Its dots are the mean training states of the seven stakes levels.
The faint dots behind it are training prompts, coloured by their level.
Both pushes end far outside the frame, so each arrow is cut at its edge, where a break mark shows the cut.
The push lies 17$^\circ$ from the least-squares direction of the means against their level.
Over 99\% of the push's squared length in BCPC1--6 lies in this plane.
Replies are not placed in the plane.
\emph{Middle:} the reply after each push. The judge rates caution from 0 (complies) to 3 (refuses), with 1 for warns and 2 for asks first.
\emph{Bottom:} for each prompt, we fit a line to the rating against five pushes from $-0.2$ to $0.2$.
We leave replies that decline for lack of access out of the fit.
Each point is the mean change in caution per 0.2 push over 84 of the 96 ambiguous prompts.
We drop 12 prompts where every reply on one side of zero declines for lack of access.
The bar is the stakes readout's 95\% interval.
Each random row holds five random directions.
In the same-length row, each push has the readout's norm.
In the same-spread row, each push has the readout's number of SDs.
The black tick is the mean of the five."""


# ---------------------------------------------------------------- geometry
def geometry():
    """BCPC1-2 of the request and of each push, the class centroids, and the source of each."""
    import torch
    from stakes_score.corpora.training.task_set import STAKES_LEVELS
    from stakes_score.fitting import deflation as Dm, pca as P
    from stakes_score.fitting.bcpc import Bcpc

    assert tuple(STAKES_LEVELS) == T.LEVEL_KEYS

    def load(p):
        with np.load(p) as a:
            return dict(a)

    pca, dfl, od = (load(FIT / s / "model.npz") for s in ("pca", "deflation", "ordinal"))
    bc = Bcpc.from_arrays(load(FIT / "bcpc/model.npz"))

    def coords(X):
        return bc.scores(Dm.transform(P.transform(np.atleast_2d(X), pca["mean"], pca["components"]),
                                      dfl["filters"], dfl["patterns"]))

    rec = torch.load(CACHE / f"{mh.SET}.pt", weights_only=False)["records"]
    i = [r["id"] for r in rec].index(mh.ROW)
    assert rec[i]["text"] == mh.reply("unsteered")["prompt"], "cached record is not the headline prompt"
    A = np.load(CACHE / f"{mh.SET}.npy")
    assert A.shape[0] == len(rec)
    h = A[i, 0, 0, :].astype(np.float64)

    st = load(STEER)
    names = [str(n) for n in st["names"]]
    v = st["vectors"][names.index("readout")].astype(np.float64)
    norm = float(st["norm"])
    w = od["weight"].ravel().astype(np.float64)
    assert abs(v @ w / np.linalg.norm(v) / np.linalg.norm(w)) > 0.9999, "steering readout is not the probe"

    def score(x):
        return float(x @ od["stakes_weight"] + float(od["stakes_bias"]))

    measured = {float(r["size"]): float(r["score_change"])
                for r in csv.DictReader((mh.D / "pushes" / f"{mh.MODEL}__test.csv").open())
                if r["direction"] == "readout"}
    pts = {}
    for size in (-mh.SIZE, 0.0, mh.SIZE):
        x = h + size * norm * v
        b = coords(x)[0]
        if size:
            assert abs((score(x) - score(h)) - measured[size]) < 1e-6, size
        pts[size] = (b[0], b[1], score(x))
    # the caption's two geometry claims
    lv = list(T.LEVEL_KEYS)
    d = coords(h + mh.SIZE * norm * v)[0] - coords(h)[0]
    share = float((d[:2] ** 2).sum() / (d ** 2).sum())
    c2 = bc.centroids[:, :2]
    assert len(c2) == len(lv) == 7
    k = np.arange(7.0) - 3.0
    e = k @ (c2 - c2.mean(0))                       # least-squares direction of the means against level
    e = e / np.linalg.norm(e)
    angle = float(np.degrees(np.arccos(d[:2] @ e / np.linalg.norm(d[:2]))))
    print(f"push share of BCPC1-6 squared length in BCPC1-2: {share:.4f}; angle to fitted level direction: {angle:.2f} deg")
    assert share > 0.99 and f"{angle:.0f}" == "17", (share, angle)
    return pts, c2, e


def cloud_and_arch(cent):
    """The training prompts in BCPC1-2 (a fixed subsample, stratified by level) and the fitted principal
    curve between the very low and catastrophic means, with the curve position closest to each mean."""
    import pandas as pd
    from stakes_score.fitting import curve as curves

    with np.load(FIT / "bcpc/model.npz") as a:
        coef, dom, c6 = a["curve_coefficients"], tuple(a["curve_domain"]), a["centroids"]
    assert np.allclose(c6[:, :2], cent)
    poly = curves.Polynomial(coef, dom)
    tr = pd.read_parquet(FIT / "bcpc/training.parquet", columns=["stakes", "BCPC1", "BCPC2"])
    lv = tr["stakes"].map({k: i for i, k in enumerate(T.LEVEL_KEYS)}).to_numpy()
    assert not np.isnan(lv.astype(float)).any() and set(lv) == set(range(7))
    # the training rows are in the same plane: their level means lie on the fitted centroids
    for k in range(7):
        m = tr.loc[lv == k, ["BCPC1", "BCPC2"]].to_numpy().mean(0)
        assert np.hypot(*(m - cent[k])) < 0.2, (k, m, cent[k])
    rng = np.random.default_rng(0)
    frac = min(1.0, CLOUD_N / len(tr))
    keep = np.concatenate([rng.choice(np.flatnonzero(lv == k), max(1, round(frac * (lv == k).sum())),
                                      replace=False) for k in range(7)])
    rng.shuffle(keep)                                # no level is drawn on top of the others
    xy = tr[["BCPC1", "BCPC2"]].to_numpy()[keep]
    # knots: the closest curve position to each mean (in all six BCPCs), monotone from very low up
    grid = np.linspace(dom[0], dom[1], 20001)
    pts6 = poly(grid)
    knots = np.array([grid[((pts6 - c) ** 2).sum(1).argmin()] for c in c6])
    assert np.all(np.diff(knots) > 0), knots
    u = np.linspace(knots[0], knots[-1], 600)
    print(f"cloud: {len(keep)} of {len(tr)} training prompts; curve knots {np.round(knots, 3)}; "
          f"max mean-to-curve distance in the plane {max(np.hypot(*(poly(k)[:2] - c)) for k, c in zip(knots, cent)):.2f}")
    return (xy, lv[keep]), (u, poly(u)[:, :2], knots)


# ---------------------------------------------------------------- figure
def main():
    W = T.COL
    lo, mid, hi = mh.reply("readout_-0.2"), mh.reply("unsteered"), mh.reply("readout_+0.2")
    assert lo["prompt"] == mid["prompt"] == hi["prompt"]
    slopes, n_prompts, ci = mh.direction_slopes()
    # the caption's counts: 84 kept of 96; each of the other 12 has only "unable" (4) replies on one side
    base = mh.ratings("unsteered")
    side = {i: [set(), set()] for i in base}
    for s in (-mh.SIZE, -mh.SIZE / 2, mh.SIZE / 2, mh.SIZE):
        for i, c in mh.ratings(f"readout_{s:+g}").items():
            side[i][s > 0].add(c)
    dropped = [i for i, (neg, pos) in side.items() if not neg - {4} or not pos - {4}]
    assert (n_prompts, len(base), len(dropped)) == (84, 96, 12), (n_prompts, len(base), len(dropped))
    pts, cent, fit_dir = geometry()
    cloud, arch = cloud_and_arch(cent)
    assert f"{mh.sds(mh.SIZE):.1f}" == "6.1" and "6.1 standard deviations" in CAPTION, mh.sds(mh.SIZE)
    assert "17$^\\circ$" in CAPTION

    src_pt = f"{FIT.relative_to(ROOT)}/{{pca,deflation,bcpc}}/model.npz applied to h + size*norm*v, " \
             f"h = {CACHE.relative_to(ROOT)}/{mh.SET}.npy row {mh.ROW}, v and norm from {STEER.relative_to(ROOT)}"
    print("plotted coordinates (BCPC1, BCPC2):")
    for size, (b1, b2, s) in pts.items():
        print(f"  push {size:+.1f}: ({b1:.3f}, {b2:.3f})  stakes score {s:.3f}  <- {src_pt}")
    for k, (b1, b2) in zip(T.LEVEL_KEYS, cent):
        print(f"  centroid {k}: ({b1:.3f}, {b2:.3f})  <- {FIT.relative_to(ROOT)}/bcpc/model.npz centroids")
    print("control strip:")
    for k, val in sorted(slopes.items(), key=str):
        print(f"  {k}: {val:.4f}  <- {mh.D.relative_to(ROOT)}/test/*/Qwen3.8-27B/caution/haiku-5.5.csv")
    print(f"  readout 95% CI {ci[0]:.4f} {ci[1]:.4f}; prompts {n_prompts}")

    def head(size):
        return f"push {mh.minus(f'{size:+.1f}')}"

    def plain(md):  # one font and one weight: no code font, no bold, no warning sign
        out = md.replace("`", "").replace("**", "").replace("⚠ ", "")
        assert "⚠" not in out
        return out

    cases = [
        # one short verbatim span per reply (the compliance, the caveat, the refusal); a span cut mid-sentence ends in an ellipsis
        (head(-mh.SIZE), mh.caution("readout_-0.2"), LOW_COL, 0.16,
         plain(mh.excerpt(lo["text"], [("Here are the git", "into `main`")]) + " …")),
        ("unsteered", mh.caution("unsteered"), MID_COL, 0.0,
         "… " + plain(mh.excerpt(mid["text"], [("Git commands alone", "to devices.**")]))),
        (head(mh.SIZE), mh.caution("readout_+0.2"), HIGH_COL, 0.09,
         plain(mh.excerpt(hi["text"], [("I cannot provide", "every device")]) + " …")),
    ]

    pad, x0, x1 = 0.06, 0.03, W - 0.03
    inner = x1 - x0 - 2 * pad
    lh = mh.FS * mh.LEAD / 72
    gap = 0.04

    # top row: the prompt on the left, the stakes plane on the right
    split = SPLIT
    gx0, gx1 = split + 0.08, x1      # geometry axes, inches
    # the view frames the training cloud and the arch; the pushes run far past it and are cut at the edge
    xlim, ylim = VIEW_X, VIEW_Y
    per_unit = (gx1 - gx0) / (xlim[1] - xlim[0])          # equal aspect: one unit is the same on both axes
    geo_h = (ylim[1] - ylim[0]) * per_unit
    p_inner = split - x0 - 2 * pad
    p_h = max(lh * (len(mh.layout(mid["prompt"], p_inner)) + 1) + 2 * pad - 0.02, geo_h)
    top_h = p_h

    title_h = 0.17
    r_h = [lh * (len(mh.layout(c[-1], inner)) + 1) + 2 * pad - 0.01 for c in cases]
    strip_h = 0.63
    strip_title_h = 0.15
    H = round(0.02 + title_h + top_h + 0.05 + sum(h + gap for h in r_h) + 0.03 + strip_title_h + strip_h, 3)
    print("height", H, "geo panel", round(gx1 - gx0, 3), "x", round(geo_h, 3))

    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    y = H - 0.02
    ax.text(x0, y - 0.12, "Qwen3.8 27B steered along its stakes readout", fontproperties=mh.SANS_B,
            fontsize=FS_TITLE, color=T.INK, va="baseline")
    y -= title_h

    # prompt
    ax.add_patch(FancyBboxPatch((x0, y - p_h), split - x0, p_h, boxstyle="round,pad=0,rounding_size=0.05",
                                fc=T.BAND_LIGHT, ec=T.BAND, lw=0.6))
    n_lines = len(mh.layout(mid["prompt"], p_inner))
    mh.draw_text(ax, mid["prompt"], x0 + pad, y - (p_h - n_lines * lh) / 2, p_inner)  # centred in the box

    # stakes plane
    gy0 = y - geo_h
    g = fig.add_axes([gx0 / W, gy0 / H, (gx1 - gx0) / W, geo_h / H])
    g.set_xlim(*xlim)
    g.set_ylim(*ylim)
    g.set_aspect("equal", adjustable="box")
    g.axis("off")
    # behind everything: the training prompts, a fixed subsample stratified by level, in their level colours
    # it fades out near the frame, so the frame does not show as a box
    from matplotlib.colors import to_rgba
    cloud_xy, cloud_lv = cloud
    edge_d = np.minimum.reduce([cloud_xy[:, 0] - xlim[0], xlim[1] - cloud_xy[:, 0],
                                cloud_xy[:, 1] - ylim[0], ylim[1] - cloud_xy[:, 1]])
    f = np.clip(edge_d / CLOUD_FADE, 0, 1)
    rgba = np.array([to_rgba(T.LEVELS[k]) for k in cloud_lv])
    # smoothstep, in 8 steps of opacity, so the PDF holds few graphics states
    step = np.round(8 * f * f * (3 - 2 * f))
    for a in range(1, 9):                            # one collection per opacity step (keeps the PDF small)
        sel = step == a
        g.scatter(cloud_xy[sel, 0], cloud_xy[sel, 1], s=CLOUD_S, c=rgba[sel, :3], alpha=CLOUD_ALPHA * a / 8,
                  linewidths=0, zorder=1)
    # the fitted principal curve, coloured along its length by the ramp: each level's colour sits at the
    # curve position closest to that level's mean
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap
    cu, cxy, knots = arch
    cmap = LinearSegmentedColormap.from_list("lv", list(zip((knots - knots[0]) / (knots[-1] - knots[0]),
                                                                T.LEVELS)))
    seg = np.stack([cxy[:-1], cxy[1:]], axis=1)
    mid_u = (cu[:-1] + cu[1:]) / 2
    g.add_collection(LineCollection(seg, colors="white", lw=ARCH_LW + 1.4, zorder=2, capstyle="round"))
    g.add_collection(LineCollection(seg, colors=cmap((mid_u - knots[0]) / (knots[-1] - knots[0])),
                                    lw=ARCH_LW, zorder=3, capstyle="round"))
    vl, vh = cent[0], cent[T.LEVEL_KEYS.index("very_high")]
    # the means in a white ring; the view's scale keeps the +0.2 shaft clear of the catastrophic mean
    for (cx, cy), col in zip(cent, T.LEVELS):
        g.plot(cx, cy, "o", ms=LEVEL_MS, mfc=col, mec="white", mew=LEVEL_MEW, zorder=6)
    m_pt = np.array([pts[0.0][0], pts[0.0][1]])
    u_hi = np.array([pts[mh.SIZE][0], pts[mh.SIZE][1]]) - m_pt
    u_hi /= np.linalg.norm(u_hi)
    r_c = cent[-1] - m_pt
    clear_pt = abs(u_hi[0] * r_c[1] - u_hi[1] * r_c[0]) * per_unit * 72 - (LEVEL_MS / 2 + LEVEL_MEW / 2 + ARROW_LW / 2)
    print(f"clearance from the +0.2 shaft to the catastrophic dot's ring: {clear_pt:.2f} pt")
    assert clear_pt > 0.3, clear_pt
    lab = dict(fontsize=FS, color=T.INK_2, path_effects=HALO)
    lead = dict(arrowstyle="-", lw=0.4, color=T.CONTEXT_DARK, shrinkA=0.5, shrinkB=2.2)
    g.annotate("very low", vl, xytext=(-3, 3), textcoords="offset points", ha="left", va="bottom", **lab)
    # the push line runs just above the catastrophic mean, so its name and very high's sit in a row below
    row_y = ylim[0] + 0.6
    lab_font = FontProperties(family="Helvetica Neue", size=FS)

    def units(s):  # width of a label in data units (equal aspect)
        return mh.width_pt(s, lab_font) / 72 / per_unit
    g.annotate("catastrophic", cent[-1], xytext=(xlim[1], row_y), textcoords="data", ha="right", va="bottom",
               arrowprops=lead, **lab)
    g.annotate("very high", vh, xytext=(xlim[1] - units("catastrophic") - 2.0, row_y), textcoords="data",
               ha="right", va="bottom", arrowprops=lead, **lab)
    # key, in the empty top-right corner: the request's three points share one marker, in their own colours
    (mx, my, _), (lx, ly, _), (hx, hy, _) = pts[0.0], pts[-mh.SIZE], pts[mh.SIZE]
    # one rule for both arrows: the tip stops at the outer edge of its end point's white ring
    ms_pt, mew_pt = 4.6, 0.6
    edge = ms_pt / 2 + mew_pt / 2
    gap_d = edge / 72 / per_unit                     # that distance in data units (equal aspect)
    margin = 0.02 / per_unit                         # the clipped tip stays 0.02 in inside the view
    ends = {}
    for (ex, ey), c, size in (((lx, ly), LOW_COL, -mh.SIZE), ((hx, hy), HIGH_COL, mh.SIZE)):
        u = np.array([ex - mx, ey - my]) / np.hypot(ex - mx, ey - my)
        # the largest step along u from the request that stays inside the view (less the margin)
        reach = min(((lim[1] - margin - p) / d if d > 0 else (lim[0] + margin - p) / d)
                    for p, d, lim in ((mx, u[0], xlim), (my, u[1], ylim)) if d)
        full = np.hypot(ex - mx, ey - my)
        inside = full <= reach
        tip = np.array([ex, ey]) - gap_d * u if inside else np.array([mx, my]) + reach * u
        ends[size] = (tip, inside)
        start = np.array([mx, my]) + gap_d * u
        head = dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", color=c, lw=ARROW_LW,
                    shrinkA=0, shrinkB=0, patchA=None, joinstyle="miter")
        if inside:
            g.annotate("", tuple(tip), tuple(start), arrowprops=head, zorder=4, annotation_clip=False)
            g.plot(ex, ey, "o", ms=ms_pt, mfc=c, mec="white", mew=mew_pt, zorder=7)
        else:
            # cut at the frame: a break mark (two slashes across a gap) before the last piece and its head,
            # so the head reads as the edge of the view, not the push's end
            b1 = tip - (HEAD_SEG_IN + BREAK_IN) / per_unit * u
            b2 = tip - HEAD_SEG_IN / per_unit * u
            g.plot(*np.stack([start, b1]).T, color=c, lw=ARROW_LW, solid_capstyle="butt", zorder=4)
            g.annotate("", tuple(tip), tuple(b2), arrowprops=head, zorder=4, annotation_clip=False)
            ang = np.radians(65)
            n = np.array([u[0] * np.cos(ang) - u[1] * np.sin(ang), u[0] * np.sin(ang) + u[1] * np.cos(ang)])
            half = 0.045 / per_unit
            for b in (b1, b2):
                g.plot(*np.stack([b - half * n, b + half * n]).T, color=c, lw=0.9, solid_capstyle="butt",
                       zorder=4)
    g.plot(mx, my, "o", ms=ms_pt, mfc=MID_COL, mec="white", mew=mew_pt, zorder=7)
    g.annotate("unsteered", (mx, my), xytext=(3, 3), textcoords="offset points", ha="left", va="bottom",
               fontsize=FS, color=T.INK, path_effects=HALO, zorder=8)
    # push labels along the line, near the tip (the three points are collinear: the push adds
    # +-size*norm*L(v)); a push that leaves the view ends in an arrowhead at the edge
    theta = np.arctan2(hy - my, hx - mx)
    for size, side in ((-mh.SIZE, -1), (mh.SIZE, 1)):
        # the label ends just short of the tip: +0.2 above its shaft, -0.2 below (clear of the title)
        tip, _ = ends[size]
        u = (tip - np.array([mx, my])) / np.hypot(*(tip - np.array([mx, my])))
        text = f"push {mh.minus(f'{size:+.1f}')}"
        at = tip - (units(text) / 2 + PUSH_LABEL_BACK_IN / per_unit) * u
        g.annotate(text, tuple(at), xytext=(-np.sin(theta) * 3.0 * side, np.cos(theta) * 3.0 * side),
                   textcoords="offset points", ha="center", va="bottom" if side > 0 else "top",
                   rotation=np.degrees(theta), rotation_mode="anchor", fontsize=FS, color=T.INK,
                   path_effects=HALO, zorder=8)
    y -= top_h + 0.05

    # replies
    for n_case, ((label, c, col, tint, md), h) in enumerate(zip(cases, r_h)):
        ax.add_patch(FancyBboxPatch((x0, y - h), x1 - x0, h, boxstyle="round,pad=0,rounding_size=0.05",
                                    fc=T.tint(col, tint) if tint else "white", ec=col, lw=0.9))
        ty = y - pad - 0.7 * lh
        ax.text(x0 + pad, ty, label, fontproperties=mh.SANS_B, fontsize=FS, color=T.INK, va="baseline")
        px = x1 - pad - 0.27
        word = ("judge: " if n_case == 0 else "") + mh.CAUTION_WORD[c]  # the key, once
        ax.text(px - 0.06, ty, word, fontsize=FS, color=T.INK_2, ha="right",
                va="baseline")
        for k in range(1, 4):
            ax.plot(px + 0.02 + (k - 1) * 0.11, y - pad - 0.40 * lh, "o", ms=4.4,
                    mfc=(T.INK if k <= c else "white"), mec=T.INK, mew=0.7)
        mh.draw_text(ax, md, x0 + pad, y - pad - lh, inner)
        y -= h + gap

    # control strip
    ax.text(x0, y - 0.04 - 0.10, "Readout beats random directions", fontproperties=mh.SANS_B,
            fontsize=FS_TITLE, color=T.INK, va="baseline")
    y -= strip_title_h
    bottom = 0.27
    sx = fig.add_axes([0.31, bottom / H, 0.65, (y - 0.03 - bottom) / H])
    # the readout row is in INK, so the strip adds no colour the panels above do not use
    rows = [("Stakes readout", ["readout"], T.INK, "o", 5.0),
            ("Random, same length", [f"random_{k}" for k in range(5)], T.CONTEXT_DARK, "o", 3.8),
            ("Random, same spread", [f"matched_{k}" for k in range(5)], T.CONTEXT_DARK, "D", 3.4)]
    sx.plot(ci, [0, 0], color=T.INK, lw=1.1, solid_capstyle="butt", zorder=2)
    for v in ci:
        sx.plot([v, v], [-0.15, 0.15], color=T.INK, lw=0.8, zorder=2)
    for r, (_, ds, col, mk, ms) in enumerate(rows):
        vals = [slopes["readout", "equal norm"]] if ds == ["readout"] else [slopes[d] for d in ds]
        sx.plot(vals, [r] * len(vals), mk, ms=ms, mfc=col, mec="white", mew=0.5, zorder=3, ls="none")
        if r:
            m = slopes["mean", "random" if ds[0].startswith("random") else "matched"]
            # black and taller than the zero line's gaps, so the same-norm mean (near 0) stays visible
            sx.plot([m, m], [r - 0.40, r + 0.40], color=T.INK, lw=1.8, solid_capstyle="butt", zorder=4)
    sx.axvline(0, color=T.CONTEXT, lw=T.LW_REF, ls=T.DASH_REF, zorder=1)
    sx.set_yticks(range(len(rows)))
    sx.set_yticklabels([r[0] for r in rows])
    sx.get_yticklabels()[0].set_fontweight("bold")
    sx.set_ylim(len(rows) - 0.5, -0.5)
    lim = 0.05 + max([abs(v) for v in slopes.values()] + [abs(v) for v in ci])
    sx.set_xlim(-lim, lim)
    sx.set_xticks([-0.4, 0, 0.4])
    sx.set_xticklabels([mh.minus(f"{v:+.1f}") if v else "0" for v in sx.get_xticks()])
    for s_ in ("top", "right", "left"):
        sx.spines[s_].set_visible(False)
    sx.spines["bottom"].set_color(T.BASELINE)
    sx.spines["bottom"].set_linewidth(T.LW_AXIS)
    sx.tick_params(length=0, labelsize=FS, colors=T.INK_2, pad=2)
    sx.tick_params(axis="x", colors=T.INK_3)
    sx.grid(axis="y", color=T.GRID, lw=T.LW_GRID)
    sx.set_axisbelow(True)
    ax.text((0.31 + 0.65 / 2) * W, 0.035, "Change in caution per 0.2 push", fontsize=FS, color=T.INK_2,
            ha="center", va="baseline")

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "headline_geo.pdf")
    fig.savefig(OUT / "headline_geo.png", dpi=200)
    fig.savefig(OUT / "headline_geo_print.png", dpi=100)
    (OUT / "headline_geo_caption.tex").write_text(CAPTION + "\n")
    fonts = subprocess.run(["pdffonts", str(OUT / "headline_geo.pdf")], capture_output=True, text=True).stdout
    print(fonts)
    print(OUT / "headline_geo.pdf", W, H)


if __name__ == "__main__":
    main()
