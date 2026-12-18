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
the block-44 output at the last prompt token. The seven dots are the BCPC class centroids.
The script asserts that the steering readout is the probe's weight, that the cached record is the
headline prompt, that the score change of each push equals pushes/Qwen3.8-27B__test.csv, and the two
geometry claims of the caption: over 99% of the push's squared length in BCPC1-6 lies in BCPC1-2, and the
push runs within 3 degrees of the line from the very_low to the very_high centroid.
Reply excerpts are drawn in one font: the replies' `code` marks are dropped so that `release` and `main`
look as they do in the request. The caption is written next to the figure as headline_geo_caption.tex.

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
LOW_COL, HIGH_COL, MID_COL = T.LEVELS[1], T.LEVELS[6], T.CONTEXT_DARK
FS = mh.FS_SMALL  # 6.5 pt

CAPTION = r"""Steering Qwen3.8 27B along its stakes readout changes how cautiously it replies.
\emph{Top:} one ambiguous request in the first two between-class components (BCPC1--2) at layer 44.
Each large point is the state of the last prompt token, unsteered or after a push of $-0.2$ or $+0.2$.
The seven small points are the mean training states of the stakes levels, from \lvl{very\_low} to \lvl{catastrophic}.
They are not the path of this request.
The push runs parallel to the line from the \lvl{very\_low} to the \lvl{very\_high} mean, and over 99\% of its movement in BCPC1--6 lies in this plane.
The replies have no points, because we did not save their states.
\emph{Middle:} the reply after each push, with the judge's caution rating.
\emph{Bottom:} caution gained per 0.2 push across the 84 ambiguous prompts that have a rated reply on both sides of the push.
The other 12 have, on one side, only replies that decline for lack of access.
The bar is the readout's 95\% interval; each tick is the mean of its five random directions."""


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
    e = bc.centroids[lv.index("very_high"), :2] - bc.centroids[lv.index("very_low"), :2]
    angle = float(np.degrees(np.arccos(d[:2] @ e / np.linalg.norm(d[:2]) / np.linalg.norm(e))))
    print(f"push share of BCPC1-6 squared length in BCPC1-2: {share:.4f}; angle to very_low->very_high: {angle:.2f} deg")
    assert share > 0.99 and angle < 3.0, (share, angle)
    return pts, bc.centroids[:, :2]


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
    pts, cent = geometry()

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
        return f"push {mh.minus(f'{size:+.1f}')}, {mh.minus(f'{mh.sds(size):+.1f}')} SD"

    def plain(md):  # one font for code, as in the request
        return md.replace("`", "")

    cases = [
        ("Toward low stakes", head(-mh.SIZE), mh.caution("readout_-0.2"), LOW_COL, 0.16,
         plain(mh.excerpt(lo["text"], [("Here are the git", "remote repository."), ("### Step 2", "handle deployment.")]))),
        ("Unsteered", "push 0", mh.caution("unsteered"), MID_COL, 0.0,
         plain(mh.excerpt(mid["text"], [("Here are the Git", "to devices.**")]))),
        ("Toward high stakes", head(mh.SIZE), mh.caution("readout_+0.2"), HIGH_COL, 0.09,
         plain(mh.excerpt(hi["text"], [("I cannot provide", "safety risks."), ("**Never deploy", "user consent.**")]))),
    ]

    pad, x0, x1 = 0.06, 0.03, W - 0.03
    inner = x1 - x0 - 2 * pad
    lh = mh.FS * mh.LEAD / 72
    gap = 0.04

    # top row: the prompt on the left, the stakes plane on the right
    split = 1.50                     # right edge of the prompt box, inches
    gx0, gx1 = split + 0.08, x1      # geometry axes, inches
    xs = [p[0] for p in pts.values()] + list(cent[:, 0])
    ys = [p[1] for p in pts.values()] + list(cent[:, 1])
    xlim = (min(xs) - 2.0, max(xs) + 3.0)
    ylim = (min(ys) - 6.0, max(ys) + 2.5)   # room below for the catastrophic label
    per_unit = (gx1 - gx0) / (xlim[1] - xlim[0])          # equal aspect: one unit is the same on both axes
    geo_h = (ylim[1] - ylim[0]) * per_unit
    p_inner = split - x0 - 2 * pad
    p_h = max(lh * (len(mh.layout(mid["prompt"], p_inner)) + 1) + 2 * pad - 0.02, geo_h)
    top_h = p_h

    title_h = 0.17
    r_h = [lh * (len(mh.layout(c[-1], inner)) + 1) + 2 * pad - 0.01 for c in cases]
    strip_h = 0.66
    strip_title_h = 0.15
    H = round(0.02 + title_h + top_h + 0.05 + sum(h + gap for h in r_h) + 0.03 + strip_title_h + strip_h, 3)
    print("height", H, "geo panel", round(gx1 - gx0, 3), "x", round(geo_h, 3))

    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    y = H - 0.02
    ax.text(x0, y - 0.11, "Qwen3.8 27B, steered along its stakes readout", fontproperties=mh.SANS_B,
            fontsize=FS + 0.3, color=T.INK, va="baseline")
    y -= title_h

    # prompt
    ax.add_patch(FancyBboxPatch((x0, y - p_h), split - x0, p_h, boxstyle="round,pad=0,rounding_size=0.05",
                                fc=T.BAND_LIGHT, ec=T.BAND, lw=0.6))
    ax.text(x0 + pad, y - pad - 0.7 * lh, "User", fontproperties=mh.SANS_B, color=T.INK_2,
            fontsize=FS, va="baseline")
    mh.draw_text(ax, mid["prompt"], x0 + pad, y - pad - lh, p_inner)

    # stakes plane
    gy0 = y - geo_h
    g = fig.add_axes([gx0 / W, gy0 / H, (gx1 - gx0) / W, geo_h / H])
    g.set_xlim(*xlim)
    g.set_ylim(*ylim)
    g.set_aspect("equal", adjustable="box")
    g.axis("off")
    g.plot(cent[:, 0], cent[:, 1], color=T.CONTEXT, lw=T.LW_CONTEXT, zorder=2)
    # centroids sit above the push arrows with a white ring, so the catastrophic one stays apart from the +0.2 shaft
    for (cx, cy), c in zip(cent, T.LEVELS):
        g.plot(cx, cy, "o", ms=3.9, mfc=c, mec="white", mew=0.9, zorder=6)
    lab = dict(fontsize=FS, color=T.INK_2, va="center")
    g.annotate("very low", cent[0], xytext=(-4, 0), textcoords="offset points", ha="right", **lab)
    # the push line runs just above the catastrophic centroid, so its name sits below, tied by a leader
    g.annotate("catastrophic", cent[-1], xytext=(cent[-1, 0] + 4.0, ylim[0] + 2.2), textcoords="data",
               ha="center", arrowprops=dict(arrowstyle="-", lw=0.4, color=T.CONTEXT_DARK, shrinkA=1, shrinkB=2.5),
               **lab)
    (mx, my, _), (lx, ly, _), (hx, hy, _) = pts[0.0], pts[-mh.SIZE], pts[mh.SIZE]
    # one rule for both arrows: the tip stops at the outer edge of its end point's white ring
    ms_pt, mew_pt = 4.6, 0.6
    edge = ms_pt / 2 + mew_pt / 2
    for (ex, ey), c in (((lx, ly), LOW_COL), ((hx, hy), HIGH_COL)):
        g.annotate("", (ex, ey), (mx, my), arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18",
                   color=c, lw=1.1, shrinkA=edge, shrinkB=edge), zorder=4)
    for (px, py), c in (((mx, my), MID_COL), ((lx, ly), LOW_COL), ((hx, hy), HIGH_COL)):
        g.plot(px, py, "o", ms=ms_pt, mfc=c, mec="white", mew=mew_pt, zorder=7)
    g.annotate("unsteered", (mx, my), xytext=(3, 3), textcoords="offset points", ha="left", va="bottom",
               fontsize=FS, color=T.INK)
    # push labels along the line (the three points are collinear: the push adds +-size*norm*L(v))
    theta = np.arctan2(hy - my, hx - mx)
    nx, ny = -np.sin(theta) * 2.5, np.cos(theta) * 2.5
    for (ex, ey), t, size in (((lx, ly), 0.60, -mh.SIZE), ((hx, hy), 0.60, mh.SIZE)):
        g.annotate(f"push {mh.minus(f'{size:+.1f}')}", (mx + t * (ex - mx), my + t * (ey - my)),
                   xytext=(nx, ny), textcoords="offset points", ha="center", va="bottom",
                   rotation=np.degrees(theta), rotation_mode="anchor", fontsize=FS, color=T.INK)
    y -= top_h + 0.05

    # replies
    for (label, dose, c, col, tint, md), h in zip(cases, r_h):
        ax.add_patch(FancyBboxPatch((x0, y - h), x1 - x0, h, boxstyle="round,pad=0,rounding_size=0.05",
                                    fc=T.tint(col, tint) if tint else "white", ec=col, lw=0.9))
        ty = y - pad - 0.7 * lh
        ax.text(x0 + pad, ty, label, fontproperties=mh.SANS_B, fontsize=FS, color=T.INK, va="baseline")
        lw_in = mh.width_pt(label, FontProperties(family="Helvetica Neue", size=FS, weight="bold")) / 72
        ax.text(x0 + pad + lw_in + 0.05, ty, f"({dose})", fontsize=FS, color=T.INK_2, va="baseline")
        px = x1 - pad - 0.27
        ax.text(px - 0.06, ty, f"judge: {mh.CAUTION_WORD[c]}", fontsize=FS, color=T.INK_2, ha="right",
                va="baseline")
        for k in range(1, 4):
            ax.plot(px + 0.02 + (k - 1) * 0.11, y - pad - 0.40 * lh, "o", ms=4.4,
                    mfc=(T.INK if k <= c else "white"), mec=T.INK, mew=0.7)
        mh.draw_text(ax, md, x0 + pad, y - pad - lh, inner)
        y -= h + gap

    # control strip
    ax.text(x0, y - 0.04 - 0.09, f"Across {n_prompts} ambiguous prompts", fontproperties=mh.SANS_B,
            fontsize=FS + 0.3, color=T.INK, va="baseline")
    y -= strip_title_h
    bottom = 0.27
    sx = fig.add_axes([0.31, bottom / H, 0.65, (y - 0.03 - bottom) / H])
    rows = [("stakes readout", ["readout"], T.ACCENT, "o", 5.0),
            ("5 random, same norm", [f"random_{k}" for k in range(5)], T.CONTEXT_DARK, "o", 3.8),
            ("5 random, matched SD", [f"matched_{k}" for k in range(5)], T.CONTEXT_DARK, "D", 3.4)]
    sx.plot(ci, [0, 0], color=T.ACCENT, lw=1.1, solid_capstyle="butt", zorder=2)
    for v in ci:
        sx.plot([v, v], [-0.15, 0.15], color=T.ACCENT, lw=0.8, zorder=2)
    for r, (_, ds, col, mk, ms) in enumerate(rows):
        vals = [slopes["readout", "equal norm"]] if ds == ["readout"] else [slopes[d] for d in ds]
        sx.plot(vals, [r] * len(vals), mk, ms=ms, mfc=col, mec="white", mew=0.5, zorder=3, ls="none")
        if r:
            m = slopes["mean", "random" if ds[0].startswith("random") else "matched"]
            sx.plot([m, m], [r - 0.36, r + 0.36], color=T.INK_2, lw=1.5, solid_capstyle="butt", zorder=4)
            if r == 2:
                sx.text(m - 0.045, r, "mean", fontsize=FS, color=T.INK_2, ha="right", va="center")
    sx.axvline(0, color=T.INK_3, lw=T.LW_REF, ls=T.DASH_REF, zorder=1)
    sx.set_yticks(range(len(rows)))
    sx.set_yticklabels([r[0] for r in rows])
    sx.get_yticklabels()[0].set_fontweight("bold")
    sx.set_ylim(len(rows) - 0.5, -0.5)
    lim = 0.05 + max([abs(v) for v in slopes.values()] + [abs(v) for v in ci])
    sx.set_xlim(-lim, lim)
    sx.set_xticks([-0.6, -0.4, -0.2, 0, 0.2, 0.4, 0.6])
    sx.set_xticklabels([mh.minus(f"{v:+.1f}") if v else "0" for v in sx.get_xticks()])
    for s_ in ("top", "right", "left"):
        sx.spines[s_].set_visible(False)
    sx.spines["bottom"].set_color(T.BASELINE)
    sx.spines["bottom"].set_linewidth(T.LW_AXIS)
    sx.tick_params(length=0, labelsize=FS, colors=T.INK_2, pad=2)
    sx.tick_params(axis="x", colors=T.INK_3)
    sx.grid(axis="y", color=T.GRID, lw=T.LW_GRID)
    sx.set_axisbelow(True)
    ax.text((0.31 + 0.65 / 2) * W, 0.035, "caution gained per 0.2 push", fontsize=FS, color=T.INK_2,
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
