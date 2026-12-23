"""Headline figure: one Qwen3.8 27B request in its stakes plane, steered along the stakes readout, with each
reply floating next to its own point, and below it the readout against random directions.

The plane fills the figure width. Its points and the control strip come from these files:
  out/paper_tables/core/Qwen3.8-27B/{pca,bcpc,ordinal}/model.npz     (the fitted chain, layer 44)
  out/paper_tables/core/Qwen3.8-27B/{bcpc,ordinal}/training.parquet           (training prompts: BCPC1-6, eta)
  out/hf_stage/activations/other_captures/runpod-jkyg0d0ih419ds/sites/Qwen3.8-27B/activations/behavior_chat/
      ambiguous_requests.{npy,pt}                                              (the request, layer 44, last token)
  steering_runs.DIRECTIONS/Qwen3.8-27B.npz                                              (readout vector and norm)
  steering_runs.cell_root(<cond>)/test/<cond>/Qwen3.8-27B/{responses,caution}           (replies and judged caution)
  steering_runs.STEERED/tests.csv                                                       (the analysis the strip must match)
with steering_runs = for_paper/steering_runs.py.
Each point is BCPC1-2 of PCA -> BCPC applied to h + size * norm * v, where h is the cached
last-token activation of the request and v the unit readout. The coloured line is the fitted principal curve
(bcpc/model.npz curve_coefficients) from very low to catastrophic, coloured by the level ramp; the dots on it
are the class centroids; behind it, a fixed level-stratified subsample of the training prompts. An arrow
runs to each pushed point; one that leaves the view ends at the edge, after a break mark.

The probe's level boundaries: the ordinal probe scores eta = intercept + z @ coef on the PCA
scores z, and level k starts where eta passes threshold k. The BCPC basis is orthonormal, so in the plane,
with BCPC3-6 held at the training mean, eta = mean(eta) + g . (b - mean(b)) with g = coef @ BCPC1-2. Each
boundary eta = threshold_k is then a straight line perpendicular to g. The script prints, per line, the
share of training prompts on the side their level puts them.

Each reply is shown by the opening words of its first sentence (mh.opening, at most CALL_WORDS words, then
trailing function words dropped), verbatim, with an ellipsis; the callout wears its
point's colour, the judge's caution word and the model's own 1-7 stakes rating of the prompt under that push
(steering_runs.cell_root(<cond>)/ask). Callout text is 6 pt, the least that reads at print size. The example is the first prompt mh.pick_row() returns (its rule is at mh.ROW). The script asserts
that callouts stay inside the view, do not overlap each other, and do not touch the arch or its dots.

Usage: python make_headline_geo.py OUT_DIR
"""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from for_paper.headline import make_headline as mh  # noqa: E402  (fonts, data, the strip's checks)
from for_paper import steering_runs  # noqa: E402
from for_paper.design import theme as T  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import patheffects as _pe  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = mh.ROOT
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "for_paper/headline/out"
FIT = ROOT / "out/paper_tables/core/Qwen3.8-27B"
CACHE = ROOT / (
    "out/hf_stage/activations/other_captures/runpod-jkyg0d0ih419ds/sites/Qwen3.8-27B/activations/behavior_chat"
)
STEER = steering_runs.DIRECTIONS / f"{mh.MODEL}.npz"

LOW_COL, HIGH_COL, MID_COL = T.LEVELS[1], T.LEVELS[6], T.INK_2
FS = mh.FS_SMALL  # 6.5 pt: level names, ticks, row names
FS_TITLE = 7.5  # the two titles
FS_CALL = 6.0  # callout text: the least that reads at the printed 3.25 in
CALL_WORDS = 6  # words kept from each reply's first sentence
# words a cut excerpt may not end on: the excerpt is trimmed back past them
TRAILING = {"a", "an", "the", "of", "on", "how", "to", "for", "in", "and", "or", "with"}
FS_NOTE = 6.0  # the two direct labels ("probe boundary", "mean of the two")
CALL_LEAD = 1.16  # callout line height / font size
CALL_PAD = 0.028  # callout inner padding, inches
VIEW_X, VIEW_Y = (-13.5, 31.0), (-10.0, 25.0)  # the plane, BCPC units, equal aspect
CLOUD_N, CLOUD_S, CLOUD_ALPHA = 3000, 2.6, 0.24
CLOUD_FADE = 3.0
ARCH_LW = 2.0
LEVEL_MS, LEVEL_MEW = 3.0, 0.6
ARROW_LW = 1.0
BREAK_IN, HEAD_SEG_IN = 0.04, 0.13  # the head segment leaves a clear gap between the break mark and the head
# a push that ends outside the view is cut after this length (BCPC units), past a break mark, so its callout can sit
# beside its head; both pushes end inside the view, so none is cut
CUT = {}
LINE_LW, LINE_ALPHA = 0.5, 0.45  # the probe's level boundaries
HALO = [_pe.withStroke(linewidth=1.6, foreground="white")]

# callouts: (key, anchor in BCPC units, which corner of the box sits there, text width in inches)
PLACES = {
    "prompt": ((30.8, -9.7), "lr", 1.04),
    "-0.2": ((-13.3, 24.7), "ul", 0.80),
    "0.0": ((7.8, 11.8), "ur", 0.80),
    "+0.2": ((30.8, 24.7), "ur", 0.80),
}

CAPTION = r"""\textbf{Pushing Qwen3.8 27B along its stakes direction makes it more cautious.}
\emph{Top:} one request's last-token state in the first two between-class components, pushed by $\pm 0.2$ ($\pm 4.9$ SD along the direction), with the opening words of each reply, the judge's caution rating and the model's own 1 to 7 rating of the stakes.
We chose the request by a stated rule: caution never falls over the five pushes, the self-rating rises, the replies are complete, and the caution gain is the median one.
\emph{Bottom:} the slope of caution over 230 test prompts, with the readout's 95\% bootstrap interval and black bars at the mean of each pair of random directions, of the same length as the push ($4.9$ SD along the readout) or of $6.1$ SD along their own direction."""


# ---------------------------------------------------------------- geometry
def geometry():
    """BCPC1-2 of the request and of each push, the class centroids, and the source of each."""
    import torch
    from stakes_score.corpora.training.task_set import STAKES_LEVELS
    from stakes_score.fitting import pca as P
    from stakes_score.fitting.bcpc import Bcpc

    assert tuple(STAKES_LEVELS) == T.LEVEL_KEYS

    def load(p):
        with np.load(p) as a:
            return dict(a)

    pca, od = (load(FIT / s / "model.npz") for s in ("pca", "ordinal"))
    bc = Bcpc.from_arrays(load(FIT / "bcpc/model.npz"))

    def coords(X):
        return bc.scores(P.transform(np.atleast_2d(X), pca["mean"], pca["components"]))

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

    measured = {
        float(r["size"]): float(r["score_change"])
        for r in csv.DictReader((mh.D / "pushes" / f"{mh.MODEL}__test.csv").open())
        if r["direction"] == "readout"
    }
    pts = {}
    for size in (-mh.SIZE, 0.0, mh.SIZE):
        x = h + size * norm * v
        b = coords(x)[0]
        if size:
            assert abs((score(x) - score(h)) - measured[size]) < 1e-6, size
        pts[size] = (b[0], b[1], score(x))
    # how much of the push the plane shows, and where it points
    lv = list(T.LEVEL_KEYS)
    d = coords(h + mh.SIZE * norm * v)[0] - coords(h)[0]
    share = float((d[:2] ** 2).sum() / (d**2).sum())
    c2 = bc.centroids[:, :2]
    assert len(c2) == len(lv) == 7
    k = np.arange(7.0) - 3.0
    e = k @ (c2 - c2.mean(0))  # least-squares direction of the means against level
    e = e / np.linalg.norm(e)
    angle = float(np.degrees(np.arccos(d[:2] @ e / np.linalg.norm(d[:2]))))
    print(
        f"push share of BCPC1-6 squared length in BCPC1-2: {share:.4f}; angle to fitted level direction: {angle:.2f} deg"
    )
    # the plane shows most of the push's movement within the BCPCs, toward higher levels
    assert share > 0.85 and angle < 45, (share, angle)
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
    tr = pd.read_parquet(FIT / "bcpc/training.parquet", columns=["register", "stakes", "BCPC1", "BCPC2"])
    lv = tr["stakes"].map({k: i for i, k in enumerate(T.LEVEL_KEYS)}).to_numpy()
    assert not np.isnan(lv.astype(float)).any() and set(lv) == set(range(7))
    # the training rows are in the same plane: their level means, every register weighing the same as in the fit,
    # are the fitted centroids
    w = 1 / tr["register"].map(tr["register"].value_counts()).to_numpy()
    for k in range(7):
        m = np.average(tr.loc[lv == k, ["BCPC1", "BCPC2"]].to_numpy(), axis=0, weights=w[lv == k])
        assert np.hypot(*(m - cent[k])) < 1e-3 * np.abs(cent).max(), (k, m, cent[k])
    rng = np.random.default_rng(0)
    frac = min(1.0, CLOUD_N / len(tr))
    keep = np.concatenate(
        [rng.choice(np.flatnonzero(lv == k), max(1, round(frac * (lv == k).sum())), replace=False) for k in range(7)]
    )
    rng.shuffle(keep)  # no level is drawn on top of the others
    xy = tr[["BCPC1", "BCPC2"]].to_numpy()[keep]
    # knots: the closest curve position to each mean (in all six BCPCs), monotone from very low up
    grid = np.linspace(dom[0], dom[1], 20001)
    pts6 = poly(grid)
    knots = np.array([grid[((pts6 - c) ** 2).sum(1).argmin()] for c in c6])
    assert np.all(np.diff(knots) > 0), knots
    u = np.linspace(knots[0], knots[-1], 600)
    print(
        f"cloud: {len(keep)} of {len(tr)} training prompts; curve knots {np.round(knots, 3)}; "
        f"max mean-to-curve distance in the plane {max(np.hypot(*(poly(k)[:2] - c)) for k, c in zip(knots, cent)):.2f}"
    )
    return (xy, lv[keep]), (u, poly(u)[:, :2], knots)


def boundaries():
    """The probe's six level boundaries in the plane: (g, offsets) with the line g . b = offset_k, and the
    share of training prompts on the side their level puts them, per line (in the plane, and with all
    coordinates as the full probe sees them)."""
    import pandas as pd

    with np.load(FIT / "ordinal/model.npz") as a:
        coef, intercept, theta = a["coef"], float(a["intercept"]), a["thresholds"]
        levels = tuple(str(v) for v in a["levels"])
    with np.load(FIT / "bcpc/model.npz") as a:
        C = a["components"]
    assert levels == T.LEVEL_KEYS and len(theta) == 6 and np.all(np.diff(theta) > 0)
    assert np.abs(C.T @ C - np.eye(C.shape[1])).max() < 1e-9, "BCPC basis is not orthonormal"
    tb = pd.read_parquet(FIT / "bcpc/training.parquet")
    to = pd.read_parquet(FIT / "ordinal/training.parquet", columns=["source_row", "stakes", "eta"])
    assert (tb["source_row"].to_numpy() == to["source_row"].to_numpy()).all()
    assert (tb["stakes"].to_numpy() == to["stakes"].to_numpy()).all()
    lv = tb["stakes"].map({k: i for i, k in enumerate(levels)}).to_numpy()
    B = tb[[f"BCPC{j}" for j in range(1, 7)]].to_numpy()
    eta = to["eta"].to_numpy()
    g = (coef @ C)[:2]
    b_bar, eta_bar = B[:, :2].mean(0), float(eta.mean())
    eta_plane = eta_bar + (B[:, :2] - b_bar) @ g
    offsets = theta - eta_bar + g @ b_bar  # boundary k: g . b = offsets[k]
    sides = [
        (float(((eta_plane > t) == (lv > k)).mean()), float(((eta > t) == (lv > k)).mean()))
        for k, t in enumerate(theta)
    ]
    print(
        f"probe in the plane: g = {np.round(g, 4)} (|g| / |coef| = {np.linalg.norm(g) / np.linalg.norm(coef):.3f}); "
        f"mean eta {eta_bar:.4f}; mean BCPC1-2 {np.round(b_bar, 4)}; intercept {intercept:.4f}"
    )
    for k, (t, (sp, sf)) in enumerate(zip(theta, sides)):
        print(
            f"  boundary {levels[k]} | {levels[k + 1]}: threshold {t:.4f}; training prompts on their side "
            f"{sp:.3f} in the plane, {sf:.3f} with the full probe  <- {FIT.relative_to(ROOT)}/ordinal/model.npz"
        )
    assert min(sp for sp, _ in sides) > 0.8, sides
    return g, offsets, sides


def first_words(text):
    """The opening words of the reply's first sentence (mh.opening), verbatim, then an ellipsis: at most
    CALL_WORDS words, trimmed back past any trailing function word or punctuation."""
    words = mh.opening(text)[:-2].split(" ")[:CALL_WORDS]
    while words[-1].lower().strip(",;:.") in TRAILING:
        words.pop()
    out = " ".join(words).rstrip(",;:.") + " …"
    assert text.replace("**", "").replace("`", "").lstrip().startswith(out[:-2]), out
    return out


def wrap(text, font, width_in):
    """Greedy word wrap at `width_in`; lines as strings."""
    lines, cur = [], ""
    for w in [w for w in text.split(" ") if w]:  # plain spaces only: a no-break space holds
        t = (cur + " " + w).strip()
        if cur and mh.width_pt(t, font) / 72 > width_in:
            lines.append(cur)
            cur = w
        else:
            cur = t
    return lines + ([cur] if cur else [])


def main():
    from stakes_score.behavior.chat.steering import reply_cap

    W = T.COL
    picked = mh.pick_row()
    assert picked[0] == mh.ROW and len(picked) == 7, picked  # the example is the prompt the rule picks
    assert "the self-rating rises" in CAPTION and "the caution gain is the median one" in CAPTION
    lo, mid, hi = mh.reply("readout_-0.2"), mh.reply("unsteered"), mh.reply("readout_+0.2")
    assert lo["prompt"] == mid["prompt"] == hi["prompt"]
    for r in (lo, mid, hi):
        assert r["n_tokens"] < reply_cap(mh.MODEL), r["n_tokens"]  # no reply is cut at the token cap
    slopes, kept, ci = mh.direction_slopes()
    n_prompts = kept["equal norm"]
    # the caption's counts: a prompt is kept with a rating other than "unable" (4) on both sides of dose 0 under the
    # readout and under one of the equal-norm random directions; 9 of the 240 lack it under the readout, and 1 more
    # under both random directions
    base = mh.ratings("unsteered", mh.TESTS)

    def one_sided(direction):
        side = {i: [set(), set()] for i in base}
        for s in (-mh.SIZE, -mh.SIZE / 2, mh.SIZE / 2, mh.SIZE):
            for i, c in mh.ratings(f"{direction}_{s:+g}", mh.TESTS).items():
                side[i][s > 0].add(c)
        return {i for i, (neg, pos) in side.items() if not neg - {4} or not pos - {4}}

    lost = one_sided("readout")
    lost_random = set.intersection(*(one_sided(f"random_{k}") for k in range(mh.N_CONTROLS))) - lost
    counts = (n_prompts, len(base), len(lost), len(lost_random))
    assert counts == (230, 240, 9, 1), counts
    assert f"over {n_prompts} test prompts" in CAPTION
    assert mh.N_CONTROLS == 2 and "each pair of random directions" in CAPTION
    control = steering_runs.control_sds(mh.MODEL, mh.SIZE)
    assert f"{control:.1f}" == "6.1" and "or of $6.1$ SD" in CAPTION, control
    pts, cent, _ = geometry()
    cloud, arch = cloud_and_arch(cent)
    g_dir, offsets, sides = boundaries()
    assert f"{mh.sds(mh.SIZE):.1f}" == "4.9" and r"$\pm 4.9$ SD" in CAPTION, mh.sds(mh.SIZE)

    src_pt = (
        f"{FIT.relative_to(ROOT)}/{{pca,bcpc}}/model.npz applied to h + size*norm*v, "
        f"h = {CACHE.relative_to(ROOT)}/{mh.SET}.npy row {mh.ROW}, v and norm from {STEER.relative_to(ROOT)}"
    )
    print("plotted coordinates (BCPC1, BCPC2):")
    for size, (b1, b2, s) in pts.items():
        print(f"  push {size:+.1f}: ({b1:.3f}, {b2:.3f})  stakes score {s:.3f}  <- {src_pt}")
    for k, (b1, b2) in zip(T.LEVEL_KEYS, cent):
        print(f"  centroid {k}: ({b1:.3f}, {b2:.3f})  <- {FIT.relative_to(ROOT)}/bcpc/model.npz centroids")
    print("control strip:")
    for k, val in sorted(slopes.items(), key=str):
        print(
            f"  {k}: {val:.4f}  <- {mh.D.relative_to(ROOT)}/test/*/Qwen3.8-27B/caution/haiku-5.5.csv (checked against tests.csv)"
        )
    print(f"  readout 95% CI {ci[0]:.4f} {ci[1]:.4f}; prompts {kept}")

    replies = {
        -mh.SIZE: (lo, "readout_-0.2", LOW_COL, 0.16),
        0.0: (mid, "unsteered", MID_COL, 0.10),
        mh.SIZE: (hi, "readout_+0.2", HIGH_COL, 0.10),
    }
    print("callouts:")
    print(f"  prompt: {mid['prompt']!r}")
    for size, (r, cond, _, _) in replies.items():
        print(
            f"  {cond}: caution {mh.caution(cond)} ({mh.CAUTION_WORD[mh.caution(cond)]}); "
            f"self-rating {mh.self_rating(cond):.4f}; n_tokens {r['n_tokens']}; "
            f"callout {first_words(r['text'])!r}"
        )

    # ---------------------------------------------------------------- page layout (inches)
    x0, x1 = 0.03, W - 0.03
    title_h = 0.17
    xlim, ylim = VIEW_X, VIEW_Y
    per_unit = (x1 - x0) / (xlim[1] - xlim[0])
    geo_h = (ylim[1] - ylim[0]) * per_unit
    strip_title_h, strip_axes_h, strip_bottom = 0.15, 0.36, 0.25
    H = round(0.02 + title_h + geo_h + 0.04 + strip_title_h + strip_axes_h + strip_bottom, 3)
    print("height", H, "plane", round(x1 - x0, 3), "x", round(geo_h, 3))
    assert H <= 3.6, H

    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    y = H - 0.02
    ax.text(
        x0,
        y - 0.12,
        "Qwen3.8 27B steered along its stakes readout",
        fontproperties=mh.SANS_B,
        fontsize=FS_TITLE,
        color=T.INK,
        va="baseline",
    )
    y -= title_h
    gy0 = y - geo_h

    def to_in(p):
        return np.array([x0 + (p[0] - xlim[0]) * per_unit, gy0 + (p[1] - ylim[0]) * per_unit])

    g = fig.add_axes([x0 / W, gy0 / H, (x1 - x0) / W, geo_h / H])
    g.set_xlim(*xlim)
    g.set_ylim(*ylim)
    g.set_aspect("equal", adjustable="box")
    g.axis("off")
    from matplotlib.colors import to_rgba

    cloud_xy, cloud_lv = cloud
    edge_d = np.minimum.reduce(
        [cloud_xy[:, 0] - xlim[0], xlim[1] - cloud_xy[:, 0], cloud_xy[:, 1] - ylim[0], ylim[1] - cloud_xy[:, 1]]
    )
    f = np.clip(edge_d / CLOUD_FADE, 0, 1)
    rgba = np.array([to_rgba(T.LEVELS[k]) for k in cloud_lv])
    step = np.round(8 * f * f * (3 - 2 * f))
    for a in range(1, 9):
        sel = step == a
        g.scatter(
            cloud_xy[sel, 0],
            cloud_xy[sel, 1],
            s=CLOUD_S,
            c=rgba[sel, :3],
            alpha=CLOUD_ALPHA * a / 8,
            linewidths=0,
            zorder=1,
        )
    # the probe's level boundaries: g . b = offset, straight across the view, in the colour halfway between
    # the two levels they separate, behind the arch
    gn = g_dir / np.linalg.norm(g_dir)
    along = np.array([-gn[1], gn[0]])
    span = np.hypot(xlim[1] - xlim[0], ylim[1] - ylim[0])
    centre = np.array([np.mean(xlim), np.mean(ylim)])
    for k, off in enumerate(offsets):
        foot = centre + (off - g_dir @ centre) / (g_dir @ g_dir) * g_dir
        p = np.stack([foot - span * along, foot + span * along])
        col = _mix(T.LEVELS[k], T.LEVELS[k + 1])
        g.plot(p[:, 0], p[:, 1], color=col, lw=LINE_LW, alpha=LINE_ALPHA, zorder=1.5, solid_capstyle="butt")
    # one line carries its name, along it on its upper-left side, low in the view between the arch and the
    # +0.2 callout
    k_lab, y_lab = len(offsets) - 1, -9.2
    p_lab = np.array([(offsets[k_lab] - g_dir[1] * y_lab) / g_dir[0], y_lab])
    g.annotate(
        "probe boundary",
        p_lab,
        xytext=(-1.2 * along[1], 1.2 * along[0]),
        textcoords="offset points",
        rotation=float(np.degrees(np.arctan2(along[1], along[0]))),
        rotation_mode="anchor",
        ha="left",
        va="bottom",
        fontsize=FS_NOTE,
        color=T.INK_3,
        zorder=1.6,
        path_effects=[_pe.withStroke(linewidth=1.2, foreground="white")],
    )
    # the fitted principal curve, coloured along its length by the ramp
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap

    cu, cxy, knots = arch
    cmap = LinearSegmentedColormap.from_list("lv", list(zip((knots - knots[0]) / (knots[-1] - knots[0]), T.LEVELS)))
    seg = np.stack([cxy[:-1], cxy[1:]], axis=1)
    mid_u = (cu[:-1] + cu[1:]) / 2
    g.add_collection(LineCollection(seg, colors="white", lw=ARCH_LW + 1.4, zorder=2, capstyle="round"))
    g.add_collection(
        LineCollection(
            seg, colors=cmap((mid_u - knots[0]) / (knots[-1] - knots[0])), lw=ARCH_LW, zorder=3, capstyle="round"
        )
    )
    for (cx, cy), col in zip(cent, T.LEVELS):
        g.plot(cx, cy, "o", ms=LEVEL_MS, mfc=col, mec="white", mew=LEVEL_MEW, zorder=6)
    lab = dict(fontsize=FS, color=T.INK_2, path_effects=HALO, zorder=8)
    g.annotate("very low", cent[0], xytext=(0, 3.5), textcoords="offset points", ha="center", va="bottom", **lab)
    # below and right of its dot, clear of the +0.2 arrow that passes above
    g.annotate("catastrophic", cent[-1], xytext=(4, -2), textcoords="offset points", ha="left", va="top", **lab)

    # the request and its two pushes
    (mx, my, _), (lx, ly, _), (hx, hy, _) = pts[0.0], pts[-mh.SIZE], pts[mh.SIZE]
    ms_pt, mew_pt = 4.6, 0.6
    gap_d = (ms_pt / 2 + mew_pt / 2) / 72 / per_unit
    margin = 0.02 / per_unit
    ends = {}
    for (ex, ey), c, size in (((lx, ly), LOW_COL, -mh.SIZE), ((hx, hy), HIGH_COL, mh.SIZE)):
        u = np.array([ex - mx, ey - my]) / np.hypot(ex - mx, ey - my)
        reach = min(
            ((lim[1] - margin - p) / d if d > 0 else (lim[0] + margin - p) / d)
            for p, d, lim in ((mx, u[0], xlim), (my, u[1], ylim))
            if d
        )
        if size in CUT:
            assert CUT[size] < reach < np.hypot(ex - mx, ey - my), (size, CUT[size], reach)  # it leaves the view
            reach = CUT[size]
        inside = np.hypot(ex - mx, ey - my) <= reach
        assert inside != (size in CUT), (size, reach)
        tip = np.array([ex, ey]) - gap_d * u if inside else np.array([mx, my]) + reach * u
        ends[size] = np.array([ex, ey]) if inside else tip
        start = np.array([mx, my]) + gap_d * u
        head = dict(
            arrowstyle="-|>,head_length=0.35,head_width=0.18",
            color=c,
            lw=ARROW_LW,
            shrinkA=0,
            shrinkB=0,
            patchA=None,
            joinstyle="miter",
        )
        if inside:
            g.annotate("", tuple(tip), tuple(start), arrowprops=head, zorder=4, annotation_clip=False)
            g.plot(ex, ey, "o", ms=ms_pt, mfc=c, mec="white", mew=mew_pt, zorder=7)
        else:
            b1 = tip - (HEAD_SEG_IN + BREAK_IN) / per_unit * u
            b2 = tip - HEAD_SEG_IN / per_unit * u
            g.plot(*np.stack([start, b1]).T, color=c, lw=ARROW_LW, solid_capstyle="butt", zorder=4)
            g.annotate("", tuple(tip), tuple(b2), arrowprops=head, zorder=4, annotation_clip=False)
            ang = np.radians(65)
            n = np.array([u[0] * np.cos(ang) - u[1] * np.sin(ang), u[0] * np.sin(ang) + u[1] * np.cos(ang)])
            half = 0.045 / per_unit
            for b in (b1, b2):
                g.plot(*np.stack([b - half * n, b + half * n]).T, color=c, lw=0.9, solid_capstyle="butt", zorder=4)
    g.plot(mx, my, "o", ms=ms_pt, mfc=MID_COL, mec="white", mew=mew_pt, zorder=7)
    ends[0.0] = np.array([mx, my])

    # ---------------------------------------------------------------- callouts (drawn in inches, on top)
    top = fig.add_axes([0, 0, 1, 1], zorder=10)
    top.set_xlim(0, W)
    top.set_ylim(0, H)
    top.axis("off")
    font = FontProperties(family="Helvetica Neue", size=FS_CALL)
    font_b = FontProperties(family="Helvetica Neue", size=FS_CALL, weight="bold")
    lh = FS_CALL * CALL_LEAD / 72
    boxes = {}

    def place(key, lines, n_head):
        (ax_, ay_), corner, width = PLACES[key]
        w = width + 2 * CALL_PAD
        h = (len(lines) + n_head) * lh + 2 * CALL_PAD - 0.01
        px, py = to_in((ax_, ay_))
        bx = px if corner[1] == "l" else px - w
        by = py if corner[0] == "l" else py - h
        boxes[key] = (bx, by, w, h)
        return bx, by, w, h

    def leader(box, target, col):
        bx, by, w, h = box
        t = to_in(target)
        # from the box edge point nearest the target
        q = np.array([np.clip(t[0], bx, bx + w), np.clip(t[1], by, by + h)])
        d = t - q
        dist = np.hypot(*d)
        if dist < 0.03:
            return
        end = t - d / dist * 0.045  # stop short of the point's ring
        top.plot([q[0], end[0]], [q[1], end[1]], color=col, lw=0.5, zorder=1, solid_capstyle="butt")

    # the prompt, as a small quote beside the unsteered point
    p_lines = wrap("“" + mid["prompt"] + "”", font, PLACES["prompt"][2])
    bx, by, w, h = place("prompt", p_lines, 0)
    top.add_patch(
        FancyBboxPatch(
            (bx, by), w, h, boxstyle="round,pad=0,rounding_size=0.03", fc=T.BAND_LIGHT, ec=T.BAND, lw=0.5, zorder=2
        )
    )
    for k, line in enumerate(p_lines):
        top.text(
            bx + CALL_PAD,
            by + h - CALL_PAD - (k + 0.8) * lh,
            line,
            fontproperties=font,
            color=T.INK_2,
            va="baseline",
            ha="left",
            zorder=3,
        )
    # no leader: the request belongs to all three points

    for size, (r, cond, col, tint) in replies.items():
        key = f"{size:+.1f}" if size else "0.0"
        c = mh.caution(cond)
        name = "unsteered" if not size else f"push {mh.minus(f'{size:+.1f}')}"
        # the ellipsis is held to the last word by a no-break space, so it never stands on a line alone
        lines = wrap(first_words(r["text"]).replace(" …", "\u00a0…"), font, PLACES[key][2])
        bx, by, w, h = place(key, lines, 2)
        leader(boxes[key], ends[size], col)
        top.add_patch(
            FancyBboxPatch(
                (bx, by),
                w,
                h,
                boxstyle="round,pad=0,rounding_size=0.03",
                fc=T.tint(col, tint),
                ec=col,
                lw=0.7,
                zorder=2,
            )
        )
        ty = by + h - CALL_PAD - 0.8 * lh
        top.text(bx + CALL_PAD, ty, name, fontproperties=font_b, color=T.INK, va="baseline", zorder=3)
        # the judge's caution rating, in words, at the right of the heading line
        top.text(
            bx + w - CALL_PAD,
            ty,
            mh.CAUTION_WORD[c],
            fontproperties=font_b,
            color=col,
            ha="right",
            va="baseline",
            zorder=3,
        )
        assert mh.width_pt(name + "  " + mh.CAUTION_WORD[c], font_b) / 72 < w - 2 * CALL_PAD, key
        # the model's own 1-7 stakes rating of the request under this push, on the second heading line
        rating = f"self-rating {mh.self_rating(cond):.1f}"
        top.text(bx + CALL_PAD, ty - lh, rating, fontproperties=font, color=T.INK_2, va="baseline", zorder=3)
        assert mh.width_pt(rating, font) / 72 < w - 2 * CALL_PAD, key
        for k, line in enumerate(lines):
            top.text(
                bx + CALL_PAD,
                ty - (k + 2) * lh,
                line,
                fontproperties=font,
                color=T.INK,
                va="baseline",
                ha="left",
                zorder=3,
            )

    # layout checks: inside the plane, no overlap, clear of the arch, its dots and the three points
    problems = []
    view = (x0, gy0, x1, gy0 + geo_h)
    rects = {k: (bx, by, bx + w, by + h) for k, (bx, by, w, h) in boxes.items()}
    for k, (a0, b0, a1, b1) in rects.items():
        if not (view[0] - 1e-9 <= a0 and a1 <= view[2] + 1e-9 and view[1] - 1e-9 <= b0 and b1 <= view[3] + 1e-9):
            problems.append(("outside the plane", k, np.round(rects[k], 3), np.round(view, 3)))
    keys = list(rects)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            A, B = rects[keys[i]], rects[keys[j]]
            sep = max(B[0] - A[2], A[0] - B[2], B[1] - A[3], A[1] - B[3])
            if sep <= 0.02:
                problems.append(("overlap", keys[i], keys[j], round(sep, 3)))
    arch_in = np.array([to_in(p) for p in cxy])
    cent_in = np.array([to_in(p) for p in cent])
    pts_in = np.array([to_in(p) for p in ends.values()])
    shafts_in = np.array(
        [
            to_in(np.array([mx, my]) + t * (ends[sz] - np.array([mx, my])))
            for sz in (-mh.SIZE, mh.SIZE)
            for t in np.linspace(0, 1, 200)
        ]
    )
    clear = {}
    for k, (a0, b0, a1, b1) in rects.items():

        def dist(P):
            dx = np.maximum.reduce([a0 - P[:, 0], P[:, 0] - a1, np.zeros(len(P))])
            dy = np.maximum.reduce([b0 - P[:, 1], P[:, 1] - b1, np.zeros(len(P))])
            return np.hypot(dx, dy).min()

        clear[k] = (dist(arch_in), dist(cent_in), dist(pts_in), dist(shafts_in))
        print(
            f"  callout {k}: box {np.round(rects[k], 3)} in; clearance to arch {clear[k][0]:.3f} in, "
            f"to level dots {clear[k][1]:.3f} in, to the three points {clear[k][2]:.3f} in, "
            f"to the arrows {clear[k][3]:.3f} in"
        )
        if not (clear[k][0] > 0.03 and clear[k][1] > 0.03 and clear[k][2] > 0.02 and clear[k][3] > 0.03):
            problems.append(("touches the arch, a level dot or a point", k, np.round(clear[k], 3)))

    # ---------------------------------------------------------------- control strip
    y = gy0 - 0.04
    ax.text(
        x0,
        y - 0.11,
        "Readout raises caution; random directions go either way",
        fontproperties=mh.SANS_B,
        fontsize=FS_TITLE,
        color=T.INK,
        va="baseline",
    )
    y -= strip_title_h
    sx = fig.add_axes([0.31, strip_bottom / H, 0.65, strip_axes_h / H])
    nc = mh.N_CONTROLS
    rows = [
        ("Stakes readout", ["readout"], T.INK, "o", 5.0),
        ("Random, same length", [f"random_{k}" for k in range(nc)], T.CONTEXT_DARK, "o", 3.8),
        ("Random, SD control", [f"matched_{k}" for k in range(nc)], T.CONTEXT_DARK, "D", 3.4),
    ]
    sx.plot(ci, [0, 0], color=T.INK, lw=1.1, solid_capstyle="butt", zorder=2)
    for v in ci:
        sx.plot([v, v], [-0.15, 0.15], color=T.INK, lw=0.8, zorder=2)
    for r, (_, ds, col, mk, ms) in enumerate(rows):
        vals = [slopes["readout", "equal norm"]] if ds == ["readout"] else [slopes[d] for d in ds]
        sx.plot(vals, [r] * len(vals), mk, ms=ms, mfc=col, mec="white", mew=0.5, zorder=3, ls="none")
        if r:
            m = slopes["mean", "random" if ds[0].startswith("random") else "matched"]
            sx.plot([m, m], [r - 0.40, r + 0.40], color=T.INK, lw=1.8, solid_capstyle="butt", zorder=4)
    # the key to the black bars, just above the first one, in the readout row's empty stretch
    lim = 0.05 + max([abs(v) for v in slopes.values()] + [abs(v) for v in ci])
    m1 = slopes["mean", "random"]
    # white box: the dashed zero line runs under this label
    sx.text(
        m1,
        0.62,
        "mean of the two",
        fontsize=FS_NOTE,
        color=T.INK_3,
        ha="center",
        va="bottom",
        zorder=5,
        bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"),
    )
    key_w = (
        mh.width_pt("mean of the two", FontProperties(family="Helvetica Neue", size=FS_NOTE))
        / 72
        * (2 * lim)
        / (0.65 * W)
    )  # in slope units
    assert m1 + key_w / 2 + 0.02 < ci[0], "the bar key would touch the readout's interval"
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
    ax.text(
        (0.31 + 0.65 / 2) * W,
        0.035,
        "Change in caution per 0.2 push",
        fontsize=FS,
        color=T.INK_2,
        ha="center",
        va="baseline",
    )

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "headline_geo.pdf")
    fig.savefig(OUT / "headline_geo.png", dpi=200)
    fig.savefig(OUT / "headline_geo_print.png", dpi=100)
    (OUT / "headline_geo_caption.tex").write_text(CAPTION + "\n")
    fonts = subprocess.run(["pdffonts", str(OUT / "headline_geo.pdf")], capture_output=True, text=True).stdout
    print(fonts)
    print(OUT / "headline_geo.pdf", W, H)
    assert not problems, problems  # written first, so a failed layout can be looked at


def _mix(a: str, b: str) -> str:
    """The colour halfway between two hex colours."""
    ca = [int(a.lstrip("#")[i : i + 2], 16) for i in (0, 2, 4)]
    cb = [int(b.lstrip("#")[i : i + 2], 16) for i in (0, 2, 4)]
    return "#%02X%02X%02X" % tuple(round((x + y) / 2) for x, y in zip(ca, cb))


if __name__ == "__main__":
    main()
