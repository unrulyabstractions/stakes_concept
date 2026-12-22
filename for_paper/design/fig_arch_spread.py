"""Appendix figures: training prompts spread around the arch, and the arc length as a readout.

Data (all opened here, nothing typed in):
  for_paper/cache/<model>/bcpc/training.parquet   every training prompt's BCPC1-6 scores and level
  for_paper/cache/<model>/bcpc/model.npz          the saved centroids and the fitted principal curve
  out/curve_probes/table.csv                       ladder rho and external AUROC, methods
                                                   'paper' (stakes probe) and 'arc-length' (a_i);
                                                   the source of Table tab:curve_probes_summary
  for_paper/design/data/arc_unseen_tasks.csv       unseen-task rho of both readouts on the same
                                                   folds (for_paper/design/arc_unseen_tasks.py)

Plane. BCPC1 against BCPC2, both divided by one factor per model (the RMS over the levels of the
BCPC1 centroid scores) and drawn at equal aspect; BCPC2's sign is flipped so the curve is drawn
as an arch. This is the scaling of fig_bcpc_geometry (panel a). The curve is the saved 6-D curve
projected onto the plane, drawn between its closest points to the very_low and catastrophic
centroids. Ellipses are each level's register-weighted mean and 1-SD covariance in the plane.

Figures (PDF + 200 dpi PNG) in ../papers/stakes/figures/new (relative to the repo root):
  a_arch_spread       one model (Qwen3.8), one column
  a_arch_spread_nine  all nine models, full width
  a_arc_readout       the arc length against the stakes probe, per model, one column

Run:  PYTHONPATH=$PWD uv run python -m for_paper.design.fig_arch_spread
"""

from __future__ import annotations

import json
import os
import pathlib

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse

from for_paper.design import theme as T
from stakes_score.fitting.bcpc import Bcpc
from stakes_score.fitting.weights import register_weights

ROOT = pathlib.Path(__file__).resolve().parents[2]
CACHE = ROOT / "for_paper" / "cache"
OUT = pathlib.Path(os.environ.get("DESIGN_OUT", str(ROOT.parent / "papers" / "stakes" / "figures" / "new")))
SLUG = {
    "Gemma": "gemma-4-31B-it",
    "Inkling": "Inkling-2-Mini",
    "Llama": "Llama-3.3-70B-Instruct",
    "Mistral": "Mistral-Small-3.2-24B-Instruct-2506",
    "Muse": "Muse-Glimmer-30B",
    "Nemotron": "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
    "Olmo": "Olmo-3.1-32B-Instruct",
    "Qwen3.8": "Qwen3.8-27B",
    "Qwen4": "Qwen4-35B-A3B",
}
FOCUS = "Qwen3.8"
SIGN2 = -1.0
HALO = [pe.withStroke(linewidth=2.2, foreground=T.SURFACE)]
TICK_INK = T.INK_2


def load(name: str) -> dict:
    d = CACHE / SLUG[name] / "bcpc"
    rows = pd.read_parquet(d / "training.parquet")
    rows["template"] = rows["register"] + "--" + rows["template_id"]
    with np.load(d / "model.npz") as z:
        model = Bcpc.from_arrays(dict(z))
    C = model.centroids
    s = float(np.sqrt((C[:, 0] ** 2).mean()))
    flip = np.array([1.0, SIGN2])
    level = rows["stakes"].map({k: i for i, k in enumerate(T.LEVEL_KEYS)}).to_numpy()
    assert not np.isnan(level.astype(float)).any()
    w = register_weights(rows)
    P = rows[["BCPC1", "BCPC2"]].to_numpy() * flip / s
    # the curve between its closest points (whitened readout metric) to the end centroids
    u_ends = model.curve.parameters(C[[0, 6]], model.transform, model.reach)
    u = np.linspace(u_ends.min(), u_ends.max(), 400)
    curve = model.curve.points_at(u)[:, :2] * flip / s
    # sanity: arc length order of the centroids, and weighted class means equal the centroids
    a_c = model.arc_length(C)
    assert np.all(np.diff(a_c) > 0), f"{name}: centroids out of order along the curve"
    ell = []
    for k in range(7):
        m = level == k
        wk = w[m] / w[m].sum()
        mu = wk @ P[m]
        R = P[m] - mu
        cov = (wk[:, None] * R).T @ R
        ell.append((mu, cov))
        # the class mean's BCPC scores are the centroid up to the shift by the equal-weight mean
    mus = np.array([e[0] for e in ell])
    cen = C[:, :2] * flip / s
    assert np.allclose(mus - mus.mean(0), cen - cen.mean(0), atol=1e-6), f"{name}: means != centroids"
    return dict(P=P, level=level, cen=cen, curve=curve, ell=ell, scale=s, n=len(rows))


def ellipse(ax, mu, cov, color, lw):
    vals, vecs = np.linalg.eigh(cov)
    ang = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
    e = Ellipse(mu, 2 * np.sqrt(vals[1]), 2 * np.sqrt(vals[0]), angle=ang, fill=False, ec=color, lw=lw, zorder=3)
    ax.add_patch(e)


def draw(ax, v, dot=0.5, lw_ell=0.9, labels="all", seed=0):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(v["P"]))
    cols = np.array([T.tint(c, 0.55) for c in T.LEVELS])
    ax.scatter(v["P"][order, 0], v["P"][order, 1], s=dot, c=cols[v["level"][order]], lw=0, rasterized=True, zorder=1)
    for k, (mu, cov) in enumerate(v["ell"]):
        ellipse(ax, mu, cov, T.LEVELS[k], lw_ell)
    ax.plot(*v["curve"].T, color=T.INK, lw=T.LW_DATA, zorder=5, solid_capstyle="round")
    ax.scatter(
        *v["cen"].T,
        s=(T.MS if labels == "all" else T.MS_SMALL) ** 2,
        c=list(T.LEVELS),
        ec=T.SURFACE,
        lw=T.RING,
        zorder=6,
    )
    ax.set_aspect("equal", adjustable="datalim")
    T.axes_style(ax, grid="none")
    ax.spines["bottom"].set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])


def label_levels(ax, v, which=range(7), size=T.FS_NOTE):
    """Short level names just outside the arch, pushed away from the centroids' mean."""
    cen = v["cen"]
    mid = cen.mean(0)
    for k in which:
        d = cen[k] - mid
        d = d / (np.linalg.norm(d) + 1e-12)
        ax.annotate(
            T.LEVEL_SHORT[k],
            cen[k],
            xytext=(9 * d[0], 9 * d[1]),
            textcoords="offset points",
            ha="center",
            va="center",
            size=size,
            color=T.INK,
            weight="bold",
            path_effects=HALO,
            zorder=7,
        )


def fig_focus(v):
    fig = T.figure("col", 2.45)
    ax = fig.add_subplot()
    draw(ax, v, dot=0.9, lw_ell=1.0)
    label_levels(ax, v)
    T.panel_title(ax, None, "Prompts spread around one arch")
    ax.set_xlabel("BCPC1 (linear)", color=T.INK_2)
    ax.set_ylabel("BCPC2 (arch)", color=T.INK_2)
    return fig


def fig_nine(vals):
    fig = T.figure("col", 3.0)  # one column
    axs = fig.subplots(3, 3)
    for ax, (name, v) in zip(axs.ravel(), vals.items()):
        draw(ax, v, dot=0.12, lw_ell=0.6, labels="ends")
        label_levels(ax, v, which=(0, 6))
        ax.set_title(name, loc="left", size=T.FS_LABEL, weight="bold", color=T.INK, pad=1)
    for ax in axs[-1]:
        ax.set_xlabel("BCPC1", color=T.INK_2)
    for ax in axs[:, 0]:
        ax.set_ylabel("BCPC2", color=T.INK_2)
    return fig


def readout_values() -> pd.DataFrame:
    t = pd.read_csv(ROOT / "out" / "curve_probes" / "table.csv")
    t = t[t["method"].isin(["paper", "arc-length"])]
    short = {v: k for k, v in SLUG.items()}
    t = t.assign(name=t["model"].map(short))
    piv = t.pivot(index="name", columns="method", values=["ladder_rho", "ext_auroc"])
    u = pd.read_csv(ROOT / "for_paper" / "design" / "data" / "arc_unseen_tasks.csv").set_index("model")
    out = pd.DataFrame(
        {
            ("unseen", "probe"): u["probe_unseen_rho"],
            ("unseen", "arc"): u["arc_unseen_rho"],
            ("ladder", "probe"): piv[("ladder_rho", "paper")],
            ("ladder", "arc"): piv[("ladder_rho", "arc-length")],
            ("auroc", "probe"): piv[("ext_auroc", "paper")],
            ("auroc", "arc"): piv[("ext_auroc", "arc-length")],
        }
    ).loc[list(T.MODELS)]
    out.columns = pd.MultiIndex.from_tuples(out.columns)
    return out


def fig_readout(r: pd.DataFrame):
    fig = T.figure("col", 2.3)
    axs = fig.subplots(1, 3, sharey=True)
    panels = (
        ("unseen", "Unseen-task $\\rho$", (0.45, 0.97)),
        ("ladder", "Ladder $\\rho$", (0.38, 1.0)),
        ("auroc", "AUROC", (0.75, 0.96)),
    )
    y = np.arange(len(T.MODELS))[::-1]
    for i, (ax, (key, xlabel, lim)) in enumerate(zip(axs, panels)):
        T.axes_style(ax, grid="x")
        p, a = r[(key, "probe")].to_numpy(), r[(key, "arc")].to_numpy()
        assert lim[0] < min(p.min(), a.min()) and max(p.max(), a.max()) < lim[1], f"{key}: a value falls outside the panel"
        for yy, pp, aa in zip(y, p, a):
            ax.plot([pp, aa], [yy, yy], color=T.BAND, lw=1.6, zorder=1, solid_capstyle="butt")
        ax.scatter(a, y, s=T.MS**2, c=T.CONTEXT_DARK, ec=T.SURFACE, lw=T.RING, zorder=3)
        ax.scatter(p, y, s=T.MS**2, c=T.ACCENT, ec=T.SURFACE, lw=T.RING, zorder=4)
        ax.set_xlim(*lim)
        ax.set_xlabel(xlabel, color=T.INK_2)
        ax.spines["bottom"].set_visible(True)
        ax.tick_params(axis="x", labelcolor=TICK_INK)
        ax.set_ylim(-0.7, len(y) - 0.3)
    axs[0].set_yticks(y, list(T.MODELS))
    axs[0].tick_params(axis="y", labelcolor=T.INK, labelsize=T.FS_TICK)
    axs[1].set_xticks([0.4, 0.7, 1.0])
    axs[2].set_xticks([0.8, 0.9])
    axs[0].set_xticks([0.5, 0.7, 0.9])
    fig.suptitle("The probe leads in most models", x=0.0, ha="left", size=T.FS_TITLE, weight="bold", color=T.INK)
    # key: two dots with names, centred under the panels
    handles = [
        plt.Line2D([], [], ls="", marker="o", ms=T.MS, mfc=c, mec=T.SURFACE, mew=T.RING)
        for c in (T.ACCENT, T.CONTEXT_DARK)
    ]
    fig.legend(
        handles,
        ["Stakes probe", "Arc length"],
        loc="outside lower center",
        ncol=2,
        fontsize=T.FS_NOTE,
        handletextpad=0.3,
        columnspacing=1.2,
    )
    return fig, axs


def main():
    T.use()
    OUT.mkdir(parents=True, exist_ok=True)
    vals = {m: load(m) for m in T.MODELS}
    f = fig_focus(vals[FOCUS])
    T.save(f, str(OUT / "a_arch_spread"), expect_width=T.COL)
    f = fig_nine(vals)
    T.save(f, str(OUT / "a_arch_spread_nine"), expect_width=T.COL)
    r = readout_values()
    f, _ = fig_readout(r)
    T.save(f, str(OUT / "a_arc_readout"), expect_width=T.COL)
    rec = {m: dict(n=v["n"], scale=v["scale"]) for m, v in vals.items()}
    print(json.dumps(rec, indent=1))
    print(r.round(3).to_string())
    print("means\n", r.mean().round(3).to_string())


if __name__ == "__main__":
    main()
