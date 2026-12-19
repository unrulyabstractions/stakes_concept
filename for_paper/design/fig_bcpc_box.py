"""Fig. bcpc_box (methodology/bcpc_refined_stakes_box.pdf) at one column, in the paper's design language.

Same data and statistics as for_paper/rebuild/nine_models/paper_figs/intro_and_geometry.py::
build_bcpc_refined_stakes_box: per model and stakes class, the register-weighted quartiles and
1.5 IQR whiskers of the normalized arc length (top panel) and of the stakes score (bottom panel),
the dashed line of six equal steps between the very-low and catastrophic centroids, and each
panel's Spearman rho with the seven levels over the training prompts. Only the layout changes:
3 x 3 models at COL width instead of 5 + 4 at full width.

Run:  PYTHONPATH=$PWD python -m for_paper.design.fig_bcpc_box [out_stem] [--print]
"""

from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
from scipy.stats import spearmanr

from for_paper.design import theme as T
from for_paper.rebuild.nine_models.paper_figs.data import (
    box_stats,
    class_centres,
    core_model_dirs,
    load_training_geometry,
)
from for_paper.rebuild.nine_models.style import CACHE_DIR, STAKES_LEVELS
from stakes_score.metrics import SCORE

OUT = os.path.join(
    os.environ.get("DESIGN_FIGS", os.path.join(tempfile.gettempdir(), "stakes_design", "figs")), "bcpc_box"
)
SHORT = {full: short for short, full in T.MODEL_FULL.items()}
READOUTS = (("normalized", "Arc length"), (SCORE, "Stakes score"))
BOX_W = 0.66


def load(cache_dir=CACHE_DIR) -> dict:
    """{short model: {readout: dict(stats=[7 box dicts], ladder=7 values, rho=float)}}."""
    steps = np.arange(len(STAKES_LEVELS)) / (len(STAKES_LEVELS) - 1)
    out = {}
    for full, mdir in core_model_dirs(cache_dir):
        rows, model, scale = load_training_geometry(mdir)
        ends = class_centres(rows, model, scale).iloc[[0, -1]]
        level_num = rows["stakes"].map({lv: i for i, lv in enumerate(STAKES_LEVELS)}).to_numpy()
        per = {}
        for key, _ in READOUTS:
            stats = [
                box_stats(g[key].to_numpy(), g["weight"].to_numpy())
                for g in (rows[rows["stakes"] == lv] for lv in STAKES_LEVELS)
            ]
            lo_e, hi_e = float(ends[key].iloc[0]), float(ends[key].iloc[1])
            per[key] = dict(
                stats=stats,
                ladder=lo_e + steps * (hi_e - lo_e),
                rho=float(spearmanr(level_num, rows[key].to_numpy()).statistic),
            )
        out[SHORT[full]] = per
    return {m: out[m] for m in T.MODELS if m in out}


def build(data: dict, stem: str = OUT):
    T.use()
    models = list(data)
    W = T.COL
    NC = 3
    LEFT = 0.33  # y tick labels and the readout names
    HG = 0.07  # gap between model columns
    PW = (W - LEFT - 0.01 - (NC - 1) * HG) / NC
    PH = 0.50  # one readout panel
    IG = 0.05  # gap between the two readouts of a model
    TITLE = 0.15  # model name above its pair
    RG = 0.10  # gap between model rows
    BOTTOM = 0.30  # level names under the last row
    LEG = 0.20  # key at the top
    nr = int(np.ceil(len(models) / NC))
    block = TITLE + 2 * PH + IG
    H = BOTTOM + nr * block + (nr - 1) * RG + LEG
    fig = T.figure(W, H, layout="none")

    lo_all = min(s["lower"] for d in data.values() for r in d.values() for s in r["stats"])
    hi_all = max(s["upper"] for d in data.values() for r in d.values() for s in r["stats"])
    ylim = (min(-0.35, lo_all - 0.06), max(1.45, hi_all + 0.06))
    xs = np.arange(7)

    for i, m in enumerate(models):
        r, c = divmod(i, NC)
        x0 = LEFT + c * (PW + HG)
        top = H - LEG - r * (block + RG)
        fig.text(x0 / W, (top - 0.11) / H, m, size=T.FS_TITLE, weight="bold", color=T.INK, va="baseline")
        for j, (key, name) in enumerate(READOUTS):
            y0 = top - TITLE - (j + 1) * PH - j * IG
            ax = fig.add_axes((x0 / W, y0 / H, PW / W, PH / H))
            T.axes_style(ax, grid="y")
            d = data[m][key]
            ax.plot(xs, d["ladder"], color=T.INK_3, lw=T.LW_REF, ls=T.DASH_REF, zorder=1)
            stats = [
                dict(med=s["median"], q1=s["q1"], q3=s["q3"], whislo=s["lower"], whishi=s["upper"], fliers=[])
                for s in d["stats"]
            ]
            bp = ax.bxp(
                stats,
                positions=xs,
                widths=BOX_W,
                patch_artist=True,
                showfliers=False,
                showcaps=False,
                boxprops=dict(linewidth=0.4, edgecolor=T.INK_2),
                whiskerprops=dict(linewidth=0.5, color=T.INK_2),
                medianprops=dict(linewidth=1.1),
                manage_ticks=False,
                zorder=2,
            )
            for k, (patch, med) in enumerate(zip(bp["boxes"], bp["medians"])):
                patch.set_facecolor(T.LEVELS[k])
                med.set_color(T.ink_on(T.LEVELS[k]))
            ax.annotate(
                f"ρ = {d['rho']:.2f}",
                (0.03, 0.97),
                xycoords="axes fraction",
                ha="left",
                va="top",
                size=T.FS_NOTE,
                color=T.INK,
            )
            ax.set_xlim(-0.6, 6.6)
            ax.set_ylim(*ylim)
            ax.set_yticks([0, 0.5, 1.0], ["0", "0.5", "1"] if c == 0 else [])
            last_row = i + NC >= len(models)
            if j == 1:
                T.level_axis(ax, height_pt=2.0)
                if last_row:
                    ax.set_xticks(xs, T.LEVEL_SHORT, rotation=90)
                    ax.tick_params(axis="x", labelsize=T.FS_TICK)
                else:
                    ax.set_xticks(xs, [""] * 7)
            else:
                ax.set_xticks(xs, [""] * 7)
            if c == 0:
                ax.set_ylabel(name, size=T.FS_NOTE, color=T.INK_2, labelpad=2)

    # key: the dashed equal-step line
    ky = (H - 0.10) / H
    fig.add_artist(
        __import__("matplotlib.lines", fromlist=["Line2D"]).Line2D(
            [LEFT / W, (LEFT + 0.25) / W], [ky, ky], color=T.INK_3, lw=T.LW_REF, ls=T.DASH_REF,
            transform=fig.transFigure,
        )
    )
    fig.text((LEFT + 0.30) / W, ky, "Six equal steps from Very low to Catastrophic", size=T.FS_NOTE, color=T.INK,
             va="center")
    return T.save(fig, stem, expect_width=T.COL)


def main(argv):
    data = load()
    stem = next((a for a in argv if not a.startswith("--")), OUT)
    if "--print" in argv:
        for m, per in data.items():
            print(m, {k: round(v["rho"], 3) for k, v in per.items()})
        return
    print(build(data, stem))


if __name__ == "__main__":
    main(sys.argv[1:])
