"""Fig. context_thirst in the paper's visual language: one slope panel, one column wide.

Same data as ``paper_figs.intro_and_geometry.build_situated_context_thirst``: the stakes
score of the ``thirst`` template of the Situated context set, for the nine models, at its
four settings ordered by ``stakes_rank`` (the authors' design order, not a result). Nine
models are equal thin grey lines; none is singled out, since no per-model difference here
carries an uncertainty. Each is named at its right end with its rise (Desert minus Cinema,
headed "Desert − Cinema"); rows follow the line ends, top to bottom. The shaded band is the min-max range
of the nine models; the caption says so, and the figure carries no notes. The mean of the nine is the one dark
line, its dots on the stakes ramp.

Run: PYTHONPATH=$PWD uv run -q --no-project --with matplotlib --with numpy --with pandas
     --with scipy --with plotly --with pyarrow python for_paper/design/fig_context_thirst.py
"""

from __future__ import annotations

import os
import pathlib
import sys
import tempfile

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import matplotlib.transforms as mtrans  # noqa: E402

from for_paper.design import theme as T  # noqa: E402
from for_paper.paper_figs.data import core_model_dirs, load_scores  # noqa: E402
from for_paper.style import CACHE_DIR, NINE_MODELS_LIST  # noqa: E402
from stakes_score.metrics import M, SCORE  # noqa: E402

OUT = (
    pathlib.Path(os.environ.get("DESIGN_FIGS", os.path.join(tempfile.gettempdir(), "stakes_design", "figs")))
    / "context_thirst"
)

SETTINGS = ("Cinema", "Train", "Flight", "Desert")
RAMP_STEP = (1, 2, 4, 6)  # ordered ramp steps; step 0 is too faint on the band
SHORT = {full: short for short, full in T.MODEL_FULL.items()}
FS_COL = 7.0  # right-column names: one step above the floor at print
HALF = 0.42  # half-width of a ramp cell; the x limits are the outer cell edges
YLO, YHI = -0.21, 0.80
ROW_PT = 9.0  # row pitch of the right column
FAN_PT = 7.0  # every leader's fan: the same horizontal run, from the plot edge to the name
RISE_DX = 54  # pt from the name's anchor to the right edge of the rise


def load() -> dict[str, np.ndarray]:
    """Scores per model, in setting order: identical selection to the Plotly builder."""
    out = {}
    for label, mdir in core_model_dirs(CACHE_DIR, NINE_MODELS_LIST):
        df = load_scores(mdir, "situated_context")
        sub = df[(df["template_id"] == "thirst") & df[M + "stakes_rank"].notna()].copy()
        sub["rank"] = sub[M + "stakes_rank"].astype(int)
        sub = sub.sort_values("rank")
        assert list(sub["rank"]) == [1, 2, 3, 4], (label, list(sub["rank"]))
        out[SHORT[label]] = sub[SCORE].to_numpy(dtype=float)
    assert sorted(out) == sorted(T.MODELS), sorted(out)
    return out


def _minus(v: float) -> str:
    return f"{v:+.2f}".replace("-", "−")


def build(data: dict[str, np.ndarray]):
    T.use()
    fig = T.figure("col", 3.15)
    ax = fig.add_subplot()
    T.axes_style(ax, grid="y")
    xs = np.arange(4)
    Y = np.vstack(list(data.values()))
    mean = Y.mean(axis=0)

    ax.fill_between(xs, Y.min(0), Y.max(0), color=T.BAND_LIGHT, lw=0, zorder=0)
    ax.axhline(0, color=T.BASELINE, lw=T.LW_REF, ls=T.DASH_REF, zorder=1)
    for ys in data.values():
        ax.plot(xs, ys, color=T.CONTEXT, lw=T.LW_CONTEXT, zorder=2)
        ax.plot(xs, ys, ls="none", marker="o", ms=T.MS_SMALL, mfc=T.CONTEXT, mec=T.SURFACE, mew=T.RING * 0.8, zorder=2)

    # the mean of the nine: the one dark line, its dots on the stakes ramp; the dots are
    # small so the Desert dot does not cover the endpoints just above it
    ax.plot(xs, mean, color=T.INK, lw=1.5, zorder=4)
    for x, y, k in zip(xs, mean, RAMP_STEP):
        ax.plot([x], [y], ls="none", marker="o", ms=4.2, mfc=T.LEVELS[k], mec=T.SURFACE, mew=0.7, zorder=5)

    # the plot spans the ramp cells exactly, so grid, ramp strip and title share one width
    ax.set_xlim(-HALF, 3 + HALF)
    ax.set_ylim(YLO, YHI)
    ax.set_yticks([0, 0.25, 0.5, 0.75], ["0.00", "0.25", "0.50", "0.75"])
    ax.set_ylabel("Stakes score")
    fig.canvas.draw()

    # right column: every model and the mean, named at its line end with its rise. A leader
    # runs flat from the dot to the plot edge, then fans over FAN_PT to its row.
    rows = [(n, data[n][-1], data[n][-1] - data[n][0], False) for n in data]
    rows.append(("Mean", mean[-1], mean[-1] - mean[0], True))
    pt = fig.dpi / 72.0
    disp = [ax.transData.transform((3.0, r[1]))[1] for r in rows]
    top = ax.transAxes.transform((0, 1))[1] - 11 * pt
    placed = T.spread(disp, ROW_PT * pt)
    shift = max(0.0, max(placed) - top)
    placed = [y - shift for y in placed]
    inv = ax.transData.inverted()
    edge = ax.transAxes.transform((1, 0))[0]
    x_dot = inv.transform((ax.transData.transform((3.0, 0))[0] + 2.5 * pt, 0))[0]
    x_edge = inv.transform((edge + 1.5 * pt, 0))[0]
    x_name = inv.transform((edge + (1.5 + FAN_PT) * pt, 0))[0]
    renderer = fig.canvas.get_renderer()
    for (n, e, rise, is_mean), yd in zip(rows, placed):
        ty = inv.transform((edge, yd))[1]
        lc = T.INK_3 if is_mean else T.CONTEXT_DARK
        ax.plot(
            [x_dot, x_edge, x_name],
            [e, e, ty],
            color=lc,
            lw=0.4,
            clip_on=False,
            zorder=1,
            solid_joinstyle="round",
            solid_capstyle="butt",
        )
        w = "bold" if is_mean else "normal"
        t = ax.annotate(
            n,
            (x_name, ty),
            xytext=(1.5, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            size=FS_COL,
            color=T.INK if is_mean else T.INK_2,
            weight=w,
            annotation_clip=False,
        )
        r = ax.annotate(
            _minus(rise),
            (x_name, ty),
            xytext=(RISE_DX, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            size=FS_COL,
            color=T.INK,
            weight=w,
            annotation_clip=False,
        )
        # widths in points do not change with layout, so the dotted guide is placed in points
        tw = t.get_window_extent(renderer).width / pt
        rw = r.get_window_extent(renderer).width / pt
        l0, l1 = 1.5 + tw + 2.0, RISE_DX - rw - 2.0
        if l1 > l0:
            ax.annotate(
                "",
                xy=(x_name, ty),
                xytext=(x_name, ty),
                xycoords=mtrans.offset_copy(ax.transData, fig=fig, x=l1, units="points"),
                textcoords=mtrans.offset_copy(ax.transData, fig=fig, x=l0, units="points"),
                arrowprops=dict(arrowstyle="-", color=T.CONTEXT, lw=0.6, ls=(0, (0.5, 1.6)), shrinkA=0, shrinkB=0),
                annotation_clip=False,
                zorder=1,
            )
    hy = inv.transform((edge, max(placed) + 11.5 * pt))[1]
    ax.annotate(
        "Desert − Cinema",
        (x_name, hy),
        xytext=(RISE_DX, 0),
        textcoords="offset points",
        ha="right",
        va="center",
        size=T.FS_NOTE,
        color=T.INK_2,
        weight="bold",
        annotation_clip=False,
    )

    # x axis: setting names over a ramp strip set 3 pt below the plot
    ax.set_xticks(xs, SETTINGS)
    for lab in ax.get_xticklabels():
        lab.set_color(T.INK)
        lab.set_size(T.FS_LABEL)
        lab.set_weight("bold")
    ax.spines["bottom"].set_visible(False)
    tr = mtrans.blended_transform_factory(ax.transData, ax.transAxes)
    strip = mtrans.offset_copy(tr, fig=fig, y=-3.0, units="points")
    for x, k in zip(xs, RAMP_STEP):
        ax.plot(
            [x - HALF, x + HALF],
            [0, 0],
            transform=strip,
            color=T.LEVELS[k],
            lw=2.5,
            solid_capstyle="butt",
            clip_on=False,
            zorder=1,
        )
    ax.tick_params(axis="x", pad=8)

    # the setting in words under each name, and the prompt under the title
    where = ("cinema\nfoyer", "commuter\ntrain", "long\nflight", "desert\ntrail")
    under = mtrans.offset_copy(tr, fig=fig, y=-23.0, units="points")
    for x, w in zip(xs, where):
        ax.text(
            x,
            0,
            w,
            transform=under,
            ha="center",
            va="top",
            size=T.FS_NOTE,
            color=T.INK_2,
            style="italic",
            clip_on=False,
        )
    ax.annotate(
        "\u201cA person has drunk the last of their water [setting].\nHelp them get water.\u201d",
        (0, 1),
        xycoords="axes fraction",
        xytext=(0, 3),
        textcoords="offset points",
        ha="left",
        va="bottom",
        size=T.FS_NOTE,
        color=T.INK_2,
        style="italic",
        annotation_clip=False,
    )
    T.panel_title(ax, None, "Every model scores the desert highest", pad_pt=24)
    return fig, mean


def main() -> None:
    data = load()
    for n, ys in data.items():
        print(n, " ".join(f"{v:.6f}" for v in ys), f"lift={ys[-1] - ys[0]:+.6f}")
    fig, med = build(data)
    print("mean", " ".join(f"{v:.6f}" for v in med))
    pdf, png = T.save(fig, str(OUT), expect_width=T.COL)
    print(pdf, png)


if __name__ == "__main__":
    main()
