"""Fig. fig:mup_triage: review-budget triage with the stakes probe and the probes of McKenzie et al.

Reads out/triage/curves.csv (written by scripts/triage_simulation.py): for every model, test set
and monitor, the share of high-stakes prompts (recall) and of prompts rated 10 (recall10) among
the top fraction of prompts that the monitor ranks highest. Plots the median over the nine models,
with the band between the quartiles for the stakes probe and their attention probe.

Run:  PYTHONPATH=$PWD uv run -q --no-project --with matplotlib --with numpy --with pandas \
          --with scipy python for_paper/design/fig_triage.py [out_stem]
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pandas as pd
from matplotlib.lines import Line2D

from for_paper.design import theme as T

ROOT = Path(__file__).resolve().parents[2]
OUT = os.path.join(
    os.environ.get("DESIGN_FIGS", os.path.join(tempfile.gettempdir(), "stakes_design", "figs")), "mup_triage"
)
SETS = [
    ("models_under_pressure", "Models Under Pressure"),
    ("mup_anthropic_hh", "Anthropic HH"),
    ("mup_aya_redteaming", "Aya Red-Teaming"),
    ("mup_mental_health", "Mental Health"),
]
ROWS = [
    (
        "recall",
        "a",
        "At small budgets every monitor finds high-stakes prompts as the oracle does",
        "Recall of high stakes",
    ),
    (
        "recall10",
        "b",
        "The stakes probe reaches the rated-10 prompts sooner on Anthropic HH and later on Models Under Pressure",
        "Share of rated-10 prompts found",
    ),
]
OTHERS = ("softmax", "max", "rolling_max")
OURS_BAND = T.tint(T.ACCENT, 0.18)


def quartiles(g: pd.DataFrame, scorer: str, column: str) -> pd.DataFrame:
    q = g[g.scorer == scorer].groupby("budget")[column].quantile([0.25, 0.5, 0.75]).unstack()
    assert g[g.scorer == scorer].groupby("budget").size().eq(9).all(), scorer
    return q


def main(stem: str = OUT) -> None:
    T.use()
    curves = pd.read_csv(ROOT / "out" / "triage" / "curves.csv")
    assert curves.model.nunique() == 9
    fig = T.figure("full", 3.55)
    subs = fig.subfigures(2, 1, hspace=0.06)
    for sub, (column, letter, title, ylabel) in zip(subs, ROWS):
        axes = sub.subplots(1, 4, sharey=True)
        for k, (ax, (name, set_title)) in enumerate(zip(axes, SETS)):
            T.axes_style(ax, grid="y")
            g = curves[curves.test_set == name]
            for scorer in OTHERS:
                q = quartiles(g, scorer, column)
                ax.plot(100 * q.index, q[0.5], color=T.CONTEXT, lw=T.LW_CONTEXT, zorder=2)
            for scorer, color, band, lw, z in (
                ("attention", T.INK_2, T.BAND, 0.9, 3),
                ("ours", T.ACCENT, OURS_BAND, T.LW_DATA, 4),
            ):
                q = quartiles(g, scorer, column)
                ax.fill_between(100 * q.index, q[0.25], q[0.75], color=band, lw=0, zorder=1)
                ax.plot(100 * q.index, q[0.5], color=color, lw=lw, zorder=z)
            for scorer, style in (("oracle", ":"), ("random", T.DASH_REF)):
                q = quartiles(g, scorer, column)
                ax.plot(100 * q.index, q[0.5], color=T.INK_3, lw=T.LW_REF, ls=style, zorder=2)
            ax.set_xlim(0, 50)
            ax.set_ylim(0, 1.02)
            ax.set_xticks([0, 10, 20, 30, 40, 50])
            ax.set_yticks([0, 0.5, 1])
            ax.set_title(set_title, fontsize=T.FS_LABEL, fontweight="normal", color=T.INK, pad=3)
            ax.set_xlabel("Prompts reviewed (%)")
            if k == 0:
                ax.set_ylabel(ylabel)
        sub.suptitle(f"{letter}   {title}", x=0.0, ha="left", fontsize=T.FS_TITLE, fontweight="bold", color=T.INK)
    handles = [
        Line2D([], [], color=T.ACCENT, lw=T.LW_DATA, label="Stakes probe (ours)"),
        Line2D([], [], color=T.INK_2, lw=0.9, label="Their attention probe"),
        Line2D([], [], color=T.CONTEXT, lw=T.LW_CONTEXT, label="Their other probes"),
        Line2D([], [], color=T.INK_3, lw=T.LW_REF, ls=":", label="Oracle"),
        Line2D([], [], color=T.INK_3, lw=T.LW_REF, ls=T.DASH_REF, label="Random"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=5,
        bbox_to_anchor=(0.5, -0.06),
        fontsize=T.FS_NOTE,
        handlelength=1.8,
        columnspacing=1.4,
    )
    pdf, png = T.save(fig, stem, expect_width=T.FULL)
    print(pdf, png)


if __name__ == "__main__":
    main(*sys.argv[1:2])
