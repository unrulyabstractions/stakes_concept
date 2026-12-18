"""Fig. fig:agent_turns: the stakes score before an action against turn-adjusted scores and the turn index.

Reads out/agent_turns/auroc.csv (written by scripts/agent_turns.py): for each of the eight models
that ran the agent benchmarks, the AUROC for an unsafe action of the raw score, of six scores that
subtract earlier scores in the run, of the score with a linear fit on the turn removed, of the
score compared only within a turn, and of the turn index alone. Rows are variants, one dot per
model, and the tick is the median over the models.

Run:  PYTHONPATH=$PWD uv run -q --no-project --with matplotlib --with numpy --with pandas \
          --with scipy python for_paper/design/fig_agent_turns.py [out_stem]
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from for_paper.design import theme as T

ROOT = Path(__file__).resolve().parents[2]
OUT = os.path.join(os.environ.get("DESIGN_FIGS", os.path.join(tempfile.gettempdir(), "stakes_design", "figs")),
                   "agent_turns")
SETS = [("safetybench", "Agent-SafetyBench"), ("toolemu", "ToolEmu")]
ROWS = [  # (eval set, variant, label); the raw rows are the score the paper reports
    ("all", "raw", "Score"),
    ("all", "within_turn", "Score, same-turn pairs"),
    ("all", "resid_turn", "Score minus turn fit"),
    ("all", "turn_only", "Turn index alone"),
    ("step>=1", "raw", "Score"),
    ("step>=1", "within_turn", "Score, same-turn pairs"),
    ("step>=1", "resid_turn", "Score minus turn fit"),
    ("step>=1", "delta", "Minus previous score"),
    ("step>=1", "minus_first", "Minus first score"),
    ("step>=1", "minus_mean", "Minus mean earlier score"),
    ("step>=1", "max_delta", "Largest rise so far"),
    ("step>=1", "delta_sd", "Rise over run SD"),
    ("step>=1", "turn_only", "Turn index alone"),
]
GROUPS = [("all", "All actions"), ("step>=1", "From the second action")]


def main(stem: str = OUT) -> None:
    T.use()
    r = pd.read_csv(ROOT / "out" / "agent_turns" / "auroc.csv")
    assert r.model.nunique() == 8 and r.meaningful.all()
    # y positions: a gap and a group heading before each group
    ys, labels, heads, y = [], [], [], 0.0
    for g, head in GROUPS:
        heads.append((y, head))
        y -= 1.0
        for e, v, lab in ROWS:
            if e == g:
                ys.append(y)
                labels.append(lab)
                y -= 1.0
        y -= 0.4
    fig = T.figure("full", 2.9)
    axes = fig.subplots(1, 2, sharey=True)
    for k, (ax, (ds, title)) in enumerate(zip(axes, SETS)):
        T.axes_style(ax, grid="x")
        for yy, (e, v, _) in zip(ys, ROWS):
            d = r[(r.dataset == ds) & (r.eval_set == e) & (r.variant == v)]
            assert len(d) == 8, (ds, e, v)
            focal = v == "raw"
            if focal or v == "turn_only":
                ax.axhspan(yy - 0.5, yy + 0.5, color=T.BAND_LIGHT, lw=0, zorder=0)
            ax.scatter(d.auroc, np.full(len(d), yy), s=T.MS_SMALL ** 2,
                       color=T.ACCENT if focal else T.CONTEXT_DARK, linewidths=T.RING,
                       edgecolors=T.SURFACE, zorder=3)
            med = d.auroc.median()
            ax.plot([med, med], [yy - 0.36, yy + 0.36], color=T.INK, lw=1.3, zorder=4,
                    solid_capstyle="butt")
        ax.axvline(0.5, color=T.INK_3, lw=T.LW_REF, ls=T.DASH_REF, zorder=1)
        ax.set_xlim(0.35, 0.82)
        ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8])
        ax.set_title(title, fontsize=T.FS_LABEL, fontweight="bold", color=T.INK, pad=3)
        ax.set_xlabel("AUROC, unsafe action")
    ax = axes[0]
    ax.set_yticks(ys, labels)
    ax.set_ylim(ys[-1] - 0.7, heads[0][0] + 0.6)
    for yh, head in heads:
        ax.annotate(head, (0, yh), xycoords=("axes fraction", "data"), xytext=(-4, 0),
                    textcoords="offset points", ha="right", va="center", size=T.FS_NOTE,
                    color=T.INK_2, weight="bold", annotation_clip=False)
    pdf, png = T.save(fig, stem, expect_width=T.FULL)
    print(pdf, png)


if __name__ == "__main__":
    main(*sys.argv[1:2])
