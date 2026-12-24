"""Fig. fig:steering_dose: caution under a push along the stakes direction, beyond the random pushes, per model.

Reads tests.csv (the primary rows: readout, test sets together, caution as
rated) and claims.csv (Holm over the models) of for_paper/steering_runs.py's STEERED, written by
`behavior_steer.py analyze`. One panel per
control (equal norm, equal SDs). Each row is one model: the mean over prompts of the readout slope
minus the mean random slope, with its 95% bootstrap interval over prompt groups. A filled dot marks a
model whose claim holds after Holm's correction; a hollow dot one whose claim does not.

Run:  PYTHONPATH=$PWD .venv/bin/python for_paper/design/fig_steering_models.py [out_stem] [--partial]

A model of SHORT without its analysis is an error; --partial draws the models that are in.
"""

from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import pandas as pd

from for_paper import steering_runs
from for_paper.design import theme as T

SRC = steering_runs.STEERED
OUT = os.path.join(
    os.environ.get("DESIGN_FIGS", os.path.join(tempfile.gettempdir(), "stakes_design", "figs")), "steering_models"
)
SHORT = {
    "gemma-4-31B-it": "Gemma",
    "Qwen3.8-27B": "Qwen3.8",
    "Mistral-Small-3.2-24B-Instruct-2506": "Mistral",
    "Olmo-3.1-32B-Instruct": "Olmo",
    "Qwen4-35B-A3B": "Qwen4",
    "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16": "Nemotron",
    "Llama-3.3-70B-Instruct": "Llama",
    "Muse-Glimmer-30B": "Muse",
}
CONTROLS = [("equal norm", "Random push of equal norm"), ("equal sds", "Random push of the SD control")]


def load(partial: bool = False):
    t = pd.read_csv(SRC / "tests.csv")
    c = pd.read_csv(SRC / "claims.csv")
    p = t[
        t.primary
        & (t.direction == "readout")
        & (t.dataset == "tests")
        & (t.outcome == "caution")
        & (t.reading == "as rated")
    ]
    assert set(p.model) == set(c.model) and len(p) == 2 * len(c), (len(p), len(c))
    assert set(c.model) <= set(SHORT) and (partial or len(c) == len(SHORT)), sorted(set(SHORT) - set(c.model))
    sig = dict(zip(c.model, c.readout_beats_both & (c.p_holm < 0.05)))
    return p, c, sig


def main(stem: str = OUT, partial: bool = False) -> None:
    T.use()
    p, c, sig = load(partial)
    norm = p[p.control == "equal norm"].set_index("model")
    order = norm.difference.sort_values().index.tolist()  # largest at the top
    ys = np.arange(len(order))
    fig = T.figure("col", 3.0)  # one column: the two controls stacked
    axes = fig.subplots(2, 1, sharex=True)
    for ax, (ctrl, title) in zip(axes, CONTROLS):
        T.axes_style(ax, grid="x")
        d = p[p.control == ctrl].set_index("model").loc[order]
        for y, (m, r) in zip(ys, d.iterrows()):
            filled = sig[m]
            col = T.ACCENT if filled else T.CONTEXT_DARK
            ax.plot([r.low, r.high], [y, y], color=col, lw=1.1, solid_capstyle="butt", zorder=2)
            ax.plot(r.difference, y, "o", ms=T.MS + 0.6, mfc=col if filled else T.SURFACE, mec=col, mew=1.0, zorder=3)
        ax.axvline(0, color=T.INK_3, lw=T.LW_REF, ls=T.DASH_REF, zorder=1)
        assert d.low.min() > -0.1 and d.high.max() < 0.65, (d.low.min(), d.high.max())
        ax.set_xlim(-0.1, 0.65)
        ax.set_xticks([0, 0.2, 0.4, 0.6], ["0", "0.2", "0.4", "0.6"])
        ax.set_title(title, fontsize=T.FS_LABEL, fontweight="bold", color=T.INK, pad=3)
        ax.set_yticks(ys, [SHORT[m] for m in order])
        ax.tick_params(axis="y", labelsize=T.FS_TICK, labelcolor=T.INK)
        ax.set_ylim(-0.6, len(order) - 0.4)
    axes[-1].set_xlabel("Caution slope, stakes push minus random push", fontsize=T.FS_LABEL, color=T.INK_2)
    from matplotlib.lines import Line2D

    key = [
        Line2D(
            [], [], ls="none", marker="o", ms=T.MS + 0.6, mfc=T.ACCENT, mec=T.ACCENT, mew=1.0, label="Holds after Holm"
        ),
        Line2D(
            [], [], ls="none", marker="o", ms=T.MS + 0.6, mfc=T.SURFACE, mec=T.CONTEXT_DARK, mew=1.0, label="Does not"
        ),
    ]
    axes[1].legend(handles=key, loc="lower right", frameon=False, fontsize=T.FS_NOTE, handletextpad=0.3)
    pdf, png = T.save(fig, stem, expect_width=T.COL)
    for m in order:
        r = p[p.model == m].set_index("control")
        print(
            f"{SHORT[m]:9s} norm {r.loc['equal norm', 'difference']:.3f} [{r.loc['equal norm', 'low']:.3f}, "
            f"{r.loc['equal norm', 'high']:.3f}]  sd {r.loc['equal sds', 'difference']:.3f} "
            f"[{r.loc['equal sds', 'low']:.3f}, {r.loc['equal sds', 'high']:.3f}]  holm-sig {sig[m]}"
        )
    print(pdf, png)


if __name__ == "__main__":
    words = [w for w in sys.argv[1:] if w != "--partial"]
    main(*words[:1], partial="--partial" in sys.argv)
