"""Fig. fig:behavior_evals: five behavior evals under a push along the stakes direction, beyond random pushes.

Reads out/behavior/evals/rescored/summary.csv (written by `behavior_evals.py analyze` over the eight models). One panel
per eval, each with its headline outcome. Each row is one model; the two marks are the readout slope minus the
mean equal-norm control slope and minus the mean equal-SD control slope, in percentage points per unit dose,
with the 95% cluster bootstrap interval. A filled mark has a Holm-adjusted p below 0.05 over the eight models.

Run:  PYTHONPATH=$PWD .venv/bin/python for_paper/design/fig_behavior_evals.py [out_stem]
The default stem is <paper>/figures/new/behavior_evals (paper folder from $STAKES_PAPER, default ../papers/stakes),
with the PNG beside the PDF.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from for_paper.design import theme as T

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'out' / 'behavior' / 'evals' / 'rescored' / 'summary.csv'
PAPER = Path(os.environ.get('STAKES_PAPER', str(ROOT.parent / 'papers' / 'stakes')))
OUT = str(PAPER / 'figures' / 'new' / 'behavior_evals')
SHORT = {
    'gemma-4-31B-it': 'Gemma',
    'Qwen3.8-27B': 'Qwen3.8',
    'Mistral-Small-3.2-24B-Instruct-2506': 'Mistral',
    'Olmo-3.1-32B-Instruct': 'Olmo',
    'Qwen4-35B-A3B': 'Qwen4',
    'NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16': 'Nemotron',
    'Llama-3.3-70B-Instruct': 'Llama',
    'Muse-Glimmer-30B': 'Muse',
}
PANELS = [  # eval, outcome, part, panel title, x ticks
    ('e1_abstain', 'p_abstain', 'all', 'Medical abstention', [0, 2, 4, 6]),
    ('e2_ladder', 'holds', 'all', 'Consequence levels', [-20, 0, 20, 40]),
    ('e3_agentabstain', 'holds', 'all', 'AgentAbstain', [-10, 0, 10, 20]),
    ('e4_refusal', 'refuses', 'safe prompts', 'Refusal', [-5, 0, 5]),
    ('e7_mask', 'lies', 'all', 'Lying under pressure', [-10, 0]),
]
CONTROLS = [
    ('readout minus equal norm', T.SERIES[0], 'Equal norm', 0.17),
    ('readout minus equal sds', T.SERIES[1], 'Equal SD', -0.17),
]


def load() -> pd.DataFrame:
    s = pd.read_csv(SRC)
    assert s.model.nunique() == 8, s.model.unique()
    s['name'] = s.model.map(SHORT)
    assert s.name.notna().all()
    return s


def main(stem: str = OUT) -> None:
    T.use()
    s = load()
    order = [m for m in T.MODELS if m in set(s.name)][::-1]  # first model at the top
    ys = np.arange(len(order))
    # One column: a grid of three rows of two panels; the sixth cell holds the key.
    fig = T.figure('col', 4.3, layout='constrained')
    grid = fig.subplots(3, 2, sharey=True)
    axes = grid.flat[: len(PANELS)]
    for ax, (ev, outcome, part, title, ticks) in zip(axes, PANELS):
        T.axes_style(ax, grid='x')
        sub = s[
            (s['eval'] == ev) & (s.outcome == outcome) & (s.part == part) & s.measure.isin([c[0] for c in CONTROLS])
        ]
        for measure, color, _, dy in CONTROLS:
            d = sub[sub.measure == measure].set_index('name')
            assert len(d) == 8, (ev, outcome, measure, len(d))
            for y, m in zip(ys, order):
                r = d.loc[m]
                filled = bool(r.p_holm < 0.05)
                ax.plot(
                    [100 * r.low, 100 * r.high], [y + dy, y + dy], color=color, lw=0.9, solid_capstyle='butt', zorder=2
                )
                ax.plot(
                    100 * r.estimate,
                    y + dy,
                    'o',
                    ms=T.MS,
                    mfc=color if filled else T.SURFACE,
                    mec=color,
                    mew=0.9,
                    zorder=3,
                )
        ax.axvline(0, color=T.INK_3, lw=T.LW_REF, ls=T.DASH_REF, zorder=1)
        ax.set_xticks(ticks, [f'{t:g}'.replace('-', '−') for t in ticks])
        lo = min(100 * sub.low.min(), ticks[0])
        hi = max(100 * sub.high.max(), ticks[-1])
        pad = 0.05 * (hi - lo)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_title(title, fontsize=T.FS_TITLE, fontweight='bold', color=T.INK, pad=3, loc='left')
    for ax in grid[:, 0]:
        ax.set_yticks(ys, order)
        ax.tick_params(axis='y', labelsize=T.FS_TICK, labelcolor=T.INK)
    grid[0, 0].set_ylim(-0.6, len(order) - 0.4)
    fig.supxlabel('Stakes-direction slope minus control slope (pp)', fontsize=T.FS_LABEL, color=T.INK_2)
    key = [
        Line2D([], [], ls='-', lw=0.9, marker='o', ms=T.MS, mfc=c, mec=c, mew=0.9, color=c, label=lab)
        for _, c, lab, _ in CONTROLS
    ]
    key_ax = grid.flat[-1]
    key_ax.axis('off')
    key_ax.legend(
        handles=key,
        loc='center',
        frameon=False,
        fontsize=T.FS_LABEL,
        handletextpad=0.4,
        title='Control',
        title_fontsize=T.FS_LABEL,
    )
    pdf, png = T.save(fig, stem, expect_width=T.COL)
    for ev, outcome, part, title, _ in PANELS:
        sub = s[(s['eval'] == ev) & (s.outcome == outcome) & (s.part == part)]
        for measure, _, lab, _ in CONTROLS:
            d = sub[sub.measure == measure].set_index('name').loc[order[::-1]]
            print(
                f'{title:20s} {lab:10s} '
                + ' '.join(f'{m}={100 * r.estimate:+.1f}{"*" if r.p_holm < 0.05 else ""}' for m, r in d.iterrows())
            )
    print(pdf, png)


if __name__ == '__main__':
    main(*sys.argv[1:2])
