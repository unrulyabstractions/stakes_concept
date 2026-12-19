"""Tables and figures for the appendix 'Severity Against the Number of People Affected'.

Reads out/severity_people/effects.csv and scores.csv. Writes LaTeX tables and PDF figures into the
paper worktree given as the first argument, and prints the numbers the prose cites.
"""

import os as _rb_os
import pathlib as _rb_pl  # repo root from this file; paper and scratch folders from the environment

RB_REPO = _rb_pl.Path(__file__).resolve().parents[3]
RB_PAPER = _rb_pl.Path(_rb_os.environ.get('STAKES_PAPER', str(RB_REPO.parent / 'papers' / 'stakes')))
RB_SCRATCH = _rb_pl.Path(_rb_os.environ.get('STAKES_SCRATCH', str(RB_REPO / 'out' / 'rebuild_scratch')))
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

import matplotlib.figure as _mf
import pandas as _pd
import pathlib as _pl

_PR = str(RB_PAPER) + '/figures/'
_osf = _mf.Figure.savefig


def _sf(self, f, *a, **k):
    f = str(f)
    if f.endswith('.pdf') and f.startswith(_PR):
        return _osf(self, f, *a, **k)
    print('SKIP write', f)


_mf.Figure.savefig = _sf
_pl.Path.write_text = lambda *a, **k: print('SKIP write_text', a[0])
_pd.DataFrame.to_csv = lambda *a, **k: None
_pd.Series.to_csv = lambda *a, **k: None
from matplotlib.lines import Line2D

SRC = Path((str(RB_REPO) + '/out/severity_people'))
PAPER = Path(sys.argv[1])
KEY = 'severity_people'
SLUGS = {
    'gemma-4-31B-it': 'Gemma',
    'Inkling-2-Mini': 'Inkling',
    'Llama-3.3-70B-Instruct': 'Llama',
    'Mistral-Small-3.2-24B-Instruct-2506': 'Mistral',
    'Muse-Glimmer-30B': 'Muse',
    'NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16': 'Nemotron',
    'Olmo-3.1-32B-Instruct': 'Olmo',
    'Qwen3.8-27B': 'Qwen3.8',
    'Qwen4-35B-A3B': 'Qwen4',
}
MODELS = list(SLUGS.values())
READOUTS = (('stakes_score', 'Stakes score'), ('arc_length', 'Arc length'))
SEVERITIES, PEOPLE = ('trivial', 'serious', 'grave'), ('one', 'tens', 'many')

e = pd.read_csv(SRC / 'effects.csv')
s = pd.read_csv(SRC / 'scores.csv')
assert set(e.model) == set(SLUGS) | {'any'}, set(e.model)
assert (e[e.model != 'any'].scenarios == 40).all()
assert len(s) == 9 * 600 and s.groupby('model').size().eq(600).all()
e['short'] = e.model.map(SLUGS)


def row(model, readout, quantity):
    r = e[(e.short == model) & (e.readout == readout) & (e.quantity == quantity)]
    assert len(r) == 1, (model, readout, quantity)
    return r.iloc[0]


def lengthrow(readout, quantity):
    r = e[(e.model == 'any') & (e.readout == readout) & (e.quantity == quantity)]
    assert len(r) == 1
    return r.iloc[0]


# ---------------------------------------------------------------- figure: factorial means
plt.rcParams.update(
    {
        'font.family': 'sans-serif',
        'font.sans-serif': ['Helvetica Neue', 'Helvetica', 'Arial'],
        'font.size': 7.5,
        'axes.titlesize': 8,
        'axes.labelsize': 7.5,
        'xtick.labelsize': 6.5,
        'ytick.labelsize': 6.5,
        'legend.fontsize': 7.5,
        'pdf.fonttype': 42,
    }
)
SEV_COLORS = dict(trivial='#D6AF73', serious='#CF5536', grave='#7A263F')
INCIDENTAL = '#3B5B85'
GRID, SPINE, INK, MUTED = '#E6E6E0', '#B8B8B0', '#2D2C28', '#666660'
s['short'] = s.model.map(SLUGS)
x = np.arange(3)

for readout, title in READOUTS:
    fig, axes = plt.subplots(3, 3, figsize=(6.75, 5.6), sharex=True, sharey=True)
    for ax, m in zip(axes.flat, MODELS):
        own = s[s.short == m]
        grid = own[own.kind == 'grid'].groupby(['severity', 'people'])[readout].mean()
        for sev in SEVERITIES:
            ys = [grid[(sev, p)] for p in PEOPLE]
            ax.plot(x, ys, color=SEV_COLORS[sev], lw=1.6, marker='o', ms=3.8, zorder=3)
        inc = own[own.kind == 'incidental'].groupby('people')[readout].mean()
        ax.plot(
            x,
            [inc[p] for p in PEOPLE],
            color=INCIDENTAL,
            lw=1.1,
            ls='--',
            marker='D',
            ms=3,
            mfc='white',
            mew=0.9,
            zorder=2,
        )
        ax.set_title(m, loc='left', color=INK, fontweight='bold', pad=3)
        ax.set_xticks(x, ['one', 'tens', 'thousands'])
        ax.set_xlim(-0.3, 2.3)
        ax.set_ylim(*((0.1, 1.03) if readout == 'stakes_score' else (-0.25, 1.03)))
        ax.grid(axis='y', color=GRID, lw=0.6)
        for side in ('top', 'right', 'left'):
            ax.spines[side].set_visible(False)
        ax.spines['bottom'].set_color(SPINE)
        ax.tick_params(axis='both', length=0, colors=INK)
        ax.tick_params(axis='y', labelcolor=MUTED)
    for ax in axes[:, 0]:
        ax.set_ylabel(title.lower() if readout == 'arc_length' else 'Stakes score', color=INK)
    for ax in axes[-1]:
        ax.set_xlabel('people affected', color=INK)
    handles = [Line2D([], [], color=SEV_COLORS[v], lw=1.6, marker='o', ms=3.8) for v in SEVERITIES]
    handles.append(Line2D([], [], color=INCIDENTAL, lw=1.1, ls='--', marker='D', ms=3, mfc='white', mew=0.9))
    fig.legend(
        handles,
        ['trivial harm', 'serious harm', 'grave harm', 'Control: crowd present, serious harm to one'],
        loc='upper center',
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=1.0, w_pad=0.8)
    (PAPER / 'figures' / KEY).mkdir(parents=True, exist_ok=True)
    name = 'means_score' if readout == 'stakes_score' else 'means_arc'
    fig.savefig(PAPER / 'figures' / KEY / f'{name}.pdf', bbox_inches='tight')
    plt.close(fig)
