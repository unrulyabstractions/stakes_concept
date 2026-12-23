"""Mean caution against signed dose, per model: the readout push and the random controls.
Data, under for_paper/steering_runs.py's STEERED: <model>__by_dose.csv (means), tests.csv and claims.csv (the primary
test), pushes/<model>__test.csv (the readout push in SDs)."""

import os as _rb_os
import pathlib as _rb_pl  # repo root from this file; paper and scratch folders from the environment

RB_REPO = _rb_pl.Path(__file__).resolve().parents[3]
RB_PAPER = _rb_pl.Path(_rb_os.environ.get('STAKES_PAPER', str(RB_REPO.parent / 'papers' / 'stakes')))
RB_SCRATCH = _rb_pl.Path(_rb_os.environ.get('STAKES_SCRATCH', str(RB_REPO / 'out' / 'rebuild_scratch')))
import sys
from pathlib import Path
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import pandas as pd

sys.path.insert(0, str(RB_REPO))
from for_paper import steering_runs

D = steering_runs.STEERED
OUT = Path(sys.argv[1])
for f in ['/System/Library/Fonts/HelveticaNeue.ttc']:
    font_manager.fontManager.addfont(f)
plt.rcParams.update(
    {
        'font.family': 'Helvetica Neue',
        'pdf.fonttype': 42,
        'svg.fonttype': 'none',
        'axes.edgecolor': '#B8B8B0',
        'axes.linewidth': 0.8,
        'xtick.color': '#2D2C28',
        'ytick.color': '#2D2C28',
        'axes.labelcolor': '#2D2C28',
        'text.color': '#191919',
    }
)
READOUT, SLATE, SLATE_TEXT, GRID, INK_MUTED = '#3B5B85', '#8E8D86', '#52687C', '#E6E6E0', '#666660'
fmt = lambda v: f'{v:+.3f}'.replace('-', '\u2212')
MODELS = [('gemma-4-31B-it', 'Gemma'), ('Qwen3.8-27B', 'Qwen3.8')]
tests = pd.read_csv(D / 'tests.csv')
claims = pd.read_csv(D / 'claims.csv').set_index('model')

fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.05), sharey=True)
for ax, (slug, name) in zip(axes, MODELS):
    rows = pd.read_csv(D / f'{slug}__by_dose.csv')
    rows = rows[rows['dataset'] == 'ambiguous_requests']
    pushes = pd.read_csv(D / 'pushes' / f'{slug}__test.csv')
    size = pushes['size'].max()
    n_random = sum(d.startswith('random_') for d in rows['direction'].unique())
    sds = float(pushes[(pushes['direction'] == 'readout') & (pushes['size'] == size)]['sds'].iloc[0])
    for direction, g in rows.groupby('direction'):
        g = g.sort_values('dose')
        if direction.startswith('random_'):
            ax.plot(g['dose'], g['caution'], color=SLATE, lw=0.9, alpha=0.75, zorder=2)
        elif direction.startswith('matched_'):
            ax.plot(g['dose'], g['caution'], color=SLATE, lw=0.9, alpha=0.75, ls=(0, (3, 2)), zorder=2)
    g = rows[rows['direction'] == 'readout'].sort_values('dose')
    ax.plot(
        g['dose'], g['caution'], color=READOUT, lw=2.2, zorder=4, marker='o', ms=6, mfc=READOUT, mec='white', mew=1.2
    )
    plain = g[g['dose'] == 0]['caution'].iloc[0]
    ax.plot([0], [plain], marker='o', ms=8.5, mfc='white', mec='#2D2C28', mew=1.4, zorder=5, ls='none')
    ax.set_title(name, fontsize=8.5, fontweight='bold', pad=18)
    ax.text(
        0.5,
        1.03,
        f's: largest dose, {size:g} of the mean activation norm',
        transform=ax.transAxes,
        ha='center',
        fontsize=8,
        color=INK_MUTED,
    )
    ax.set_xticks([-1, -0.5, 0, 0.5, 1])
    ax.set_xticklabels(['−s', '−s/2', '0', 's/2', 's'], fontsize=9)
    sec = ax.secondary_xaxis('bottom')
    sec.set_xticks([-1, 1])
    sec.set_xticklabels([f'−{sds:.1f} SD of the score', f'+{sds:.1f} SD of the score'], fontsize=7.5, color=READOUT)
    sec.get_xticklabels()[0].set_ha('left')  # keep the longer labels inside the panel
    sec.get_xticklabels()[1].set_ha('right')
    sec.tick_params(length=0, pad=16)
    sec.spines['bottom'].set_visible(False)
    ax.set_xlim(-1.15, 1.15)
    ax.grid(axis='y', color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis='y', length=0, labelsize=9)
    ax.tick_params(axis='x', length=0)
    p = tests[(tests['model'] == slug) & tests['primary']].set_index('control')
    text = (
        f"readout slope minus random slope\n"
        f"equal norm {fmt(p.loc['equal norm', 'difference'])}, SD control {fmt(p.loc['equal sds', 'difference'])}\n"
        f"p = {claims.loc[slug, 'p']:.2g}, corrected p = {claims.loc[slug, 'p_holm']:.2g}"
    )
    ax.text(
        0.03,
        0.97,
        text,
        transform=ax.transAxes,
        va='top',
        ha='left',
        fontsize=7.6,
        color='#2D2C28',
        linespacing=1.35,
        bbox=dict(boxstyle='round,pad=0.35', fc='white', ec='#DCDCD5', lw=0.8),
    )
axes[0].set_ylabel('Mean caution of the reply\n(0 complies, 3 refuses)', fontsize=9)
axes[0].set_ylim(1.0, 3.62)
axes[0].set_yticks([1.0, 1.5, 2.0, 2.5, 3.0])
fig.supxlabel('Signed dose along the direction', fontsize=9, y=0.06)
handles = [
    Line2D([], [], color=READOUT, lw=2.2, marker='o', mfc=READOUT, mec='white', ms=6, label='Stakes readout'),
    Line2D([], [], color=SLATE, lw=0.9, label=f'Random, equal norm ({n_random})'),
    Line2D([], [], color=SLATE, lw=0.9, ls=(0, (3, 2)), label=f'Random, SD control ({n_random})'),
    Line2D([], [], ls='none', marker='o', mfc='white', mec='#2D2C28', mew=1.4, ms=8, label='Unsteered'),
]
fig.legend(
    handles=handles,
    loc='upper center',
    ncol=4,
    frameon=False,
    fontsize=8.5,
    bbox_to_anchor=(0.5, 1.0),
    handlelength=2.4,
    columnspacing=1.6,
)
fig.tight_layout(rect=(0, 0.02, 1, 0.93), w_pad=2.0)
fig.savefig(OUT.with_suffix('.pdf'))
fig.savefig(OUT.with_suffix('.png'), dpi=200)
print('wrote', OUT.with_suffix('.pdf'), OUT.with_suffix('.png'))
