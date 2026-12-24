"""Main-text plot for tab:balance: probes trained on balanced, random and linked subsets, and with the confounds erased.

Numbers: parsed from tables/results/balance.tex, the bands 'Mean AUROC, four external datasets' and
'Order correlation rho, all scenarios of the Stakes ladder set', rows All tasks, Random, Balanced, Linked, Confounds erased (2 x 5 x 9 = 90).
Cross-check: out/ablations/confound_balance_fold_eraser/table.csv (kinds full, random, balanced, linked, erased;
columns mean_auroc and ladder_all), each to the table's two decimals.
Writes figures/main_plots/balance.pdf.
"""

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from _common import BAND, COLOR, GREY, INK, LONG, ROOT, FS, close, header_models, open_axes, parse_table, plt, row, save

MODELS = header_models('balance')
assert MODELS == ['Gemma', 'Inkling', 'Llama', 'Mistral', 'Muse', 'Nemotron', 'Olmo', 'Qwen3.8', 'Qwen4']
rows = parse_table('balance')
BANDS = [
    ('Mean AUROC, four external datasets', 'mean_auroc', 'External datasets', 'Mean AUROC'),
    (
        'Order correlation $\\rho$, all scenarios of the \\evalset{Stakes ladder} set',
        'ladder_all',
        'Order correlation',
        r'Spearman $\rho$',
    ),
]
KINDS = [
    ('All tasks', 'full', 'All tasks'),
    ('Random subsets', 'random', 'Random subsets'),
    ('Balanced subsets', 'balanced', 'Subsets balanced\non confounds'),
    ('Linked subsets', 'linked', 'Subsets linked\nto confounds'),
    ('Confounds erased', 'erased', 'Confounds erased'),
]
C = pd.read_csv(f'{ROOT}/out/ablations/confound_balance_fold_eraser/table.csv').set_index(['model', 'kind'])
V = {}
n = 0
for band, col, _, _ in BANDS:
    for lab, kind, _ in KINDS:
        v = [c['value'] for c in row(rows, band, lab)]
        assert len(v) == 9 and None not in v
        V[(col, kind)] = v
        print(f'{col:10s} {kind:9s}', v)
        for m, x in zip(MODELS, v):
            close(x, C.loc[(LONG[m], kind), col], 0.0051, f'{m} {kind} {col}')
            n += 1
assert n == 90
assert V[('mean_auroc', 'erased')] == [0.87, 0.76, 0.87, 0.88, 0.88, 0.87, 0.90, 0.90, 0.86]
assert V[('ladder_all', 'erased')] == [0.72, 0.47, 0.54, 0.54, 0.59, 0.39, 0.43, 0.53, 0.36]
print('all 90 values match out/ablations/confound_balance_fold_eraser/table.csv')

# ---------------------------------------------------------------- draw
fig, axes = plt.subplots(2, 1, figsize=(2.90, 3.35), sharey=True, gridspec_kw=dict(hspace=0.6))
y = np.arange(len(KINDS))[::-1]
off = np.linspace(-0.22, 0.22, len(MODELS))
LIMS = {
    'mean_auroc': ((0.75, 0.97), [0.8, 0.85, 0.9, 0.95]),
    'ladder_all': ((0.35, 1.0), [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]),
}
for ax, (band, col, title, xl) in zip(axes, BANDS):
    open_axes(ax)
    ax.axhspan(y[-1] - 0.45, y[-1] + 0.45, color=BAND, zorder=0, lw=0)
    rmed = np.median(V[(col, 'random')])
    ax.axvline(rmed, color=GREY, lw=0.6, ls=(0, (2, 2)), zorder=1)
    for yi, (_, kind, _) in zip(y, KINDS):
        v = V[(col, kind)]
        ax.scatter(v, yi + off, s=7, c=[COLOR[m] for m in MODELS], linewidths=0, zorder=3)
        med = np.median(v)
        ax.plot([med, med], [yi - 0.36, yi + 0.36], color=INK, lw=1.1, zorder=4)
    lim, ticks = LIMS[col]
    ax.set_xlim(*lim)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f'{t:g}' for t in ticks])
    ax.set_xlabel(xl, color=GREY, labelpad=1)
    ax.set_title(title, loc='left', fontweight='bold', color=INK, pad=11)
    ax.set_yticks(y)
    ax.set_yticklabels([k[2] for k in KINDS], linespacing=0.95)
    ax.set_ylim(-0.55, len(KINDS) - 0.45)
    ax.text(rmed, len(KINDS) - 0.45, 'random-subset median ', ha='right', va='bottom', fontsize=FS, color=GREY)
hh = [Line2D([], [], ls='', marker='o', ms=3, color=COLOR[m], label=m) for m in MODELS]
hh.append(Line2D([], [], color=INK, lw=1.1, label='Median'))
fig.legend(
    handles=hh,
    loc='lower center',
    ncol=5,
    frameon=False,
    bbox_to_anchor=(0.5, 0.945),  # key on top
    columnspacing=0.8,
    handlelength=1.0,
    handletextpad=0.25,
    labelspacing=0.25,
    fontsize=FS,
)
save(fig, 'balance')
