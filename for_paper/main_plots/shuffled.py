"""Main-text plot for tab:shuffled: the stakes probe against 999 probes trained on shuffled labels.

Numbers: parsed from tables/results/shuffled.tex, rows 'rho with the labels', 'Shuffled, highest of 999',
'Mean AUROC', 'Shuffled, 95th percentile' (4 x 9 = 36).
Cross-check: out/ablations/permutation/<model>/{observed.json,null.csv}: observed cv_rho, max of the 999
null cv_rho, observed mean of the four external AUROCs, 95th percentile of the per-permutation mean.
Writes figures/main_plots/shuffled.pdf.
"""

import json

import numpy as np
import pandas as pd

from _common import (
    GREY,
    INK,
    LONG,
    ROOT,
    SLATE,
    SPINE,
    FS,
    close,
    header_models,
    open_axes,
    parse_table,
    plt,
    row,
    save,
)

assert header_models('shuffled') == [
    'Gemma',
    'Inkling',
    'Llama',
    'Mistral',
    'Muse',
    'Nemotron',
    'Olmo',
    'Qwen3.8',
    'Qwen4',
]
MODELS = header_models('shuffled')
rows = parse_table('shuffled')
U, T = 'Unseen tasks', 'Transfer, four datasets together'
V = {
    'rho': [c['value'] for c in row(rows, U, '$\\rho$ with the labels')],
    'rho_null': [c['value'] for c in row(rows, U, 'Shuffled, highest of 999')],
    'auc': [c['value'] for c in row(rows, T, 'Mean AUROC')],
    'auc_null': [c['value'] for c in row(rows, T, 'Shuffled, 95th percentile')],
}
for k, v in V.items():
    print(f'{k:9s}', dict(zip(MODELS, v)))
assert V['rho'] == [0.93, 0.86, 0.93, 0.91, 0.91, 0.91, 0.91, 0.92, 0.90]
assert V['rho_null'] == [0.24, 0.16, 0.22, 0.20, 0.16, 0.21, 0.19, 0.19, 0.16]
assert V['auc'] == [0.94, 0.84, 0.92, 0.94, 0.93, 0.94, 0.93, 0.93, 0.92]
assert V['auc_null'] == [0.90, 0.77, 0.87, 0.89, 0.88, 0.93, 0.90, 0.92, 0.84]

D = ['models_under_pressure_auroc', 'mup_anthropic_hh_auroc', 'mup_aya_redteaming_auroc', 'mup_mental_health_auroc']
for i, m in enumerate(MODELS):
    d = f'{ROOT}/out/ablations/permutation/{LONG[m]}'
    n = pd.read_csv(f'{d}/null.csv')
    o = json.load(open(f'{d}/observed.json'))
    assert len(n) == 999, (m, len(n))
    close(V['rho'][i], o['cv_rho'], 0.0051, f'{m} rho')
    close(V['rho_null'][i], n.cv_rho.max(), 0.0051, f'{m} rho null max')
    close(V['auc'][i], np.mean([o[k] for k in D]), 0.0051, f'{m} mean auroc')
    close(V['auc_null'][i], n[D].mean(axis=1).quantile(0.95), 0.0051, f'{m} auroc null p95')
print('all 36 values match out/ablations/permutation')

# ---------------------------------------------------------------- draw
y = np.arange(len(MODELS))[::-1]
fig, axes = plt.subplots(1, 2, figsize=(3.50, 2.0), sharey=True, gridspec_kw=dict(wspace=0.12, width_ratios=[1.25, 1]))
PANELS = [
    ('rho', 'rho_null', 'Unseen tasks', r'Spearman $\rho$', (0, 1.0), [0, 0.25, 0.5, 0.75, 1.0]),
    ('auc', 'auc_null', 'External datasets', 'Mean AUROC', (0.75, 0.96), [0.8, 0.9]),
]
for ax, (k, kn, title, xl, lim, ticks) in zip(axes, PANELS):
    open_axes(ax)
    for yi, a, b in zip(y, V[k], V[kn]):
        ax.plot([b, a], [yi, yi], color=SPINE, lw=0.9, zorder=2, solid_capstyle='butt')
    ax.plot(V[kn], y, ls='', marker='|', ms=6, mew=1.4, color=GREY, zorder=3)
    ax.scatter(V[k], y, s=16, color=SLATE, zorder=4, linewidths=0)
    ax.set_xlim(*lim)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f'{t:g}' for t in ticks])
    ax.set_xlabel(xl, color=GREY, labelpad=2)
    ax.set_title(title, loc='left', fontweight='bold', color=INK, pad=3)
axes[0].set_yticks(y)
axes[0].set_yticklabels(MODELS)
axes[0].set_ylim(-0.6, len(MODELS) - 0.25)
# direct labels on the top row of the left panel: the dot is the stakes probe, the tick the shuffled probes
LBOX = dict(facecolor='white', edgecolor='none', pad=0.5)
axes[0].text(
    V['rho_null'][0],
    y[0] + 0.25,
    'Shuffled labels',
    color=GREY,
    fontsize=FS,
    ha='center',
    va='bottom',
    bbox=LBOX,
    zorder=5,
)
axes[0].text(
    V['rho'][0] + 0.04,
    y[0] + 0.25,
    'True labels',
    color=SLATE,
    fontsize=FS,
    ha='right',
    va='bottom',
    bbox=LBOX,
    zorder=5,
)
save(fig, 'shuffled')
