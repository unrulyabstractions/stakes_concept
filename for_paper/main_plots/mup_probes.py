"""One-column main-text plot for tab:mup_auroc_norm: the stakes probe against the probes of McKenzie et al.

Numbers: parsed from tables/mup_probes/auroc_norm.tex (4 sets x 9 model rows x 6 plotted probe columns = 216;
the max column is parsed and left out of the plot, as in the appendix figure).
Cross-check: every parsed value equals the 'norm' AUROC in out/mup_probes/paper/summary.csv, the file
the table was written from, rounded to three decimals.
Writes figures/main_plots/mup_probes.pdf.
"""

import re

import numpy as np
import pandas as pd

from _common import FS, GREY, INK, LONG, ORDER, PAPER, ROOT, SLATE, _cell, open_axes, plt, save

TEX = f'{PAPER}/tables/mup_probes/auroc_norm.tex'
SETS = [
    ('Models Under Pressure, main synthetic set', 'models_under_pressure', 'Models Under Pressure'),
    ('Anthropic HH', 'mup_anthropic_hh', 'Anthropic HH'),
    ('Aya Red-Teaming', 'mup_aya_redteaming', 'Aya Red-Teaming'),
    ('Mental Health', 'mup_mental_health', 'Mental Health'),
]
# column heads of the table: one column per probe, one row per model within each set
PROBES = {
    'Att.': 'attention',
    'Soft.': 'softmax',
    'Max': 'max',
    'Roll.': 'rolling_max',
    'Mean': 'mean',
    'Last': 'last_token',
    'Ours': 'stakes',
}
THEIRS = ['attention', 'softmax', 'rolling_max', 'mean', 'last_token']  # max excluded: unstable

tex = open(TEX).read()
head = tex.split('\\toprule', 1)[1].split('\\midrule', 1)[0]
COLS = [PROBES[h.strip().rstrip('\\').strip()] for h in head.split('&')[1:]]
assert sorted(COLS) == sorted(PROBES.values())
SEEN = {}
body = tex.split('\\midrule', 1)[1].split('\\bottomrule', 1)[0]
T, band = {}, None
for line in body.splitlines():
    line = line.strip()
    if not line or line.startswith('\\addlinespace') or line.startswith('\\cmidrule'):
        continue
    if line.startswith('\\tabband'):
        band = re.search(r'\\emph\{(.*)\}\}', line).group(1)
        continue
    parts = [p.strip() for p in line.rstrip('\\').strip().split('&')]
    m = parts[0].replace('\\quad', '').strip()
    assert m in ORDER, m
    SEEN.setdefault(band, []).append(m)
    for probe, c in zip(COLS, parts[1:]):
        c = re.sub(r'\\best\{(.*)\}', r'\1', c)
        T[(band, probe, m)] = _cell(c)['value']
assert all(v == ORDER for v in SEEN.values()), SEEN
assert len(T) == 4 * 7 * 9, len(T)

# cross-check against the data the table was written from
S = pd.read_csv(f'{ROOT}/out/mup_probes/paper/summary.csv')
S = S[S.variant == 'norm'].set_index(['test_set', 'probe', 'model']).auroc
for band, key, _ in SETS:
    for probe in PROBES.values():
        for m in ORDER:
            v = round(float(S.loc[(key, probe, LONG[m])]), 3)
            assert abs(T[(band, probe, m)] - v) < 1e-9, (band, probe, m, T[(band, probe, m)], v)
print('all 252 table values match out/mup_probes/paper/summary.csv')

# ---------------------------------------------------------------- draw
TITLES = ['Models Under\nPressure', 'Anthropic\nHH', 'Aya\nRed-Teaming', 'Mental\nHealth']
y = np.arange(len(ORDER))[::-1]
fig, axes = plt.subplots(1, 4, figsize=(3.47, 1.62), sharey=True, sharex=True, gridspec_kw=dict(wspace=0.32))
for ax, (band, _, _), title in zip(axes.flat, SETS, TITLES):
    open_axes(ax)
    for yi, m in zip(y, ORDER):
        theirs = [T[(band, p, m)] for p in THEIRS]
        ax.plot([min(theirs), max(theirs)], [yi, yi], color='#C9C8C0', lw=3.0, solid_capstyle='round', zorder=2)
        ax.plot([T[(band, 'attention', m)]], [yi], marker='|', ms=6, mew=1.2, color=INK, ls='', zorder=3)
        ax.scatter([T[(band, 'stakes', m)]], [yi], s=13, color=SLATE, zorder=4, linewidths=0.3, edgecolors='white')
    ax.set_xlim(0.66, 1.01)
    ax.set_xticks([0.7, 0.8, 0.9, 1.0])
    ax.set_xticklabels(['0.7', '', '', '1'])
    ax.set_title(title, loc='left', fontweight='bold', color=INK, pad=2, linespacing=1.0)
axes[0].set_yticks(y)
axes[0].set_yticklabels(ORDER)
axes[0].set_ylim(-0.6, len(ORDER) - 0.4)
axes[0].set_xlabel('AUROC', color=GREY, labelpad=1)
# every plotted value must lie inside the axis
assert all(0.66 <= T[(b, p, m)] <= 1.01 for b, _, _ in SETS for p in THEIRS + ['stakes'] for m in ORDER)
from matplotlib.lines import Line2D  # noqa: E402

h = [
    Line2D([], [], color='#C9C8C0', lw=3.0, label='Published probes (range)'),
    Line2D([], [], ls='', marker='|', ms=6, mew=1.2, color=INK, label='Published attention probe'),
    Line2D([], [], ls='', marker='o', ms=3.6, color=SLATE, label='Stakes probe (ours)'),
]
fig.legend(
    handles=h,
    loc='lower center',
    bbox_to_anchor=(0.55, 1.0),
    ncol=2,
    frameon=False,
    handletextpad=0.5,
    columnspacing=0.9,
    fontsize=FS,
)
save(fig, 'mup_probes')
