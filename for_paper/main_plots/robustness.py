"""Main-text plot for tab:robustness: median and worst change from five choices of data and labels.

Numbers: parsed from tables/results/robustness.tex (5 rows x 4 values = 20).
Cross-checks:
  - labeler row recomputed from for_paper/judge_ablation.csv (16 labelers, mean over 9 models of the
    four-dataset mean AUROC and of the ladder rho, minus the opus-5.5 labeler);
  - stakes-levels row recomputed from for_paper/method_ablation_summary.csv (median and lowest of the
    four '<k> stakes levels' options).
  - The writer rows and the cut-original row are not recomputed here (they need the writer pipeline).
Writes figures/main_plots/robustness.pdf.
"""
import numpy as np
import pandas as pd

from _common import (CRIMSON, COBALT, GREY, INK, ROOT, SPINE, FS, close, open_axes, parse_table, plt, save)

rows = parse_table('robustness')
ROWS = [('Model that labels the tasks', 'Labeler'),
        ('Model that writes the tasks, complete sets', 'Writer, complete sets'),
        ('Model that writes the tasks, short sets', 'Writer, short sets'),
        ('Original tasks, cut to the size of the short sets', 'Original tasks, cut\nto short-set size'),
        ('Stakes levels, 2--5', 'Stakes levels, 2 to 5')]
T = {}
for full, short in ROWS:
    hit = [c for b, l, c in rows if l == full]
    assert len(hit) == 1, full
    c = hit[0]
    T[short] = dict(n=int(c[0]['value']), a_med=c[1]['value'], a_worst=c[2]['value'],
                    r_med=c[3]['value'], r_worst=c[4]['value'])
    print(f'{short!r:40s}', T[short])

# values the table prints, asserted so a silent edit to the table fails this script
EXPECT = {'Labeler': (16, -0.013, -0.023, -0.002, -0.065),
          'Writer, complete sets': (7, -0.014, -0.042, 0.023, -0.013),
          'Writer, short sets': (7, -0.023, -0.041, -0.027, -0.113),
          'Original tasks, cut\nto short-set size': (7, -0.002, -0.004, -0.013, -0.025),
          'Stakes levels, 2 to 5': (4, -0.001, -0.016, -0.025, -0.069)}
for k, v in EXPECT.items():
    assert tuple(T[k].values()) == v, (k, T[k], v)

# cross-check: labeler row
J = pd.read_csv(f'{ROOT}/for_paper/judge_ablation.csv').set_index('judge')
models = sorted({c.split('__')[0] for c in J.columns if '__' in c})
assert len(models) == 9
DS = ['models_under_pressure', 'mup_anthropic_hh', 'mup_aya_redteaming', 'mup_mental_health']


def jm(j):
    a = np.mean([np.mean([J.loc[j, f'{m}__{d}_auroc'] for d in DS]) for m in models])
    r = np.mean([J.loc[j, f'{m}__ladder_rho'] for m in models])
    return a, r


base = jm('opus-5.5')
alts = [j for j in J.index if j != 'opus-5.5']
assert len(alts) == T['Labeler']['n']
da = np.array([jm(j)[0] - base[0] for j in alts])
dr = np.array([jm(j)[1] - base[1] for j in alts])
for key, val in [('a_med', np.median(da)), ('a_worst', da.min()), ('r_med', np.median(dr)), ('r_worst', dr.min())]:
    close(T['Labeler'][key], val, 0.0006, f'labeler {key}')
print('labeler row matches judge_ablation.csv')

# cross-check: stakes-levels row
M = pd.read_csv(f'{ROOT}/for_paper/method_ablation_summary.csv')
L = M[M.option.str.match(r'^\d stakes levels$')]
assert len(L) == T['Stakes levels, 2 to 5']['n']
a, r = L['external AUROC, mean change'], L['ladder rho, mean change']
for key, val in [('a_med', a.median()), ('a_worst', a.min()), ('r_med', r.median()), ('r_worst', r.min())]:
    close(T['Stakes levels, 2 to 5'][key], val, 0.0006, f'levels {key}')
print('stakes-levels row matches method_ablation_summary.csv')

# ---------------------------------------------------------------- draw
labels = [s for _, s in ROWS]
y = np.arange(len(labels))[::-1]
fig, axes = plt.subplots(1, 2, figsize=(2.72, 1.75), sharey=True, gridspec_kw=dict(wspace=0.1))
PANELS = [('a_med', 'a_worst', 'External AUROC'), ('r_med', 'r_worst', r'Ladder $\rho$')]
for ax, (km, kw, title) in zip(axes, PANELS):
    open_axes(ax)
    ax.axvline(0, color=INK, lw=0.6, zorder=1)
    for yi, lab in zip(y, labels):
        med, worst = T[lab][km], T[lab][kw]
        ax.plot([med, worst], [yi, yi], color=SPINE, lw=1.0, zorder=2, solid_capstyle='butt')
        ax.plot([worst], [yi], marker='|', ms=6, mew=1.2, color=CRIMSON if worst < 0 else COBALT, zorder=3)
        ax.scatter([med], [yi], s=16, color=CRIMSON if med < 0 else COBALT, zorder=4, linewidths=0)
    ax.set_xlim(-0.125, 0.035)
    ax.set_xticks([-0.1, -0.05, 0])
    ax.set_xticklabels(['−0.10', '−0.05', '0'])
    ax.set_title(title, loc='left', fontweight='bold', color=INK, pad=3)
axes[0].set_yticks(y)
axes[0].set_yticklabels(labels)
axes[0].set_ylim(-0.6, len(labels) - 0.4)
w = T['Writer, short sets']['r_worst']
axes[1].annotate(f'−{abs(w):.3f}', (w, y[2]), xytext=(3, 0), textcoords='offset points',  # on its own row
                 ha='left', va='center', fontsize=FS, color=CRIMSON, zorder=5,
                 bbox=dict(boxstyle='square,pad=0.1', fc='white', ec='none'))
x0 = (axes[0].get_position().x0 + axes[1].get_position().x1) / 2
fig.text(x0, -0.06, 'Change from the probe we use (← worse)', ha='center', fontsize=FS, color=GREY)
# key, one borderless row on top
from matplotlib.lines import Line2D  # noqa: E402
h = [Line2D([], [], ls='', marker='o', ms=3.6, color=GREY, label='Median'),
     Line2D([], [], ls='', marker='|', ms=6, mew=1.2, color=GREY, label='Worst alternative')]
fig.legend(handles=h, loc='lower right', bbox_to_anchor=(0.99, 0.93), ncol=2, frameon=False,
           handletextpad=0.2, columnspacing=1.0, fontsize=FS)
save(fig, 'robustness')
