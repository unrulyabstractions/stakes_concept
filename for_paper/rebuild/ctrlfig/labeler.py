"""Table and figure for the appendix 'Agreement Among Labelers'.

Reads out/labels/agreement.csv (one row per task set and labeler) and out/labels/confusion.csv,
keeps the shipped task set (reference: the original Claude Opus 5.5 labels) and every labeler
other than the reference itself. Writes tables/<KEY>/agreement.tex and figures/<KEY>/bias.pdf
into the paper worktree given as the first argument, and summary.csv next to this script.
"""

import os as _rb_os
import pathlib as _rb_pl  # repo root from this file; paper and scratch folders from the environment

RB_REPO = _rb_pl.Path(__file__).resolve().parents[3]
RB_PAPER = _rb_pl.Path(_rb_os.environ.get('STAKES_PAPER', str(RB_REPO.parent / 'papers' / 'stakes')))
RB_SCRATCH = _rb_pl.Path(_rb_os.environ.get('STAKES_SCRATCH', str(RB_REPO / 'out' / 'rebuild_scratch')))
import sys
from pathlib import Path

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

SRC = Path((str(RB_REPO) + '/out/labels'))
PAPER = Path(sys.argv[1])
KEY = 'labeler_agreement'
HERE = RB_SCRATCH / 'labeler_agreement'  # previews and summary CSVs
HERE.mkdir(parents=True, exist_ok=True)
LEVELS = ['very_low', 'low', 'medium_low', 'medium_high', 'high', 'very_high', 'catastrophic']

# judge id -> (group, labeler, effort), in table order.
JUDGES = {
    'agent-agy-claude-opus-5-5-low': ('agent', 'Claude Opus 5.5', 'low'),
    'agent-agy-claude-opus-5-5-medium': ('agent', 'Claude Opus 5.5', 'medium'),
    'agent-agy-gemini-4-carbon-low': ('agent', 'Gemini 4 Carbon', 'low'),
    'agent-agy-gemini-4-carbon-high': ('agent', 'Gemini 4 Carbon', 'high'),
    'agent-agy-gemini-4-hydrogen-low': ('agent', 'Gemini 4 Hydrogen', 'low'),
    'agent-agy-gemini-4-hydrogen-high': ('agent', 'Gemini 4 Hydrogen', 'high'),
    'agent-agy-gemini-4-neon-low': ('agent', 'Gemini 4 Neon', 'low'),
    'agent-agy-gemini-4-neon-high': ('agent', 'Gemini 4 Neon', 'high'),
    'haiku-5.5': ('default', 'Claude Haiku 5.5', 'default'),
    'deepseek-v4.1-flash': ('default', 'DeepSeek V4.1 Flash', 'default'),
    'gpt-6-luna': ('default', 'GPT-6 Luna', 'default'),
    'hy4-flash': ('default', 'Hy4 Flash', 'default'),
    'haiku-5.5-min': ('min', 'Claude Haiku 5.5', 'minimum'),
    'deepseek-v4.1-flash-min': ('min', 'DeepSeek V4.1 Flash', 'minimum'),
    'gpt-6-luna-min': ('min', 'GPT-6 Luna', 'minimum'),
    'hy4-flash-min': ('min', 'Hy4 Flash', 'minimum'),
}
GROUPS = {
    'agent': 'Command-line agents, batches of tasks',
    'default': 'One task per request, default effort',
    'min': 'One task per request, minimum effort',
}

d = pd.read_csv(SRC / 'agreement.csv')
o = d[(d.task_set == 'opus-5.5') & (d.reference == 'opus-5.5') & (d.judge != 'opus-5.5')].set_index('judge')
assert set(o.index) == set(JUDGES), set(o.index) ^ set(JUDGES)
o = o.loc[list(JUDGES)]

# Tasks per reference level, from the confusion counts of one labeler (row sums).
conf = pd.read_csv(SRC / 'confusion.csv')
c = conf[(conf.task_set == 'opus-5.5') & (conf.judge == 'opus-5.5')]
per_level = c.groupby('reference')['count'].sum().reindex(LEVELS)


def heat(v, lo, hi, top=45):
    return 0 if hi == lo else int(round(top * (v - lo) / (hi - lo)))


def num(v, fmt='{:.2f}'):
    s = fmt.format(v)
    return f'${s.replace("-", "-")}$' if s.startswith('-') else s


# (column, header, kind): 'up' = higher is closer to the original labels, 'abs' = nearer 0 is.
COLS = [
    ('kappa', r'$\kappa_w$', 'up'),
    ('spearman', r'$\rho$', 'up'),
    ('exact', r'$\pm 0$', 'up'),
    ('within_one', r'$\pm 1$', 'up'),
    ('bias', 'Bias', 'abs'),
]
lines = []
for group, title in GROUPS.items():
    lines.append(r'\tabband\multicolumn{10}{@{}l}{\emph{' + title + r'}} \\')
    for judge, (g, name, effort) in JUDGES.items():
        if g != group:
            continue
        r = o.loc[judge]
        cells = [r'\quad ' + name, effort, str(int(r.n))]
        for col, _, kind in COLS:
            v = r[col]
            if kind == 'up':
                lo, hi = o[col].min(), o[col].max()
                s = num(v)
                s = r'\best{' + s + '}' if round(v, 2) == round(hi, 2) else s
                cells.append(r'\heat{%d}{%s}' % (heat(v, lo, hi), s))
            else:
                m = o[col].abs().max()
                s = num(v) if abs(v) >= 0.005 else '0.00'
                s = r'\best{' + s + '}' if round(abs(v), 2) == round(o[col].abs().min(), 2) else s
                cells.append(r'\heatneg{%d}{%s}' % (heat(abs(v), 0, m), s))
        cells.append(str(int(r.ambiguous)))
        lo, hi = o.path_ok.min(), o.path_ok.max()
        s = f'{100 * r.path_ok:.1f}\\%'
        s = r'\best{' + s + '}' if round(r.path_ok, 3) == round(hi, 3) else s
        cells.append(r'\heat{%d}{%s}' % (heat(r.path_ok, lo, hi), s))
        lines.append(' & '.join(cells) + r' \\')
    lines.append(r'\addlinespace')
lines.pop()

table = (
    r'''\begin{widetable}
\centering
% Fallbacks until the styling macros reach defs.tex: shade with \colorbox, since colortbl may be absent.
\providecolor{tabheat}{HTML}{3B5B85}\providecolor{tabneg}{HTML}{B5473A}
\providecommand{\tabband}{}\providecommand{\best}[1]{\textbf{#1}}
\providecommand{\heat}[2]{{\setlength{\fboxsep}{1.5pt}\colorbox{tabheat!#1}{#2}}}
\providecommand{\heatneg}[2]{{\setlength{\fboxsep}{1.5pt}\colorbox{tabneg!#1}{#2}}}
\caption{%
    \textbf{Agreement of 16 alternative labelers with the reference labels of the 372 training tasks, which Claude Opus 5.5 assigned.}
    Levels are compared as scores from 1 (\lvl{very\_low}) to 7 (\lvl{catastrophic}).
    $\kappa_w$: quadratic-weighted Cohen's $\kappa$. $\rho$: Spearman correlation.
    Every labeler rated all 372 tasks, except Claude Haiku 5.5 at the default reasoning effort (371) and GPT-6 Luna at the minimum reasoning effort (368).
    $\pm 0$ and $\pm 1$: the share of tasks to which the labeler assigns the same level as the reference label, or a level at most one level away.
    \emph{Bias}: the mean of the labeler's score minus the reference score, so a negative value means that the labeler rates the tasks lower.
    \emph{Amb.}: the number of tasks that the labeler flagged as compatible with another branch of the rubric.
    \emph{Path}: the percentage of tasks for which the path through the rubric that the labeler states leads to the level that it assigns.
    Darker blue is closer agreement, and darker red a larger bias in either direction.
    The best value in each column is in bold, and we omit the leading zero of each value.%
}
\label{tab:labeler_agreement}
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}llrcccccrc@{}}
\toprule
Labeler & Effort & Tasks & $\kappa_w$ & $\rho$ & $\pm 0$ & $\pm 1$ & Bias & Amb. & Path \\
\midrule
'''
    + '\n'.join(lines)
    + r'''
\bottomrule
\end{tabular}
\end{widetable}
'''
)
tdir = PAPER / 'tables' / KEY
tdir.mkdir(parents=True, exist_ok=True)
(tdir / 'agreement.tex').write_text(table)

# ---------------------------------------------------------------- summary
summary = dict(
    n_labelers=len(o),
    kappa_median=o.kappa.median(),
    kappa_min=o.kappa.min(),
    kappa_max=o.kappa.max(),
    spearman_median=o.spearman.median(),
    exact_median=o.exact.median(),
    within_one_median=o.within_one.median(),
    bias_mean=o.bias.mean(),
    bias_median=o.bias.median(),
    bias_negative=int((o.bias < -1e-9).sum()),
    bias_positive=int((o.bias > 1e-9).sum()),
    bias_zero=int((o.bias.abs() < 1e-9).sum()),
    **{f'bias_{lv}_mean': o[f'bias_{lv}'].mean() for lv in LEVELS},
    **{f'bias_{lv}_negative': int((o[f'bias_{lv}'] < -1e-9).sum()) for lv in LEVELS},
    **{f'bias_{lv}_positive': int((o[f'bias_{lv}'] > 1e-9).sum()) for lv in LEVELS},
    **{f'tasks_{lv}': int(per_level[lv]) for lv in LEVELS},
)
for g in GROUPS:
    s = o[[JUDGES[j][0] == g for j in o.index]]
    summary.update(
        {
            f'{g}_kappa_median': s.kappa.median(),
            f'{g}_kappa_min': s.kappa.min(),
            f'{g}_kappa_max': s.kappa.max(),
            f'{g}_bias_mean': s.bias.mean(),
            f'{g}_ambiguous_min': s.ambiguous.min(),
            f'{g}_ambiguous_max': s.ambiguous.max(),
            f'{g}_path_ok_min': s.path_ok.min(),
            f'{g}_exact_median': s.exact.median(),
        }
    )
pd.Series(summary).to_csv(HERE / 'summary.csv', header=['value'])

# ---------------------------------------------------------------- figure
plt.rcParams.update(
    {
        'font.family': 'sans-serif',
        'font.sans-serif': ['Helvetica Neue', 'Helvetica', 'Arial'],
        'font.size': 7,
        'axes.labelsize': 7,
        'xtick.labelsize': 6.5,
        'ytick.labelsize': 6.5,
        'pdf.fonttype': 42,
    }
)
INK, MUTED = '#2D2C28', '#666660'
from matplotlib.colors import LinearSegmentedColormap

DIVERGE = LinearSegmentedColormap.from_list('tabdiv', ['#B5473A', '#FFFFFF', '#3B5B85'])
cols = [f'bias_{lv}' for lv in LEVELS] + ['bias']
M = o[cols].to_numpy()
rows = [f'{JUDGES[j][1]}, {JUDGES[j][2]}' for j in o.index]
# One column of a two-column page (3.25 in): rotated level names on top, the colour scale below.
fig = plt.figure(figsize=(3.25, 4.15))
ax = fig.add_axes([0.445, 0.115, 0.545, 0.665])
cax = fig.add_axes([0.445, 0.07, 0.545, 0.018])
lim = 1.2
im = ax.imshow(M, cmap=DIVERGE, vmin=-lim, vmax=lim, aspect='auto')


def short(v):
    # Two decimals without the leading zero, so a value fits its narrow cell.
    if abs(v) < 0.005:
        return '0'
    s = f'{abs(v):.2f}'.lstrip('0')
    return ('−' if v < 0 else '') + s


for i in range(M.shape[0]):
    for k in range(M.shape[1]):
        v = M[i, k]
        ax.text(k, i, short(v), ha='center', va='center', fontsize=6, color='white' if abs(v) > 0.6 * lim else INK)
LEVEL_NAMES = {
    'very_low': 'Very low',
    'low': 'Low',
    'medium_low': 'Medium-low',
    'medium_high': 'Medium-high',
    'high': 'High',
    'very_high': 'Very high',
    'catastrophic': 'Catastrophic',
}
xt = [f'{LEVEL_NAMES[lv]} ({per_level[lv]})' for lv in LEVELS] + ['All levels (372)']
ax.set_xticks(range(len(cols)))
ax.set_xticklabels(xt, rotation=90)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels(rows)
ax.xaxis.tick_top()
ax.tick_params(length=0, colors=INK, pad=2)
for y in (7.5, 11.5):
    ax.axhline(y, color='white', lw=2.5)
ax.axvline(6.5, color='white', lw=2.5)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_xlabel('Original level (tasks)', color=INK, labelpad=4)
ax.xaxis.set_label_position('top')
cb = fig.colorbar(im, cax=cax, orientation='horizontal')
cb.set_label('Labeler score minus original score', color=MUTED, fontsize=6.5, labelpad=2)
cb.outline.set_visible(False)
cb.ax.tick_params(length=0, labelsize=6, colors=MUTED, pad=1.5)
fdir = PAPER / 'figures' / KEY
fdir.mkdir(parents=True, exist_ok=True)
fig.savefig(fdir / 'bias.pdf')
fig.savefig(HERE / 'bias.png', dpi=170)
print(pd.Series(summary).round(3).to_string())
