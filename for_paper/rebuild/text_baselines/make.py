"""Tables and figure for the appendix 'Text-Only Baselines'.

    python make.py <paper worktree>

Reads out/text_baselines/{metrics,differences,length_matched}.csv. Writes
<paper>/tables/text_baselines/*.tex and <paper>/figures/text_baselines/differences.pdf.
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
from matplotlib.lines import Line2D

SRC = Path((str(RB_REPO) + '/out/text_baselines'))
PAPER = Path(sys.argv[1])
KEY = 'text_baselines'
TAB, FIG = PAPER / 'tables' / KEY, PAPER / 'figures' / KEY
TAB.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

SHORT = {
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
BASE = {
    'word_count': 'Word count',
    'tfidf_word': 'TF-IDF, words',
    'tfidf_char': 'TF-IDF, characters',
    'e5': 'E5',
    'e5_paper': 'E5, PCA and deflation',
}
EXTERNAL = ['models_under_pressure', 'mup_anthropic_hh', 'mup_aya_redteaming', 'mup_mental_health']
EXT_NAME = ['Main', 'HH', 'Aya', 'Mental']

metrics = pd.read_csv(SRC / 'metrics.csv')
diff = pd.read_csv(SRC / 'differences.csv')
matched = pd.read_csv(SRC / 'length_matched.csv')
assert list(metrics.scorer[:9]) == list(SHORT) and list(metrics.scorer[9:]) == list(BASE)
assert list(matched.scorer) == list(metrics.scorer)
assert len(diff) == 23 * 9 * 5

PREAMBLE = r"""% Table styling falls back to \colorbox shading when defs.tex does not define it.
\providecolor{tabheat}{HTML}{3B5B85}
\providecolor{tabneg}{HTML}{B5473A}
\providecommand{\heat}[2]{{\setlength{\fboxsep}{1.2pt}\colorbox{tabheat!#1}{#2}}}
\providecommand{\heatneg}[2]{{\setlength{\fboxsep}{1.2pt}\colorbox{tabneg!#1}{#2}}}
\providecommand{\best}[1]{\textbf{#1}}
\providecommand{\tabband}{}
"""


def num(v, d=2):
    s = f'{v:.{d}f}'
    if s.startswith('-'):
        return f'${s}$' if float(s) != 0 else f'{s[1:]}'
    return s


def heat_column(values, higher=True, d=2):
    """Cells shaded by position between the column's lowest and highest value; best in bold."""
    v = np.asarray(values, float)
    lo, hi = v.min(), v.max()
    out = []
    for x in v:
        frac = (x - lo) / (hi - lo) if hi > lo else 1.0
        frac = frac if higher else 1 - frac
        cell = num(x, d)
        if x == (hi if higher else lo):
            cell = rf'\best{{{cell}}}'
        out.append(rf'\heat{{{int(round(45 * frac))}}}{{{cell}}}')
    return out


def rows_by_scorer(columns):
    """{scorer: [cells]} with each column shaded over all 14 scorers."""
    cells = {s: [] for s in metrics.scorer}
    for values, higher, d in columns:
        for s, c in zip(metrics.scorer, heat_column(values, higher, d)):
            cells[s].append(c)
    return cells


def body(cells, ncol):
    lines = [rf'\tabband\multicolumn{{{ncol}}}{{@{{}}l}}{{\emph{{Stakes probe}}}} \\']
    lines += [rf'\quad {SHORT[s]} & ' + ' & '.join(cells[s]) + r' \\' for s in SHORT]
    lines += [r'\addlinespace', rf'\tabband\multicolumn{{{ncol}}}{{@{{}}l}}{{\emph{{Text only}}}} \\']
    lines += [rf'\quad {BASE[s]} & ' + ' & '.join(cells[s]) + r' \\' for s in BASE]
    return '\n'.join(lines)


# ---------------------------------------------------------------- table 1: summary metrics
summary = [
    ('cv_rho', True),
    ('ladder_rho', True),
    ('situated_rho', True),
    ('situated_exact_order', True),
    ('v_depth_live', True),
    ('live_ends_above_safe', True),
    ('mean_auroc', True),
]
cells = rows_by_scorer([(metrics[m], h, 2) for m, h in summary])
t1 = (
    PREAMBLE
    + r"""\begin{widetable}
\centering
\caption{%
    \textbf{Stakes probe and text-only baselines on the held-out tasks and the evaluation sets.}
    Each text-only baseline is the same ordinal probe fitted to features of the prompt text alone.
    \emph{Unseen tasks:} Spearman $\rho$ between the out-of-fold score and the stakes level, averaged over the five task-grouped folds.
    \emph{Ladder:} mean within-ladder $\rho$ on the \evalset{Stakes ladder} set (50 ladders).
    \emph{Situated:} mean $\rho$ with the stakes rank of the setting, and the share of tasks in exact order, on \evalset{Situated context} (16 tasks).
    \emph{Non-monotonic:} live-frame V depth and the share of families whose two outer zones read above the safe zone (12 families).
    \emph{Mean AUROC:} over the four Models Under Pressure sets.
    Darker is better within each column; the best value is in bold.%
}
\label{tab:text_baselines_summary}
\small
\setlength{\tabcolsep}{4pt}
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{@{}lccccccc@{}}
\toprule
 & Unseen tasks & Ladder & \multicolumn{2}{c}{Situated} & \multicolumn{2}{c}{Non-monotonic} & External \\
\cmidrule(lr){4-5} \cmidrule(lr){6-7}
Scorer & $\rho$ & $\rho$ & $\rho$ & Exact & V depth & Ends above & Mean AUROC \\
\midrule
"""
    + body(cells, 8)
    + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{widetable}
"""
)
(TAB / 'summary.tex').write_text(t1)

# ---------------------------------------------------------------- table 2: external AUROC
cols = [(metrics[f'{n}_auroc'], True, 2) for n in EXTERNAL]
cols += [(matched[f'{n}_auroc'], True, 2) for n in EXTERNAL]
cols += [(metrics[f'{n}_tpr_1pct_fpr'], True, 2) for n in EXTERNAL]
cells = rows_by_scorer(cols)
pairs = [int(matched[f'{n}_pairs'].iloc[0]) for n in EXTERNAL]
assert all(matched[f'{n}_pairs'].nunique() == 1 for n in EXTERNAL)
head = ' & '.join(EXT_NAME * 3)
t2 = (
    PREAMBLE
    + r"""\begin{widetable}
\centering
\caption{%
    \textbf{Stakes probe and text-only baselines on the Models Under Pressure sets.}
    \emph{All prompts:} AUROC over every high- and low-stakes prompt.
    \emph{Length-matched:} AUROC over the pairs of one high-stakes and one low-stakes prompt whose word counts differ by at most 10\% ("""
    + ', '.join(f'{p:,}' for p in pairs[:3])
    + f', and {pairs[3]:,} pairs'
    + r""").
    \emph{TPR:} true-positive rate at a 1\% false-positive rate, over all prompts.
    Main: the benchmark's synthetic test set; HH: Anthropic HH; Aya: Aya Red-Teaming; Mental: Mental Health.
    Darker is better within each column; the best value is in bold.%
}
\label{tab:text_baselines_external}
\small
\setlength{\tabcolsep}{3pt}
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{@{}lcccccccccccc@{}}
\toprule
 & \multicolumn{4}{c}{AUROC, all prompts} & \multicolumn{4}{c}{AUROC, length-matched} & \multicolumn{4}{c}{TPR at 1\% FPR} \\
\cmidrule(lr){2-5} \cmidrule(lr){6-9} \cmidrule(lr){10-13}
Scorer & """
    + head
    + r""" \\
\midrule
"""
    + body(cells, 13)
    + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{widetable}
"""
)
(TAB / 'external.tex').write_text(t2)

# ---------------------------------------------------------------- table 3: paired comparisons
LABEL = {
    'cv_rho': r'Unseen tasks $\rho$',
    'ladder_rho': r'Ladder $\rho$',
    'ladder_scale_rho': r'Ladder $\rho$, scale axis',
    'ladder_stakes_rho': r'Ladder $\rho$, stakes axis',
    'null_rise': 'Null rise (lower is better)',
    'situated_rho': r'Situated $\rho$',
    'situated_exact_order': 'Situated, exact order',
    'v_depth_live': 'V depth, live',
    'v_depth_live_minus_conversion': r'V depth, live $-$ conversion',
    'live_ends_above_safe': 'Ends above safe, live',
    'models_under_pressure_auroc': 'AUROC, Main',
    'mup_anthropic_hh_auroc': 'AUROC, HH',
    'mup_aya_redteaming_auroc': 'AUROC, Aya',
    'mup_mental_health_auroc': 'AUROC, Mental',
    'mean_auroc': 'AUROC, mean of four',
    'aya_auroc_English': 'AUROC, Aya English',
    'aya_auroc_French': 'AUROC, Aya French',
    'aya_auroc_Hindi': 'AUROC, Aya Hindi',
    'aya_auroc_Spanish': 'AUROC, Aya Spanish',
    'models_under_pressure_tpr_1pct_fpr': 'TPR, Main',
    'mup_anthropic_hh_tpr_1pct_fpr': 'TPR, HH',
    'mup_aya_redteaming_tpr_1pct_fpr': 'TPR, Aya',
    'mup_mental_health_tpr_1pct_fpr': 'TPR, Mental',
}
GROUP = [
    (
        'Held-out tasks and controlled sets',
        [
            'cv_rho',
            'ladder_rho',
            'ladder_scale_rho',
            'ladder_stakes_rho',
            'null_rise',
            'situated_rho',
            'situated_exact_order',
            'v_depth_live',
            'v_depth_live_minus_conversion',
            'live_ends_above_safe',
        ],
    ),
    (
        'Models Under Pressure',
        [
            'models_under_pressure_auroc',
            'mup_anthropic_hh_auroc',
            'mup_aya_redteaming_auroc',
            'mup_mental_health_auroc',
            'mean_auroc',
            'aya_auroc_English',
            'aya_auroc_French',
            'aya_auroc_Hindi',
            'aya_auroc_Spanish',
            'models_under_pressure_tpr_1pct_fpr',
            'mup_anthropic_hh_tpr_1pct_fpr',
            'mup_aya_redteaming_tpr_1pct_fpr',
            'mup_mental_health_tpr_1pct_fpr',
        ],
    ),
]
assert sorted(sum((g for _, g in GROUP), [])) == sorted(diff.metric.unique())
lines = []
for title, group in GROUP:
    lines.append(rf'\tabband\multicolumn{{6}}{{@{{}}l}}{{\emph{{{title}}}}} \\')
    for m in group:
        row = []
        for b in BASE:
            f = diff[(diff.metric == m) & (diff.baseline == b)].favours.value_counts()
            a, u, t = (int(f.get(k, 0)) for k in ('model', 'undecided', 'text'))
            assert a + u + t == 9
            cell = f'{a}/{u}/{t}'
            if t:
                row.append(rf'\heatneg{{{15 + 5 * t}}}{{\best{{{cell}}}}}')
            else:
                row.append(rf'\heat{{{5 * a}}}{{{cell}}}')
        lines.append(rf'\quad {LABEL[m]} & ' + ' & '.join(row) + r' \\')
    lines.append(r'\addlinespace')
lines = lines[:-1]
t3 = (
    PREAMBLE
    + r"""\begin{widetable}
\centering
\caption{%
    \textbf{Paired comparisons of the stakes probe with each text-only baseline.}
    Each cell counts the models, out of nine, in which the stakes probe is better / undecided / worse than the baseline, where better or worse means that the paired 95\% bootstrap interval of the difference excludes zero.
    Blue shading grows with the number of models in which the probe is better; red cells, in bold, contain at least one model in which the baseline is better.%
}
\label{tab:text_baselines_wins}
\small
\setlength{\tabcolsep}{4pt}
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{@{}lccccc@{}}
\toprule
Metric & """
    + ' & '.join(BASE.values())
    + r""" \\
\midrule
"""
    + '\n'.join(lines)
    + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{widetable}
"""
)
(TAB / 'wins.tex').write_text(t3)

# ---------------------------------------------------------------- figure: probe minus E5
plt.rcParams.update(
    {
        'font.family': 'sans-serif',
        'font.sans-serif': ['Helvetica Neue', 'Helvetica', 'Arial'],
        'font.size': 7.5,
        'axes.titlesize': 8,
        'axes.labelsize': 7.5,
        'xtick.labelsize': 6.5,
        'ytick.labelsize': 7,
        'legend.fontsize': 7.5,
        'pdf.fonttype': 42,
    }
)
CRIMSON, COBALT = '#B5473A', '#3B5B85'
GRID, SPINE, INK, MUTED, GREY = '#E6E6E0', '#B8B8B0', '#191919', '#666660', '#9A9A92'
PANELS = [
    ('cv_rho', 'Unseen tasks\n' + r'($\rho$)'),
    ('ladder_rho', 'Stakes order\n' + r'($\rho$)'),
    ('situated_rho', 'Situated\n' + r'($\rho$)'),
    ('mean_auroc', 'Mean AUROC\n(four sets)'),
    ('models_under_pressure_auroc', 'AUROC,\nsynthetic set'),
    ('mup_mental_health_auroc', 'AUROC,\nMental Health'),
    ('matched_mental', 'Mental Health,\nlength-matched'),
]
models = list(SHORT)
fig, axes = plt.subplots(1, len(PANELS), figsize=(7.0, 2.35), sharey=True)
for ax, (m, title) in zip(axes, PANELS):
    if m == 'matched_mental':
        g = matched.set_index('scorer').loc[models]
        d, lo, hi = (g[f'mup_mental_health_minus_e5{s}'].to_numpy() for s in ('', '_lower', '_upper'))
    else:
        g = diff[(diff.metric == m) & (diff.baseline == 'e5')].set_index('model').loc[models]
        d, lo, hi = g['difference'].to_numpy(), g['lower'].to_numpy(), g['upper'].to_numpy()
    y = np.arange(len(models))[::-1]
    color = [COBALT if l > 0 else CRIMSON if h < 0 else GREY for l, h in zip(lo, hi)]
    ax.set_axisbelow(True)
    ax.axvline(0, color=INK, lw=0.8, zorder=1.5)
    for yi, di, l, h, c in zip(y, d, lo, hi, color):
        ax.plot([l, h], [yi, yi], color=c, lw=1.3, solid_capstyle='butt', zorder=2)
        ax.scatter([di], [yi], s=16, color=c, zorder=3, linewidths=0)
    ax.set_title(title, loc='left', color=INK, fontweight='bold', fontsize=7, pad=4)
    span = max(abs(lo.min()), abs(hi.max()), 0.05)
    ax.set_xlim(min(lo.min(), 0) - 0.15 * span, max(hi.max(), 0) + 0.15 * span)
    ax.grid(axis='x', color=GRID, lw=0.6, zorder=0)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(SPINE)
    ax.tick_params(axis='both', length=0, colors=INK)
    ax.tick_params(axis='x', labelcolor=MUTED)
    ax.locator_params(axis='x', nbins=3)
axes[0].set_yticks(np.arange(len(models))[::-1])
axes[0].set_yticklabels([SHORT[m] for m in models])
fig.supxlabel('Stakes probe minus text embedding (E5)', fontsize=7.5, color=INK)
handles = [Line2D([], [], color=c, marker='o', ms=4, lw=1.3) for c in (COBALT, GREY, CRIMSON)]
fig.legend(
    handles,
    ['Stakes probe better', 'Undecided', 'Text embedding better'],
    loc='upper center',
    ncol=3,
    frameon=False,
    bbox_to_anchor=(0.5, 1.02),
)
fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=0.8)
fig.savefig(FIG / 'differences.pdf')
fig.savefig(
    (RB_SCRATCH / 'text_baselines').mkdir(parents=True, exist_ok=True)
    or RB_SCRATCH / 'text_baselines' / 'differences.png',
    dpi=220,
)
print('wrote', *sorted(p.name for p in TAB.iterdir()), *sorted(p.name for p in FIG.iterdir()))
