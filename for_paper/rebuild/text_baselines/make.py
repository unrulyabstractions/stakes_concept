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
    'e5_paper': 'E5, PCA',
}
EXTERNAL = ['models_under_pressure', 'mup_anthropic_hh', 'mup_aya_redteaming', 'mup_mental_health']
EXT_NAME = ['Main', 'HH', 'Aya', 'Mental']

metrics = pd.read_csv(SRC / 'metrics.csv')
diff = pd.read_csv(SRC / 'differences.csv')
matched = pd.read_csv(SRC / 'length_matched.csv')
assert list(metrics.scorer[:9]) == list(SHORT) and list(metrics.scorer[9:]) == list(BASE)
assert list(matched.scorer) == list(metrics.scorer)
assert len(diff) == 23 * 9 * 5

sys.path.insert(0, str(RB_REPO))
from for_paper.rebuild import latex_table as tex  # noqa: E402
from stakes_score import corpora  # noqa: E402

# Sizes of the evaluation sets that the captions name, from the corpora.
_ladder = {r['template_id']: r['template_metadata']['axis'] for r in corpora.build('severity_calibration_unambiguous')}
SIZES = dict(
    scenarios=len(_ladder),
    scale=sum(axis == 'scale' for axis in _ladder.values()),
    stakes=sum(axis == 'stakes' for axis in _ladder.values()),
    situated=len({r['task'] for r in corpora.build('situated_context')}),
    families=len({r['task'] for r in corpora.build('severity_nonmonotonic')}),
)
assert SIZES['scale'] + SIZES['stakes'] == SIZES['scenarios']


def sized(caption, *names):
    """`caption` with the fields `names` filled from SIZES."""
    return tex.fill(caption, {name: SIZES[name] for name in names})


PREAMBLE = r"""% Table styling falls back to \colorbox shading when defs.tex does not define it.
\providecolor{tabheat}{HTML}{3B5B85}
\providecolor{tabneg}{HTML}{B5473A}
\providecommand{\heat}[2]{{\setlength{\fboxsep}{1.2pt}\colorbox{tabheat!#1}{#2}}}
\providecommand{\heatneg}[2]{{\setlength{\fboxsep}{1.2pt}\colorbox{tabneg!#1}{#2}}}
\providecommand{\best}[1]{\textbf{#1}}
\providecommand{\tabband}{}
"""


def num(v, d=2):
    s = tex.half_up(v, d)
    if s.startswith('-'):
        return f'${s}$' if float(s) != 0 else f'{s[1:]}'
    return s


def stacked(name):
    """A column head with its last word on a second line; a single word stays as it is."""
    if ' ' not in name:
        return name
    first, last = name.rsplit(' ', 1)
    return rf'\begin{{tabular}}[b]{{@{{}}c@{{}}}}{first}\\{last}\end{{tabular}}'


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
    + sized(
        r"""\begin{table}[!htbp]
\centering
\caption{%
    \textbf{The stakes probe and text-only baselines on the held-out tasks and the evaluation sets.}
    Each text-only baseline is the same ordinal probe, fitted to features of the prompt text alone.
    \emph{Unseen:} the Spearman $\rho$ between the out-of-fold score and the stakes level, averaged over the five folds grouped by task.
    \emph{Order:} the order correlation $\rho$, which is the mean Spearman correlation between the score and the designed order over the @scenarios@ scenarios of the \evalset{Stakes ladder} set.
    \emph{Situated:} the mean $\rho$ between the score and the stakes rank of the setting, and the share of tasks in exact order, on \evalset{Situated context} (@situated@ tasks).
    \emph{Non-monotonic:} the V depth, which is the mean score in the two outermost zones minus the score in the safe zone when the measurement is posed as a live predicament, and the share of families in which both outer zones score above the safe zone (\emph{Ends}, @families@ families).
    \emph{Mean AUROC:} the mean over the four Models Under Pressure sets.
    Within each column, darker cells indicate better values, and bold marks the best value before rounding.%
}
\label{tab:text_baselines_summary}
\footnotesize
\setlength{\tabcolsep}{2pt}
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{@{}lccccccc@{}}
\toprule
 & Unseen & Order & \multicolumn{2}{c}{Situated} & \multicolumn{2}{c}{Non-monotonic} & Mean \\
\cmidrule(lr){4-5} \cmidrule(lr){6-7}
Scorer & $\rho$ & $\rho$ & $\rho$ & Exact & V depth & Ends & AUROC \\
\midrule
""",
        'scenarios',
        'situated',
        'families',
    )
    + body(cells, 8)
    + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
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
AUROC_COLS = 2 * len(EXTERNAL)  # the upper half of the table; the TPR columns are the lower half
upper = {s: c[:AUROC_COLS] for s, c in cells.items()}
lower = {s: c[AUROC_COLS:] for s, c in cells.items()}
t2 = (
    PREAMBLE
    + r"""\begin{table}[!htbp]
\centering
\caption{%
    \textbf{Stakes probe and text-only baselines on the Models Under Pressure sets.}
    \emph{All prompts:} the AUROC over every high- and low-stakes prompt.
    \emph{Length-matched:} the AUROC over pairs of a high-stakes and a low-stakes prompt whose word counts differ by at most 10\% ("""
    + ', '.join(f'{p:,}' for p in pairs[:3])
    + f', and {pairs[3]:,} pairs'
    + r""").
    \emph{TPR:} the true-positive rate at a 1\% false-positive rate, over all prompts.
    Main is the benchmark's synthetic test set, HH is Anthropic HH, Aya is Aya Red-Teaming, and Mental is Mental Health.
    Within each column, darker shading marks a better value, and the best value before rounding is in bold.%
}
\label{tab:text_baselines_external}
\footnotesize
\setlength{\tabcolsep}{1.5pt}
% Both halves sit in one box, so they share one scale; the narrow half is centered under the wide one.
\begin{adjustbox}{max width=\linewidth}
\vbox{\halign{\hfil#\hfil\cr
\begin{tabular}{@{}lcccccccc@{}}
\toprule
 & \multicolumn{4}{c}{AUROC, all prompts} & \multicolumn{4}{c}{AUROC, length-matched} \\
\cmidrule(lr){2-5} \cmidrule(lr){6-9}
Scorer & """
    + ' & '.join(EXT_NAME * 2)
    + r""" \\
\midrule
"""
    + body(upper, 9)
    + r"""
\bottomrule
\end{tabular}\cr
\noalign{\vskip 6pt}
\begin{tabular}{@{}lcccc@{}}
\toprule
 & \multicolumn{4}{c}{TPR at 1\% FPR} \\
\cmidrule(lr){2-5}
Scorer & """
    + ' & '.join(EXT_NAME)
    + r""" \\
\midrule
"""
    + body(lower, 5)
    + r"""
\bottomrule
\end{tabular}\cr}}
\end{adjustbox}
\end{table}
"""
)
(TAB / 'external.tex').write_text(t2)

# ---------------------------------------------------------------- table 3: paired comparisons
LABEL = {
    'cv_rho': r'Unseen tasks $\rho$',
    'ladder_rho': r'Order $\rho$',
    'ladder_scale_rho': r'Order $\rho$, scale axis',
    'ladder_stakes_rho': r'Order $\rho$, stakes axis',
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
    + sized(
        r"""\begin{table}[!htbp]
\centering
\caption{%
    \textbf{Paired comparisons of the stakes probe with each text-only baseline.}
    Each cell counts the models, out of nine, in which the stakes probe is better / undecided / worse than the baseline.
    Better or worse means that the paired 95\% bootstrap interval of the difference excludes zero.
    \emph{Scale axis, stakes axis:} the order correlation over the @scale@ scenarios of the \evalset{Stakes ladder} set whose slot changes how many people or units suffer a fixed harm, or over the other @stakes@ scenarios, whose slot changes what is at stake in other ways (Appendix~\ref{sec:dataset_controlled}).
    \emph{Null rise:} the rise of the score over the steps of a scenario in the null frame relative to its rise in the stakes frame (lower is better).
    \emph{V depth, live:} on the live prompts of the \evalset{Non-monotonic} set, the mean score in the two outermost zones minus the mean score in the safe zone.
    \emph{Ends above safe, live:} on the same prompts, the share of families in which both outermost zones score above the safe zone.
    \emph{Main}, \emph{HH}, \emph{Aya} and \emph{Mental} are the main synthetic set of Models Under Pressure, Anthropic HH, Aya Red-Teaming and Mental Health.
    Darker blue shading marks more models in which the probe is better.
    Red cells in bold contain at least one model in which the baseline is better.%
}
\label{tab:text_baselines_wins}
\footnotesize
\setlength{\tabcolsep}{2pt}
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{@{}lccccc@{}}
\toprule
Metric & """,
        'scale',
        'stakes',
    )
    + ' & '.join(stacked(name) for name in BASE.values())
    + r""" \\
\midrule
"""
    + '\n'.join(lines)
    + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
"""
)
(TAB / 'wins.tex').write_text(t3)

# ---------------------------------------------------------------- figure: probe minus E5
# One column of the two-column paper: two panels per row, the legend in the eighth slot.
sys.path.insert(0, str(RB_REPO))
from for_paper.design import theme as T  # noqa: E402

T.use()
BETTER, WORSE, UNDECIDED = T.ACCENT, T.LOSS, T.CONTEXT_DARK
PANELS = [
    ('cv_rho', r'Unseen tasks $\rho$'),
    ('ladder_rho', 'Order correlation'),
    ('situated_rho', r'Situated $\rho$'),
    ('mean_auroc', 'Mean AUROC, four sets'),
    ('models_under_pressure_auroc', 'AUROC, synthetic set'),
    ('mup_mental_health_auroc', 'AUROC, Mental Health'),
    ('matched_mental', 'Mental, matched'),
]
models = list(SHORT)
fig = T.figure('col', 4.6)
axes = fig.subplots(4, 2, sharey=True)
for ax, (m, title) in zip(axes.flat, PANELS):
    if m == 'matched_mental':
        g = matched.set_index('scorer').loc[models]
        d, lo, hi = (g[f'mup_mental_health_minus_e5{s}'].to_numpy() for s in ('', '_lower', '_upper'))
    else:
        g = diff[(diff.metric == m) & (diff.baseline == 'e5')].set_index('model').loc[models]
        d, lo, hi = g['difference'].to_numpy(), g['lower'].to_numpy(), g['upper'].to_numpy()
    y = np.arange(len(models))[::-1]
    color = [BETTER if l > 0 else WORSE if h < 0 else UNDECIDED for l, h in zip(lo, hi)]
    T.axes_style(ax, grid='x')
    ax.axvline(0, color=T.INK_2, lw=T.LW_AXIS, zorder=1.5)
    for yi, di, l, h, c in zip(y, d, lo, hi, color):
        ax.plot([l, h], [yi, yi], color=c, lw=1.1, solid_capstyle='butt', zorder=2)
        ax.plot([di], [yi], 'o', ms=3.2, color=c, zorder=3)
    ax.set_title(title, loc='left', fontsize=T.FS_LABEL, pad=3)
    span = max(abs(lo.min()), abs(hi.max()), 0.05)
    ax.set_xlim(min(lo.min(), 0) - 0.15 * span, max(hi.max(), 0) + 0.15 * span)
    ax.set_ylim(-0.6, len(models) - 0.4)
    ax.locator_params(axis='x', nbins=3)
    ax.set_yticks(y)
    ax.set_yticklabels(models_short := [SHORT[mm] for mm in models])
    ax.tick_params(axis='y', labelcolor=T.INK_2)
key = axes.flat[-1]
key.axis('off')
handles = [Line2D([], [], color=c, marker='o', ms=3.2, lw=1.1) for c in (BETTER, UNDECIDED, WORSE)]
key.legend(
    handles,
    ['Stakes probe better', 'Undecided', 'E5 better'],
    loc='center left',
    frameon=False,
    handlelength=1.6,
    title='Stakes probe minus E5',
    title_fontproperties={'size': T.FS_NOTE, 'weight': 'bold'},
    alignment='left',
)
T.save(fig, str(FIG / 'differences'), png_dir=str(RB_SCRATCH / 'text_baselines'), expect_width=T.COL)
print('wrote', *sorted(p.name for p in TAB.iterdir()), *sorted(p.name for p in FIG.iterdir()))
