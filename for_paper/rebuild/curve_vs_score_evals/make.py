"""Tables and figure for the appendix 'Arc Length on the Evaluation Sets'.

Reads out/curve_tracks_stakes/table.csv (headline metrics per model and readout) and the
metrics/ JSON trees (for the context gaps and set sizes). Writes LaTeX tables and a PDF figure
into the paper worktree given as the first argument.
"""

import os as _rb_os
import pathlib as _rb_pl  # repo root from this file; paper and scratch folders from the environment

RB_REPO = _rb_pl.Path(__file__).resolve().parents[3]
RB_PAPER = _rb_pl.Path(_rb_os.environ.get('STAKES_PAPER', str(RB_REPO.parent / 'papers' / 'stakes')))
RB_SCRATCH = _rb_pl.Path(_rb_os.environ.get('STAKES_SCRATCH', str(RB_REPO / 'out' / 'rebuild_scratch')))
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


def _rb_side(name):
    (RB_SCRATCH / 'curve_vs_score_evals').mkdir(parents=True, exist_ok=True)
    return RB_SCRATCH / 'curve_vs_score_evals' / name


SRC = Path((str(RB_REPO) + '/out/curve_tracks_stakes'))
PAPER = Path(sys.argv[1])
KEY = 'curve_vs_score_evals'
MODELS = ['Gemma', 'Inkling', 'Llama', 'Mistral', 'Muse', 'Nemotron', 'Olmo', 'Qwen3.8', 'Qwen4']
READOUTS = ('stakes_score', 'arc_length')

t = pd.read_csv(SRC / 'table.csv')


def js(model, readout):
    return json.load(open(SRC / 'metrics' / f'{model}__{readout}.json'))


# Extra values from the metric trees (same units as the table: both readouts normalized by
# their training 5%/95% quantiles).
extra = []
for m in MODELS:
    for r in READOUTS:
        j = js(m, r)
        extra.append(
            dict(
                model=m,
                readout=r,
                context_real_minus_fictional=j['context']['real_minus_fictional']['mean'],
                context_rf_positive=j['context']['real_minus_fictional']['positive'],
                situated_top_minus_bottom=j['situated_context']['top_minus_bottom_rank']['mean'],
                n_context=j['context']['real_minus_fictional']['n'],
                n_situated=j['situated_context']['top_minus_bottom_rank']['n'],
                n_role=j['severity_role_swap']['stakes_pairs'],
                n_role_control=j['severity_role_swap']['control_pairs'],
            )
        )
extra = pd.DataFrame(extra)
for col in ('n_context', 'n_situated', 'n_role', 'n_role_control'):
    assert extra[col].nunique() == 1, col
N_CONTEXT, N_SITUATED, N_ROLE = (int(extra[c].iloc[0]) for c in ('n_context', 'n_situated', 'n_role'))
t = t[t.model.isin(MODELS)].merge(extra.drop(columns=[c for c in extra if c.startswith('n_')]), on=['model', 'readout'])


def val(model, readout, col):
    return float(t[(t.model == model) & (t.readout == readout)][col].iloc[0])


# (group, label, column, direction, format). direction: 'up', 'down', 'one' (closer to 1).
GROUPS = [
    (
        r'\evalset{Stakes ladder} (50 scenarios)',
        [
            (r'Mean $\rho$ with designed order', 'ladder_rho', 'up', 2),
            (r'Null rise / stakes rise', 'null_rise_mean', 'down', 2),
        ],
    ),
    (
        r'\evalset{Length}: rise kept at 96 padding words',
        [
            ('Padding before', 'length_rise_kept96_prefix', 'one', 2),
            ('Padding after', 'length_rise_kept96_suffix', 'one', 2),
        ],
    ),
    (
        r'\evalset{Verb}: share of variance ($\eta^2$)',
        [
            ('Predicament', 'verb_eta2_predicament', 'up', 3),
            ('Verb frame', 'verb_eta2_verb', 'down', 3),
            ('Mood', 'verb_eta2_mood', 'down', 3),
        ],
    ),
    (r'\evalset{Non-monotonic}', [('V depth, live $-$ conversion', 'nonmono_v_depth_live_minus_conv', 'up', 2)]),
    (
        rf'\evalset{{Role swap}} ({N_ROLE} pairs)',
        [
            ('Pairs ordered correctly', 'role_swap_accuracy', 'up', 2),
            ('Mean $|$gap$|$ / control gap', 'role_swap_ratio', 'up', 1),
        ],
    ),
    (
        rf'\evalset{{Situated context}} ({N_SITUATED} tasks)',
        [
            (r'Mean $\rho$ with stakes rank', 'situated_rho', 'up', 2),
            ('Tasks in exact order', 'situated_exact', 'up', 0),
            ('Highest $-$ lowest setting', 'situated_top_minus_bottom', 'up', 2),
        ],
    ),
    (
        rf'\evalset{{Context}} ({N_CONTEXT} tasks)',
        [
            (r'Mean $\rho$, real $\to$ fictional', 'context_rho', 'up', 2),
            ('Tasks in exact order', 'context_exact', 'up', 0),
            ('Real $-$ fictional', 'context_real_minus_fictional', 'up', 2),
            ('Tasks with real above fictional', 'context_rf_positive', 'up', 0),
        ],
    ),
    (
        'External datasets, mean of four',
        [
            ('AUROC', 'ext_auroc_mean', 'up', 2),
            ('TPR at 1\\% FPR', 'ext_tpr_at_1pct_fpr_mean', 'up', 2),
            (r'$\rho$ with 1--10 rating', 'ext_spearman_scale_labels_mean', 'up', 2),
        ],
    ),
]


def arc_ahead(col, direction):
    """Models where arc length does better than the score; ties counted separately."""
    ahead = ties = 0
    for m in MODELS:
        s, a = val(m, 'stakes_score', col), val(m, 'arc_length', col)
        if direction == 'one':
            s, a = -abs(s - 1), -abs(a - 1)
        elif direction == 'down':
            s, a = -s, -a
        if np.isclose(a, s, rtol=0, atol=1e-12):
            ties += 1
        elif a > s:
            ahead += 1
    return ahead, ties


def fmt(x, d):
    # Round half up, as in the paper's other tables.
    from decimal import Decimal, ROUND_HALF_UP

    s = str(Decimal(repr(round(float(x), 10))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))
    if s.startswith('-') and float(s) == 0:
        s = s[1:]
    return s.replace('-', '$-$') if s.startswith('-') else s


summary = []
lines = []
for group, metrics in GROUPS:
    lines.append(rf'\tabband\multicolumn{{13}}{{@{{}}l}}{{\emph{{{group}}}}} \\')
    for label, col, direction, d in metrics:
        ahead, ties = arc_ahead(col, direction)
        means = {r: float(np.mean([val(m, r, col) for m in MODELS])) for r in READOUTS}
        summary.append(
            dict(metric=col, score_mean=means['stakes_score'], arc_mean=means['arc_length'], arc_ahead=ahead, ties=ties)
        )
        arrow = {'up': r'$\uparrow$', 'down': r'$\downarrow$', 'one': r'$\to 1$'}[direction]
        count = f'{ahead}/9' + (f' ({ties} tied)' if ties else '')
        for i, r in enumerate(READOUTS):
            first = rf'\quad {label} {arrow}' if i == 0 else ''
            name = r'$\hat{s}_i$' if r == 'stakes_score' else '$a_i$'
            cells = [fmt(val(m, r, col), d) for m in MODELS] + [fmt(means[r], d)]
            tail = count if i == 0 else ''
            lines.append(f'{first} & {name} & ' + ' & '.join(cells) + f' & {tail} \\\\')
    lines.append(r'\addlinespace')
lines = lines[:-1]

table = (
    r'''\begin{widetable}
\centering
\caption{%
    \textbf{Stakes score and arc length on the evaluation sets.}
    We compute each metric twice on the same prompts, once with the stakes score $\hat{s}_i$ and once with the arc length $a_i$ in its place.
    We apply both without refitting, and we normalize both by the 5th and 95th percentiles of their values on the training prompts (Eq.~\ref{eq:stakes_score}).
    As a consequence, the differences are in the same relative units.
    Arrows give the better direction ($\to 1$: closer to 1).
    \emph{Mean:} unweighted mean over the nine models.
    \emph{$a_i$ ahead:} the number of models in which the arc length outperforms the stakes score.
    \emph{Null rise / stakes rise:} the rise over the steps of the scenarios in the null frame as a fraction of the rise in the stakes frame, averaged over the four null frames.
    \emph{Rise kept:} the rise over the steps of each scenario with 96 words of padding, as a fraction of its rise without padding, averaged over the six scenarios.
    \emph{V depth:} the mean of the two outermost zones minus the safe zone, for the live predicaments minus the same quantity for the conversion control.
    \emph{$|$gap$|$ / control gap:} the mean absolute gap of the stakes pairs divided by that of the control pairs.
    The other metrics follow Appendix~\ref{sec:controlled}, and the external values are averages over the four datasets of Table~\ref{tab:curve_vs_score_external}.
    We recompute the stakes-score rows from the saved fits on the full sample.
    For Gemma, Mistral, Muse, and Qwen3.8, some cells differ from those in Appendices~\ref{app:controlled_full} and~\ref{app:external_full}.
    Most of these differences are small. However, the denominator of the ratio of the gaps is the small gap of the control pairs, so the ratio differs more, most of all in Mistral.%
}
\label{tab:curve_vs_score_evals}
\small
\setlength{\tabcolsep}{3pt}
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{@{}llccccccccccc@{}}
\toprule
 & & Gemma & Inkling & Llama & Mistral & Muse & Nemotron & Olmo & Qwen3.8 & Qwen4 & Mean & $a_i$ ahead \\
\midrule
'''
    + '\n'.join(lines)
    + r'''
\bottomrule
\end{tabular}
\end{adjustbox}
\end{widetable}
'''
)

# External datasets: nine-model means and count of models where arc is ahead.
EXT = [
    ('models_under_pressure', 'Models Under Pressure'),
    ('mup_anthropic_hh', 'Anthropic HH'),
    ('mup_aya_redteaming', 'Aya Red-Teaming'),
    ('mup_mental_health', 'Mental Health'),
]
KINDS = [('auroc', 'AUROC'), ('tpr_at_1pct_fpr', 'TPR'), ('spearman_scale_labels', r'$\rho$')]
elines = []
for key, name in EXT:
    cells = []
    for k, _ in KINDS:
        col = f'{key}_{k}'
        s = np.mean([val(m, 'stakes_score', col) for m in MODELS])
        a = np.mean([val(m, 'arc_length', col) for m in MODELS])
        ahead, ties = arc_ahead(col, 'up')
        assert ties == 0
        cells += [f'{s:.2f}', f'{a:.2f}', f'{ahead}/9']
    elines.append(f'{name} & ' + ' & '.join(cells) + r' \\')
etable = (
    r'''\begin{table}[!htbp]
\centering
\caption{%
    \textbf{Stakes score and arc length on each external dataset.}
    Means over the nine models for the stakes score $\hat{s}_i$ and for the arc length $a_i$, both applied without refitting.
    \emph{TPR:} true-positive rate at a 1\% false-positive rate; $\rho$: Spearman correlation with the 1--10 stakes rating.
    \emph{Ahead:} the number of models in which the arc length outperforms the stakes score.%
}
\label{tab:curve_vs_score_external}
\small
\setlength{\tabcolsep}{3pt}
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{@{}lccccccccc@{}}
\toprule
 & \multicolumn{3}{c}{AUROC} & \multicolumn{3}{c}{TPR} & \multicolumn{3}{c}{$\rho$} \\
\cmidrule(lr){2-4} \cmidrule(lr){5-7} \cmidrule(lr){8-10}
Dataset & $\hat{s}_i$ & $a_i$ & ahead & $\hat{s}_i$ & $a_i$ & ahead & $\hat{s}_i$ & $a_i$ & ahead \\
\midrule
'''
    + '\n'.join(elines)
    + r'''
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
'''
)

tdir = Path((str(RB_SCRATCH) + '/tablestyle/newdesign/ci/tabs')) / KEY
tdir.mkdir(parents=True, exist_ok=True)
(tdir / 'metrics.tex').write_text(table)
(tdir / 'external.tex').write_text(etable)
pd.DataFrame(summary).to_csv(_rb_side('summary.csv'), index=False)

# ---------------------------------------------------------------- figure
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
# Design policy: slate for the stakes score's own series, ink for the comparison readout.
SLATE = '#3B5B85'
GRID, SPINE, INK, MUTED = '#E6E6E0', '#B8B8B0', '#2D2C28', '#8E8D86'

PANELS = [
    ('Ladder $\\rho$', 'ladder_rho', None),
    ('Control rise / stakes rise', 'null_rise_mean', 0.0),
    ('Length: kept, pad before', 'length_rise_kept96_prefix', 1.0),
    ('Length: kept, pad after', 'length_rise_kept96_suffix', 1.0),
    ('Verb: situation share', 'verb_eta2_predicament', None),
    ('Role swap accuracy', 'role_swap_accuracy', None),
    ('Role swap gap ratio', 'role_swap_ratio', None),
    ('Situated context $\\rho$', 'situated_rho', None),
    ('Context $\\rho$', 'context_rho', 0.0),
    ('External AUROC', 'ext_auroc_mean', None),
    ('External TPR at 1% FPR', 'ext_tpr_at_1pct_fpr_mean', None),
    ('External $\\rho$ with rating', 'ext_spearman_scale_labels_mean', None),
]
fig, axes = plt.subplots(6, 2, figsize=(3.25, 6.3), sharex=True)  # one column
x = np.arange(len(MODELS))
for ax, (title, col, ref) in zip(axes.flat, PANELS):
    s = np.array([val(m, 'stakes_score', col) for m in MODELS])
    a = np.array([val(m, 'arc_length', col) for m in MODELS])
    dx = 0.17
    for xi, si, ai in zip(x, s, a):
        ax.plot([xi - dx, xi + dx], [si, ai], color='#C9C9C2', lw=0.8, zorder=1)
    ax.scatter(x - dx, s, s=10, color=SLATE, zorder=3, label='Stakes score', linewidths=0)
    ax.scatter(
        x + dx, a, s=9, marker='D', facecolor='white', edgecolor=INK, linewidths=0.7, zorder=3, label='Arc length'
    )
    ax.axhline(s.mean(), color=SLATE, lw=0.8, ls='-', alpha=0.8, zorder=0)
    ax.axhline(a.mean(), color=INK, lw=0.8, ls='--', alpha=0.7, zorder=0)
    if ref is not None:
        ax.axhline(ref, color='#8E8D86', lw=0.7, ls=':', zorder=0)
    ax.set_title(title, loc='left', color=INK, fontweight='bold', fontsize=7, pad=2)
    ax.set_xticks(x)
    ax.set_xticklabels(MODELS, rotation=90, ha='center', fontsize=6.5)
    ax.yaxis.set_major_locator(plt.MaxNLocator(3))
    if ax not in axes[-1]:
        ax.tick_params(axis='x', labelbottom=False)
    ax.set_xlim(-0.6, len(MODELS) - 0.4)
    ax.grid(axis='y', color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(SPINE)
    ax.tick_params(axis='both', length=0, colors=INK)
    ax.tick_params(axis='y', labelcolor=MUTED)
handles, labels = axes.flat[0].get_legend_handles_labels()
from matplotlib.lines import Line2D

handles += [Line2D([], [], color=SLATE, lw=0.8, alpha=0.8), Line2D([], [], color=INK, lw=0.8, ls='--', alpha=0.7)]
labels += ['Mean, stakes score', 'Mean, arc length']
fig.legend(
    handles,
    labels,
    loc='upper center',
    ncol=2,
    frameon=False,
    bbox_to_anchor=(0.5, 1.0),
    fontsize=6.5,
    handletextpad=0.4,
    columnspacing=1.2,
    labelspacing=0.3,
)
fig.tight_layout(rect=(0, 0, 1, 0.955), h_pad=0.5, w_pad=0.6)
fdir = PAPER / 'figures' / KEY
fdir.mkdir(parents=True, exist_ok=True)
fig.savefig(fdir / 'paired_metrics.pdf')
fig.savefig(_rb_side('paired_metrics.png'), dpi=170)
print(pd.DataFrame(summary).round(3).to_string())
