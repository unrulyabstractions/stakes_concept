"""Tables and figures for the appendix 'The Shape of the Stakes Curve'.

Reads only the reviewed outputs under out/curve_dimension/ (fictional_decomposition/,
score_dimension/, full_space_curve/). Writes LaTeX tables and PDF figures into the paper
worktree given as the first argument, and PNG previews next to this script.
"""

import os as _rb_os
import pathlib as _rb_pl  # repo root from this file; paper and scratch folders from the environment

RB_REPO = _rb_pl.Path(__file__).resolve().parents[3]
RB_PAPER = _rb_pl.Path(_rb_os.environ.get('STAKES_PAPER', str(RB_REPO.parent / 'papers' / 'stakes')))
RB_SCRATCH = _rb_pl.Path(_rb_os.environ.get('STAKES_SCRATCH', str(RB_REPO / 'out' / 'rebuild_scratch')))
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

SRC = Path((str(RB_REPO) + '/out/curve_dimension'))
PAPER = Path(sys.argv[1])
HERE = RB_SCRATCH / 'curve_geometry'  # previews and summary CSVs
HERE.mkdir(parents=True, exist_ok=True)
KEY = 'curve_geometry'
TDIR = PAPER / 'tables' / KEY
FDIR = PAPER / 'figures' / KEY
TDIR.mkdir(parents=True, exist_ok=True)
FDIR.mkdir(parents=True, exist_ok=True)
MODELS = ['Gemma', 'Inkling', 'Llama', 'Mistral', 'Muse', 'Nemotron', 'Olmo', 'Qwen3.8', 'Qwen4']
VARIANT = 'level_register__principal'  # the primary full-space curve

# ---------------------------------------------------------------- sources
REV = pd.read_csv(SRC / 'score_dimension/review/review_table.csv', index_col=0)  # readouts, geometry
FD = pd.read_csv(SRC / 'fictional_decomposition/summary.csv', index_col=0)  # Euclidean arc rho
RC = pd.read_csv(SRC / 'fictional_decomposition/review/recheck.csv', index_col=0)  # shift decomposition
STEPS = pd.read_csv(SRC / 'full_space_curve/review/table_context_steps.csv')  # pairwise steps
A = pd.read_csv(SRC / 'score_dimension/table_a_beta_spectrum.csv', index_col=0)
HO = pd.read_csv(SRC / 'score_dimension/table_b_heldout_spearman.csv')
CR = pd.read_csv(SRC / 'score_dimension/table_b_eval_context_rho.csv')
ID = pd.read_csv(SRC / 'score_dimension/table_c_intrinsic_dimension.csv', index_col=0)
GEO = pd.read_csv(SRC / 'full_space_curve/table_geometry.csv')
GEO = GEO[GEO.variant == VARIANT].set_index('model')
POL = pd.read_csv(SRC / 'full_space_curve/table_polygon.csv', index_col=0)
CTX = pd.read_csv(SRC / 'full_space_curve/table_context_rho_primary.csv', index_col=0)
EV = pd.read_csv(SRC / 'full_space_curve/table_evals.csv')
EV = EV[EV.variant == VARIANT]
EVM = pd.read_csv(SRC / 'full_space_curve/table_evals_mean.csv')
EVM = EVM[EVM.variant == VARIANT].set_index('readout')

# Consistency checks between the reviewed sources (they were computed by different scripts).
for m in MODELS:
    assert abs(float(REV.loc['rho | eta (full probe)', m]) - CTX.loc[m, 'stakes_score']) < 1e-9, m
    assert abs(float(REV.loc['rho | arc length', m]) - CTX.loc[m, 'bcpc_arc']) < 1e-9, m
    assert abs(RC.loc[m, 'rho_arc_w'] - CTX.loc[m, 'bcpc_arc']) < 1e-9, m
    assert abs(FD.loc[m, 'rho_arc_euclid'] - CTX.loc[m, 'bcpc_cubic_euclid6']) < 1e-9, m
    assert (
        abs(
            float(EV[(EV.model == m) & (EV.readout == 'arc_full_whitened')].context_rho.iloc[0])
            - CTX.loc[m, 'arc_full_whitened']
        )
        < 1e-9
    ), m
    assert GEO.loc[m, 'sel_degree'] == 3, m


def fmt(x, d=2, sign=False):
    s = str(Decimal(repr(round(float(x), 10))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))
    if s.startswith('-') and float(s) == 0:
        s = s[1:]
    if sign and not s.startswith('-') and float(s) != 0:
        s = '+' + s
    return s.replace('-', '$-$') if s.startswith('-') else s


def shade(v, d=2):
    """Signed shading for a correlation or cosine: slate for positive, tabneg for negative."""
    pct = int(round(45 * min(abs(float(v)), 1.0)))
    if float(v) < 0:
        return rf'\heatneg{{{pct}}}{{{fmt(v, d)}}}'
    return rf'\heat{{{pct}}}{{{fmt(v, d)}}}'


def row(label, vals, cell):
    vals = list(vals)
    return rf'\quad {label} & ' + ' & '.join(cell(v) for v in vals) + ' & ' + cell(np.mean(vals)) + r' \\'


def band(text, ncol=11):
    return rf'\tabband\multicolumn{{{ncol}}}{{@{{}}l}}{{\emph{{{text}}}}} \\'


HEAD = ' & ' + ' & '.join(MODELS) + r' & Mean \\'


def widetable(caption, label, body, cols='@{}lcccccccccc@{}', head=HEAD):
    return (
        r'''\begin{widetable}
\centering
\caption{%
'''
        + caption
        + r'''%
}
\label{'''
        + label
        + r'''}
\small
\setlength{\tabcolsep}{3pt}
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{'''
        + cols
        + r'''}
\toprule
'''
        + head
        + r'''
\midrule
'''
        + '\n'.join(body)
        + r'''
\bottomrule
\end{tabular}
\end{adjustbox}
\end{widetable}
'''
    )


def rv(name):
    return [float(REV.loc[name, m]) for m in MODELS]


# ---------------------------------------------------------------- Table 1: Context readouts
def steps(readout, col):
    s = STEPS[STEPS.readout == readout].set_index('model')
    return [s.loc[m, col] * 20 for m in MODELS]


cnt = lambda v: fmt(v, 1) if abs(v - round(v)) > 1e-9 else str(int(round(v)))
t1 = [
    band(r'Within-task $\rho$, real $>$ simulated $>$ fictional'),
    row(r'Stakes score $\hat{s}_i$', rv('rho | eta (full probe)'), shade),
    row(r'$\eta_i$ restricted to the BCPC span', rv('rho | eta restricted to BCPC span'), shade),
    row('BCPC1 score', rv('rho | BCPC1 score'), shade),
    row(r'Chord projection, BCPC coordinates', rv('rho | chord projection (BCPC, raw)'), shade),
    row(r'Chord projection, whitened metric', rv('rho | chord projection (whitened metric)'), shade),
    row(r'Arc length $a_i$, whitened metric', rv('rho | arc length'), shade),
    row(r'Arc length, Euclidean metric', [FD.loc[m, 'rho_arc_euclid'] for m in MODELS], shade),
    r'\addlinespace',
    band(r'Tasks in which the higher-stakes framing reads higher (of 20)'),
]
for lab, col in (
    ('real $>$ simulated', 'real_gt_sim'),
    ('simulated $>$ fictional', 'sim_gt_fic'),
    ('real $>$ fictional', 'real_gt_fic'),
):
    t1.append(row(rf'$\hat{{s}}_i$, {lab}', steps('stakes score (probe)', col), cnt))
    t1.append(row(rf'$a_i$, {lab}', steps('BCPC arc (paper)', col), cnt))
t1 += [
    r'\addlinespace',
    band('Where the shift sits on the curve'),
    row(r'Cosine of mean shift with local tangent', rv('mean shift: cos with local tangent (whitened)'), shade),
    row(
        r'Arc-length percentile of real prompts',
        [100 * v for v in rv('real arc percentile in training (median)')],
        lambda v: fmt(v, 0),
    ),
]
(TDIR / 'context.tex').write_text(
    widetable(
        r'''    \textbf{Straight readouts and the arc length on the \evalset{Context} set.}
    Every readout is applied to the same 20 tasks without refitting.
    \emph{Within-task $\rho$:} mean Spearman $\rho$ between the readout and the order real, simulated, fictional.
    \emph{$\eta_i$ restricted to the BCPC span:} the stakes probe's weights projected onto BCPC1--6.
    \emph{Chord projection:} position along the straight line from the \lvl{very\_low} to the \lvl{catastrophic} centroid.
    \emph{Tasks:} a task counts when the higher-stakes framing reads strictly higher; chance is about 10.
    \emph{Cosine:} between the mean real-minus-fictional shift and the mean local tangent at the fictional prompts' closest points, in the whitened metric.
    \emph{Percentile:} median over the 20 real prompts of the share of training prompts with a smaller arc length.
    Shading: slate for positive and red for negative values, darker for larger magnitude.''',
        'tab:curve_geometry_context',
        t1,
    )
)

# ---------------------------------------------------------------- Table 2: shift decomposition
t2 = [
    band('Share of the shift outside the BCPC span (median over pairs)'),
    row('Real $-$ fictional', [RC.loc[m, 'fict_frac_out'] for m in MODELS], fmt),
    row('Adjacent stakes levels', [RC.loc[m, 'stakes_single_frac_out'] for m in MODELS], fmt),
    row('Filler $-$ filler', [RC.loc[m, 'filler_frac_out'] for m in MODELS], fmt),
    r'\addlinespace',
    band('Share of the in-span shift along the local tangent (median over pairs)'),
    row('Real $-$ fictional', [RC.loc[m, 'fict_tan_in'] for m in MODELS], fmt),
    row('Adjacent stakes levels', [RC.loc[m, 'stakes_single_tan_in'] for m in MODELS], fmt),
    row('Filler $-$ filler', [RC.loc[m, 'filler_tan_in'] for m in MODELS], fmt),
    r'\addlinespace',
    band('Share of the task-averaged in-span shift along the local tangent'),
    row('Real $-$ fictional, mean of 20 tasks', [RC.loc[m, 'fict_systematic_tan_in'] for m in MODELS], fmt),
    r'\quad Adjacent stakes levels, mean of 20 pairs & '
    + ' & '.join(fmt(RC.loc[m, 'stakes_systematic20_tan_in_median']) for m in MODELS)
    + ' & '
    + fmt(np.mean([RC.loc[m, 'stakes_systematic20_tan_in_median'] for m in MODELS]))
    + r' \\[-1.5pt]',
    r' & '
    + ' & '.join(
        rf"{{\scriptsize [{fmt(RC.loc[m, 'stakes_systematic20_tan_in_q05'])}, {fmt(RC.loc[m, 'stakes_systematic20_tan_in_q95'])}]}}"
        for m in MODELS
    )
    + r' & \\[1.5pt]',
    r'\addlinespace',
    band('Median length of the shift (deflated units)'),
    row('Real $-$ fictional', [RC.loc[m, 'fict_median_norm'] for m in MODELS], lambda v: fmt(v, 1)),
    row('Adjacent stakes levels', [RC.loc[m, 'stakes_single_median_norm'] for m in MODELS], lambda v: fmt(v, 1)),
]
(TDIR / 'shift.tex').write_text(
    widetable(
        r'''    \textbf{Where the real-minus-fictional shift points, against single-prompt stakes shifts.}
    \emph{Real $-$ fictional:} the 20 \evalset{Context} tasks, one pair each.
    \emph{Adjacent stakes levels:} pairs of single training prompts one level apart in the same template and register (3,480 pairs per model).
    \emph{Filler $-$ filler:} pairs of neutral filler clauses within a \evalset{Context} task.
    \emph{Along the local tangent:} squared component along the curve's unit tangent at the pair's midpoint, over the squared length of the shift inside BCPC1--6; an isotropic shift gives $1/6 \approx 0.17$.
    \emph{Task-averaged:} the same share for the mean shift; for stakes pairs, the median over 200 draws of 20 pairs with the 5th and 95th percentiles in brackets.''',
        'tab:curve_geometry_shift',
        t2,
    )
)


# ---------------------------------------------------------------- Table 3: dimension
def ho(fam, k, frame=HO):
    r = frame[(frame.family == fam) & (frame.k.astype(str) == str(k))].iloc[0]
    return [float(r[m]) for m in MODELS]


heat_rho = lambda v: rf'\heat{{{int(round(45 * max(0.0, min(1.0, (float(v) - 0.5) / 0.45))))}}}{{{fmt(v)}}}'
t3 = [
    band('Deflated training activations'),
    row('Rank', [A.loc[m, 'rank'] for m in MODELS], lambda v: fmt(v, 0)),
    row('Participation ratio of task means', [ID.loc[m, 'taskmean_pr'] for m in MODELS], lambda v: fmt(v, 1)),
    row('TwoNN dimension of task means', [ID.loc[m, 'taskmean_twonn'] for m in MODELS], lambda v: fmt(v, 1)),
    row('Share of task-mean variance between levels', [ID.loc[m, 'taskmean_between_level_share'] for m in MODELS], fmt),
    r'\addlinespace',
    band(r'What the stakes score reads'),
    row(r'Participation ratio of $\eta_i$ variance', [A.loc[m, 'pr_beta_etavar'] for m in MODELS], lambda v: fmt(v, 1)),
    row(r'Share of $\eta_i$ variance on the top 3 principal axes', [A.loc[m, 'etavar_top3'] for m in MODELS], fmt),
    row(r'Share of $\eta_i$ variance on the top 6 principal axes', [A.loc[m, 'etavar_top6'] for m in MODELS], fmt),
    row(r'$R^2$ of $\eta_i$ on BCPC1--6', [A.loc[m, 'eta_R2_bcpc'] for m in MODELS], fmt),
    row(
        r'Share of $\boldsymbol{\beta}$ energy inside the BCPC span',
        [A.loc[m, 'beta_energy_in_bcpc'] for m in MODELS],
        fmt,
    ),
    r'\addlinespace',
    band('Class centroids'),
    row('Participation ratio of the 7 centroids', [ID.loc[m, 'centroid_pr'] for m in MODELS], lambda v: fmt(v, 1)),
    row('Share of centroid variance on BCPC1', [ID.loc[m, 'centroid_pc1'] for m in MODELS], fmt),
    r'\addlinespace',
    band(r'Probe refit on $k$ axes: held-out $\rho$ with level'),
    row('BCPC1', ho('bcpc', 1), heat_rho),
    row('BCPC1--2', ho('bcpc', 2), heat_rho),
    row('BCPC1--6', ho('bcpc', 6), heat_rho),
    row('6 random axes', ho('random', 6), heat_rho),
    row('All axes (stakes probe)', ho('bcpc', 'all'), heat_rho),
    r'\addlinespace',
    band(r'Probe refit on $k$ axes: \evalset{Context} $\rho$'),
    row('BCPC1--2', ho('bcpc', 2, CR), shade),
    row('All axes (stakes probe)', ho('bcpc', 'all', CR), shade),
]
for m in MODELS:  # the full-rank refit is the stakes probe
    assert abs(float(CR[(CR.family == 'bcpc') & (CR.k == 'all')][m].iloc[0]) - CTX.loc[m, 'stakes_score']) < 1e-9
(TDIR / 'dimension.tex').write_text(
    widetable(
        r'''    \textbf{Dimension of the stakes signal.}
    \emph{Participation ratio:} $(\sum_j \lambda_j)^2 / \sum_j \lambda_j^2$ over the eigenvalues $\lambda_j$ of a covariance.
    \emph{TwoNN:} the two-nearest-neighbour estimate of intrinsic dimension.
    \emph{$\eta_i$ variance:} the variance of $\eta_i$ over the training prompts, split over the eigenaxes of the deflated covariance.
    \emph{$\boldsymbol{\beta}$ energy:} the squared norm of the probe's weights that lies inside BCPC1--6.
    \emph{Probe refit:} the ordinal probe refit on the first $k$ axes with the saved $\lambda$; held-out values use five task-grouped folds, with axes fitted on the training folds.
    Shading in the held-out rows grows from 0.5 to 0.95; in the \evalset{Context} rows it follows Table~\ref{tab:curve_geometry_context}.''',
        'tab:curve_geometry_dimension',
        t3,
    )
)

# ---------------------------------------------------------------- Table 4: curve shape
GALL = pd.read_csv(SRC / 'full_space_curve/table_geometry.csv')
SB = GALL[GALL.variant == 'score_bins__principal'].set_index('model')
N_DEG3 = int((GALL.sel_degree == 3).sum())
N_FITS = len(GALL)
turn_raw = rv('turning deg [0,1] raw BCPC')
turn_w = rv('turning deg [0,1] whitened')
lines = []
cols4 = []
for i, m in enumerate(MODELS):
    c = [
        turn_raw[i],
        turn_w[i],
        GEO.loc[m, 'full_turning_deg'],
        GEO.loc[m, 'bcpc_len_over_chord'],
        GEO.loc[m, 'null_line_bcpc_lc_q95'],
        GEO.loc[m, 'full_len_over_chord'],
        GEO.loc[m, 'null_line_full_lc_q95'],
        POL.loc[m, 'xfit_turn_at_L'],
        POL.loc[m, 'xfit_turn_at_H'],
        100 * GEO.loc[m, 'span_tangent_energy_in_bcpc'],
        100 * SB.loc[m, 'span_tangent_energy_in_bcpc'],
    ]
    assert c[3] > c[4] and c[5] > c[6], m
    cols4.append(c)
cols4 = np.array(cols4, float)
fmts4 = [lambda v: fmt(v, 0)] * 3 + [fmt] * 4 + [lambda v: fmt(v, 0)] * 4
for m, c in zip(MODELS, cols4):
    lines.append(f'{m} & ' + ' & '.join(f(v) for f, v in zip(fmts4, c)) + r' \\')
lines.append(r'\midrule')
lines.append('Mean & ' + ' & '.join(f(v) for f, v in zip(fmts4, cols4.mean(0))) + r' \\')
head4 = (
    r' & \multicolumn{3}{c}{Turning (degrees)} & \multicolumn{4}{c}{Length / chord} & '
    r'\multicolumn{2}{c}{Polygon turn} & \multicolumn{2}{c}{Tangent in span (\%)} \\' + '\n'
    r'\cmidrule(lr){2-4} \cmidrule(lr){5-8} \cmidrule(lr){9-10} \cmidrule(lr){11-12}' + '\n'
    r'Model & BCPC & BCPC, wh. & Full & BCPC & null & Full & null & at \lvl{low} & at \lvl{high} & Levels & Score bins \\'
)
cap4 = (
    r'''    \textbf{Shape of the stakes curve between \lvl{very\_low} and \lvl{catastrophic}.}
    \emph{BCPC:} the paper's cubic in BCPC1--6, in plain coordinates or in the whitened metric (wh.).
    \emph{Full:} the curve fitted in the full deflated space through the means of each level and register.
    \emph{Turning:} total change in tangent direction along the curve.
    \emph{Length / chord:} curve length over the straight distance between its ends; \emph{null:} 95th percentile of the same value over 30 task resamples in which every anchor is moved onto a straight line.
    \emph{Polygon turn:} angle between successive steps of the seven level means in the full space, cross-fitted on two halves of the tasks; it is largest at \lvl{low} and smallest at \lvl{high} in every model.
    \emph{Tangent in span:} share of the full-space curve's squared tangent that lies in BCPC1--6, for level anchors and for anchors at 49 quantile bins of the stakes score that ignore the labels.
    Held-out tasks select degree 3 in '''
    + f'{N_DEG3} of {N_FITS}'
    + r''' fits over the three anchor schemes and two fitting methods.'''
)
(TDIR / 'shape.tex').write_text(
    widetable(cap4, 'tab:curve_geometry_shape', lines, cols='@{}lccccccccccc@{}', head=head4)
)

# ---------------------------------------------------------------- Table 5: full-space readouts
READ = [
    ('stakes_score', r'Stakes score $\hat{s}_i$'),
    ('bcpc_arc', 'BCPC cubic (paper)'),
    ('bcpc_cubic_whitened_full', 'BCPC cubic, full metric'),
    ('arc_full_euclid', 'Full curve, Euclidean'),
    ('arc_full_whitened', 'Full curve, full metric'),
    ('full_curve_in_bcpc_whitened6', 'Full curve in BCPC'),
    ('line_full_whitened', 'Straight line'),
]
for m in MODELS:  # the straight line reads the same in both metrics
    e = EV[EV.model == m].set_index('readout')
    assert abs(e.loc['line_full_whitened', 'context_rho'] - e.loc['line_full_euclid', 'context_rho']) < 1e-12
t5 = []
for k, lab in READ:
    r = EVM.loc[k]
    v = [CTX.loc[m, k] for m in MODELS]
    assert abs(np.mean(v) - r.context_rho) < 1e-9
    t5.append(
        f'{lab} & '
        + ' & '.join(shade(x) for x in v)
        + ' & '
        + shade(r.context_rho)
        + ' & '
        + fmt(r.ladder_rho)
        + ' & '
        + fmt(r.ext_auroc_mean)
        + r' \\'
    )
head5 = (
    r' & \multicolumn{10}{c}{\evalset{Context} $\rho$} & Ladder $\rho$ & AUROC \\' + '\n'
    r'\cmidrule(lr){2-11} \cmidrule(lr){12-12} \cmidrule(lr){13-13}' + '\n'
    r'Readout & ' + ' & '.join(MODELS) + r' & Mean & Mean & Mean \\'
)
cap5 = r'''    \textbf{Readouts of the full-space curve.}
    \emph{Context $\rho$:} mean within-task Spearman $\rho$ on the \evalset{Context} set, shaded as in Table~\ref{tab:curve_geometry_context}.
    \emph{Ladder $\rho$:} mean over the 50 ladders of the stakes frame.
    \emph{AUROC:} mean over the four external datasets.
    \emph{BCPC cubic (paper):} the arc length $a_i$ of the paper, in the whitened metric of BCPC1--6.
    \emph{Full curve:} the curve fitted in the full deflated space.
    \emph{Full metric:} the whitened metric built in the full deflated space.
    \emph{In BCPC:} the full curve projected onto BCPC1--6 and read in the paper's whitened metric.
    \emph{Straight line:} the degree-one fit through the same anchors, which reads the same in both metrics.
    Figure~\ref{fig:curve_geometry_readouts} shows the ladder and AUROC of every model.'''
(TDIR / 'readouts.tex').write_text(
    widetable(cap5, 'tab:curve_geometry_readouts', t5, cols='@{}lcccccccccccc@{}', head=head5)
)

# ---------------------------------------------------------------- figures: style
plt.rcParams.update(
    {
        'font.family': 'sans-serif',
        'font.sans-serif': ['Helvetica Neue', 'Helvetica', 'Arial'],
        'font.size': 7.5,
        'axes.titlesize': 8,
        'axes.labelsize': 7,
        'xtick.labelsize': 6.5,
        'ytick.labelsize': 6.5,
        'legend.fontsize': 7,
        'pdf.fonttype': 42,
    }
)
SLATE, NEG, INK, GREY = '#3B5B85', '#B5473A', '#2D2C28', '#8E8D86'
GRID, SPINE, BAND = '#E6E6E0', '#B8B8B0', '#EFEBE3'
RAMP = ['#DACEB9', '#D6AF73', '#D98722', '#CF5536', '#B2293F', '#7A263F', '#36131E']


def tint(hex_, a):
    c = np.array(matplotlib.colors.to_rgb(hex_))
    return tuple(1 - a * (1 - c))


def clean(ax, grid='y'):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.spines['left'].set_color(SPINE)
    ax.spines['bottom'].set_color(SPINE)
    ax.tick_params(length=0, colors=INK)
    ax.tick_params(axis='y', labelcolor=GREY)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(FDIR / f'{name}.pdf', bbox_inches='tight', pad_inches=0.02)
    fig.savefig(HERE / f'{name}.png', bbox_inches='tight', pad_inches=0.02, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- Figure 1: Context readouts
reads = [
    ('rho | eta (full probe)', 'Stakes score', INK, None),
    ('rho | eta restricted to BCPC span', 'Probe score within class-mean axes', SLATE, None),
    ('rho | BCPC1 score', 'Class-mean axis 1', tint(SLATE, 0.7), None),
    ('rho | chord projection (BCPC, raw)', 'Straight line from very low to catastrophic', tint(SLATE, 0.45), None),
    ('rho | chord projection (whitened metric)', 'The same, variance-scaled', tint(SLATE, 0.25), None),
    ('rho | arc length', 'Arc length', GREY, None),
]
fig, axs = plt.subplots(1, 2, figsize=(6.75, 2.55), gridspec_kw=dict(width_ratios=[2.35, 1]))
ax = axs[0]
names = MODELS + ['Mean']
xb = np.arange(len(names))
wd = 0.135
for i, (k, lab, col, _) in enumerate(reads):
    v = [float(REV.loc[k, m]) for m in MODELS]
    v = v + [float(np.mean(v))]
    ax.bar(xb + (i - 2.5) * wd, v, wd, color=col, label=lab, edgecolor='white', linewidth=0.3)
ax.axhline(0, color=INK, lw=0.6)
ax.axvspan(len(MODELS) - 0.5, len(MODELS) + 0.5, color=BAND, zorder=0)
ax.set_xticks(xb, names, rotation=35, ha='right', rotation_mode='anchor')
ax.set_xlim(-0.55, len(names) - 0.45)
ax.set_ylabel(r'Context order ($\rho$)')
ax.set_title('Straight readouts keep the effect; arc length loses it', loc='left', fontweight='bold', color=INK)
clean(ax)
ax.legend(
    loc='upper center',
    bbox_to_anchor=(0.5, -0.27),
    ncol=2,
    frameon=False,
    handlelength=1.0,
    columnspacing=1.2,
    handletextpad=0.4,
)
ax = axs[1]
x = np.array(rv('mean shift: cos with local tangent (whitened)'))
y = np.array(rv('rho | arc length'))
ax.axhline(0, color=SPINE, lw=0.6)
ax.axvline(0, color=SPINE, lw=0.6)
ax.scatter(x, y, s=16, color=INK, zorder=3, linewidths=0)
off = {'Inkling': (-3, 3), 'Muse': (-3, -8), 'Nemotron': (3, -7), 'Qwen3.8': (3, 2), 'Llama': (3, 2), 'Olmo': (3, -8)}
for m, xi, yi in zip(MODELS, x, y):
    dx, dy = off.get(m, (3, 2))
    ax.annotate(
        m,
        (xi, yi),
        fontsize=6.5,
        color=INK,
        xytext=(dx, dy),
        textcoords='offset points',
        ha='right' if dx < 0 else 'left',
    )
ax.set_xlabel('cosine of mean shift with local tangent')
ax.set_ylabel(r'Arc length: context order ($\rho$)')
ax.set_title('Arc length follows the local tangent', loc='left', fontweight='bold', color=INK)
ax.set_xlim(-0.55, 0.75)
clean(ax, grid='both')
fig.tight_layout(w_pad=1.5)
save(fig, 'context_readouts')

# ---------------------------------------------------------------- Figure 2: curve geometry with arrows
fig, axs = plt.subplots(3, 3, figsize=(6.75, 6.9))
for ax, m in zip(axs.flat, MODELS):
    z = np.load(SRC / 'score_dimension/review/geom' / f'{m}.npz')
    C = z['cent']
    e1 = (C[6] - C[0]) / np.linalg.norm(C[6] - C[0])
    dev = z['curve'] - C[0]
    dev = dev - np.outer(dev @ e1, e1)
    e2 = np.linalg.svd(dev - dev.mean(0), full_matrices=False)[2][0]
    P = lambda Y: np.column_stack([(Y - C[0]) @ e1, (Y - C[0]) @ e2])
    cv = P(z['curve'])
    # Orient the bend upward in every panel so the panels read alike (a reflection of the view only).
    flip = -1.0 if np.mean(P(C)[1:6, 1]) < 0 else 1.0
    Q = lambda Y: P(Y) * np.array([1.0, flip])
    cv = Q(z['curve'])
    ax.plot(cv[:, 0], cv[:, 1], '-', color=INK, lw=1.1, zorder=2)
    pf, pr = Q(z['fict']), Q(z['real'])
    up = z['arc_r'] > z['arc_f']
    for a, b, u in zip(pf, pr, up):
        ax.annotate(
            '',
            b,
            a,
            arrowprops=dict(
                arrowstyle='-|>', color=SLATE if u else NEG, lw=0.7, mutation_scale=5, shrinkA=0, shrinkB=0
            ),
            zorder=3,
        )
    ax.scatter(pf[:, 0], pf[:, 1], s=6, facecolor='white', edgecolor=GREY, linewidths=0.6, zorder=4)
    cc = Q(C)
    ax.scatter(cc[:, 0], cc[:, 1], s=26, c=RAMP, edgecolors=INK, linewidths=0.5, zorder=5)
    arc_rho = float(REV.loc['rho | arc length', m])
    chord_rho = float(REV.loc['rho | chord projection (whitened metric)', m])
    ax.set_title(m, fontweight='bold', color=INK, pad=3)
    ax.text(
        0.02,
        0.03,
        rf'Arc length $\rho$ {fmt(arc_rho, 2, True)}, straight line $\rho$ {fmt(chord_rho, 2, True)}'
        + '\n'
        + f'Curve turns {fmt(float(REV.loc["turning deg [0,1] whitened", m]), 0)}\u00b0, '
        + f'{int(up.sum())} of 20 rise',
        transform=ax.transAxes,
        fontsize=6.5,
        color=GREY,
        va='bottom',
        ha='left',
        bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, pad=0.5),
    )
    ax.set_aspect('equal', adjustable='datalim')
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(SPINE)
        s.set_linewidth(0.6)
    assert int(up.sum()) == int(REV.loc['pos20 | arc length', m]), m
for ax in axs[-1]:
    ax.set_xlabel('Along the very-low-to-catastrophic line')
for ax in axs[:, 0]:
    ax.set_ylabel('Distance off that line')
handles = [
    Line2D([], [], color=INK, lw=1.1, label='Fitted curve'),
    Line2D(
        [],
        [],
        ls='none',
        marker='o',
        mfc=RAMP[3],
        mec=INK,
        mew=0.5,
        ms=5,
        label='class centroids (very low to catastrophic)',
    ),
    Line2D([], [], ls='none', marker='o', mfc='white', mec=GREY, ms=3.5, label='fictional prompt'),
    Line2D([], [], color=SLATE, lw=1.0, label=r'fictional$\to$real, arc length rises'),
    Line2D([], [], color=NEG, lw=1.0, label=r'fictional$\to$real, arc length falls'),
]
fig.legend(
    handles=handles,
    loc='upper center',
    ncol=3,
    frameon=False,
    bbox_to_anchor=(0.5, 1.0),
    handlelength=1.4,
    columnspacing=1.2,
)
fig.tight_layout(rect=(0, 0, 1, 0.955), h_pad=0.8, w_pad=0.6)
save(fig, 'curve_arrows')

# ---------------------------------------------------------------- Figure 3: full-space readouts
METRICS = [
    ('context_rho', r'Context order ($\rho$)'),
    ('ladder_rho', r'Stakes order ($\rho$)'),
    ('ext_auroc_mean', 'AUROC on outside datasets'),
]
FIG_READ = {
    'stakes_score': 'Stakes score',  # plain row names for the figure; the table keeps its own
    'bcpc_arc': 'Fitted curve (used in the paper)',
    'bcpc_cubic_whitened_full': 'Fitted curve, variance-scaled',
    'arc_full_euclid': 'Curve in all axes',
    'full_curve_in_bcpc_whitened6': 'Curve in class-mean axes',
}
fig, axs = plt.subplots(1, 3, figsize=(6.75, 2.35), sharey=True)
ylab = [FIG_READ.get(k, lab) for k, lab in READ]
yy = np.arange(len(READ))[::-1]
for ax, (col, title) in zip(axs, METRICS):
    ref = float(EVM.loc['stakes_score', col])
    ax.axhspan(yy[0] - 0.45, yy[0] + 0.45, color=BAND, zorder=0)
    for yi, (k, _) in zip(yy, READ):
        v = EV[EV.readout == k].set_index('model').loc[MODELS, col].to_numpy(float)
        ax.scatter(v, np.full(len(v), yi), s=9, color=GREY, alpha=0.75, linewidths=0, zorder=2)
        ax.plot([v.mean()] * 2, [yi - 0.3, yi + 0.3], color=INK, lw=1.6, zorder=3)
        assert abs(v.mean() - EVM.loc[k, col]) < 1e-9
    ax.axvline(ref, color=SLATE, lw=0.8, ls='--', zorder=1)
    if col == 'context_rho':
        ax.axvline(0, color=SPINE, lw=0.6, zorder=1)
    ax.set_title(title, loc='left', fontweight='bold', color=INK)
    ax.set_yticks(yy, ylab)
    clean(ax, grid='x')
    ax.tick_params(axis='y', labelcolor=INK)
    ax.tick_params(axis='x', labelcolor=GREY)
axs[0].set_xlim(-0.75, 1.0)
axs[0].set_xticks([-0.5, 0.0, 0.5])
axs[1].set_xlim(0.48, 1.02)
axs[1].set_xticks([0.6, 0.8])
axs[2].set_xlim(0.72, 0.97)
axs[2].set_xticks([0.75, 0.85, 0.95])
handles = [
    Line2D([], [], ls='none', marker='o', color=GREY, ms=3.5, label='one model'),
    Line2D([], [], color=INK, lw=1.6, label='nine-model mean'),
    Line2D([], [], color=SLATE, lw=0.8, ls='--', label='stakes score, mean'),
]
fig.legend(handles=handles, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.62, 1.07))
fig.tight_layout(w_pad=1.4)
save(fig, 'readouts')
print('ok')
