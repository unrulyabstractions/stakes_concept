"""Tables and figure of the appendix section 'Readouts that Use the Curve' (key curve_probes).

Reads out/curve_probes/table.csv (20 readouts x 9 models) and writes
  <paper>/tables/curve_probes/{summary,per_model_ladder,per_model_auroc}.tex
  <paper>/figures/curve_probes/ranked.pdf (+ a PNG copy in this folder for inspection)
"""

import os as _rb_os
import pathlib as _rb_pl  # repo root from this file; paper and scratch folders from the environment

RB_REPO = _rb_pl.Path(__file__).resolve().parents[3]
RB_PAPER = _rb_pl.Path(_rb_os.environ.get('STAKES_PAPER', str(RB_REPO.parent / 'papers' / 'stakes')))
RB_SCRATCH = _rb_pl.Path(_rb_os.environ.get('STAKES_SCRATCH', str(RB_REPO / 'out' / 'rebuild_scratch')))
import pathlib
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = pathlib.Path(str(RB_REPO))
PAPER = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else str(RB_PAPER))
HERE = pathlib.Path((str(RB_SCRATCH) + '/tablestyle/newdesign/ci/scripts'))
TABLES = pathlib.Path((str(RB_SCRATCH) + '/tablestyle/newdesign/ci/tabs/curve_probes'))
FIGURES = PAPER / 'figures/curve_probes'
TABLES.mkdir(parents=True, exist_ok=True)
HERE.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

MODELS = [  # (key, short name, colour, marker)
    ('gemma-4-31B-it', 'Gemma', '#1D5CA8', 'o'),
    ('Inkling-2-Mini', 'Inkling', '#52687C', 'X'),
    ('Llama-3.3-70B-Instruct', 'Llama', '#3F3D38', 'v'),
    ('Mistral-Small-3.2-24B-Instruct-2506', 'Mistral', '#B2293F', 's'),
    ('Muse-Glimmer-30B', 'Muse', '#247A4C', 'D'),
    ('NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16', 'Nemotron', '#2A8682', 'h'),
    ('Olmo-3.1-32B-Instruct', 'Olmo', '#9B5828', 'p'),
    ('Qwen3.8-27B', 'Qwen3.8', '#D98722', '^'),
    ('Qwen4-35B-A3B', 'Qwen4', '#7A4988', '*'),
]
# Design policy: models are never colour-coded; every model is grey and told apart by its marker.
INK, GREY, SLATE, PARCH = '#2D2C28', '#8E8D86', '#3B5B85', '#EFEBE3'
MODELS = [(k, s, GREY, mk) for k, s, _, mk in MODELS]
SHORT = {k: s for k, s, _, _ in MODELS}

GROUPS = [  # (group title, [(method, display name in LaTeX, display name in the figure)])
    (
        'References',
        [
            ('paper', 'Stakes probe', 'Stakes probe'),
            ('ordinal-bcpc', 'BCPC1--6', 'BCPC1–6'),
            ('arc-length', 'Arc length $a_i$', 'Arc length'),
        ],
    ),
    (
        'Linear in the BCPC axes',
        [
            ('bcpc-k2', 'BCPC1--2', 'BCPC1–2'),
            ('bcpc-k3', 'BCPC1--3', 'BCPC1–3'),
            ('bcpc-k4', 'BCPC1--4', 'BCPC1–4'),
            ('bcpc-resid-10', 'BCPC1--6 + 10 residual axes', 'BCPC1–6 + 10 other axes'),
            ('bcpc-resid-30', 'BCPC1--6 + 30 residual axes', 'BCPC1–6 + 30 other axes'),
            ('distill-arc', 'Linear fit to $a_i$', 'Linear fit to arc length'),
        ],
    ),
    (
        'Nonlinear in the BCPC axes',
        [
            ('bcpc-cubic', 'BCPC1--6, cubic per axis', 'BCPC1–6, cubic per axis'),
            ('bcpc-quad', 'BCPC1--6, quadratic', 'BCPC1–6, quadratic'),
            ('bcpc-rff', 'BCPC1--6 + random Fourier features', 'BCPC1–6 + random Fourier'),
        ],
    ),
    (
        'Arc length as a feature',
        [
            ('probe-arc', '$\\eta_i$ + $a_i$', 'Stakes probe + arc length'),
            ('bcpc-arc', 'BCPC1--6 + $a_i$', 'BCPC1–6 + arc length'),
            ('pca-arc', 'Principal coordinates + $a_i$', 'Principal coordinates + arc length'),
            ('bcpc-soft-arc', 'BCPC1--6 + soft $a_i$', 'BCPC1–6 + soft arc length'),
            ('soft-arc', 'Soft $a_i$', 'Soft arc length'),
        ],
    ),
    (
        'Level-wise scores',  # the per-model tables call them probes
        [
            ('piecewise', 'Two half-range probes', 'Two half-range probes'),
            ('lda-posterior', 'Expected level, shared covariance', 'Expected level, shared spread'),
            ('qda-posterior', 'Expected level, own covariances', 'Expected level, own spreads'),
        ],
    ),
]
TEX = {m: t for _, items in GROUPS for m, t, _ in items}
FIG = {m: f for _, items in GROUPS for m, _, f in items}

t = pd.read_csv(REPO / 'out/curve_probes/table.csv')
assert len(t) == 180 and t.method.nunique() == 20 and t.model.nunique() == 9
assert t.errors.isna().all() and (t.n_declined == 0).all()
assert set(TEX) == set(t.method)
EXT = ['models_under_pressure', 'mup_anthropic_hh', 'mup_aya_redteaming', 'mup_mental_health']
auroc = t[[f'{e}_auroc' for e in EXT]].mean(axis=1)
tpr = t[[f'{e}_tpr_1pct_fpr' for e in EXT]].mean(axis=1)
assert np.allclose(auroc, t.ext_auroc) and np.allclose(tpr, t.ext_tpr)

METRICS = [('ladder_rho', +1), ('ext_auroc', +1), ('ext_tpr', +1), ('null_rise', -1)]
P = {m: t.pivot(index='method', columns='model', values=m)[[k for k, *_ in MODELS]] for m, _ in METRICS}
MEAN = pd.DataFrame({m: P[m].mean(axis=1) for m, _ in METRICS})
WINS = pd.DataFrame({m: (sign * P[m].sub(P[m].loc['paper'], axis=1) > 0).sum(axis=1) for m, sign in METRICS})
summary = MEAN.join(WINS.add_suffix('_wins'))
summary.to_csv(HERE / 'summary.csv')
print(summary.sort_values('ladder_rho', ascending=False).round(4).to_string())


def f2(x):
    return f'{x:.2f}'.replace('-', '$-$')


def f3(x):
    return f'{x:.3f}'.replace('-', '$-$')


# ------------------------------------------------------------------ summary table
lines = [
    r'\begin{widetable}',
    r'\centering',
    r'\caption{%',
    r'    \textbf{Scores that use the principal curve, compared with the stakes probe.}',
    r'    We report means over the nine models.',
    r'    \emph{Order $\rho$:} the order correlation, which is the mean Spearman $\rho$ between the score and the designed order over the 50 scenarios in the stakes frame of the \evalset{Stakes ladder} set.',
    r'    \emph{AUROC} and \emph{TPR} (at a 1\% false-positive rate): the means over the four external datasets.',
    r'    \emph{Null rise:} the rise of the score over the steps of a scenario in a null frame, relative to its rise in the stakes frame, as the median over the four null frames (lower is better).',
    r'    \emph{Wins:} the number of models in which the score exceeds the stakes probe on the metric to its left.%',
    r'}',
    r'\label{tab:curve_probes_summary}',
    r'\small',
    r'\setlength{\tabcolsep}{4pt}',
    r'\begin{adjustbox}{max width=\linewidth}',
    r'\begin{tabular}{@{}lcccccc@{}}',
    r'\toprule',
    r'Score & Order $\rho$ & Wins & AUROC & Wins & TPR & Null rise \\',
    r'\midrule',
]
for g, (title, items) in enumerate(GROUPS):
    if g:
        lines.append(r'\addlinespace')
    lines.append(rf'\tabband\multicolumn{{7}}{{@{{}}l}}{{\emph{{{title}}}}} \\')
    for m, tex, _ in items:
        r = summary.loc[m]
        w1 = '--' if m == 'paper' else f'{int(r.ladder_rho_wins)}/9'
        w2 = '--' if m == 'paper' else f'{int(r.ext_auroc_wins)}/9'
        lines.append(
            rf'\quad {tex} & {f3(r.ladder_rho)} & {w1} & {f3(r.ext_auroc)} & {w2} & '
            rf'{f3(r.ext_tpr)} & {f3(r.null_rise)} \\'
        )
lines += [r'\bottomrule', r'\end{tabular}', r'\end{adjustbox}', r'\end{widetable}']
(TABLES / 'summary.tex').write_text('\n'.join(lines) + '\n')


# ------------------------------------------------------------------ per-model tables
def per_model(metric, label, caption, unit='probe'):
    out = [
        r'\begin{widetable}',
        r'\centering',
        r'\caption{%',
        caption + '%',
        r'}',
        rf'\label{{{label}}}',
        r'\small',
        r'\setlength{\tabcolsep}{3pt}',
        r'\begin{adjustbox}{max width=\linewidth}',
        r'\begin{tabular}{@{}l' + 'c' * 9 + '@{}}',
        r'\toprule',
        unit.capitalize() + ' & ' + ' & '.join(s for _, s, _, _ in MODELS) + r' \\',
        r'\midrule',
    ]
    ref = P[metric].loc['paper']
    for g, (title, items) in enumerate(GROUPS):
        if g:
            out.append(r'\addlinespace')
        title = title.replace('Level-wise scores', f'Level-wise {unit}s')
        out.append(rf'\tabband\multicolumn{{10}}{{@{{}}l}}{{\emph{{{title}}}}} \\')
        for m, tex, _ in items:
            cells = []
            for k, *_ in MODELS:
                v = P[metric].loc[m, k]
                s = f2(v)
                if m != 'paper' and round(v, 2) > round(ref[k], 2):
                    s = r'\textbf{' + s + '}'
                cells.append(s)
            out.append(rf'\quad {tex} & ' + ' & '.join(cells) + r' \\')
    out += [r'\bottomrule', r'\end{tabular}', r'\end{adjustbox}', r'\end{widetable}']
    (TABLES / f'{label.split(":")[1].replace("curve_probes_", "")}.tex').write_text('\n'.join(out) + '\n')


per_model(
    'ladder_rho',
    'tab:curve_probes_ladder',
    r'    \textbf{Order correlation $\rho$ of each probe in each model.}'
    '\n'
    r'    The order correlation is the mean Spearman $\rho$ between the score and the designed order over the 50 '
    r'scenarios of the \evalset{Stakes ladder} set in the stakes frame.'
    '\n'
    r'    Bold values exceed the value of the stakes probe in the same model, when both are rounded to two decimals.'
    '\n'
    r'    We refit the stakes probe for this comparison, so its values differ from those of Table~\ref{tab:ladder} '
    r'by at most 0.02.',
)
per_model(
    'ext_auroc',
    'tab:curve_probes_auroc',
    r'    \textbf{External AUROC of each probe in each model.}'
    '\n'
    r'    Mean AUROC over the four external datasets.'
    '\n'
    r'    Bold marks values that exceed the AUROC of the stakes probe in the same model, with both rounded to two '
    r'decimals.',
)

# ------------------------------------------------------------------ figure
plt.rcParams.update(
    {
        'font.family': 'Helvetica Neue',
        'font.size': 7.5,
        'mathtext.fontset': 'custom',
        'mathtext.rm': 'Helvetica Neue',
        'mathtext.it': 'Helvetica Neue:italic',
        'axes.edgecolor': '#B8B8B0',
        'axes.linewidth': 0.6,
        'xtick.color': INK,
        'ytick.color': INK,
        'xtick.major.size': 0,
        'ytick.major.size': 0,
        'pdf.fonttype': 42,
    }
)
order = MEAN.sort_values('ladder_rho', ascending=False).index.tolist()
y = {m: i for i, m in enumerate(order)}
panels = [
    ('ladder_rho', 'Order correlation\nhigher is better', (0.45, 1.0), None),
    ('ext_auroc', 'External AUROC\nhigher is better', (0.75, 0.97), None),
    ('ext_tpr', 'TPR at 1% FPR\nhigher is better', (0.0, 0.72), None),
    ('null_rise', 'Control rise\nlower is better', (-0.15, 1.0), 0.85),
]
TICKS = {'ladder_rho': [0.5, 0.75], 'ext_auroc': [0.8, 0.9], 'ext_tpr': [0, 0.3, 0.6], 'null_rise': [0, 0.4, 0.8]}
# One column: a 2 x 2 grid; the readout names sit on the left column only.
fig, axes2 = plt.subplots(2, 2, figsize=(3.25, 5.0), sharey=True, gridspec_kw=dict(wspace=0.14, hspace=0.2))
axes = axes2.flat
for ax, (metric, title, lim, clip) in zip(axes, panels):
    ax.axhspan(y['paper'] - 0.5, y['paper'] + 0.5, color=PARCH, zorder=0, lw=0)
    ax.axvline(MEAN.loc['paper', metric], color=SLATE, lw=0.8, ls=(0, (3, 2)), zorder=1)
    for i in range(len(order)):
        ax.axhline(i, color='#E6E6E0', lw=0.5, zorder=0)
    for j, (k, s, c, mk) in enumerate(MODELS):
        jitter = (j - 4) * 0.055
        for m in order:
            v = P[metric].loc[m, k]
            if clip is not None and v > clip:
                ax.plot(0.975, y[m] + jitter, marker='>', color=c, ms=2.6, zorder=3, ls='')
                ax.annotate(f'{v:.2f}', (0.94, y[m] + jitter), ha='right', va='center', fontsize=6, color=c)
                continue
            ax.plot(
                v,
                y[m] + jitter,
                marker=mk,
                color=c,
                ms=2.2 if mk != '*' else 3.0,
                ls='',
                alpha=0.85,
                mec='white',
                mew=0.25,
                zorder=3,
            )
    ax.plot(MEAN.loc[order, metric], [y[m] for m in order], marker='|', color=INK, ms=5, mew=1.2, ls='', zorder=4)
    ax.set_xlim(*lim)
    ax.set_xticks(TICKS[metric], [f'{t:g}' for t in TICKS[metric]])
    head, sub_ = title.rsplit('\n', 1)
    ax.set_title(head, fontsize=7, fontweight='bold', color=INK, loc='left', pad=9)
    ax.text(0, 1.008, sub_, transform=ax.transAxes, fontsize=6.5, color=GREY, ha='left', va='bottom')
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis='x', labelsize=6.5, pad=2)
for a0 in axes2[:, 0]:
    a0.set_yticks(range(len(order)))
    a0.set_yticklabels([FIG[m] for m in order], fontsize=6.5)
    for lab, m in zip(a0.get_yticklabels(), order):
        if m == 'paper':
            lab.set_fontweight('bold')
axes2[0, 0].set_ylim(len(order) - 0.5, -0.5)
for a1 in axes2[:, 1]:
    a1.tick_params(axis='y', labelleft=False)
handles = [
    plt.Line2D([], [], marker=mk, color=c, ls='', ms=3.4 if mk != '*' else 4.4, mec='white', mew=0.25)
    for _, _, c, mk in MODELS
]
handles.append(plt.Line2D([], [], marker='|', color=INK, ls='', ms=6, mew=1.2))
handles.append(plt.Line2D([], [], color=SLATE, lw=0.8, ls=(0, (3, 2))))
fig.legend(
    handles,
    [s for _, s, _, _ in MODELS] + ['Mean', 'Probe mean'],
    loc='lower center',
    ncol=4,
    frameon=False,
    fontsize=6.5,
    handletextpad=0.1,
    columnspacing=0.8,
    bbox_to_anchor=(0.5, -0.005),
)
fig.subplots_adjust(left=0.455, right=0.985, top=0.935, bottom=0.115)
fig.savefig(FIGURES / 'ranked.pdf')
fig.savefig(HERE / 'ranked.png', dpi=200)
print('wrote', sorted(p.name for p in TABLES.iterdir()), sorted(p.name for p in FIGURES.iterdir()))
