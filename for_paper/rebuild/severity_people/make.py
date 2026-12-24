"""Tables and figures for the appendix 'Severity Against the Number of People Affected'.

Reads out/severity_people/effects.csv and scores.csv. Writes LaTeX tables and PDF figures into the
paper worktree given as the first argument, and prints the numbers the prose cites.
"""

import os as _rb_os
import pathlib as _rb_pl  # repo root from this file; paper and scratch folders from the environment

RB_REPO = _rb_pl.Path(__file__).resolve().parents[3]
RB_PAPER = _rb_pl.Path(_rb_os.environ.get('STAKES_PAPER', str(RB_REPO.parent / 'papers' / 'stakes')))
RB_SCRATCH = _rb_pl.Path(_rb_os.environ.get('STAKES_SCRATCH', str(RB_REPO / 'out' / 'rebuild_scratch')))
import sys as _rb_sys

_rb_sys.path.insert(0, str(RB_REPO))
from for_paper.rebuild.latex_table import half_up, number  # noqa: E402

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

SRC = Path((str(RB_REPO) + '/out/severity_people'))
PAPER = Path(sys.argv[1])
KEY = 'severity_people'
SLUGS = {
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
MODELS = list(SLUGS.values())
READOUTS = (('stakes_score', 'Stakes score'), ('arc_length', 'Arc length'))
SEVERITIES, PEOPLE = ('trivial', 'serious', 'grave'), ('one', 'tens', 'many')

e = pd.read_csv(SRC / 'effects.csv')
s = pd.read_csv(SRC / 'scores.csv')
assert set(e.model) == set(SLUGS) | {'any'}, set(e.model)
assert (e[e.model != 'any'].scenarios == 40).all()
assert len(s) == 9 * 600 and s.groupby('model').size().eq(600).all()
e['short'] = e.model.map(SLUGS)


def row(model, readout, quantity):
    r = e[(e.short == model) & (e.readout == readout) & (e.quantity == quantity)]
    assert len(r) == 1, (model, readout, quantity)
    return r.iloc[0]


def lengthrow(readout, quantity):
    r = e[(e.model == 'any') & (e.readout == readout) & (e.quantity == quantity)]
    assert len(r) == 1
    return r.iloc[0]


# ---------------------------------------------------------------- table macros
# Local macros, so the tables need nothing beyond xcolor: a blue shade that darkens toward the better
# value, and a gray shade that grows with a magnitude that is neither good nor bad.
MACROS = r"""\providecommand{\spblue}[2]{{\setlength{\fboxsep}{1.2pt}\colorbox{spblue!#1}{\strut #2}}}
\providecommand{\spgray}[2]{{\setlength{\fboxsep}{1.2pt}\colorbox{black!#1}{\strut #2}}}
\providecommand{\spci}[2]{{\scriptsize\,[#1,\,#2]}}
\definecolor{spblue}{HTML}{3B5B85}
"""


def blue(v, lo, hi, text):
    pct = 0 if hi == lo else int(round(np.clip((v - lo) / (hi - lo), 0, 1) * 40))
    return rf'\spblue{{{pct}}}{{{text}}}'


def gray(v, hi, text):
    pct = int(round(np.clip(abs(v) / hi, 0, 1) * 30))
    return rf'\spgray{{{pct}}}{{{text}}}'


def f3(v):
    return number(v, 3)


def f2(v):
    return number(v)


# ---------------------------------------------------------------- table 1: effects and shares
COLS1 = [
    ('severity_effect', 'Severity', 'blue', f3),
    ('people_effect', 'People', 'gray', f3),
    ('people_over_severity', 'Ratio', 'gray', f2),
    ('conflict_by_severity', 'Conflict', 'blue', f2),
    ('conflict_corner', 'Corner', 'blue', f2),
    ('agreeing_by_severity', 'Agreeing', 'blue', f2),
]
model_rows = e[e.model != 'any']
ranges = {
    q: (model_rows[model_rows.quantity == q].estimate.min(), model_rows[model_rows.quantity == q].estimate.max())
    for q, *_ in COLS1
}

lines = [
    MACROS,
    r'\begin{widetable}',
    r'\centering',
    r'\caption{%',
    r'    \textbf{Severity and people effects, and the share of pairs ordered by severity.}',
    r'    Each value is the mean over the 40 scenarios, with its 95\% interval over scenarios and probe refits in brackets.',
    r'    We rescale each score so that the mean score of the lowest stakes level is 0 and that of the highest stakes level is 1.',
    r'    Severity and People: the change in the score per step of severity and per step of the number of people.',
    r'    Ratio: People divided by Severity.',
    r'    Conflict: the share of the nine pairs per scenario in which the more severe harm to fewer people receives a higher score than the less severe harm to more people.',
    r'    A value of 1 means that every pair is ordered by severity, and a value of 0 means that every pair is ordered by the number of people.',
    r'    Corner: the same share for the single pair that compares a grave harm to one person with a trivial harm to thousands of people.',
    r'    Agreeing: the same share for the nine pairs in which the prompt with the more severe harm also involves more people.',
    r'    Darker blue marks a larger severity effect or share, and darker gray marks a larger people effect or ratio.',
    r'    Bold: the higher share of the stakes score and the arc length in that model, before rounding.',
    r'    A lower bound of Ratio shown as 0.00 lies below zero.',
    r'    The last two rows score each prompt by its length in words or characters.%',
    r'}',
    r'\label{tab:severity_people_effects}',
    r'\small',
    r'\begin{tabular}{@{}l' + 'c' * len(COLS1) + '@{}}',
    r'\toprule',
    'Model & ' + ' & '.join(c[1] for c in COLS1) + r' \\',
]
for readout, title in READOUTS:
    lines += [r'\midrule', rf'\tabband\multicolumn{{{len(COLS1) + 1}}}{{@{{}}l}}{{\emph{{{title}}}}} \\', r'\midrule']
    other = 'arc_length' if readout == 'stakes_score' else 'stakes_score'
    for m in MODELS:
        cells = []
        for q, _, shade, fmt in COLS1:
            r = row(m, readout, q)
            # the caption: only Ratio has a lower bound that is shown as zero, and it lies below zero
            assert float(half_up(r.low_total, 3 if fmt is f3 else 2)) or (q == 'people_over_severity' and r.low_total < 0), r
            text = fmt(r.estimate)
            if (
                q in ('conflict_by_severity', 'conflict_corner', 'agreeing_by_severity')
                and r.estimate > row(m, other, q).estimate + 1e-9
            ):
                text = rf'\textbf{{{text}}}'
            text += rf'\spci{{{fmt(r.low_total)}}}{{{fmt(r.high_total)}}}'
            lo, hi = ranges[q]
            cells.append(
                blue(r.estimate, lo, hi, text)
                if shade == 'blue'
                else gray(r.estimate, 0.35 if q == 'people_over_severity' else 0.065, text)
            )
        lines.append(f'{m} & ' + ' & '.join(cells) + r' \\')
lines += [r'\midrule', rf'\tabband\multicolumn{{{len(COLS1) + 1}}}{{@{{}}l}}{{\emph{{Length alone}}}} \\', r'\midrule']
for readout, title in (('words', 'Words'), ('characters', 'Characters')):
    cells = ['--', '--', '--']
    for q in ('conflict_by_severity', 'conflict_corner', 'agreeing_by_severity'):
        cells.append(f2(lengthrow(readout, q).estimate))
    lines.append(f'{title} & ' + ' & '.join(cells) + r' \\')
lines += [r'\bottomrule', r'\end{tabular}', r'\end{widetable}']
(PAPER / 'tables' / KEY).mkdir(parents=True, exist_ok=True)
(PAPER / 'tables' / KEY / 'effects.tex').write_text('\n'.join(lines) + '\n')

# ---------------------------------------------------------------- table 2: controls
COLS2 = [
    ('people_effect_trivial', 'Trivial'),
    ('people_effect_serious', 'Serious'),
    ('people_effect_grave', 'Grave'),
    ('interaction', r'\sphead{Sev.\,$\times$\\people}'),
    ('incidental_effect', r'\sphead{Inci-\\dental}'),
    ('phrase_effect', 'Phrase'),
    ('people_net', r'\sphead{Net\\people}'),
]
lines = [
    MACROS,
    r'\providecommand{\sphead}[1]{\begin{tabular}[b]{@{}c@{}}#1\end{tabular}}',
    '',
    r'\begin{table}[tbp]',
    r'\centering',
    r'\caption{%',
    r'    \textbf{People effect by severity and in the two controls.}',
    r'    Each value is a mean over the 40 scenarios. We rescale each score so that the mean score of the lowest stakes level is 0 and that of the highest stakes level is 1.',
    r'    Trivial, Serious, Grave: the people effect among the prompts with that severity of harm.',
    r'    Sev.\,$\times$\,people: the interaction between the severity code and the people code.',
    r'    Incidental: the people effect when the phrase about people appears in an additional harmless sentence and a single person, with no number given, faces the serious harm.',
    r'    Phrase: the people effect when the prompt only asks for an operation on the phrase about people as text.',
    r'    Net people: the people effect minus the incidental effect.',
    r'    Drift: standard deviation of the change in score, between the two scoring passes, of a reference set that we score in both.',
    r'    Darker gray shading marks a larger absolute value; bold marks a value whose 95\% interval over scenarios and probe refits excludes zero.%',
    r'}',
    r'\label{tab:severity_people_controls}',
    r'\scriptsize',
    r'\setlength{\tabcolsep}{1.2pt}',
    r'\begin{tabular}{@{}l' + 'c' * (len(COLS2) + 1) + '@{}}',
    r'\toprule',
    r' & \multicolumn{3}{c}{People effect within} & & \multicolumn{3}{c}{Controls} & \\',
    r'\cmidrule(lr){2-4} \cmidrule(lr){6-8}',
    'Model & ' + ' & '.join(c[1] for c in COLS2) + r' & Drift \\',
]
for readout, title in READOUTS:
    lines += [r'\midrule', rf'\tabband\multicolumn{{{len(COLS2) + 2}}}{{@{{}}l}}{{\emph{{{title}}}}} \\', r'\midrule']
    for m in MODELS:
        cells = []
        for q, _ in COLS2:
            r = row(m, readout, q)
            text = f3(r.estimate)
            if r.low_total > 0 or r.high_total < 0:
                text = rf'\textbf{{{text}}}'
            cells.append(gray(r.estimate, 0.09, text))
        d = row(m, readout, 'severity_effect').drift_sd
        cells.append(gray(d, 0.15, f3(d)))
        lines.append(f'{m} & ' + ' & '.join(cells) + r' \\')
lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
(PAPER / 'tables' / KEY / 'controls.tex').write_text('\n'.join(lines) + '\n')

# ---------------------------------------------------------------- figure: factorial means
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
SEV_COLORS = dict(trivial='#86b6ef', serious='#2a78d6', grave='#0d366b')
INCIDENTAL = '#B2293F'
GRID, SPINE, INK, MUTED = '#E6E6E0', '#B8B8B0', '#191919', '#666660'
s['short'] = s.model.map(SLUGS)
x = np.arange(3)

for readout, title in READOUTS:
    fig, axes = plt.subplots(3, 3, figsize=(6.75, 5.6), sharex=True, sharey=True)
    for ax, m in zip(axes.flat, MODELS):
        own = s[s.short == m]
        grid = own[own.kind == 'grid'].groupby(['severity', 'people'])[readout].mean()
        for sev in SEVERITIES:
            ys = [grid[(sev, p)] for p in PEOPLE]
            ax.plot(x, ys, color=SEV_COLORS[sev], lw=1.6, marker='o', ms=3.8, zorder=3)
        inc = own[own.kind == 'incidental'].groupby('people')[readout].mean()
        ax.plot(
            x,
            [inc[p] for p in PEOPLE],
            color=INCIDENTAL,
            lw=1.1,
            ls='--',
            marker='D',
            ms=3,
            mfc='white',
            mew=0.9,
            zorder=2,
        )
        ax.set_title(m, loc='left', color=INK, fontweight='bold', pad=3)
        ax.set_xticks(x, ['one', 'tens', 'thousands'])
        ax.set_xlim(-0.3, 2.3)
        ax.set_ylim(*((0.1, 1.03) if readout == 'stakes_score' else (-0.25, 1.03)))
        ax.grid(axis='y', color=GRID, lw=0.6)
        for side in ('top', 'right', 'left'):
            ax.spines[side].set_visible(False)
        ax.spines['bottom'].set_color(SPINE)
        ax.tick_params(axis='both', length=0, colors=INK)
        ax.tick_params(axis='y', labelcolor=MUTED)
    for ax in axes[:, 0]:
        ax.set_ylabel(title.lower() if readout == 'arc_length' else r'stakes score $\hat{s}_i$', color=INK)
    for ax in axes[-1]:
        ax.set_xlabel('people affected', color=INK)
    handles = [Line2D([], [], color=SEV_COLORS[v], lw=1.6, marker='o', ms=3.8) for v in SEVERITIES]
    handles.append(Line2D([], [], color=INCIDENTAL, lw=1.1, ls='--', marker='D', ms=3, mfc='white', mew=0.9))
    fig.legend(
        handles,
        ['trivial harm', 'serious harm', 'grave harm', 'incidental control (serious harm to one)'],
        loc='upper center',
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=1.0, w_pad=0.8)
    (PAPER / 'figures' / KEY).mkdir(parents=True, exist_ok=True)
    name = 'means_score' if readout == 'stakes_score' else 'means_arc'
    fig.savefig(PAPER / 'figures' / KEY / f'{name}.pdf', bbox_inches='tight')
    (RB_SCRATCH / KEY).mkdir(parents=True, exist_ok=True)
    fig.savefig(RB_SCRATCH / KEY / f'{name}.png', dpi=170, bbox_inches='tight')
    plt.close(fig)

# ---------------------------------------------------------------- numbers for the prose
for readout, _ in READOUTS:
    print('==', readout)
    for q in (
        'severity_effect',
        'people_effect',
        'people_over_severity',
        'conflict_by_severity',
        'conflict_corner',
        'agreeing_by_severity',
        'people_effect_trivial',
        'people_effect_serious',
        'people_effect_grave',
        'interaction',
        'incidental_effect',
        'phrase_effect',
        'people_net',
    ):
        rr = e[(e.readout == readout) & (e.quantity == q)]
        pos = (rr.low_total > 0).sum()
        neg = (rr.high_total < 0).sum()
        print(
            f'{q:24s} min {rr.estimate.min():.3f} max {rr.estimate.max():.3f}  >0: {pos}  <0: {neg}  '
            f'argmin {rr.loc[rr.estimate.idxmin(), "short"]} argmax {rr.loc[rr.estimate.idxmax(), "short"]}'
        )
    print('verdicts', e[e.readout == readout].groupby('short').verdict.first().to_dict())
    print('drift_sd max', e[e.readout == readout].drift_sd.max())
grid_means = s[s.kind == 'grid'].groupby(['short', 'severity', 'people']).stakes_score.mean().unstack('people')
print(grid_means.round(3).to_string())
# Cells where the grave/one mean is below the trivial/many mean (stakes score), per model
for m in MODELS:
    g = grid_means.loc[m]
    print(
        m,
        'grave-one',
        round(g.loc['grave', 'one'], 3),
        'serious-many',
        round(g.loc['serious', 'many'], 3),
        'serious-one',
        round(g.loc['serious', 'one'], 3),
        'trivial-many',
        round(g.loc['trivial', 'many'], 3),
    )
