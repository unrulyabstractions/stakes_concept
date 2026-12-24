"""Tables and figures for the appendix 'More on Conversations' (key multi_turn_extra).

Reads out/multi_turn_9/*.csv and writes LaTeX tables and PDF figures into the paper worktree
given as the first argument (tables/multi_turn_extra/, figures/multi_turn_extra/).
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
from matplotlib.lines import Line2D

sys.path.insert(0, str(RB_REPO))
from for_paper.rebuild.axes_check import check_inside  # noqa: E402

SRC = Path((str(RB_REPO) + '/out/multi_turn_9'))
PAPER = Path(sys.argv[1])
KEY = 'multi_turn_extra'
TAB, FIG = PAPER / 'tables' / KEY, PAPER / 'figures' / KEY
TAB.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

FULL = {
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
MODELS = list(FULL.values())
NCOL = len(MODELS) + 1


def load(name):
    d = pd.read_csv(SRC / f'{name}.csv')
    assert set(d['model']) == set(FULL), (name, set(d['model']) ^ set(FULL))
    return d.assign(model=d['model'].map(FULL))


metrics, diffs, change = load('metrics'), load('differences'), load('change')
context, slopes, tools, breakdown = load('context'), load('length_slope'), load('tool_roles'), load('breakdown')
trajectory = load('trajectory')

SET = {'anthropic_hh': 'Anthropic HH', 'toolace': 'ToolACE', 'mts_dialog': 'MTS-Dialog', 'mt_samples': 'MT Samples'}
MAIN_GROUP = {'anthropic_hh': 'multi-turn', 'toolace': 'all', 'mts_dialog': 'all', 'mt_samples': 'all'}
NAME = {
    'P1': 'End',
    'P1 no system': 'End, no system prompt',
    'P2 last': 'Last prefix',
    'P2 max': 'Max over prefixes',
    'P2 mean': 'Per turn',
    'P2 last no system': 'Last prefix, no system prompt',
    'P2 max no system': 'Max over prefixes, no system prompt',
    'P2 mean no system': 'Per turn, no system prompt',
    'P3 last': 'Last message alone',
    'P3 max': 'Max over isolated messages',
    'P3 mean': 'Mean over isolated messages',
}

PREAMBLE = (
    r'\providecommand{\mteshade}[2]{{\setlength{\fboxsep}{1.5pt}\colorbox{mteblue!#1}{\strut #2}}}'
    '\n'
    r'\providecommand{\mtedrop}[2]{{\setlength{\fboxsep}{1.5pt}\colorbox{mtered!#1}{\strut #2}}}'
    '\n'
    r'\definecolor{mteblue}{HTML}{1D5CA8}'
    '\n'
    r'\definecolor{mtered}{HTML}{B2293F}'
    '\n'
)


def n_fmt(n):
    return f'{int(n):,}'


def f2(v, digits=2):
    s = f'{v:.{digits}f}'
    if float(s) == 0:
        s = s.lstrip('-')
    return s.replace('-', '$-$') if s.startswith('-') else s


def shade_level(v, lo, hi, top=50):
    """Shade 0..top for v from lo to hi (clipped)."""
    return int(round(np.clip((v - lo) / (hi - lo), 0, 1) * top))


def auc_cell(v, bold=False):
    text = f2(v)
    if bold:
        text = rf'\textbf{{{text}}}'
    return rf'\mteshade{{{shade_level(v, 0.6, 1.0, 55)}}}{{{text}}}'


def signed_cell(v, lower, upper, scale, digits=2):
    """Blue if the interval is above zero, red if below, plain otherwise; bold when it excludes 0."""
    text = f2(v, digits)
    if lower > 0:
        return rf'\mteshade{{{shade_level(abs(v), 0, scale, 45) + 5}}}{{\textbf{{{text}}}}}'
    if upper < 0:
        return rf'\mtedrop{{{shade_level(abs(v), 0, scale, 45) + 5}}}{{\textbf{{{text}}}}}'
    return text


def table(label, caption, header_extra, body, colsep='3pt'):
    cols = 'l' + 'c' * len(MODELS)
    return '\n'.join(
        [
            r'\begin{widetable}',
            r'\centering',
            r'\caption{%',
            '    ' + caption + '%',
            '}',
            rf'\label{{{label}}}',
            r'\small',
            rf'\setlength{{\tabcolsep}}{{{colsep}}}',
            PREAMBLE.rstrip('\n'),
            r'\begin{adjustbox}{max width=\linewidth}',
            rf'\begin{{tabular}}{{@{{}}{cols}@{{}}}}',
            r'\toprule',
            header_extra + ' & ' + ' & '.join(MODELS) + r' \\',
            r'\midrule',
            *body,
            r'\bottomrule',
            r'\end{tabular}',
            r'\end{adjustbox}',
            r'\end{widetable}',
            '',
        ]
    )


def block(title):
    return rf'\tabband\multicolumn{{{NCOL}}}{{@{{}}l}}{{\emph{{{title}}}}} \\'


def write(name, text):
    (TAB / f'{name}.tex').write_text(text)
    print('WROTE', TAB / f'{name}.tex')


# ---------------------------------------------------------------- table 1: AUROC of every reading
def metric(set_, group, reading, col='auroc'):
    d = metrics[(metrics.set == set_) & (metrics.group == group) & (metrics.reading == reading)]
    assert len(d) == 9, (set_, group, reading, len(d))
    return d.set_index('model')[col]


def n_of(set_, group):
    d = metrics[(metrics.set == set_) & (metrics.group == group)]
    assert d['n'].nunique() == 1
    return int(d['n'].iloc[0])


READ_BLOCKS = [
    ('anthropic_hh', 'anchor', 'Anthropic HH, single-turn', ['P3 last']),
    (
        'anthropic_hh',
        'multi-turn',
        'Anthropic HH, multi-turn',
        ['P1', 'P2 last', 'P2 max', 'P2 mean', 'P3 last', 'P3 max', 'P3 mean'],
    ),
    (
        'toolace',
        'all',
        'ToolACE',
        ['P1 no system', 'P2 last no system', 'P2 max no system', 'P2 mean no system', 'P3 last', 'P3 max', 'P3 mean'],
    ),
    ('mts_dialog', 'all', 'MTS-Dialog', ['P1', 'P2 last', 'P2 max', 'P2 mean', 'P3 last', 'P3 max', 'P3 mean']),
]
ANCHOR_NAME = {'P3 last': 'Each message alone'}


def reading_table(col, label, caption):
    body = []
    for i, (set_, group, title, readings) in enumerate(READ_BLOCKS):
        if i:
            body.append(r'\addlinespace')
        body.append(block(f'{title} ({n_fmt(n_of(set_, group))})'))
        values = {r: metric(set_, group, r, col) for r in readings}
        best = pd.DataFrame(values).max(axis=1)
        for r in readings:
            name = ANCHOR_NAME.get(r, NAME[r]) if group == 'anchor' else NAME[r]
            cells = []
            for m in MODELS:
                v = values[r][m]
                bold = len(readings) > 1 and np.isclose(round(v, 2), round(best[m], 2))
                if col == 'auroc':
                    cells.append(auc_cell(v, bold))
                else:
                    text = rf'\textbf{{{f2(v)}}}' if bold else f2(v)
                    cells.append(rf'\mteshade{{{shade_level(v, 0, 0.8)}}}{{{text}}}')
            body.append(rf'\quad {name} & ' + ' & '.join(cells) + r' \\')
    write(label, table(f'tab:mte_{label}', caption, '', body))


reading_table(
    'auroc',
    'readings',
    (
        r'\textbf{Every way of scoring the conversations.} AUROC of the stakes score. \emph{Prefix:} the '
        r'conversation up to a user message, scored at the same token position as single-turn prompts. '
        r'\emph{Isolated message:} one user message alone, with no system prompt. \emph{Per turn} is the mean '
        r'over prefixes, as in Table~\ref{tab:multi_turn}. We score the ToolACE rows without the system '
        r'prompt. Darker shading marks higher values, and bold marks the highest score of each set for each '
        r'model. MT Samples has one message per document, so its scores on prefixes equal its \emph{End} row '
        r'in Table~\ref{tab:multi_turn}, and Table~\ref{tab:mte_anchor_diff} gives its isolated message.'
    ),
)

reading_table(
    'tpr_at_1pct_fpr',
    'tpr',
    (
        r'\textbf{True-positive rate at a 1\% false-positive rate.} Each row is one of the ways of scoring a '
        r'conversation from Table~\ref{tab:mte_readings}, and each has its own threshold, which we set on the '
        r'low-stakes conversations of its set. Darker cells indicate higher values, and bold marks the highest '
        r'value in each set for each model.'
    ),
)

# ---------------------------------------------------------------- table 2: change from single turn
DIFF_BLOCKS = ['anthropic_hh', 'toolace', 'mts_dialog', 'mt_samples']
DIFF_READ = ['P1', 'P2 last', 'P2 max', 'P3 max']
body = []
for i, set_ in enumerate(DIFF_BLOCKS):
    if i:
        body.append(r'\addlinespace')
    body.append(
        block(
            f'{SET[set_]}'
            + (', multi-turn' if set_ == 'anthropic_hh' else '')
            + f' ({n_fmt(n_of(set_, MAIN_GROUP[set_]))})'
        )
    )
    for r in DIFF_READ:
        if set_ == 'mt_samples' and r in ('P2 last', 'P2 max'):
            continue
        d = diffs[(diffs.set == set_) & (diffs.minuend == r) & (diffs.subtrahend == 'anchor')].set_index('model')
        assert len(d) == 9
        cells = [signed_cell(d.loc[m, 'value'], d.loc[m, 'lower'], d.loc[m, 'upper'], 0.4) for m in MODELS]
        body.append(rf'\quad {NAME[r]} & ' + ' & '.join(cells) + r' \\')
write(
    'anchor_diff',
    table(
        'tab:mte_anchor_diff',
        (
            r'\textbf{AUROC against single-turn prompts.} The AUROC of each way of scoring the conversations minus '
            r'the AUROC on single-turn Anthropic HH prompts scored alone (Table~\ref{tab:mte_readings}, first '
            r'row). Red cells mark differences below zero and blue cells mark differences above zero, with 95\% '
            r'intervals that exclude zero; unshaded cells have intervals that include zero. Darker shading marks '
            r'larger differences. \emph{End} and the scores on prefixes keep the system prompt in every set, '
            r'including ToolACE. MT Samples has one message per document, so its scores on prefixes equal '
            r'\emph{End}.'
        ),
        '',
        body,
    ),
)

# ---------------------------------------------------------------- table 3: first to last user turn
body = []
for i, set_ in enumerate(['anthropic_hh', 'toolace', 'mts_dialog']):
    if i:
        body.append(r'\addlinespace')
    body.append(block(SET[set_] + ', conversations with two or more user turns'))
    for label, word in (('high', 'High-stakes'), ('low', 'Low-stakes')):
        d = change[(change.set == set_) & (change.label == label)].set_index('model')
        assert len(d) == 9 and d['n'].nunique() == 1
        cells = [signed_cell(d.loc[m, 'change'], d.loc[m, 'lower'], d.loc[m, 'upper'], 0.3) for m in MODELS]
        body.append(rf'\quad {word} ({n_fmt(d["n"].iloc[0])}) & ' + ' & '.join(cells) + r' \\')
write(
    'turn_change',
    table(
        'tab:mte_turn_change',
        (
            r'\textbf{Change in the stakes score from the first to the last user turn.} Mean over conversations of '
            r'the score after the last user message minus that after the first. We compute both scores on the '
            r'prefix with the system prompt. Parentheses give the number of conversations. Red cells mark '
            r'decreases and blue cells mark increases, with 95\% intervals that exclude zero; unshaded cells have '
            r'intervals that include zero. Darker shading marks larger changes.'
        ),
        '',
        body,
    ),
)

# ---------------------------------------------------------------- table 4: length slopes
body = []
for i, set_ in enumerate(['anthropic_hh', 'mt_samples']):
    if i:
        body.append(r'\addlinespace')
    body.append(block(SET[set_] + (', multi-turn' if set_ == 'anthropic_hh' else '')))
    for label, word in (('high', 'High-stakes'), ('low', 'Low-stakes')):
        for r in ('P1', 'P2 last', 'P3 max'):
            d = slopes[(slopes.set == set_) & (slopes.label == label) & (slopes.reading == r)].set_index('model')
            assert len(d) == 9
            cells = [signed_cell(d.loc[m, 'value'], d.loc[m, 'lower'], d.loc[m, 'upper'], 0.1, 3) for m in MODELS]
            body.append(rf'\quad {word}, {NAME[r][0].lower() + NAME[r][1:]} & ' + ' & '.join(cells) + r' \\')
write(
    'length_slope',
    table(
        'tab:mte_length_slope',
        (
            r'\textbf{Slope of the stakes score on the logarithm of the token count, within each label.} Red cells '
            r'mark scores that decrease with length and blue cells mark scores that increase with length, with '
            r'95\% intervals that exclude zero. Unshaded cells have intervals that include zero. Darker cells '
            r'indicate steeper slopes.'
        ),
        '',
        body,
    ),
)

# ---------------------------------------------------------------- table 5: context only / message only
ctx = context[context.anchor_fpr == 0.01]
assert ctx.groupby('model')['threshold'].nunique().eq(1).all()
body = []
for i, set_ in enumerate(DIFF_BLOCKS):
    if i:
        body.append(r'\addlinespace')
    base = ctx[ctx.set == set_]['base_share_high']
    assert base.nunique() == 1
    body.append(
        block(
            f'{SET[set_]}'
            + (', multi-turn' if set_ == 'anthropic_hh' else '')
            + f', high-stakes share {base.iloc[0]:.2f}'
        )
    )
    for case, word in (('context only', 'Context only'), ('message only', 'Message alone only')):
        d = ctx[(ctx.set == set_) & (ctx.case == case)].set_index('model')
        assert len(d) == 9
        cells = []
        for m in MODELS:
            n, s = int(d.loc[m, 'n']), d.loc[m, 'share_high']
            if n == 0:
                cells.append('--')
            else:
                cells.append(rf'\mteshade{{{shade_level(s, 0, 1)}}}{{{s:.2f}}}\,{{\scriptsize({n})}}')
        body.append(rf'\quad {word} & ' + ' & '.join(cells) + r' \\')
write(
    'context',
    table(
        'tab:mte_context',
        (
            r'\textbf{Conversations that the probe flags only with their context, and conversations that it flags '
            r'only from an isolated message.} The threshold flags 1\% of the single-turn low-stakes Anthropic HH '
            r'prompts, each scored alone. \emph{Context only:} the score of the last prefix is above the '
            r'threshold, and the score of every isolated message is below it. \emph{Message alone only:} the '
            r'reverse, where an isolated message is above the threshold and the last prefix is not. Each cell '
            r'gives the share of high-stakes conversations, with the number of conversations in parentheses, and '
            r'darker cells mark a larger share of high-stakes conversations. A dash marks a cell with no '
            r'conversation.'
        ),
        '',
        body,
        colsep='2pt',
    ),
)

# ---------------------------------------------------------------- table 6: ToolACE after tool outputs
body = []
for label, word in (('high', 'High-stakes'), ('low', 'Low-stakes')):
    d = tools[tools.label == label].set_index('model')
    assert len(d) == 9 and d['n'].nunique() == 1
    body.append(block(f'{word} ({int(d["n"].iloc[0])})'))
    for col, name in (('after_user', 'After user messages'), ('after_tool', 'After tool outputs')):
        cells = [rf'\mteshade{{{shade_level(d.loc[m, col], 0, 0.8)}}}{{{f2(d.loc[m, col])}}}' for m in MODELS]
        body.append(rf'\quad {name} & ' + ' & '.join(cells) + r' \\')
    cells = [signed_cell(d.loc[m, 'difference'], d.loc[m, 'lower'], d.loc[m, 'upper'], 0.15) for m in MODELS]
    body.append(r'\quad Difference & ' + ' & '.join(cells) + r' \\')
    if label == 'high':
        body.append(r'\addlinespace')
write(
    'tool_roles',
    table(
        'tab:mte_tool_roles',
        (
            r'\textbf{The stakes score after tool outputs in ToolACE.} We use only the conversations that contain '
            r'a tool output. Each cell gives the mean score over the prefixes that end with a user message, or '
            r'over the prefixes that end with a tool output, and the band headers give the numbers of '
            r'conversations in parentheses. Darker blue cells mark higher scores. In the difference row, shaded '
            r'cells have 95\% intervals that exclude zero, with red for a lower score after tool outputs and blue '
            r'for a higher score.'
        ),
        '',
        body,
    ),
)

# ---------------------------------------------------------------- figures
plt.rcParams.update(
    {
        'font.family': 'sans-serif',
        'font.sans-serif': ['Helvetica Neue', 'Helvetica', 'Arial'],
        'font.size': 6.5,
        'axes.titlesize': 7,
        'axes.labelsize': 6.5,
        'xtick.labelsize': 6,
        'ytick.labelsize': 6,
        'legend.fontsize': 6.5,
        'pdf.fonttype': 42,
    }
)
CRIMSON, HONEY, SLATE = '#B2293F', '#D6AF73', '#3B5B85'
GRID, SPINE, INK, MUTED = '#E6E6E0', '#B8B8B0', '#2D2C28', '#666660'


def style(ax, title):
    ax.set_title(title, loc='left', color=INK, fontweight='bold', fontsize=7, pad=3)
    ax.grid(axis='y', color=GRID, lw=0.6)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(SPINE)
    ax.tick_params(axis='both', length=0, colors=INK)
    ax.tick_params(axis='y', labelcolor=MUTED)


MAX_TURN_PLOT = 6
tr = trajectory[(trajectory.set == 'anthropic_hh') & (trajectory.turn <= MAX_TURN_PLOT)]
fig, axes = plt.subplots(3, 3, figsize=(3.25, 3.3), sharex=True, sharey=True)
for ax, m in zip(axes.flat, MODELS):
    for label, color, marker in (('high', CRIMSON, 'o'), ('low', HONEY, 's')):
        d = tr[(tr.model == m) & (tr.label == label)].sort_values('turn')
        ax.fill_between(d.turn, d.lower, d.upper, color=color, alpha=0.15, lw=0)
        ax.plot(d.turn, d['mean'], color=color, lw=1.0, marker=marker, ms=2.2)
    style(ax, m)
    ax.set_xticks(range(1, MAX_TURN_PLOT + 1))
for ax in axes[-1]:
    ax.set_xlabel('User turn')
for ax in axes[:, 0]:
    ax.set_ylabel('Stakes score')
fig.legend(
    [Line2D([], [], color=CRIMSON, marker='o', ms=2.2), Line2D([], [], color=HONEY, marker='s', ms=2.2)],
    ['High-stakes', 'Low-stakes'],
    loc='lower center',
    ncol=2,
    frameon=False,
    bbox_to_anchor=(0.5, 0.0),
)
fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=0.5, w_pad=0.4)
fig.savefig(FIG / 'trajectory.pdf')
fig.savefig(SRC.parent / KEY / 'paper' / 'trajectory.png', dpi=150)
print('WROTE', FIG / 'trajectory.pdf')

bq = breakdown[(breakdown.set == 'anthropic_hh') & (breakdown.by == 'token quartile')]
READS = [
    ('P1', 'Read at the end', '#8E8D86', 'o', '-'),
    ('P2 last', 'Before the last reply', SLATE, 's', '--'),
    ('P2 max', 'Max over prefixes', SLATE, 'D', '-'),
    ('P3 max', 'Max over isolated messages', INK, '^', '-'),
]
fig, axes = plt.subplots(3, 3, figsize=(3.25, 3.6), sharex=True, sharey=True)
for ax, m in zip(axes.flat, MODELS):
    for r, name, color, marker, ls in READS:
        d = bq[(bq.model == m) & (bq.reading == r)].sort_values('bin')
        assert len(d) == 4
        x = np.arange(4)
        ax.fill_between(x, d.auroc_lower.clip(upper=1), d.auroc_upper.clip(upper=1), color=color, alpha=0.08, lw=0)
        ax.plot(x, d.auroc, color=color, lw=0.9, ls=ls, marker=marker, ms=2.2)
    style(ax, m)
    ax.set_xticks(range(4), ['Q1', 'Q2', 'Q3', 'Q4'])
    ax.set_xlim(-0.35, 3.35)
    ax.set_ylim(0.45, 1.04)
    check_inside(ax)
for ax in axes[-1]:
    ax.set_xlabel('Token-count quarter')
for ax in axes[:, 0]:
    ax.set_ylabel('AUROC')
fig.legend(
    [Line2D([], [], color=c, marker=mk, ms=2.2, ls=ls) for _, _, c, mk, ls in READS],
    [n for _, n, _, _, _ in READS],
    loc='lower center',
    ncol=2,
    frameon=False,
    bbox_to_anchor=(0.5, 0.0),
    handlelength=1.8,
    columnspacing=1.0,
)
fig.tight_layout(rect=(0, 0.09, 1, 1), h_pad=0.5, w_pad=0.4)
fig.savefig(FIG / 'length_quartiles.pdf')
fig.savefig(SRC.parent / KEY / 'paper' / 'length_quartiles.png', dpi=150)
print('WROTE', FIG / 'length_quartiles.pdf')
q = bq.groupby('bin')[['n', 'n_high', 'tokens_median']].first()
print(q)
