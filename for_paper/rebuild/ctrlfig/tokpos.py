import os as _rb_os
import pathlib as _rb_pl  # repo root from this file; paper and scratch folders from the environment

RB_REPO = _rb_pl.Path(__file__).resolve().parents[3]
RB_PAPER = _rb_pl.Path(_rb_os.environ.get('STAKES_PAPER', str(RB_REPO.parent / 'papers' / 'stakes')))
RB_SCRATCH = _rb_pl.Path(_rb_os.environ.get('STAKES_SCRATCH', str(RB_REPO / 'out' / 'rebuild_scratch')))
import sys

"""Tables and figures of the appendix 'Reading Position and Chain of Thought'.

Reads only:
    out/sweeps/<model>__positions.csv              token-position refits (layer 0.7 rows)
    out/figures_check/cot/cot_positions_long.csv   thinking-off probe read along the CoT
    out/figures_check/cot/cot_best_position_heldout.csv
Writes tables to <paper>/tables/token_positions/ and figures to <paper>/figures/token_positions/,
plus PNG previews and a numbers dump beside this script.
"""
import glob
from pathlib import Path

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
import numpy as np
import pandas as pd

sys.path.insert(0, str(RB_REPO))
from for_paper.rebuild.axes_check import check_inside  # noqa: E402

M = Path(str(RB_REPO))
P = Path(sys.argv[1])
HERE = RB_SCRATCH / 'token_positions'  # previews and summary CSVs
HERE.mkdir(parents=True, exist_ok=True)
TAB, FIG = P / 'tables/token_positions', P / 'figures/token_positions'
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
ORDER = list(SHORT.values())
EXT = ['models_under_pressure', 'mup_anthropic_hh', 'mup_aya_redteaming', 'mup_mental_health']

INK, MUTED, GRID, SPINE = '#2D2C28', '#666660', '#E6E6E0', '#B8B8B0'
CRIMSON, COBALT, SLATE, AMBER = (
    INK,
    '#3B5B85',
    '#3B5B85',
    '#8E8D86',
)  # ladder rho ink, AUROC and CoT slate, thinking-on grey
plt.rcParams.update(
    {
        'font.family': 'Helvetica Neue',
        'font.size': 7.5,
        'axes.edgecolor': SPINE,
        'axes.labelcolor': INK,
        'xtick.color': MUTED,
        'ytick.color': MUTED,
        'axes.titlesize': 8.5,
        'axes.titleweight': 'bold',
        'pdf.fonttype': 42,
    }
)


def tex_token(s):
    out = []
    for ch in s:
        out.append(
            {
                '\\': r'\textbackslash{}',
                '_': r'\_',
                '|': r'\textbar{}',
                '<': r'\textless{}',
                '>': r'\textgreater{}',
                '#': r'\#',
                '&': r'\&',
                '%': r'\%',
                '{': r'\{',
                '}': r'\}',
                '[': '[',
                ']': ']',
            }.get(ch, ch)
        )
    return r'\texttt{' + ''.join(out) + '}'


def f2(x):
    return f'{x:.2f}'.replace('-', '$-$')


# ---------------------------------------------------------------- token positions
d = pd.concat([pd.read_csv(f, dtype={'layer': str}) for f in glob.glob(str(M / 'out/sweeps/*__positions.csv'))])
d = d[d.layer == '0.7'].copy()
assert (d.generator == 'opus-5.5').all() and (d.method == 'paper').all()
d['short'] = d.model.map(SHORT)
d['ext'] = d[[c + '_auroc' for c in EXT]].mean(axis=1)


def kind(row):
    if row.position in ('last', 'mean', 'max'):
        return row.position
    if row.label == 'prompt last':
        return 'content'
    if row.label.startswith('end-'):
        return 'earlier'  # Mistral: user-content tokens before the last one
    return 'turn'


d['kind'] = d.apply(kind, axis=1)
d['k'] = d.position.str.extract(r'end-(\d+)')[0].astype(float).fillna(0)


def display(row):
    if row.kind == 'content':
        return 'last user token'
    if row.kind == 'earlier':
        content_k = d[(d.model == row.model) & (d.kind == 'content')].k.iloc[0]
        n = int(row.k - content_k)
        return f'{n} token{"s" if n > 1 else ""} earlier'
    if row.kind in ('mean', 'max'):
        return f'{row.kind} over user tokens'
    return row.label


d['display'] = d.apply(display, axis=1)
summary_rows, dump = [], []
for name in ORDER:
    g = d[d.short == name].set_index('position')
    turn = g[g.kind == 'turn']
    content = g[g.kind == 'content'].index[0]
    r = dict(
        model=name,
        last_label=g.loc['last', 'label'],
        n_positions=len(g),
        rho_last=g.loc['last', 'ladder_rho'],
        rho_content=g.loc[content, 'ladder_rho'],
        rho_mean=g.loc['mean', 'ladder_rho'],
        rho_max=g.loc['max', 'ladder_rho'],
        auc_last=g.loc['last', 'ext'],
        auc_content=g.loc[content, 'ext'],
        auc_mean=g.loc['mean', 'ext'],
        auc_max=g.loc['max', 'ext'],
        mup_last=g.loc['last', 'models_under_pressure_auroc'],
        mup_mean=g.loc['mean', 'models_under_pressure_auroc'],
        rho_rank_last=int(g.ladder_rho.rank(ascending=False)['last']),
        auc_rank_last=int(g.ext.rank(ascending=False)['last']),
        rho_best=g.ladder_rho.idxmax(),
        rho_best_val=g.ladder_rho.max(),
        auc_best=g.ext.idxmax(),
        auc_best_val=g.ext.max(),
    )
    summary_rows.append(r)
S = pd.DataFrame(summary_rows)
S.to_csv(HERE / 'token_position_summary.csv', index=False)
pooled = S[
    [
        'rho_last',
        'rho_content',
        'rho_mean',
        'rho_max',
        'auc_last',
        'auc_content',
        'auc_mean',
        'auc_max',
        'mup_last',
        'mup_mean',
    ]
].mean()
pooled.to_csv(HERE / 'token_position_pooled.csv')

# Table 1: summary per model.
lines = [
    r'\begin{widetable}',
    r'\centering',
    r'\caption{%',
    r'    \textbf{Stakes probe refitted at each token position.}',
    r'    For each column, we refit the stakes probe on the activations of the training prompts at that position of the formatted prompt (with reasoning disabled, at block $\lfloor 0.7L \rfloor$).',
    r'    We then score the evaluation prompts at the same position.',
    r'    $\rho$: the order correlation, the mean Spearman correlation over the scenarios of the \evalset{Stakes ladder} set.',
    r'    AUROC: mean over the four external test sets.',
    r'    Last: the final token, which is the position that we use in the rest of the paper.',
    r'    User: the last user-content token.',
    r'    Mean and Max: mean and elementwise max over the user-content tokens.',
    r'    Tables~\ref{tab:token_positions_full} and~\ref{tab:token_positions_full_b} give the chat-template tokens between the last user-content token and the final token.',
    r'    Bold marks the best of the four positions in each row, compared before rounding.%',
    '}',
    r'\label{tab:token_positions}',
    r'\small',
    r'\begin{tabular}{@{}lccccccccc@{}}',
    r'\toprule',
    r' & \multicolumn{4}{c}{Order $\rho$} & & \multicolumn{4}{c}{External AUROC} \\',
    r'\cmidrule(lr){2-5} \cmidrule(l){7-10}',
    r'Model & Last & User & Mean & Max & & Last & User & Mean & Max \\',
    r'\midrule',
]


def cells(vals):
    best = max(vals)
    return [(r'\textbf{' + f2(v) + '}') if abs(v - best) < 1e-12 else f2(v) for v in vals]


for _, r in S.iterrows():
    a = cells([r.rho_last, r.rho_content, r.rho_mean, r.rho_max])
    b = cells([r.auc_last, r.auc_content, r.auc_mean, r.auc_max])
    lines.append(f'{r.model} & ' + ' & '.join(a) + ' & & ' + ' & '.join(b) + r' \\')
lines.append(r'\midrule')
a = [f2(pooled[c]) for c in ('rho_last', 'rho_content', 'rho_mean', 'rho_max')]
b = [f2(pooled[c]) for c in ('auc_last', 'auc_content', 'auc_mean', 'auc_max')]
lines.append(r'Mean of nine & ' + ' & '.join(a) + ' & & ' + ' & '.join(b) + r' \\')
lines += [r'\bottomrule', r'\end{tabular}', r'\end{widetable}', '']
(TAB / 'summary.tex').write_text('\n'.join(lines))

# Table 2: every position.
order_kind = {'last': 0, 'turn': 1, 'content': 2, 'earlier': 3, 'mean': 4, 'max': 5}
d['ok'] = d.kind.map(order_kind)
full = d.sort_values(['short', 'ok', 'k'], key=lambda s: s.map(ORDER.index) if s.name == 'short' else s)


def block(models):
    out = [
        r'\begin{tabular}{@{}llccc@{}}',
        r'\toprule',
        r'Position & Token & $\rho$ & Ext. & MUP \\',
        r'\midrule',
    ]
    for i, m in enumerate(models):
        g = full[full.short == m]
        out.append(rf'\tabband\multicolumn{{5}}{{@{{}}l}}{{\emph{{{m}}}}} \\')
        for j, (_, r) in enumerate(g.iterrows()):
            pos = (
                'last'
                if r.position == 'last'
                else (r.position if r.kind in ('turn', 'content', 'earlier') else r.position + ' pool')
            )
            pos = pos.replace('end-', r'end$-$')
            tok = (
                ''
                if r.kind in ('mean', 'max')
                else (r'\emph{content}' if r.kind in ('content', 'earlier') else tex_token(r.label))
            )
            out.append(
                f"{pos} & {tok} & {f2(r.ladder_rho)} & {f2(r.ext)} & {f2(r.models_under_pressure_auroc)}"
                + r' \\'
            )
    out += [r'\bottomrule', r'\end{tabular}']
    return out


lines = []
for part, (models, label) in enumerate(
    ((ORDER[:4], 'tab:token_positions_full'), (ORDER[4:], 'tab:token_positions_full_b'))
):
    if part == 0:
        cap = [
            r'    \textbf{Every token position, with one refit of the probe at each position: Gemma to Mistral.}',
            r'    Position end$-k$ is the token $k$ places before the final token.',
            r'    The token column gives the chat-template token at that position, and \emph{content} marks a token of the user content.',
            r'    $\rho$: the order correlation $\rho$. Ext.: the external AUROC. Both are as in Table~\ref{tab:token_positions}. MUP: the AUROC on the main Models Under Pressure test set alone.%',
        ]
    else:
        cap = [
            r'    \textbf{Every token position, with one refit of the probe at each position: Muse to Qwen4.}',
            r'    The columns are as in Table~\ref{tab:token_positions_full}.%',
        ]
    lines += [r'\begin{widetable}', r'\centering', r'\caption{%'] + cap + ['}', r'\label{' + label + '}', r'\small']
    lines += block(models) + [r'\end{widetable}', '']
(TAB / 'full.tex').write_text('\n'.join(lines))

# Figure 1: ladder rho and external AUROC by position, per model.
# One column wide (3.25 in), 3 x 3 models. Only four sites are named on the axis (last user token,
# final token, the two pools); the chat-template tokens between them are named in the tables.
from matplotlib.lines import Line2D

fig, axes = plt.subplots(3, 3, figsize=(3.25, 3.75), sharey=True)
for ax, name in zip(axes.flat, ORDER):
    g = d[d.short == name]
    seq = pd.concat(
        [
            g[g.kind.isin(['earlier'])].sort_values('k', ascending=False),
            g[g.kind == 'content'],
            g[g.kind == 'turn'].sort_values('k', ascending=False),
            g[g.kind == 'last'],
        ]
    )
    pools = pd.concat([g[g.kind == 'mean'], g[g.kind == 'max']])
    x = np.arange(len(seq))
    xp = len(seq) + 0.9 + 1.1 * np.arange(2)
    for y, c in (('ladder_rho', CRIMSON), ('ext', COBALT)):
        ax.plot(x, seq[y], '-o', color=c, ms=2.2, lw=0.9, zorder=3)
        ax.plot(xp, pools[y], 'D', color=c, ms=2.6, mfc='white', mew=0.9, zorder=3)
        ax.plot(x[-1], seq[y].iloc[-1], 'o', ms=5.0, mfc='none', mec=c, mew=0.8, zorder=4)
    ax.axvline(len(seq) - 0.1 + 0.25, color=SPINE, lw=0.5, ls=(0, (2, 2)))
    ci = int(np.flatnonzero((seq.kind == 'content').to_numpy())[0])
    ticks = [x[ci], x[-1], xp[0], xp[1]]
    ax.set_xticks(ticks)
    ax.set_xticklabels(['user', 'final', 'mean', 'max'], rotation=90, fontsize=6.5)
    ax.get_xticklabels()[1].set_fontweight('bold')
    ax.set_title(name, loc='left', color=INK, fontsize=7.5, pad=2.5)
    ax.set_ylim(0.15, 1.02)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.tick_params(axis='y', labelsize=6.5)
    ax.grid(axis='y', color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s_ in ('top', 'right', 'left'):
        ax.spines[s_].set_visible(False)
    ax.tick_params(axis='both', length=0, pad=1.5)
    ax.set_xlim(-0.6, xp[-1] + 0.6)
for ax in axes[:, 0]:
    ax.set_yticklabels(['0.25', '0.50', '0.75', '1.00'])
axes[1, 0].set_ylabel('Order correlation or AUROC', fontsize=7)
h = [
    Line2D([], [], color=CRIMSON, marker='o', ms=2.2, lw=0.9),
    Line2D([], [], color=COBALT, marker='o', ms=2.2, lw=0.9),
    Line2D([], [], color=MUTED, marker='D', mfc='white', ls='none', ms=2.6, mew=0.9),
    Line2D([], [], color=MUTED, marker='o', mfc='none', ls='none', ms=5.0, mew=0.8),
]
l = ['Order correlation', 'External AUROC', 'Pool over user tokens', 'Final token (paper)']
fig.legend(h, l, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0), fontsize=6.5,
           handlelength=1.6, columnspacing=1.2, labelspacing=0.3)
fig.tight_layout(rect=(0, 0, 1, 0.915), h_pad=0.5, w_pad=0.3)
fig.savefig(FIG / 'by_position.pdf')
fig.savefig(HERE / 'by_position.png', dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- chain of thought
COT = [
    'gemma-4-31B-it',
    'Muse-Glimmer-30B',
    'NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16',
    'Qwen3.8-27B',
    'Qwen4-35B-A3B',
]
L = pd.read_csv(M / 'out/figures_check/cot/cot_positions_long.csv')
L = L[L.prompts == 'closed CoT']
H = pd.read_csv(M / 'out/figures_check/cot/cot_best_position_heldout.csv')
H = H[H.prompts == 'closed CoT'].set_index('model')
SITES = [
    ('last-off', 'Last token, thinking off'),
    ('last-on', 'Last token, thinking on'),
    ('close', 'Think-close token'),
    ('close-1', 'Last CoT token'),
    ('cot-mean', 'Mean over the CoT'),
    ('cot-max', 'Max over the CoT'),
]


lines = [
    r'\begin{widetable}',
    r'\centering',
    r'\caption{%',
    r'    \textbf{The stakes probe fitted with reasoning disabled, applied at token positions in the chain of thought.}',
    r'    For each model, we fit one probe at the last prompt token with reasoning disabled, and we apply it unchanged at each token position of the same prompts with reasoning enabled.',
    r'    \emph{Off}, \emph{On}: the last prompt token with reasoning disabled and with reasoning enabled.',
    r'    \emph{Close}: the token that closes the chain of thought.',
    r'    \emph{Pre}: the last token of the chain of thought before that token.',
    r'    \emph{Mean}, \emph{Max}: the mean and the maximum of the score over the chain of thought.',
    r'    \emph{Best}: the token position in the chain of thought with the highest value on separate data, evaluated on the held-out data.',
    r'    For the order correlation, the separate data are the other scenarios of the \evalset{Stakes ladder} set, since we leave one scenario out at a time. For the AUROC on Models Under Pressure, the separate data are the other half of a stratified split, and we average over 50 such splits.',
    r'    \emph{Pick}: the token position that is chosen most often, and the share of the choices in which it is chosen.',
    r'    T$k$ is the $k$th token of the chain of thought, First is the mean over its first twentieth, and Close, Mean and Max are the columns of the same names.',
    r'    We use only the prompts whose chain of thought closed and contains at least 32 tokens.',
    r'    On the \evalset{Stakes ladder} set, these are 220 prompts in each model except Qwen3.8, which has 123, from the scenarios in which at least three steps remain after this filter.',
    r'    On the Models Under Pressure test set, they are 999, 989, 999, 973 and 995 prompts, from Gemma to Qwen4.%',
    '}',
    r'\label{tab:cot_sites}',
    r'\footnotesize',
    r'\setlength{\tabcolsep}{2.1pt}',
    r'\begin{tabular}{@{}l' + 'c' * (len(SITES) + 1) + 'l@{}}',
    r'\toprule',
    'Model & Off & On & Close & Pre & Mean & Max & Best & Pick' + r' \\',
]
pick = {'start+0': 'T1', 'start+1': 'T2', 'start+2': 'T3', 'cot-mean': 'Mean', 'bin 0.00': 'First', 'close': 'Close', 'cot-max': 'Max'}
ncol = len(SITES) + 3
for metric, head in (('ladder_rho', r'Order correlation $\rho$'), ('auroc', 'Models Under Pressure AUROC')):
    key = 'ladder' if metric == 'ladder_rho' else 'auroc'
    lines += [r'\midrule', r'\tabband\multicolumn{' + str(ncol) + r'}{@{}l}{\emph{' + head + r'}} \\']
    for m in COT:
        row = [SHORT[m]]
        for pos, _ in SITES:
            row.append(f2(L[(L.model == m) & (L.position == pos)].iloc[0][metric]))
        row.append(f2(H.loc[m, f'{key}_best_heldout']))
        p_ = H.loc[m, f'{key}_pick']
        row.append(f"{pick.get(p_, p_)} {H.loc[m, f'{key}_pick_share'] * 100:.0f}\\%")
        lines.append(' & '.join(row) + r' \\')
lines += [r'\bottomrule', r'\end{tabular}', r'\end{widetable}', '']
(TAB / 'cot_sites.tex').write_text('\n'.join(lines))

# Numbers dump for the prose.
dump = L[L.position.isin([p for p, _ in SITES] + ['bin 0.00', 'bin 0.50', 'bin 0.95', 'start+0'])][
    [
        'model',
        'position',
        'ladder_rho',
        'ladder_lo',
        'ladder_hi',
        'auroc',
        'auroc_lo',
        'auroc_hi',
        'ladder_minus_last_off',
        'ladder_minus_last_off_lo',
        'ladder_minus_last_off_hi',
        'auroc_minus_last_off',
        'auroc_minus_last_off_lo',
        'auroc_minus_last_off_hi',
        'ladder_minus_last_on',
        'ladder_minus_last_on_lo',
        'ladder_minus_last_on_hi',
        'auroc_minus_last_on',
        'auroc_minus_last_on_lo',
        'auroc_minus_last_on_hi',
    ]
]
dump.to_csv(HERE / 'cot_numbers.csv', index=False)

# Figure 2: signal along the CoT.
# One column wide (3.25 in): one row per model, ladder rho left and AUROC right.
START = [f'start+{k}' for k in range(32)]
BINS = [f'bin {k / 20:.2f}' for k in range(20)]
CLOSE = [f'close-{k}' for k in range(32, 0, -1)] + ['close']
xs = {'last-off': -5.0, 'last-on': -2.6}
xs.update({p: 0.0 + 6.0 * k / 31 for k, p in enumerate(START)})
xs.update({p: 7.6 + 8.0 * (k + 0.5) / 20 for k, p in enumerate(BINS)})
xs.update({p: 17.2 + 6.0 * k / 32 for k, p in enumerate(CLOSE)})
fig, axes = plt.subplots(len(COT), 2, figsize=(3.25, 5.0), sharex=True, sharey='col')
for j, m in enumerate(COT):
    g = L[L.model == m].set_index('position')
    for i, (metric, key, c) in enumerate((('ladder_rho', 'ladder', SLATE), ('auroc', 'auroc', SLATE))):
        ax = axes[j, i]
        off = g.loc['last-off', metric]
        ax.axhline(off, color=INK, lw=0.7, ls=(0, (3, 2)), zorder=1)
        for seg in (START, BINS, CLOSE):
            xx = [xs[p] for p in seg]
            ax.fill_between(xx, g.loc[seg, key + '_lo'], g.loc[seg, key + '_hi'], color=c, alpha=0.13, lw=0)
            ax.plot(xx, g.loc[seg, metric], color=c, lw=0.8)
        ax.plot(xs['close'], g.loc['close', metric], 'o', color=c, ms=3.2, zorder=4)
        for site, col in (('last-off', INK), ('last-on', AMBER)):
            v = g.loc[site, metric]
            ax.errorbar(
                [xs[site]],
                [v],
                yerr=[[v - g.loc[site, key + '_lo']], [g.loc[site, key + '_hi'] - v]],
                fmt='s',
                color=col,
                ms=2.8,
                lw=0.7,
                capsize=0,
                zorder=4,
            )
        for b in (-1.0, 6.8, 16.4):
            ax.axvline(b, color=SPINE, lw=0.5)
        ax.grid(axis='y', color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for s_ in ('top', 'right', 'left'):
            ax.spines[s_].set_visible(False)
        ax.tick_params(axis='both', length=0, labelsize=6.5, pad=1.5)
        if i == 0:
            ax.set_title(SHORT[m], loc='left', color=INK, fontsize=7.5, pad=2.5)
axes[0, 0].set_ylim(-0.5, 1.0)
axes[0, 0].set_yticks([0, 0.5, 1.0])
axes[0, 1].set_ylim(0.6, 1.0)
axes[0, 1].set_yticks([0.6, 0.8, 1.0])
check_inside(*axes.flat)
for ax, head in zip(axes[0], ('Order correlation', 'MUP AUROC')):
    ax.text(1.0, 1.0, head, transform=ax.transAxes, ha='right', va='bottom', fontsize=7, color=INK,
            fontweight='bold')
for ax in axes[-1]:
    ax.set_xticks([xs['last-off'], xs['last-on'], 3.0, 11.6, 20.2, xs['close']])
    ax.set_xticklabels(['off', 'on', 'first 32', 'twentieths', 'last 32', 'close'], rotation=90,
                       ha='center', fontsize=6.5)
from matplotlib.lines import Line2D

handles = [
    Line2D([], [], color=INK, marker='s', ls=(0, (3, 2)), ms=2.8, lw=0.7, label='Final token, thinking off'),
    Line2D([], [], color=AMBER, marker='s', ls='none', ms=2.8, label='Final token, thinking on'),
    Line2D([], [], color=SLATE, lw=0.8, label='Along the CoT (95% band)'),
    Line2D([], [], color=SLATE, marker='o', ls='none', ms=3.2, label='Think-close token'),
]
fig.legend(handles=handles, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0), fontsize=6.5,
           handlelength=1.6, columnspacing=1.0, labelspacing=0.3)
fig.tight_layout(rect=(0, 0, 1, 0.935), h_pad=0.35, w_pad=0.6)
fig.savefig(FIG / 'along_cot.pdf')
fig.savefig(HERE / 'along_cot.png', dpi=200)
plt.close(fig)
print(S.to_string())
print(pooled)
