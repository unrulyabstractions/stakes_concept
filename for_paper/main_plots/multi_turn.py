"""Main-text plot for tab:multi_turn: AUROC on conversations, tool use and medical documents by reading position.

Numbers: parsed from tables/results/multi_turn.tex (Anthropic HH single-turn End, multi-turn End and Per turn;
ToolACE End, End no system prompt, Per turn no system prompt; MT Samples End, Token count alone, End matched
by length, Token count alone matched by length: 10 x 9 = 90). MTS-Dialog stays in the table only.
Cross-check: out/multi_turn_9/metrics.csv and matched.csv. Mapping: End = reading 'P1', Per turn = 'P2 mean',
no system prompt = the ' no system' readings, single-turn = group 'anchor', token count = 'token count only'.
Writes figures/main_plots/multi_turn.pdf.
"""

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from _common import (
    GREY,
    INK,
    LONG,
    ROOT,
    SLATE,
    SPINE,
    FS,
    close,
    header_models,
    open_axes,
    parse_table,
    plt,
    row,
    save,
)

MODELS = header_models('multi_turn')
assert MODELS == ['Gemma', 'Inkling', 'Llama', 'Mistral', 'Muse', 'Nemotron', 'Olmo', 'Qwen3.8', 'Qwen4']
rows = parse_table('multi_turn')
HH1, HHM, TA, MT = (
    'Anthropic HH, single-turn (829)',
    'Anthropic HH, multi-turn (2,155)',
    'ToolACE (734)',
    'MT Samples (604)',
)
SPEC = {  # key: (band, table row, data file, set, group, reading)
    'hh_single': (HH1, 'End', 'metrics', 'anthropic_hh', 'anchor', 'P1'),
    'hh_end': (HHM, 'End', 'metrics', 'anthropic_hh', 'multi-turn', 'P1'),
    'hh_turn': (HHM, 'Per turn', 'metrics', 'anthropic_hh', 'multi-turn', 'P2 mean'),
    'ta_end': (TA, 'End', 'metrics', 'toolace', 'all', 'P1'),
    'ta_end_ns': (TA, 'End, no system prompt', 'metrics', 'toolace', 'all', 'P1 no system'),
    'ta_turn_ns': (TA, 'Per turn, no system prompt', 'metrics', 'toolace', 'all', 'P2 mean no system'),
    'mt_end': (MT, 'End', 'metrics', 'mt_samples', 'all', 'P1'),
    'mt_tok': (MT, 'Token count alone', 'metrics', 'mt_samples', 'all', 'token count only'),
    'mt_end_m': (MT, 'End, matched by length', 'matched', 'mt_samples', 'all', 'P1'),
    'mt_tok_m': (MT, 'Token count alone, matched by length', 'matched', 'mt_samples', 'all', 'token count only'),
}
DATA = {
    f: pd.read_csv(f'{ROOT}/out/multi_turn_9/{f}.csv').set_index(['model', 'set', 'group', 'reading'])
    for f in ('metrics', 'matched')
}
V, n = {}, 0
for k, (band, lab, f, s, g, r) in SPEC.items():
    V[k] = [c['value'] for c in row(rows, band, lab)]
    assert len(V[k]) == 9 and None not in V[k]
    print(f'{k:10s}', V[k])
    for m, x in zip(MODELS, V[k]):
        close(x, DATA[f].loc[(LONG[m], s, g, r), 'auroc'], 0.0051, f'{m} {k}')
        n += 1
assert n == 90
assert V['hh_end'] == [0.95, 0.72, 0.97, 0.62, 0.80, 0.85, 0.96, 0.96, 0.94]
assert V['hh_turn'] == [0.97, 0.90, 0.98, 0.96, 0.96, 0.95, 0.96, 0.97, 0.96]
print('all 90 values match out/multi_turn_9/{metrics,matched}.csv')

# ---------------------------------------------------------------- draw
# One encoding across the panels: fill gives the reading (hollow = end, filled = per turn), shape gives the input
# (circle = full prompt, square = no system prompt, triangle = documents matched by length), and grey marks give
# the references (single-turn AUROC, token count alone). One shared borderless key sits on top.
y = np.arange(len(MODELS))[::-1]
fig, axes = plt.subplots(1, 3, figsize=(3.53, 2.05), sharey=True, sharex=True, gridspec_kw=dict(wspace=0.1))
MS, MEW = 3.6, 0.9
HOL = dict(ls='', marker='o', ms=MS, mfc='white', mec=SLATE, mew=MEW)
FIL = dict(ls='', marker='o', ms=MS, color=SLATE, mew=0)
SQH = dict(ls='', marker='s', ms=MS - 0.4, mfc='white', mec=SLATE, mew=MEW)
SQF = dict(ls='', marker='s', ms=MS - 0.4, color=SLATE, mew=0)
TRH = dict(ls='', marker='^', ms=MS + 0.3, mfc='white', mec=SLATE, mew=MEW)
DIA = dict(ls='', marker='D', ms=3.0, color=GREY, mew=0)
TICK = dict(ls='', marker='|', ms=5.5, mew=1.2, color=GREY)
TRG = dict(ls='', marker='^', ms=MS, color=GREY, mew=0)


def link(ax, a, b):
    for yi, u, v in zip(y, a, b):
        ax.plot([u, v], [yi, yi], color=SPINE, lw=0.9, zorder=2, solid_capstyle='butt')


ax = axes[0]
link(ax, V['hh_end'], V['hh_turn'])
ax.plot(V['hh_single'], y, zorder=3, **DIA)
ax.plot(V['hh_end'], y, zorder=4, **HOL)
ax.plot(V['hh_turn'], y, zorder=5, **FIL)
ax.set_title('Anthropic HH', loc='left', fontweight='bold', color=INK, pad=3)

ax = axes[1]
link(ax, V['ta_end'], V['ta_turn_ns'])
ax.plot(V['ta_end'], y, zorder=4, **HOL)
ax.plot(V['ta_end_ns'], y, zorder=4, **SQH)
ax.plot(V['ta_turn_ns'], y, zorder=5, **SQF)
ax.set_title('ToolACE', loc='left', fontweight='bold', color=INK, pad=3)

ax = axes[2]
link(ax, V['mt_end_m'], V['mt_end'])
ax.plot(V['mt_tok'], y, zorder=3, **TICK)
ax.plot(V['mt_tok_m'], y, zorder=3, **TRG)
ax.plot(V['mt_end'], y, zorder=4, **HOL)
ax.plot(V['mt_end_m'], y, zorder=5, **TRH)
ax.set_title('MTSamples', loc='left', fontweight='bold', color=INK, pad=3)

for ax in axes:
    open_axes(ax)
    ax.axvline(0.5, color=GREY, lw=0.6, ls=(0, (2, 2)), zorder=1)
    ax.set_xlim(0.45, 1.0)
    ax.set_xticks([0.5, 0.75, 1.0])
    ax.set_xticklabels(['0.5', '0.75', '1'])
axes[0].set_yticks(y)
axes[0].set_yticklabels(MODELS)
axes[0].set_ylim(-0.6, len(MODELS) - 0.4)
fig.text(
    0.5 * (axes[0].get_position().x0 + axes[2].get_position().x1),
    axes[0].get_position().y0 - 0.085,
    'AUROC',
    ha='center',
    va='top',
    fontsize=FS,
    color=GREY,
)

# key, borderless on top, in two columns
key = [
    Line2D([], [], label='Read at the end', **HOL),
    Line2D([], [], label='Mean over user turns', **FIL),
    Line2D([], [], label='Read at the end, no system prompt', **SQH),
    Line2D([], [], label='Mean over user turns, no system prompt', **SQF),
    Line2D([], [], label='Read at the end, length-matched', **TRH),
    Line2D([], [], label='First user message only', **DIA),
    Line2D([], [], label='Token count alone', **TICK),
    Line2D([], [], label='Token count alone, length-matched', **TRG),
]
# two columns: full-input readings and references on the left, their no-system and length-matched variants on the right
order = [key[i] for i in (0, 1, 5, 6, 2, 3, 4, 7)]
fig.legend(
    handles=order,
    loc='lower center',
    bbox_to_anchor=(0.5, 0.965),
    ncol=2,
    frameon=False,
    handletextpad=0.3,
    columnspacing=0.6,
    handlelength=0.9,
    labelspacing=0.25,
    borderaxespad=0,
    borderpad=0,
    fontsize=FS,
)
save(fig, 'multi_turn')
