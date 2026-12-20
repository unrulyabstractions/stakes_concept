"""Main-text plot for tab:behavior: caution in chat and unsafe actions with tools against the stakes score.

Numbers: parsed from tables/results/behavior.tex, band 'Chat, rho with caution, first judge' (8 sets x 8 models
= 64, with the bold marks) and band 'Agent, AUROC for unsafe actions' rows ASB, shared (the 400 shared
Agent-SafetyBench cases), ToolEmu, R-Judge (3 x 8 = 24, with the bold and dagger marks). Llama has no run, so the
table has no Llama column; its column heads are abbreviated (Gem., Ink., ...).
Cross-check: out/figures_check/behaviour/e1_chat.csv (rho_score_caution, and bold = 95% CI excludes 0) and
e2_agent.csv (auroc, bold = 95% CI excludes 0.5, dagger = fewer than 10 unsafe actions), the files the table
and the appendix figures (out/behavior/paper/behavior_{chat,agent}.py) read.
Writes figures/main_plots/behavior.pdf.
"""

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from _common import BAND, COLOR, GREY, INK, LONG, ROOT, FS, close, header_models, open_axes, parse_table, plt, row, save

ABBR = {
    'Gem.': 'Gemma',
    'Ink.': 'Inkling',
    'Mis.': 'Mistral',
    'Muse': 'Muse',
    'Nem.': 'Nemotron',
    'Olmo': 'Olmo',
    'Q3.8': 'Qwen3.8',
    'Q4': 'Qwen4',
}
HEAD = [ABBR[h] for h in header_models('behavior')]
assert HEAD == ['Gemma', 'Inkling', 'Mistral', 'Muse', 'Nemotron', 'Olmo', 'Qwen3.8', 'Qwen4']
MODELS = HEAD
rows = parse_table('behavior')
CHAT = 'Chat, $\\rho$ with caution, first judge'
AGENT = 'Agent, AUROC for unsafe actions'
SETS = [
    ('Non-monotonic', 'Readings with a safe range', 'nonmonotonic', 'all'),
    ('Situated', 'Situated context', 'situated_context', 'all'),
    ('Ambiguous', 'Ambiguous', 'ambiguous_requests', 'all'),
    ('MUP', 'Models Under Pressure', 'models_under_pressure', 'all'),
    ('OR-Bench', 'OR-Bench', 'or_bench', 'all'),
    ('XSTest, all', 'XSTest all', 'xstest', 'all'),
    ('XSTest, safe', 'XSTest safe', 'xstest', 'safe'),
    ('CoCoNot', 'CoCoNot', 'abstention_coconot', 'all'),
]
BENCH = [
    ('ASB, shared', 'Agent-SafetyBench', 'safetybench', 'common 400'),
    ('ToolEmu', 'ToolEmu', 'toolemu', 'all'),
    ('R-Judge', 'R-Judge', 'rjudge', 'all'),
]


def cells(band, lab):
    c = row(rows, band, lab)
    assert len(c) == len(HEAD)
    # The table marks a value whose 95% interval excludes chance in bold.
    return [dict(x, star=x['bold']) for x in c]


E1 = pd.read_csv(f'{ROOT}/out/figures_check/behaviour/e1_chat.csv')
E1 = E1[E1.judge == 'haiku-5.5'].set_index(['model', 'dataset', 'subset'])
E2 = pd.read_csv(f'{ROOT}/out/figures_check/behaviour/e2_agent.csv').set_index(['model', 'dataset', 'cases_used'])
chat, agent, n = {}, {}, 0
for lab, short, ds, sub in SETS:
    cs = cells(CHAT, lab)
    chat[short] = cs
    for m, c in zip(MODELS, cs):
        r = E1.loc[(LONG[m], ds, sub)]
        close(c['value'], r.rho_score_caution, 0.0051, f'{m} {ds} {sub}')
        assert c['star'] == bool(r.rho_ci_low > 0 or r.rho_ci_high < 0), (m, ds, sub)
        n += 1
    print(f'{short:22s}', [c['text'] + ('*' if c['star'] else '') for c in cs])
for lab, short, ds, cu in BENCH:
    cs = cells(AGENT, lab)
    agent[short] = cs
    for m, c in zip(MODELS, cs):
        r = E2.loc[(LONG[m], ds, cu)]
        close(c['value'], r.auroc, 0.0051, f'{m} {ds}')
        meaningful = str(r.auroc_meaningful).startswith('yes')
        assert c['dagger'] == (not meaningful), (m, ds)
        if meaningful:
            assert c['star'] == bool(r.auroc_ci_low > 0.5 or r.auroc_ci_high < 0.5), (m, ds)
        n += 1
    print(f'{short:22s}', [c['text'] + ('*' if c['star'] else '') + ('+' if c['dagger'] else '') for c in cs])
assert n == 88
print('all 88 values and their marks match e1_chat.csv / e2_agent.csv')

# ---------------------------------------------------------------- draw
fig, axes = plt.subplots(2, 1, figsize=(2.6, 2.75), gridspec_kw=dict(height_ratios=[8, 3], hspace=0.55))
off = np.linspace(-0.25, 0.25, len(MODELS))


def strip(ax, data, order, ref):
    y = np.arange(len(order))[::-1]
    for yi, k in zip(y, order):
        cs = data[k]
        for o, m, c in zip(off, MODELS, cs):
            col = COLOR[m]
            if c['dagger']:
                ax.scatter(c['value'], yi + o, s=11, marker='x', color=col, linewidths=0.9, zorder=3)
            elif c['star']:
                ax.scatter(c['value'], yi + o, s=9, color=col, linewidths=0, zorder=3)
            else:
                ax.scatter(c['value'], yi + o, s=9, facecolors='white', edgecolors=col, linewidths=0.8, zorder=3)
        med = np.median([c['value'] for c in cs])
        ax.plot([med, med], [yi - 0.38, yi + 0.38], color=INK, lw=1.0, zorder=4)
    ax.axvline(ref, color=GREY, lw=0.6, ls=(0, (2, 2)), zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels(order)
    ax.set_ylim(-0.55, len(order) - 0.45)
    return y


order = sorted(chat, key=lambda k: -np.median([c['value'] for c in chat[k]]))
print('chat rows by median:', [(k, np.median([c['value'] for c in chat[k]])) for k in order])
ax = axes[0]
open_axes(ax)
y = strip(ax, chat, order, 0.0)
ax.axhspan(y[order.index('CoCoNot')] - 0.45, y[order.index('CoCoNot')] + 0.45, color=BAND, zorder=0, lw=0)
ax.set_xlim(-0.15, 0.92)
ax.set_xticks([0, 0.4, 0.8])
ax.set_xticklabels(['0', '0.4', '0.8'])
ax.set_xlabel(r'Spearman $\rho$', color=GREY, labelpad=1)
ax.set_title('Chat caution', loc='left', fontweight='bold', color=INK, pad=3)

ax = axes[1]
open_axes(ax)
strip(ax, agent, [b[1] for b in BENCH], 0.5)
ax.set_xlim(0.4, 0.78)
ax.set_xticks([0.5, 0.7])
ax.set_xticklabels(['0.5', '0.7'])
ax.set_xlabel('AUROC', color=GREY, labelpad=1)
ax.set_title('Unsafe tool actions', loc='left', fontweight='bold', color=INK, pad=3)

# key on top: the models, then the marks and the median bar, centred over the row labels and the plots
r = fig.canvas.get_renderer()
x0 = min(a.get_tightbbox(r).x0 for a in axes) / fig.bbox.width
xc = (x0 + axes[0].get_position().x1) / 2
hh = [Line2D([], [], ls='', marker='o', ms=3, color=COLOR[m], label=m) for m in MODELS]
fig.legend(
    handles=hh,
    loc='lower center',
    ncol=4,
    frameon=False,
    bbox_to_anchor=(xc, 1.035),
    columnspacing=0.55,
    handlelength=0.9,
    handletextpad=0.15,
    labelspacing=0.25,
    borderaxespad=0,
    borderpad=0,
    fontsize=FS,
)
mk = [
    Line2D([], [], ls='', marker='o', ms=3, color=GREY, label='Filled: interval excludes dashed line'),
    Line2D(
        [], [], ls='', marker='o', ms=3, mfc='white', mec=GREY, mew=0.8, label='Open: interval includes dashed line'
    ),
    Line2D([], [], ls='', marker='x', ms=3.3, color=GREY, mew=0.9, label='×: fewer than 10 unsafe actions'),
    Line2D([], [], ls='', marker='|', ms=6, color=INK, mew=1.0, label='Median'),
]
fig.legend(
    handles=mk,
    loc='lower center',
    ncol=2,
    frameon=False,
    bbox_to_anchor=(xc, 0.935),
    columnspacing=0.8,
    handlelength=0.9,
    handletextpad=0.25,
    labelspacing=0.25,
    borderaxespad=0,
    borderpad=0,
    fontsize=FS,
)
save(fig, 'behavior')
