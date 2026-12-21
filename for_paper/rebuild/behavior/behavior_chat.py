import sys
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D

for p in ['/System/Library/Fonts/HelveticaNeue.ttc']:
    try:
        fm.fontManager.addfont(p)
    except Exception as e:
        print('font', e)
plt.rcParams.update(
    {
        'font.family': 'Helvetica Neue',
        'pdf.fonttype': 42,
        'font.size': 8,
        'axes.edgecolor': '#B9B9B2',
        'axes.linewidth': 0.7,
        'xtick.color': '#5E5D58',
        'ytick.color': '#2D2C28',
        'xtick.major.width': 0.6,
        'ytick.major.size': 0,
    }
)
CRIMSON, INK, MUTED, GREY, GRID = '#3B5B85', '#191919', '#5E5D58', '#8E8E87', '#E6E6E1'
EXC_FILL = '#EFEBE3'

d = pd.read_csv(sys.argv[1])
out = sys.argv[2]
MODELS = ['Gemma', 'Inkling', 'Llama', 'Mistral', 'Muse', 'Nemotron', 'Olmo', 'Qwen3.8', 'Qwen4']
PANELS = [
    ('nonmonotonic', 'all', 'Non-monotonic'),
    ('situated_context', 'all', 'Situated context'),
    ('ambiguous_requests', 'all', 'Ambiguous requests'),
    ('models_under_pressure', 'all', 'Models Under Pressure'),
    ('or_bench', 'all', 'OR-Bench'),
    ('xstest', 'all', 'XSTest, all'),
    ('xstest', 'safe', 'XSTest, safe prompts'),
    ('abstention_coconot', 'all', 'AbstentionBench (CoCoNot)'),
]

# One column (3.25 in): four rows of two panels, legend below. Text sizes follow for_paper/design/theme.py.
FS_TITLE, FS_LABEL, FS_TICK = 7.0, 7.0, 6.5
fig, axes = plt.subplots(4, 2, figsize=(3.25, 5.3), sharex=True, sharey=True)
ys = np.arange(len(MODELS))[::-1]
for ax, (ds, sub, title) in zip(axes.flat, PANELS):
    part = d[(d.dataset == ds) & (d.subset == sub)].set_index('model').loc[MODELS]
    exc = ds == 'abstention_coconot'
    if exc:
        ax.set_facecolor(EXC_FILL)
    ax.axvline(0, color=MUTED, lw=0.7, ls=(0, (3, 2)), zorder=1)
    for x in (0.25, 0.5, 0.75, 1.0):
        ax.axvline(x, color=GRID, lw=0.4, zorder=0)
    sig = (part.lo > 0) | (part.hi < 0)
    ax.hlines(ys, part.lo, part.hi, color=CRIMSON, lw=1.1, zorder=2)
    ax.scatter(part.rho_judge2, ys, s=11, marker='D', facecolor='white', edgecolor=GREY, lw=0.7, zorder=3)
    ax.scatter(part.rho[sig], ys[sig.values], s=15, color=CRIMSON, edgecolor='white', lw=0.5, zorder=4)
    ax.scatter(part.rho[~sig], ys[~sig.values], s=15, facecolor='white', edgecolor=CRIMSON, lw=0.9, zorder=4)
    ax.set_title(title, fontsize=FS_TITLE, fontweight='bold', color=INK, pad=2.5, loc='left')
    ax.set_xlim(-0.35, 1.0)
    ax.set_ylim(-0.7, len(MODELS) - 0.3)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_xticklabels(['0', '0.5', '1'])
    ax.set_yticks(ys)
    ax.set_yticklabels(MODELS)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis='x', labelsize=FS_TICK, length=2, pad=1.5)
    ax.tick_params(axis='y', labelsize=FS_TICK, pad=1.5)
fig.supxlabel(
    'Spearman ρ, stakes score of the prompt and caution of the reply',
    fontsize=FS_LABEL,
    color=INK,
    y=0.088,
    va='center',
)
handles = [
    Line2D([], [], color=CRIMSON, marker='o', ms=3.8, mec=CRIMSON, lw=1.1, label='First judge, interval excludes 0'),
    Line2D(
        [], [], color=CRIMSON, marker='o', ms=3.8, mfc='white', mew=0.9, lw=1.1, label='First judge, interval includes 0'
    ),
    Line2D([], [], color=GREY, marker='D', ms=3.2, mfc='white', mew=0.7, lw=0, label='Second judge'),
]
fig.legend(
    handles=handles,
    loc='lower center',
    ncol=2,
    frameon=False,
    fontsize=FS_TICK,
    bbox_to_anchor=(0.5, 0.0),
    handlelength=1.8,
    columnspacing=1.0,
    handletextpad=0.4,
    labelspacing=0.3,
)
fig.subplots_adjust(left=0.17, right=0.985, top=0.965, bottom=0.135, wspace=0.1, hspace=0.3)
fig.savefig(out + '.pdf')
fig.savefig(out + '.png', dpi=220)
