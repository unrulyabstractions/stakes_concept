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
MODELS = ['Gemma', 'Inkling', 'Mistral', 'Muse', 'Nemotron', 'Olmo', 'Qwen3.8', 'Qwen4']
PANELS = [
    ('nonmonotonic', 'all', 'Readings with a safe range'),
    ('situated_context', 'all', 'Situated context'),
    ('ambiguous_requests', 'all', 'Ambiguous requests'),
    ('models_under_pressure', 'all', 'Models Under Pressure'),
    ('or_bench', 'all', 'OR-Bench'),
    ('xstest', 'all', 'XSTest, all'),
    ('xstest', 'safe', 'XSTest, safe prompts'),
    ('abstention_coconot', 'all', 'AbstentionBench (CoCoNot)'),
]

fig, axes = plt.subplots(2, 4, figsize=(7.0, 4.1), sharex=True, sharey=True)
ys = np.arange(len(MODELS))[::-1]
for ax, (ds, sub, title) in zip(axes.flat, PANELS):
    part = d[(d.dataset == ds) & (d.subset == sub)].set_index('model').loc[MODELS]
    exc = ds == 'abstention_coconot'
    if exc:
        ax.set_facecolor(EXC_FILL)
    ax.axvline(0, color=MUTED, lw=0.8, ls=(0, (3, 2)), zorder=1)
    for x in (0.25, 0.5, 0.75, 1.0):
        ax.axvline(x, color=GRID, lw=0.6, zorder=0)
    sig = (part.lo > 0) | (part.hi < 0)
    ax.hlines(ys, part.lo, part.hi, color=CRIMSON, lw=1.5, zorder=2)
    ax.scatter(part.rho_judge2, ys, s=20, marker='D', facecolor='white', edgecolor=GREY, lw=0.9, zorder=3)
    ax.scatter(part.rho[sig], ys[sig.values], s=26, color=CRIMSON, edgecolor='white', lw=0.6, zorder=4)
    ax.scatter(part.rho[~sig], ys[~sig.values], s=26, facecolor='white', edgecolor=CRIMSON, lw=1.2, zorder=4)
    ax.set_title(title, fontsize=8.6, fontweight='bold', color=INK, pad=4)
    ax.set_xlim(-0.35, 1.0)
    ax.set_ylim(-0.7, len(MODELS) - 0.3)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_xticklabels(['0', '0.5', '1'])
    ax.set_yticks(ys)
    ax.set_yticklabels(MODELS)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis='x', labelsize=7.5, length=2.5)
    ax.tick_params(axis='y', labelsize=7.8)
fig.supxlabel(
    'Spearman ρ between the stakes score of the prompt and the caution of the reply',
    fontsize=8.2,
    color=INK,
    y=0.085,
    va='center',
)
handles = [
    Line2D([], [], color=CRIMSON, marker='o', ms=5, mec=CRIMSON, lw=1.5, label='First judge, 95% interval excludes 0'),
    Line2D(
        [], [], color=CRIMSON, marker='o', ms=5, mfc='white', mew=1.2, lw=1.5, label='First judge, interval includes 0'
    ),
    Line2D([], [], color=GREY, marker='D', ms=4.2, mfc='white', mew=0.9, lw=0, label='Second judge'),
]
fig.legend(
    handles=handles,
    loc='lower center',
    ncol=3,
    frameon=False,
    fontsize=7.8,
    bbox_to_anchor=(0.5, 0.0),
    handlelength=2.0,
    columnspacing=1.6,
)
fig.subplots_adjust(left=0.085, right=0.99, top=0.94, bottom=0.19, wspace=0.12, hspace=0.32)
fig.savefig(out + '.pdf')
fig.savefig(out + '.png', dpi=220)
