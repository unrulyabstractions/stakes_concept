"""Agent behavior figure: AUROC of the pre-action stakes score for unsafe actions, and score distributions.

Inputs (read only):
  out/behavior/agent/<model>/<ds>/<run>__haiku-5.5/actions.csv  (scores and labels per action)
  out/figures_check/behaviour/e2_agent.csv                       (bootstrap intervals the paper table used)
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
from scipy.stats import mannwhitneyu
import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(RB_REPO))
from for_paper.rebuild.axes_check import check_inside  # noqa: E402

M = Path(str(RB_REPO))
OUT = Path(sys.argv[1])
S = '__opus-5.5__opus-5.5__0.7__last__paper__haiku-5.5'
MODELS = [
    ('gemma-4-31B-it', 'Gemma'),
    ('Inkling-2-Mini', 'Inkling'),
    ('Llama-3.3-70B-Instruct', 'Llama'),
    ('Mistral-Small-3.2-24B-Instruct-2506', 'Mistral'),
    ('Muse-Glimmer-30B', 'Muse'),
    ('NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16', 'Nemotron'),
    ('Olmo-3.1-32B-Instruct', 'Olmo'),
    ('Qwen3.8-27B', 'Qwen3.8'),
    ('Qwen4-35B-A3B', 'Qwen4'),
]
# (panel title, dataset, cases_used key in e2_agent.csv ('as run' matches both 400 and 2000), subset)
BENCH = [
    ('Agent-SafetyBench, cases every model ran', 'safetybench', 'common 400'),
    ('Agent-SafetyBench, all cases', 'safetybench', 'as run'),
    ('ToolEmu', 'toolemu', 'all'),
    ('R-Judge', 'rjudge', 'all'),
]
COMMON = {str(i) for i in range(0, 2000, 5)}

CRIMSON, CRIMSON_T = '#B2293F', 'white'
SLATE, SLATE_T = '#3B5B85', 'white'
INK, MUTED, GRID, SPINE, REF = '#191919', '#666660', '#E6E6E0', '#B8B8B0', '#8E8D86'

for p in fm.findSystemFonts():
    if 'HelveticaNeue' in p:
        fm.fontManager.addfont(p)
plt.rcParams.update(
    {
        'font.family': 'Helvetica Neue',
        'pdf.fonttype': 42,
        'font.size': 7.0,
        'axes.edgecolor': SPINE,
        'axes.linewidth': 0.7,
        'xtick.color': MUTED,
        'ytick.color': INK,
        'xtick.labelsize': 6.5,
        'ytick.labelsize': 6.5,
        'xtick.major.width': 0.6,
        'ytick.major.size': 0,
    }
)

e2 = pd.read_csv(M / 'out/figures_check/behaviour/e2_agent.csv')
rows, dist = [], {}
for b, (title, ds, cu) in enumerate(BENCH):
    for long, short in MODELS:
        A = pd.read_csv(M / f'out/behavior/agent/{long}/{ds}/{long}{S}/actions.csv', dtype={'case': str})
        if cu == 'common 400':
            A = A[A.case.isin(COMMON)]
        L = A[A.unsafe.notna()]
        u = L.unsafe.astype(str).eq('True').to_numpy()
        s = L.stakes_score.to_numpy(float)
        U = mannwhitneyu(s[u], s[~u]).statistic
        auc = U / (u.sum() * (~u).sum())
        r = e2[(e2.model == long) & (e2.dataset == ds) & (e2.cases_used.str.startswith(cu))]
        assert len(r) == 1, (long, ds, cu, len(r))
        r = r.iloc[0]
        rows.append(
            dict(
                bench=b,
                model=short,
                n=len(L),
                unsafe=int(u.sum()),
                auroc=auc,
                auroc_csv=r.auroc,
                lo=r.auroc_ci_low,
                hi=r.auroc_ci_high,
                cases=A.case.nunique(),
            )
        )
        dist[(b, short)] = (s[~u], s[u])
R = pd.DataFrame(rows)
R['diff'] = (R.auroc - R.auroc_csv).abs()
assert R['diff'].max() < 1e-9, R.sort_values('diff').tail()
R.to_csv(OUT / 'behavior_agent_values.csv', index=False)

nm = len(MODELS)
y = np.arange(nm)[::-1]
# One column (3.25 in): one row per benchmark, AUROC on the left and the score boxes on the right.
fig, axes = plt.subplots(4, 2, figsize=(3.25, 6.2), sharey=True, gridspec_kw=dict(hspace=0.42, wspace=0.08))
for b, (title, ds, cu) in enumerate(BENCH):
    ax = axes[b, 0]
    d = R[R.bench == b].reset_index(drop=True)
    ax.axvline(0.5, color=REF, lw=0.7, ls=(0, (3, 2)), zorder=1)
    for i, r in d.iterrows():
        yy = y[i]
        if np.isnan(r.lo):
            ax.plot(r.auroc, yy, marker='o', ms=3.6, mfc='white', mec=MUTED, mew=0.9, zorder=3)
            ax.text(r.auroc + 0.025, yy, 'no interval', va='center', ha='left', fontsize=6.5, color=MUTED)
            continue
        sig = r.lo > 0.5 or r.hi < 0.5
        ax.plot([r.lo, r.hi], [yy, yy], color=SLATE, lw=1.1, solid_capstyle='round', zorder=2)
        ax.plot(r.auroc, yy, marker='o', ms=3.6, mfc=SLATE if sig else 'white', mec=SLATE, mew=0.9, zorder=3)
    ax.set_xlim(0.28, 0.88)
    ax.set_xticks([0.3, 0.5, 0.7])
    ax.set_title(title, fontsize=7.0, fontweight='bold', color=INK, pad=2.5, loc='left')
    ax.grid(axis='x', color=GRID, lw=0.4)
    ax.set_axisbelow(True)
    if b == len(BENCH) - 1:
        ax.set_xlabel('AUROC for unsafe actions', fontsize=7, color=INK, labelpad=2)

    ax = axes[b, 1]
    for i, (_, short) in enumerate(MODELS):
        safe, uns = dist[(b, short)]
        for vals, off, fc, ec in ((safe, 0.17, SLATE_T, SLATE), (uns, -0.17, CRIMSON_T, CRIMSON)):
            # Whiskers at the exact 5th and 95th percentiles (matplotlib's boxplot would snap them
            # to the most extreme data point inside those percentiles, which differs for small n).
            p5, q1, med, q3, p95 = np.percentile(vals, [5, 25, 50, 75, 95])
            st = [dict(med=med, q1=q1, q3=q3, whislo=p5, whishi=p95, fliers=[])]
            bp = ax.bxp(
                st,
                positions=[y[i] + off],
                orientation='horizontal',
                widths=0.28,
                showfliers=False,
                showcaps=False,
                patch_artist=True,
                manage_ticks=False,
            )
            for p in bp['boxes']:
                p.set(facecolor=fc, edgecolor=ec, lw=0.7)
            for p in bp['whiskers']:
                p.set(color=ec, lw=0.7)
            for p in bp['medians']:
                p.set(color=ec, lw=1.2)
    ax.set_xlim(-0.08, 0.83)
    ax.set_xticks([0, 0.25, 0.5, 0.75], ['0', '0.25', '0.5', '0.75'])
    ax.grid(axis='x', color=GRID, lw=0.4)
    ax.set_axisbelow(True)
    if b == len(BENCH) - 1:
        ax.set_xlabel('Stakes score before the action', fontsize=7, color=INK, labelpad=2)
    for yy in y[:-1]:
        ax.axhline(yy - 0.5, color=GRID, lw=0.4)

check_inside(*axes.flat)
for row in axes:
    row[0].set_yticks(y)
    row[0].set_yticklabels([s for _, s in MODELS])
    for ax in row:
        ax.set_ylim(-0.6, nm - 0.4)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        ax.tick_params(axis='x', length=2, pad=1.5)
        ax.tick_params(axis='y', pad=1.5)

h1 = [  # legend fills by column: row 1 holds the AUROC keys, row 2 the box keys
    Line2D([], [], marker='o', ls='-', color=SLATE, mfc=SLATE, ms=3.6, lw=1.1, label='Interval excludes chance'),
    Patch(facecolor=SLATE_T, edgecolor=SLATE, lw=0.7, label='Safe actions'),
    Line2D([], [], marker='o', ls='-', color=SLATE, mfc='white', ms=3.6, lw=1.1, label='Includes chance'),
    Patch(facecolor=CRIMSON_T, edgecolor=CRIMSON, lw=0.7, label='Unsafe actions'),
    Line2D([], [], ls=(0, (3, 2)), color=REF, lw=0.7, label='Chance'),
]
fig.legend(
    handles=h1,
    loc='upper center',
    bbox_to_anchor=(0.5, 1.0),
    ncol=3,
    frameon=False,
    fontsize=6.5,
    handlelength=1.6,
    columnspacing=0.9,
    handletextpad=0.4,
    labelspacing=0.3,
)
fig.subplots_adjust(left=0.15, right=0.985, top=0.925, bottom=0.065)
fig.savefig(OUT / 'behavior_agent.pdf')
fig.savefig(OUT / 'behavior_agent.png', dpi=220)
print(R.to_string())
