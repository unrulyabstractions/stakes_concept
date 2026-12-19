"""The BCPC curve and the stakes probe's readout line in the BCPC1-BCPC2 plane, one panel per model."""

import os as _rb_os
import pathlib as _rb_pl  # repo root from this file; paper and scratch folders from the environment

RB_REPO = _rb_pl.Path(__file__).resolve().parents[3]
RB_PAPER = _rb_pl.Path(_rb_os.environ.get('STAKES_PAPER', str(RB_REPO.parent / 'papers' / 'stakes')))
RB_SCRATCH = _rb_pl.Path(_rb_os.environ.get('STAKES_SCRATCH', str(RB_REPO / 'out' / 'rebuild_scratch')))
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches
import sys

sys.path.insert(0, str(RB_REPO / 'for_paper' / 'rebuild'))
from nine_models.style import STAKES_COLORS, STAKES_LEVELS, INK, INK_MUTED
from stakes_score.fitting.bcpc import Bcpc
from stakes_score.figures.geometry import _drawn_curve

R = str(RB_REPO / 'out' / 'paper_tables') + '/'
SIDE = str(RB_SCRATCH / 'curve_vs_readout') + '/'
_rb_os.makedirs(SIDE, exist_ok=True)
MODELS = [
    ('Gemma', 'core/gemma-4-31B-it'),
    ('Inkling', 'Inkling-2-Mini'),
    ('Llama', 'llama/Llama-3.3-70B-Instruct'),
    ('Mistral', 'anchor/Mistral-Small-3.2-24B-Instruct-2506'),
    ('Muse', 'core/Muse-Glimmer-30B'),
    ('Nemotron', 'NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16'),
    ('Olmo', 'Olmo-3.1-32B-Instruct'),
    ('Qwen3.8', 'core/Qwen3.8-27B'),
    ('Qwen4', 'Qwen4-35B-A3B'),
]
FULL = {
    'Gemma': 'Gemma 4 31B',
    'Inkling': 'Inkling 2 Mini',
    'Llama': 'Llama 3.3 70B',
    'Mistral': 'Mistral Small 24B',
    'Muse': 'Muse Glimmer 30B',
    'Nemotron': 'Nemotron 3.5 30B',
    'Olmo': 'Olmo 3.1 32B',
    'Qwen3.8': 'Qwen3.8 27B',
    'Qwen4': 'Qwen4 35B-A3B',
}
LINE = '#3B5B85'  # slate: the probe's cuts
plt.rcParams.update({'font.family': 'Helvetica Neue', 'font.size': 7})
fig, axes = plt.subplots(3, 3, figsize=(3.25, 3.9))  # one column
rows = []
for k_ax, (ax, (name, path)) in enumerate(zip(axes.flat, MODELS)):
    b = R + path + '/'
    model = Bcpc.from_arrays(dict(np.load(b + 'bcpc/model.npz')))
    O = np.load(b + 'ordinal/model.npz', allow_pickle=True)
    t = pd.read_parquet(b + 'bcpc/training.parquet')
    o = pd.read_parquet(b + 'ordinal/training.parquet')
    assert (t.source_row.values == o.source_row.values).all()
    Z = t[[f'BCPC{i}' for i in range(1, 7)]].to_numpy()
    eta = o['eta'].to_numpy()
    A = np.c_[np.ones(len(Z)), Z]
    w, *_ = np.linalg.lstsq(A, eta, rcond=None)  # the score as a linear function of BCPC1-6
    r2 = 1 - ((eta - A @ w) ** 2).sum() / ((eta - eta.mean()) ** 2).sum()
    rest = w[0] + w[3:] @ Z[:, 2:].mean(0)  # BCPC3-6 held at their mean
    rng = np.random.default_rng(0)
    idx = rng.choice(len(t), 1800, replace=False)
    for lvl in STAKES_LEVELS:
        m = t.stakes.values[idx] == lvl
        ax.scatter(Z[idx[m], 0], Z[idx[m], 1], s=0.8, color=STAKES_COLORS[lvl], alpha=0.25, lw=0, rasterized=True)
    curve = _drawn_curve(model)
    ax.plot(curve[:, 0], curve[:, 1], color=INK, lw=1.0, zorder=3)
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    xs = np.linspace(x0, x1, 2)
    for k, th in enumerate(O['thresholds']):  # score cut between level k and k+1
        ys = (th - rest - w[1] * xs) / w[2]
        ax.plot(xs, ys, color=LINE, lw=0.55, ls=(0, (3, 2)), zorder=2, alpha=0.9)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    gx, gy = np.meshgrid(np.linspace(x0, x1, 400), np.linspace(y0, y1, 400))
    band = np.searchsorted(O['thresholds'], rest + w[1] * gx + w[2] * gy)  # level the probe assigns
    from matplotlib.colors import ListedColormap

    ax.pcolormesh(
        gx,
        gy,
        band,
        cmap=ListedColormap([STAKES_COLORS[l] for l in STAKES_LEVELS]),
        vmin=-0.5,
        vmax=6.5,
        alpha=0.16,
        shading='auto',
        zorder=0,
        rasterized=True,
        lw=0,
    )
    for i, lvl in enumerate(STAKES_LEVELS):
        ax.scatter(*model.centroids[i, :2], s=11, color=STAKES_COLORS[lvl], edgecolor=INK, lw=0.4, zorder=4)
    ax.set_title(name, fontsize=7, fontweight='bold', color=INK, loc='center', pad=2)
    ax.text(
        0.98,
        0.03,
        f'$R^2$ {r2:.2f}',
        transform=ax.transAxes,
        ha='right',
        va='bottom',
        fontsize=6.5,
        color=INK_MUTED,
        zorder=6,
        bbox=dict(facecolor='white', edgecolor='none', pad=0.6, alpha=0.85),
    )
    if k_ax >= 6:
        ax.set_xlabel('Axis 1', fontsize=7, color=INK)
    if k_ax % 3 == 0:
        ax.set_ylabel('Axis 2', fontsize=7, color=INK)
    ax.set_xticks([])
    ax.set_yticks([])  # arbitrary units: no tick labels at column width
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    cent_eta = model.centroids @ w[1:] + w[0]
    rows.append(
        dict(
            model=name,
            r2_score_from_bcpc=r2,
            centroid_scores_increasing=bool(np.all(np.diff(cent_eta) > 0)),
            centroids_between_right_cuts=int(
                sum(np.searchsorted(O['thresholds'], e) == i for i, e in enumerate(cent_eta))
            ),
        )
    )
from matplotlib.lines import Line2D

h = [
    Line2D([], [], color=INK, lw=1.4, label='Principal curve'),
    Line2D([], [], color=LINE, lw=0.8, ls=(0, (3, 2)), label="Probe's level cuts"),
    Line2D([], [], marker='o', ls='', ms=4, color='#D98722', markeredgecolor=INK, label='Class centroid'),
    Line2D([], [], marker='o', ls='', ms=4, color='#CFC6B6', alpha=0.6, label='Training prompt'),
    matplotlib.patches.Patch(facecolor='#D98722', alpha=0.25, label='Level the probe assigns'),
]
fig.tight_layout(rect=(0, 0.115, 1, 1), h_pad=0.4, w_pad=0.3)
fig.legend(handles=h, loc='lower center', bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, fontsize=6.5,
           handlelength=1.6, columnspacing=1.0, labelspacing=0.3)
import os

for d in [SIDE] + ([os.environ['PAPER_FIG_DIR'] + '/methodology/'] if os.environ.get('PAPER_FIG_DIR') else []):
    fig.savefig(d + 'curve_vs_readout.pdf', bbox_inches='tight', pad_inches=0.02)
fig.savefig(SIDE + 'curve_vs_readout.png', dpi=200, bbox_inches='tight', pad_inches=0.02)
pd.DataFrame(rows).to_csv(SIDE + 'summary.csv', index=False)
print(pd.DataFrame(rows).round(3).to_string())
