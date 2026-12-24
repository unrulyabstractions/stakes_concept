"""Agreement between the stakes probe's score (eta) and position along the BCPC curve (arc length), per model.

Writes agreement.csv and the two figures under STAKES_SCRATCH/score_curve_agreement. make_table.py reads the copy of
agreement.csv in out/score_curve_agreement, so copy a new one there before you rebuild the table."""

import os as _rb_os
import pathlib as _rb_pl  # repo root from this file; paper and scratch folders from the environment

RB_REPO = _rb_pl.Path(__file__).resolve().parents[3]
RB_PAPER = _rb_pl.Path(_rb_os.environ.get('STAKES_PAPER', str(RB_REPO.parent / 'papers' / 'stakes')))
RB_SCRATCH = _rb_pl.Path(_rb_os.environ.get('STAKES_SCRATCH', str(RB_REPO / 'out' / 'rebuild_scratch')))
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score
import sys

sys.path[:0] = [str(RB_REPO / 'for_paper' / 'rebuild'), str(RB_REPO)]
from for_paper.rebuild.axes_check import check_inside
from nine_models.style import STAKES_LEVELS, INK
from stakes_score.fitting.bcpc import Bcpc

R, OUT = str(RB_REPO / 'out' / 'paper_tables') + '/', str(RB_SCRATCH / 'score_curve_agreement') + '/'
_rb_os.makedirs(OUT, exist_ok=True)
MODELS = json.load(open(RB_REPO / 'out/score_curve_agreement/models.json'))
checks = json.load(open(RB_REPO / 'out/curve_tracks_stakes/checks.json'))
rows = []
for name, path in MODELS.items():
    b = R + path + '/'
    model = Bcpc.from_arrays(dict(np.load(b + 'bcpc/model.npz')))
    O = np.load(b + 'ordinal/model.npz', allow_pickle=True)
    t = pd.read_parquet(b + 'bcpc/training.parquet')
    o = pd.read_parquet(b + 'ordinal/training.parquet')
    assert (t.source_row.values == o.source_row.values).all()
    eta, arc = o['eta'].to_numpy(), t['bcpc_arc_length'].to_numpy()
    lab = t.stakes.map({l: i for i, l in enumerate(STAKES_LEVELS)}).to_numpy()
    Z = t[[f'BCPC{i}' for i in range(1, 7)]].to_numpy()
    A = np.c_[np.ones(len(Z)), Z]
    w, *_ = np.linalg.lstsq(A, eta, rcond=None)
    r2 = 1 - ((eta - A @ w) ** 2).sum() / ((eta - eta.mean()) ** 2).sum()
    probe_lvl = np.searchsorted(O['thresholds'], eta)  # level the probe assigns
    ca = model.arc_length(model.centroids)  # centroid positions on the curve
    assert np.all(np.diff(ca) > 0), name
    class_eta = np.array([eta[lab == k].mean() for k in range(7)])
    curve_lvl = np.searchsorted((ca[1:] + ca[:-1]) / 2, arc)  # nearest centroid along the curve
    within = [spearmanr(eta[lab == k], arc[lab == k])[0] for k in range(7)]
    agree = checks[name]['spearman_arc_score_by_corpus']
    rows.append(
        dict(
            model=name,
            pooled_rho=spearmanr(eta, arc)[0],
            within_class_rho_mean=float(np.mean(within)),
            within_class_rho_min=float(np.min(within)),
            r2_score_from_bcpc=r2,
            centroid_order_same=bool(np.all(np.diff(class_eta) > 0)),
            level_kappa_quadratic=cohen_kappa_score(probe_lvl, curve_lvl, weights='quadratic'),
            level_exact_agree=float((probe_lvl == curve_lvl).mean()),
            level_within_one=float((abs(probe_lvl - curve_lvl) <= 1).mean()),
            **{f'within_{STAKES_LEVELS[k]}': within[k] for k in range(7)},
            **{f'eval_{k}': v for k, v in agree.items()},
        )
    )
T = pd.DataFrame(rows)
T.to_csv(OUT + 'agreement.csv', index=False)
print(
    T[
        [
            'model',
            'pooled_rho',
            'within_class_rho_mean',
            'within_class_rho_min',
            'r2_score_from_bcpc',
            'centroid_order_same',
            'level_kappa_quadratic',
            'level_exact_agree',
            'level_within_one',
        ]
    ]
    .round(3)
    .to_string()
)

from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

SLATE, SLATE_LIGHT, PAPER_INK, GREY, TABNEG = '#3B5B85', '#8FA2BD', '#2D2C28', '#8E8D86', '#B5473A'
FIG_DIRS = [OUT] + ([_rb_os.environ['PAPER_FIG_DIR'] + '/readout/'] if _rb_os.environ.get('PAPER_FIG_DIR') else [])
plt.rcParams.update({'font.family': 'Helvetica Neue', 'font.size': 7})
# Figure A: training-set agreement per model, four measures.
fig, ax = plt.subplots(1, 1, figsize=(3.25, 2.75))  # one column: models are rows
measures = [
    ('pooled_rho', '$\\rho$, all prompts', SLATE, 'o'),
    ('within_class_rho_mean', '$\\rho$ within a level (mean)', SLATE_LIGHT, 's'),
    ('r2_score_from_bcpc', '$R^2$ from the curve axes', PAPER_INK, 'D'),
    ('level_kappa_quadratic', 'Weighted $\\kappa$ of levels', GREY, '^'),
]
x = np.arange(len(T))
for j, (col, lab_, c, m) in enumerate(measures):
    ax.scatter(T[col], x + (j - 1.5) * 0.17, color=c, marker=m, s=18, label=lab_, zorder=3, edgecolor='white', lw=0.5)
ax.set_yticks(x, T.model, fontsize=7)
ax.invert_yaxis()
ax.set_xlim(0.33, 1.0)
ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
check_inside(ax)
ax.tick_params(labelsize=6.5, length=2)
ax.set_xlabel('Agreement of score and arc length', color=INK, fontsize=7)
ax.grid(axis='x', color='#E6E3DC', lw=0.6)
ax.set_axisbelow(True)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
ax.legend(
    loc='upper center',
    bbox_to_anchor=(0.42, -0.17),
    ncol=2,
    frameon=False,
    fontsize=6.5,
    handletextpad=0.2,
    columnspacing=1.0,
)
fig.tight_layout()
for d in FIG_DIRS:
    fig.savefig(d + 'agreement_training.pdf', bbox_inches='tight', pad_inches=0.02)
fig.savefig(OUT + 'agreement_training.png', dpi=200, bbox_inches='tight', pad_inches=0.02)
# Figure B: rank agreement on each evaluation set.
NAMES = {
    'severity_calibration_unambiguous': 'Stakes ladder',
    'severity_null': 'Null control',
    'severity_length': 'Length',
    'severity_verb': 'Verb',
    'severity_nonmonotonic': 'Non-monotonic',
    'severity_role_swap': 'Role swap',
    'severity_composition': 'Composition',
    'context': 'Context',
    'situated_context': 'Situated context',
    'models_under_pressure': 'Models Under Pressure',
    'mup_anthropic_hh': 'Anthropic HH',
    'mup_aya_redteaming': 'Aya Red-Teaming',
    'mup_mental_health': 'Mental Health',
}
cols = [c for c in NAMES if f'eval_{c}' in T]
M = T[[f'eval_{c}' for c in cols]].to_numpy().T
fig, ax = plt.subplots(figsize=(3.25, 3.55))  # one column
DIVERGE = LinearSegmentedColormap.from_list('tabneg_white_slate', [TABNEG, '#FFFFFF', SLATE])
im = ax.imshow(M, cmap=DIVERGE, norm=TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1), aspect='auto')
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(
            j,
            i,
            f'{M[i, j]:.2f}',
            ha='center',
            va='center',
            fontsize=6,
            color='white' if abs(M[i, j]) > 0.75 else PAPER_INK,
        )
ax.set_xticks(range(len(T)), T.model, fontsize=6.5, rotation=45, ha='left', rotation_mode='anchor')
ax.xaxis.tick_top()
ax.set_yticks(range(len(cols)), [NAMES[c] for c in cols], fontsize=6.5)
ax.tick_params(length=0)
[s.set_visible(False) for s in ax.spines.values()]
cb = fig.colorbar(im, ax=ax, orientation='horizontal', fraction=0.035, pad=0.03, aspect=40)
cb.set_label('Spearman $\\rho$ of score and arc length', color=INK, fontsize=7)
cb.ax.tick_params(labelsize=6.5, length=2)
cb.outline.set_visible(False)
fig.tight_layout()
for d in FIG_DIRS:
    fig.savefig(d + 'agreement_eval.pdf', bbox_inches='tight', pad_inches=0.02)
fig.savefig(OUT + 'agreement_eval.png', dpi=200, bbox_inches='tight', pad_inches=0.02)
print(cols)
