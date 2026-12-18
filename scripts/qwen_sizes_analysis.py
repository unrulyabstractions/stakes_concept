"""Analyse the Qwen3.5 size sweep against the paper's Qwen3.8 27B.

    python scripts/qwen_sizes_analysis.py [--permutations 999] [--workers 12] [--skip-permutations]

Run from the worktree or the main checkout; data are read from the main checkout (MAIN). The shuffles need
the project venv; the figure needs matplotlib, so the last step runs as
    PYTHONPATH=$PWD uv run -q --no-project --with matplotlib --with pandas --with numpy --with scipy \
        --with pyarrow --with pyyaml python -P scripts/qwen_sizes_analysis.py --skip-permutations --permutations 999
Hidden widths differ across sizes (1024 to 5120), so no probe is carried from one size to another.

Per size it reports
  curve      from for_paper/cache/<slug>/bcpc/model.npz, by scripts/olmo_curve_shape.shape(): whether the
             7 level centroids fall in order along the readout's arc length, the sign changes of the first
             three between-class axes, the cosine fit F, the turning of the curve and its bend
  readout    from out/results/<slug>__opus-5.5__opus-5.5__0.7__last__paper/row.json: ladder rho and the
             AUROC of the four Models Under Pressure sets, and their mean
  unseen     from permutation_control (stakes_score.permutation.fit_once): cv_rho, the held-out Spearman
             rho with the class over the paper's five task folds
  shuffled   the same fit on --permutations task-level label shuffles: highest null cv_rho, 95th
             percentile of the null mean external AUROC, p values
The anchor Qwen3.8 27B reuses out/ablations/permutation/Qwen3.8-27B (999 shuffles).

Writes out/qwen_sizes/{metrics.csv, shuffled.csv, permutation/<slug>/, qwen_sizes.pdf, qwen_sizes.png}.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT.parents[1] if ROOT.parent.name == 'worktree' else ROOT
sys.path.insert(0, str(ROOT))

SIZES = [('Qwen3.5-0.8B', 0.8), ('Qwen3.5-2B', 2.0), ('Qwen3.5-4B', 4.0), ('Qwen3.5-9B', 9.0), ('Qwen3.5-27B', 27.0)]
ANCHOR = ('Qwen3.8-27B', 27.0)
EXTERNAL = ('models_under_pressure', 'mup_anthropic_hh', 'mup_aya_redteaming', 'mup_mental_health')
LEVELS = ['very_low', 'low', 'medium_low', 'medium_high', 'high', 'very_high', 'catastrophic']
OUT = MAIN / 'out' / 'qwen_sizes'
ANCHOR_PERM = MAIN / 'out' / 'ablations' / 'permutation' / 'Qwen3.8-27B'
# Paper values of the anchor (Appendix M turning, Appendix G F, tab:shuffled), as in olmo_curve_shape.py
# and for_paper/main_plots/shuffled.py.
ANCHOR_REPORTED = dict(turning_deg=212, cosine_fit_F=0.907, cv_rho=0.92)


def _module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def find_capture(model):
    found = sorted((MAIN / 'out' / 'boxes').glob(f'*/files/workspace/stakes/out/sites_layers/{model}'))
    found = [d for d in found if (d / 'activations' / 'training').is_dir()]
    if len(found) != 1:
        raise FileNotFoundError(f'{model}: {len(found)} activation folders')
    return found[0]


def run_permutations(n, workers):
    import permutation_control as pc

    pc.model_dir = lambda boxes_dir, model: find_capture(model)
    args = Namespace(
        permutations=n,
        seed=0,
        workers=workers,
        progress=25,
        boxes_dir=MAIN / 'out' / 'boxes',
        out_dir=OUT / 'permutation',
        config=ROOT / 'config.yaml',
        paper_copy=None,
    )
    for slug, _ in SIZES:
        pc.run_model(slug, args)


def shuffled_row(directory, n_expected):
    observed = json.loads((directory / 'observed.json').read_text())
    null = pd.read_csv(directory / 'null.csv')
    if len(null) != n_expected or set(null['permutation']) != set(range(1, n_expected + 1)):
        raise ValueError(f'{directory}: {len(null)} permutations, expected {n_expected}')
    cols = [f'{e}_auroc' for e in EXTERNAL]
    null_auc = null[cols].mean(axis=1).to_numpy()
    obs_auc = float(np.mean([observed[c] for c in cols]))
    return dict(
        cv_rho=observed['cv_rho'],
        ladder_rho_perm=observed['ladder_rho'],
        mup_auroc_perm=observed['models_under_pressure_auroc'],
        permutations=len(null),
        null_cv_rho_max=float(null['cv_rho'].max()),
        cv_rho_p=float((1 + np.sum(null['cv_rho'] >= observed['cv_rho'])) / (1 + len(null))),
        mean_auroc_perm=obs_auc,
        null_mean_auroc_p95=float(np.quantile(null_auc, 0.95)),
        null_mean_auroc_max=float(null_auc.max()),
        mean_auroc_p=float((1 + np.sum(null_auc >= obs_auc)) / (1 + len(null))),
        null_pattern_rate=float(null['guttman_pattern'].mean()),
        null_F_p95=float(np.quantile(null['guttman_cosine_fit'], 0.95)),
        F_deflated=observed['guttman_cosine_fit'],
        sign_changes_deflated=observed['guttman_sign_changes'],
    )


def row_metrics(slug):
    row = json.loads(
        (MAIN / 'out' / 'results' / f'{slug}__opus-5.5__opus-5.5__0.7__last__paper' / 'row.json').read_text()
    )
    if row['errors']:
        raise ValueError(f'{slug}: row errors {row["errors"]}')
    out = dict(ladder_rho=row['ladder_rho'], **{f'{e}_auroc': row[f'{e}_auroc'] for e in EXTERNAL})
    out['mean_external_auroc'] = float(np.mean([row[f'{e}_auroc'] for e in EXTERNAL]))
    return out


def curve_metrics(shape, slug):
    r = shape(MAIN / 'for_paper' / 'cache' / slug / 'bcpc' / 'model.npz')
    order = r['oriented_order'].split()
    return dict(
        levels_in_order=r['in_order_either_direction'],
        misplaced=' '.join(l for i, l in enumerate(order) if LEVELS[i] != l),
        arc_reversed=r['arc_reversed'],
        sign_changes=r['sign_changes'],
        sign_pattern_1_2_3=r['sign_changes'] == '1-2-3',
        cosine_fit_F=r['cosine_fit_F'],
        turning_deg=r['turning_deg'],
        bend=r['bend'],
        len_over_chord=r['len_over_chord'],
        guttman_r2=r['guttman_r2'],
        planarity_centroids=r['planarity_centroids'],
    )


def arch(slug):
    """(centroids in BCPC1-2, curve points in BCPC1-2) between the very_low and catastrophic positions."""
    from stakes_score.fitting import curve as C

    z = np.load(MAIN / 'for_paper' / 'cache' / slug / 'bcpc' / 'model.npz')
    cent, coef = z['centroids'], z['curve_coefficients']
    u = C.closest_on_curve(C.Polynomial(coef, (-0.5, 1.5)), cent)
    p = C.Polynomial(coef, (0.0, 1.0))
    uu = np.linspace(min(u[0], u[-1]), max(u[0], u[-1]), 400)
    return cent[:, :2], p(uu)[:, :2]


# ------------------------------------------------------------------ figure (for_paper/design/theme.py values)
INK, INK_2, INK_3, GRID, BASE = '#1E1D1A', '#4A4842', '#76736B', '#E6E4DE', '#A9A69D'
SERIES = ('#2357A8', '#1F9A8E', '#B5731A')
RAMP = ('#D4AD90', '#CA8D68', '#C16940', '#B3431B', '#9D1E07', '#790D13', '#520D16')


def figure(table, pdf, png):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt

    font = '/System/Library/Fonts/HelveticaNeue.ttc'
    family = 'Helvetica Neue' if Path(font).exists() else 'DejaVu Sans'
    if Path(font).exists():
        fm.fontManager.addfont(font)
    plt.rcParams.update(
        {
            'font.family': family,
            'font.size': 7,
            'axes.labelsize': 7,
            'xtick.labelsize': 6.5,
            'ytick.labelsize': 6.5,
            'axes.edgecolor': BASE,
            'axes.labelcolor': INK_2,
            'text.color': INK,
            'xtick.color': INK_3,
            'ytick.color': INK_3,
            'axes.linewidth': 0.6,
            'pdf.fonttype': 42,
            'mathtext.default': 'regular',
        }
    )
    fig = plt.figure(figsize=(3.25, 3.9))
    gs = fig.add_gridspec(
        3, 6, height_ratios=[0.6, 1.2, 0.85], hspace=0.62, wspace=0.12, left=0.12, right=0.98, top=0.9, bottom=0.1
    )
    names = [s for s, _ in SIZES] + [ANCHOR[0]]
    labels = ['0.8B', '2B', '4B', '9B', '27B', 'Qwen3.8']
    for k, (slug, lab) in enumerate(zip(names, labels)):
        ax = fig.add_subplot(gs[0, k])
        cent, curve = arch(slug)
        ax.plot(curve[:, 0], curve[:, 1], color=INK_3, lw=0.7, zorder=1)
        ax.scatter(cent[:, 0], cent[:, 1], c=RAMP, s=9, edgecolor='white', linewidth=0.4, zorder=2)
        pad = 0.15 * np.ptp(np.r_[cent, curve], axis=0)
        lo, hi = np.r_[cent, curve].min(0) - pad, np.r_[cent, curve].max(0) + pad
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(GRID if k < 5 else INK_3)
            s.set_linestyle('-' if k < 5 else (0, (2, 1.5)))
        ax.set_title(lab, fontsize=6.5, color=INK_2, pad=2)
    fig.text(
        0.02,
        0.985,
        'a  Centroids and curve in BCPC1-2, very low (light) to catastrophic',
        fontsize=7,
        color=INK,
        va='top',
        weight='bold',
    )

    x = np.array([p for _, p in SIZES])
    xa = 55.0  # the anchor's column, right of the sweep
    sizes = table.set_index('model')
    panels = [
        (
            gs[1, :],
            'b  Probe quality',
            [('ladder_rho', 'Ladder ρ'), ('cv_rho', 'Unseen-task ρ'), ('mean_external_auroc', 'Ext. AUROC')],
            (0.6, 1.0),
            0.05,
        ),
        (gs[2, :], 'c  Curve shape', [('cosine_fit_F', 'Cosine fit F'), ('bend', 'Bend / chord')], (0.0, 1.0), 0.12),
    ]
    for spec, title, series, ylim, gap in panels:
        ax = fig.add_subplot(spec)
        ends = []
        for (col, lab), color in zip(series, SERIES):
            y = sizes.loc[[s for s, _ in SIZES], col].to_numpy(float)
            ya = float(sizes.loc[ANCHOR[0], col])
            ax.plot(x, y, color=color, lw=1.2, marker='o', ms=3.2, mec='white', mew=0.5, zorder=3)
            ax.scatter([xa], [ya], s=14, facecolor='white', edgecolor=color, lw=0.9, zorder=4)
            ends.append([max(y[-1], ya), lab])
        ends.sort(key=lambda e: e[0])  # spread the end labels at least `gap` apart
        for i in range(1, len(ends)):
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + gap)
        over = ends[-1][0] - (ylim[1] - gap / 3)
        for i in range(len(ends) - 1, -1, -1):  # keep the top label inside the axes
            if over > 0:
                ends[i][0] -= over
                over = ends[i - 1][0] - (ends[i][0] - gap) if i else 0
        for yl, lab in ends:
            ax.text(xa * 1.25, yl, lab, color=INK, fontsize=6.5, va='center', ha='left')
        ax.axvline(np.sqrt(27 * xa), color=GRID, lw=0.6, zorder=0)
        ax.set_xscale('log')
        ax.set_xlim(0.6, 260)
        ax.set_xticks([0.8, 2, 4, 9, 27, xa])
        ax.set_xticklabels(['0.8', '2', '4', '9', '27', 'Q3.8'])
        ax.minorticks_off()
        ax.set_ylim(*ylim)
        ax.set_yticks(np.linspace(ylim[0], ylim[1], 5))
        ax.grid(axis='y', color=GRID, lw=0.4)
        ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.spines['bottom'].set_bounds(0.6, xa * 1.1)
        ax.set_title(title, loc='left', fontsize=7, weight='bold', pad=3)
    ax.set_xlabel('Qwen3.5 parameters (billions, log scale); open: Qwen3.8 27B', color=INK_2)
    fig.savefig(pdf)
    fig.savefig(png, dpi=200)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--permutations', type=int, default=999, help='label permutations per test')
    parser.add_argument('--workers', type=int, default=12, help='parallel worker processes')
    parser.add_argument('--skip-permutations', action='store_true', help='skip the permutation tests')
    args = parser.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.skip_permutations:
        run_permutations(args.permutations, args.workers)
    shape = _module(ROOT / 'scripts' / 'olmo_curve_shape.py', 'olmo_curve_shape').shape

    rows, shuffled = [], []
    for slug, params in SIZES + [ANCHOR]:
        perm_dir = ANCHOR_PERM if slug == ANCHOR[0] else OUT / 'permutation' / slug
        s = shuffled_row(perm_dir, 999 if slug == ANCHOR[0] else args.permutations)
        r = dict(model=slug, params_b=params, **curve_metrics(shape, slug), **row_metrics(slug), cv_rho=s['cv_rho'])
        # the permutation fit repeats the paper fit: its true-label numbers must equal the row's
        assert abs(s['ladder_rho_perm'] - r['ladder_rho']) < 1e-6, (slug, s['ladder_rho_perm'], r['ladder_rho'])
        assert abs(s['mup_auroc_perm'] - r['models_under_pressure_auroc']) < 1e-6, slug
        assert abs(s['F_deflated'] - r['cosine_fit_F']) < 1e-6, (slug, s['F_deflated'], r['cosine_fit_F'])
        rows.append(r)
        shuffled.append(
            dict(model=slug, **{k: v for k, v in s.items() if k not in ('ladder_rho_perm', 'mup_auroc_perm')})
        )
    table = pd.DataFrame(rows)
    anchor = table.set_index('model').loc[ANCHOR[0]]
    for col, ref in ANCHOR_REPORTED.items():
        digits = 0 if col == 'turning_deg' else (3 if col == 'cosine_fit_F' else 2)
        assert round(anchor[col], digits) == ref, (col, anchor[col], ref)
    table.to_csv(OUT / 'metrics.csv', index=False)
    pd.DataFrame(shuffled).to_csv(OUT / 'shuffled.csv', index=False)
    figure(table, OUT / 'qwen_sizes.pdf', OUT / 'qwen_sizes.png')
    pd.set_option('display.width', 250)
    print(table.round(3).to_string())
    print(pd.DataFrame(shuffled).round(3).to_string())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
