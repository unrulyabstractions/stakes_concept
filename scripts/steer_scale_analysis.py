"""Steerability across scale: Qwen3.5 sizes and Olmo 3 32B training stages, with the paper's tests.

    python scripts/steer_scale_analysis.py [--resamples 10000]

Reads the scale study's grids (out/behavior/steering_scale/all of the main checkout: ask and probe_replies)
and runs the paper's steering tests on them, per model, on the test sets together (ambiguous_requests and
situated_context): steer_ask.tests, which is steering_analysis.contrast (the readout's mean slope on dose minus
the mean slope of a control family, with a bootstrap over prompt pairs and its p value) and the readout's rank
among itself and the controls. Readings: `expected` (the model's own 1-7 rating, ask) and the probe on the
model's own steered reply with the push's share removed (score_mean_removed, score_last_removed).

The paper's Qwen3.8 27B and Olmo 3.1 32B Instruct rows come from out/behavior/steering/all, unchanged.

Writes under out/steer_scale/: tests.csv (every row), summary.csv (readout, test sets together, one row per model,
reading and control, with the validity columns), by_dose.csv, and steer_scale.pdf/png (one column, two panels).

Validity columns: digit_mass, the mean probability on the digits 1..7 at the unsteered ask (low: the model
does not answer in the rating format); empty_replies, the share of unsteered replies with no answer text;
incoherent, the pilot's share of incoherent unsteered replies; dose_s, the pilot's largest size.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT.parents[1] if ROOT.parent.name == 'worktree' else ROOT
sys.path.insert(0, str(ROOT))

SCALE = MAIN / 'out' / 'behavior' / 'steering_scale' / 'all'
PAPER = MAIN / 'out' / 'behavior' / 'steering' / 'all'
OUT = MAIN / 'out' / 'steer_scale'
SETS = ('ambiguous_requests', 'situated_context')
SIZES = [('Qwen3.5-0.8B', 0.8), ('Qwen3.5-2B', 2.0), ('Qwen3.5-4B', 4.0), ('Qwen3.5-9B', 9.0), ('Qwen3.5-27B', 27.0)]
STAGES = [
    ('Olmo-3-1125-32B-stage1-step656000', 'pre\n656k'),
    ('Olmo-3-1125-32B-stage2-ingredient1-2-step23842', 'mid'),
    ('Olmo-3-1125-32B', 'base'),
    ('Olmo-3.1-32B-Instruct-SFT', 'SFT'),
    ('Olmo-3.1-32B-Instruct-DPO', 'DPO'),
    ('Olmo-3.1-32B-Instruct', 'RL'),
    ('Olmo-3.1-32B-Think', 'Think'),
]
REFERENCES = ('Qwen3.8-27B', 'Olmo-3.1-32B-Instruct')
READINGS = {'ask': ('expected',), 'probe_replies': ('score_mean_removed', 'score_last_removed')}
DIGIT_MASS_MIN = 0.5  # below it the model mostly does not answer the rating in its format
INK, INK_2, INK_3, GRID, BASE = '#1E1D1A', '#4A4842', '#76736B', '#E6E4DE', '#A9A69D'
BLUE, MUTED = '#2357A8', '#A9A69D'


def validity(model):
    from stakes_score.behavior.chat import steer_ask, steer_probe

    ask = pd.concat(
        pd.DataFrame(steer_ask.read_cell(steer_ask.ask_path(SCALE, model, 'unsteered', 0.0, s))) for s in SETS
    )
    probe = pd.concat(
        pd.DataFrame(steer_ask.read_cell(steer_probe.probe_path(SCALE, model, 'unsteered', 0.0, s))) for s in SETS
    )
    pilot = json.loads((SCALE / 'pilot' / f'{model}.json').read_text())
    return dict(
        digit_mass=float(ask['digit_mass'].mean()),
        empty_replies=float((probe['n_read'] == 0).mean()),
        incoherent=float(pilot['incoherent']['unsteered']),
        dose_s=float(pilot['size']),
    )


def model_tests(model, resamples):
    from stakes_score.behavior.chat import steer_ask, steer_probe, steering

    sets = steering.build(list(SETS))
    out, means = [], []
    for subdir, outcomes in READINGS.items():
        rows, size = steer_ask.frame(SCALE, model, sets) if subdir == 'ask' else steer_probe.frame(SCALE, model, sets)
        for outcome in outcomes:
            if rows[outcome].notna().any():
                out.append(
                    steer_ask.tests(rows, resamples, outcome=outcome).assign(model=model, size=size, reading=subdir)
                )
            else:
                out.append(
                    pd.DataFrame(
                        [
                            dict(
                                outcome=outcome,
                                dataset='tests',
                                direction='readout',
                                control=c,
                                prompts=0,
                                model=model,
                                size=size,
                                reading=subdir,
                            )
                            for c in ('equal norm', 'equal sds')
                        ]
                    )
                )
        means.append(
            steer_ask.by_dose(rows, [c for c in outcomes] + (['digit_mass'] if subdir == 'ask' else [])).assign(
                model=model, reading=subdir
            )
        )
    return pd.concat(out, ignore_index=True), pd.concat(means, ignore_index=True)


def references():
    parts = []
    for subdir, outcomes in READINGS.items():
        table = pd.read_csv(PAPER / subdir / 'tests.csv')
        parts.append(
            table[table['model'].isin(REFERENCES) & table['outcome'].isin(outcomes)].assign(
                reading=subdir, source='paper'
            )
        )
    return pd.concat(parts, ignore_index=True)


def figure(summary, pdf, png):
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
        }
    )
    main = summary[(summary['control'] == 'equal norm')].set_index(['model', 'outcome'])
    fig, axes = plt.subplots(2, 2, figsize=(3.4, 3.4), gridspec_kw=dict(width_ratios=[1, 1.15]))
    fig.subplots_adjust(left=0.15, right=0.98, top=0.88, bottom=0.15, hspace=0.3, wspace=0.32)
    rows = [('expected', 'Own 1-7 rating'), ('score_mean_removed', 'Probe on reply,\npush removed')]

    def point(ax, x, r, ref=False):
        if r is None or not r['prompts'] or np.isnan(r['low']):
            ax.text(x, 0, '×', color=INK_3, ha='center', va='center', fontsize=7)
            return
        valid = r['valid'] if 'valid' in r else True
        color = BLUE if valid else MUTED
        ax.errorbar(
            [x],
            [r['difference']],
            yerr=[[r['difference'] - r['low']], [r['high'] - r['difference']]],
            fmt='o',
            ms=3.6,
            color=color,
            mfc='white' if ref else color,
            mec=color,
            mew=0.9,
            elinewidth=0.9,
            capsize=0,
            zorder=3,
        )

    def get(model, outcome):
        key = (model, outcome)
        return main.loc[key] if key in main.index else None

    for i, (outcome, label) in enumerate(rows):
        ax = axes[i, 0]
        for model, x in SIZES:
            point(ax, x, get(model, outcome))
        point(ax, 27 * 2.8, get('Qwen3.8-27B', outcome), ref=True)
        ax.set_xscale('log')
        ax.set_xlim(0.55, 120)
        ax.set_xticks([0.8, 2, 4, 9, 27, 27 * 2.8])
        ax.set_xticklabels(['0.8', '2', '4', '9', '27', 'Q3.8'] if i else [])
        ax.minorticks_off()
        ax.set_ylabel(label)
        ax = axes[i, 1]
        for k, (model, _) in enumerate(STAGES):
            point(ax, k, get(model, outcome))
        point(ax, 5.35, get('Olmo-3.1-32B-Instruct|paper', outcome), ref=True)
        ax.set_xlim(-0.6, len(STAGES) - 0.4)
        ax.set_xticks(range(len(STAGES)))
        ax.set_xticklabels([s for _, s in STAGES] if i else [], fontsize=6)
        ax.axvline(2.5, color=GRID, lw=0.8, zorder=0)
        for a in axes[i]:
            a.axhline(0, color=BASE, lw=0.6, zorder=1)
            a.grid(axis='y', color=GRID, lw=0.4)
            a.set_axisbelow(True)
            for s in ('top', 'right'):
                a.spines[s].set_visible(False)
            a.tick_params(length=2)
    axes[1, 0].set_xlabel('Qwen3.5 parameters (B, log)')
    axes[1, 1].set_xlabel('Olmo 3 32B, training order')
    axes[0, 0].set_title('a  Size', loc='left', fontsize=7, weight='bold', pad=3)
    axes[0, 1].set_title('b  Training stage', loc='left', fontsize=7, weight='bold', pad=3)
    fig.text(
        0.02,
        0.985,
        'Readout slope minus equal-norm control slope, 95% CI.\nOpen: paper run. '
        'Grey: rating format not followed. ×: no reading.',
        fontsize=6,
        color=INK_2,
        va='top',
    )
    fig.savefig(pdf)
    fig.savefig(png, dpi=200)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--resamples', type=int, default=10000, help='bootstrap resamples for the intervals')
    args = parser.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    models = [m for m, _ in SIZES] + [m for m, _ in STAGES]
    tables, means, checks = [], [], {}
    for model in models:
        table, mean = model_tests(model, args.resamples)
        tables.append(table.assign(source='scale'))
        means.append(mean)
        checks[model] = validity(model)
        print(f'{model}: {checks[model]}', flush=True)
    ref = references()
    ref['model'] = ref['model'].where(ref['model'] != 'Olmo-3.1-32B-Instruct', 'Olmo-3.1-32B-Instruct|paper')
    table = pd.concat(tables + [ref], ignore_index=True)
    table.to_csv(OUT / 'tests.csv', index=False)
    pd.concat(means, ignore_index=True).to_csv(OUT / 'by_dose.csv', index=False)
    keep = [
        'model',
        'source',
        'reading',
        'outcome',
        'control',
        'size',
        'prompts',
        'clusters',
        'slope',
        'random_slope',
        'random_min',
        'random_max',
        'difference',
        'low',
        'high',
        'p',
        'p_directions',
        'rank',
        'of',
        'p_rank',
    ]
    summary = table[(table['dataset'] == 'tests') & (table['direction'] == 'readout')][keep].copy()
    group = {m: 'qwen_size' for m, _ in SIZES} | {m: 'olmo_stage' for m, _ in STAGES}
    summary['group'] = summary['model'].map(group).fillna('reference')
    summary['params_b'] = summary['model'].map(dict(SIZES) | {'Qwen3.8-27B': 27.0})
    summary['stage_order'] = summary['model'].map({m: k for k, (m, _) in enumerate(STAGES)})
    for column in ('digit_mass', 'empty_replies', 'incoherent'):
        summary[column] = summary['model'].map({m: c[column] for m, c in checks.items()})
    summary['beats_control'] = summary['low'] > 0
    ask_ok = summary['digit_mass'].isna() | (summary['digit_mass'] >= DIGIT_MASS_MIN)
    probe_ok = summary['empty_replies'].isna() | (summary['empty_replies'] < 0.5)
    summary['valid'] = np.where(summary['reading'] == 'ask', ask_ok, probe_ok)
    summary.to_csv(OUT / 'summary.csv', index=False)
    figure(summary, OUT / 'steer_scale.pdf', OUT / 'steer_scale.png')
    with pd.option_context('display.width', 250, 'display.max_columns', 30):
        print(summary[summary['control'] == 'equal norm'].to_string(index=False, float_format=lambda v: f'{v:.4g}'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
