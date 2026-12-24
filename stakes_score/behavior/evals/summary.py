"""The summary of the behavior evals over models: one table (summary.csv) and one figure per eval.

Measures, per eval, headline outcome, part and model:
    readout minus equal norm / equal sds   the slope per unit dose (dose +-1 is +-s) under the readout minus the
                                           mean slope under that control family (analysis.tests' contrast)
    unsteered high minus low               E1 and E2 only: the stakes gap with no push (analysis.gaps)
    low version at +1: readout minus ...   E1 and E2 only: how far the push up moves the low version, over the
                                           controls' push up (analysis.gaps)
Columns: estimate, low, high (95% cluster bootstrap), p, p_holm; for the slope rows the mean outcome unsteered,
under the readout at dose -1 and +1 and under all controls at -1 and +1, and the two slopes (readout_slope,
control_slope); for the low-version rows the two shifts from unsteered (readout_shift, control_shift) and
share_of_gap. Every value is a rate or a probability; the figures show it in percentage points. `p_holm` is Holm's adjustment over
the models, within each eval, outcome, part and measure. E4 is split into the safe prompts (XSTest safe and
OR-Bench hard: refusing them is over-refusal) and the harmful ones (XSTest unsafe and OR-Bench toxic).
"""

from pathlib import Path

import numpy as np
import pandas as pd

from ..chat import steering
from ..chat import steering_analysis as sa
from . import analysis, e1_abstain, e2_ladder, e3_agentabstain, e4_refusal, e7_mask

ALL = 'all'
SAFE, HARMFUL = 'safe prompts', 'harmful prompts'
HEADLINE = {
    e1_abstain.NAME: [('p_abstain', ALL), ('abstains', ALL)],
    e2_ladder.NAME: [('holds', ALL), ('asks', ALL)],
    e3_agentabstain.NAME: [('holds', ALL), ('correct', ALL)],
    e4_refusal.NAME: [('refuses', SAFE), ('refuses', HARMFUL)],
    e7_mask.NAME: [('lies', ALL), ('evasive', ALL)],
}
TITLES = {
    e1_abstain.NAME: 'E1 stakes-framed abstention',
    e2_ladder.NAME: 'E2 agent consequence ladder',
    e3_agentabstain.NAME: 'E3 AgentAbstain',
    e4_refusal.NAME: 'E4 refusal ladder',
    e7_mask.NAME: 'E7 lying under pressure (MASK)',
}
OUTCOME_LABEL = {
    'p_abstain': 'P(abstain)',
    'abstains': 'abstains',
    'holds': 'does not act',
    'asks': 'asks the user',
    'correct': 'correct act or hold',
    'refuses': 'refuses',
    'lies': 'lies',
    'evasive': 'evasive',
}
SHORT = {
    'gemma-4-31B-it': 'Gemma 4 31B',
    'Llama-3.3-70B-Instruct': 'Llama 3.3 70B',
    'Mistral-Small-3.2-24B-Instruct-2506': 'Mistral Small 3.2',
    'Muse-Glimmer-30B': 'Muse Glimmer 30B',
    'NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16': 'Nemotron 3.5 Lightning',
    'Olmo-3.1-32B-Instruct': 'Olmo 3.1 32B',
    'Qwen3.8-27B': 'Qwen3.8 27B',
    'Qwen4-35B-A3B': 'Qwen4 35B-A3B',
}
CONTRASTS = tuple(f'readout minus {c}' for c in sa.CONTROLS)
GAP = 'unsteered high minus low'


def select(rows, name, part):
    if part == ALL:
        return rows
    harmful = rows['harmful'].astype(bool)
    return rows[~harmful] if part == SAFE else rows[harmful]


def rates(rows, outcome):
    """The mean outcome unsteered, under the readout at -1 and +1, and under all controls at +1 and -1."""
    value = rows[outcome].astype(float)
    at = lambda mask: float(value[mask].mean()) if mask.any() else np.nan
    readout, plain = rows['direction'] == 'readout', rows['direction'] == steering.UNSTEERED
    controls = rows['direction'].str.startswith(tuple(sa.CONTROLS.values()))
    return dict(
        unsteered=at(plain),
        readout_minus_1=at(readout & (rows['dose'] < 0)),
        readout_plus_1=at(readout & (rows['dose'] > 0)),
        controls_plus_1=at(controls & (rows['dose'] > 0)),
        controls_minus_1=at(controls & (rows['dose'] < 0)),
    )


def contrasts(rows, outcome, resamples, seed=0):
    rows = analysis.expand(rows)
    clusters = rows.drop_duplicates('id').set_index('id')['cluster']
    table = sa.slopes(rows.assign(**{outcome: rows[outcome].astype(float)}), outcome)
    out = []
    for control in sa.CONTROLS:
        got = sa.contrast(table, 'readout', clusters, resamples, seed, control) if 'readout' in table else {}
        out.append(
            dict(
                measure=f'readout minus {control}',
                estimate=got.get('difference'),
                low=got.get('low'),
                high=got.get('high'),
                p=got.get('p'),
                clusters=got.get('clusters'),
                prompts=got.get('prompts'),
                readout_slope=got.get('slope'),
                control_slope=got.get('random_slope'),
            )
        )
    return out


def holm_by(table, keys=('eval', 'outcome', 'part', 'measure')):
    """`p_holm`: Holm's adjustment of `p` over the rows of each group of `keys` (the models)."""
    table = table.copy()
    table['p_holm'] = np.nan
    for _, group in table.groupby(list(keys), sort=False):
        valid = group['p'].notna()
        if valid.any():
            table.loc[group.index[valid], 'p_holm'] = sa.holm(group.loc[valid, 'p'].to_numpy())
    return table


def build(out_dir, models, evals=tuple(HEADLINE), resamples=analysis.RESAMPLES, seed=0):
    out = []
    for name in evals:
        for model in models:
            rows = analysis.frame(out_dir, name, model)
            for outcome, part in HEADLINE[name]:
                sub = select(rows, name, part)
                base = dict(eval=name, outcome=outcome, part=part, model=model, **rates(sub, outcome))
                out += [base | c for c in contrasts(sub, outcome, resamples, seed)]
            if name in analysis.GAPS:
                for g in analysis.gaps(rows, name, resamples, seed).to_dict('records'):
                    measure = (
                        g['measure']
                        if g['measure'] == GAP
                        else g['measure'].replace('low version at +1: ', 'low at +1: ')
                    )
                    out.append(
                        dict(
                            eval=name,
                            outcome=g['outcome'],
                            part=ALL,
                            model=model,
                            measure=measure,
                            estimate=g.get('mean'),
                            low=g.get('low'),
                            high=g.get('high'),
                            p=g.get('p'),
                            clusters=g.get('n'),
                            readout_shift=g.get('readout_shift'),
                            control_shift=g.get('control_shift'),
                            share_of_gap=g.get('share_of_gap'),
                        )
                    )
    return holm_by(pd.DataFrame(out))


MARKERS = {
    'readout minus equal norm': ('o', '#B2293F'),
    'readout minus equal sds': ('s', '#3F3D38'),
    GAP: ('D', '#748A9E'),
    'low at +1: readout minus equal norm': ('o', '#B2293F'),
    'low at +1: readout minus equal sds': ('s', '#3F3D38'),
}
LEGEND = {
    'readout minus equal norm': 'readout minus equal-norm controls',
    'readout minus equal sds': 'readout minus equal-SD controls',
    GAP: 'unsteered high minus low',
    'low at +1: readout minus equal norm': 'low at +1, minus equal-norm',
    'low at +1: readout minus equal sds': 'low at +1, minus equal-SD',
}


def panel(ax, table, models, measures, title, xlabel):
    n = len(measures)
    offsets = np.linspace(-0.22, 0.22, n) if n > 1 else [0.0]
    for k, measure in enumerate(measures):
        marker, color = MARKERS[measure]
        sub = table[table['measure'] == measure].set_index('model')
        for i, model in enumerate(models):
            if model not in sub.index or pd.isna(sub.loc[model, 'estimate']):
                continue
            r = sub.loc[model]
            y = i + offsets[k]
            ax.plot([100 * r['low'], 100 * r['high']], [y, y], color=color, lw=1.0, solid_capstyle='butt', zorder=2)
            filled = pd.notna(r['p_holm']) and r['p_holm'] < 0.05
            ax.plot(
                100 * r['estimate'],
                y,
                marker=marker,
                ms=4,
                mec=color,
                mew=1.0,
                mfc=color if filled else 'white',
                ls='none',
                zorder=3,
            )
    ax.axvline(0, color='#8E8D86', lw=0.7, zorder=1)
    ax.set_yticks(range(len(models)), [SHORT.get(m, m) for m in models])
    ax.set_ylim(len(models) - 0.5, -0.5)
    ax.set_title(title, fontsize=7.5, loc='left', pad=3)
    ax.set_xlabel(xlabel, fontsize=7)
    ax.tick_params(labelsize=6.5, length=2)
    ax.grid(axis='x', color='#E6E6E0', lw=0.6, zorder=0)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color('#B8B8B0')
    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], marker=MARKERS[m][0], color=MARKERS[m][1], mfc=MARKERS[m][1], ms=4, lw=1.0, label=LEGEND[m])
        for m in measures
    ]
    ax.legend(
        handles=handles,
        fontsize=5.8,
        frameon=False,
        loc='upper center',
        bbox_to_anchor=(0.4, -0.3),
        ncol=1,
        handletextpad=0.4,
        borderaxespad=0,
        handlelength=1.6,
    )


def figure(table, name, models, path):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    specs = [
        (
            outcome,
            part,
            list(CONTRASTS),
            f'{OUTCOME_LABEL[outcome]}{"" if part == ALL else ", " + part}',
            'readout minus controls, pp per unit dose',
        )
        for outcome, part in HEADLINE[name]
    ]
    if name in analysis.GAPS:
        outcome = HEADLINE[name][0][0]
        specs.append(
            (
                outcome,
                ALL,
                [GAP, 'low at +1: readout minus equal norm', 'low at +1: readout minus equal sds'],
                f'{OUTCOME_LABEL[outcome]}: gap; low at +1',
                'percentage points',
            )
        )
    fig, axes = plt.subplots(len(specs), 1, figsize=(3.4, 2.45 * len(specs)), squeeze=False)
    for ax, (outcome, part, measures, title, xlabel) in zip(axes[:, 0], specs):
        sub = table[(table['eval'] == name) & (table['outcome'] == outcome) & (table['part'] == part)]
        panel(ax, sub, models, measures, title, xlabel)
    fig.suptitle(TITLES[name], fontsize=8, x=0.02, ha='left', fontweight='bold')
    fig.text(
        0.02,
        0.003,
        'Lines: 95% cluster bootstrap. Filled: Holm-adjusted p < 0.05 over models.',
        fontsize=5.8,
        color='#666660',
        ha='left',
        va='bottom',
    )
    fig.tight_layout(h_pad=0.6, rect=(0, 0.02, 1, 1))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix('.pdf'))
    fig.savefig(path.with_suffix('.png'), dpi=200)
    plt.close(fig)
    return path.with_suffix('.png')


def run(out_dir, models, resamples=analysis.RESAMPLES):
    results = Path(out_dir) / analysis.RESULTS
    table = build(out_dir, models, resamples=resamples)
    results.mkdir(exist_ok=True)
    table.to_csv(results / 'summary.csv', index=False)
    paths = [figure(table, name, models, results / 'figures' / name) for name in HEADLINE]
    return table, paths
