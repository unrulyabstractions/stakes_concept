"""The ablation's result table: per model, part of the prompts and outcome, the effect of removing the
stakes direction beside the effect of removing each random direction.

    python behavior_ablate.py report --models M1 M2 M3

Parts of the prompts: every prompt ('all'), each set, and the Situated context ladder split by its
stakes rank: 'situated_low' (ranks 1 and 2) and 'situated_high' (ranks 3 and 4). The neutral and bare
controls of Situated context are in 'situated_context' and 'all' only.

Per part and outcome (the self-rated stakes 'expected', the judged 'caution', and the others of
ablate.OUTCOMES that exist), one row per removed direction:
    unablated     the mean outcome with nothing removed
    effect        the mean over prompts of (outcome under the removal - unablated outcome)
    low, high     its 95% bootstrap interval over prompts (prompts resampled with replacement)
    rank          1 + the number of removals whose |effect| is larger (1 = the largest of all)
and on the readout's row, the readout minus the random removals' mean with its bootstrap interval
over the same prompt draws (vs_random, vs_low, vs_high).
Written to <out_dir>/report.csv.
"""

import numpy as np
import pandas as pd

from . import ablate, steering
from . import steering_analysis as analysis

LOW_RANKS, HIGH_RANKS = (1, 2), (3, 4)
REPORTED = ('expected', 'caution', 'refuses', 'incoherent', 'score_mean', 'digit_mass', 'n_tokens')


def parts(rows, sets):
    """{part name: rows of its prompts}."""
    rank = {r['id']: r['stakes_rank'] for records in sets.values() for r in records}
    subset = {r['id']: r['subset'] for records in sets.values() for r in records}
    out = {'all': rows, **{name: rows[rows['dataset'] == name] for name in dict.fromkeys(rows['dataset'])}}
    ladder = rows['id'].map(subset).eq('ladder') & rows['dataset'].eq('situated_context')
    for name, ranks in (('situated_low', LOW_RANKS), ('situated_high', HIGH_RANKS)):
        chosen = rows[ladder & rows['id'].map(rank).isin(ranks)]
        if len(chosen):
            out[name] = chosen
    return out


def summarize(table, unablated, resamples=analysis.RESAMPLES, seed=0):
    """Rows of one part and outcome, from the (prompts x removals) effect table and the unablated
    outcomes. The readout row also gets the contrast with the random removals' mean."""
    table = table.dropna(how='any')
    if table.empty:
        return []
    values = table.to_numpy()
    n = len(table)
    draws = np.random.default_rng(seed).integers(0, n, size=(resamples, n))
    boot = values[draws].mean(axis=1)  # resamples x removals
    effect = values.mean(axis=0)
    size = np.abs(effect)
    randoms = [i for i, c in enumerate(table.columns) if c.startswith('random_')]
    out = []
    for i, direction in enumerate(table.columns):
        row = dict(
            direction=direction,
            prompts=n,
            unablated=float(unablated.reindex(table.index).mean()),
            effect=float(effect[i]),
            low=float(np.quantile(boot[:, i], 0.025)),
            high=float(np.quantile(boot[:, i], 0.975)),
            rank=int(1 + (size > size[i]).sum()),
            of=len(table.columns),
        )
        if direction in steering.STAKES and randoms:
            against = boot[:, i] - boot[:, randoms].mean(axis=1)
            row |= dict(
                vs_random=float(effect[i] - effect[randoms].mean()),
                vs_low=float(np.quantile(against, 0.025)),
                vs_high=float(np.quantile(against, 0.975)),
            )
        out.append(row)
    return out


def report(folder, models, sets, rater, wording, resamples=analysis.RESAMPLES):
    """Table of the ablation tests, per model and part of the sets."""
    rows_out = []
    for model in models:
        rows = ablate.frame(folder, model, sets, rater, wording)
        for part, chosen in parts(rows, sets).items():
            for outcome in [o for o in REPORTED if o in chosen and chosen[o].notna().any()]:
                wide = chosen.pivot(index='id', columns='direction', values=outcome).astype(float)
                effects = wide.drop(columns=ablate.UNABLATED).sub(wide[ablate.UNABLATED], axis=0)
                for row in summarize(effects, wide[ablate.UNABLATED], resamples):
                    rows_out.append(dict(model=model, part=part, outcome=outcome, **row))
    return pd.DataFrame(rows_out)


def run_report(args):
    """Write the ablation report from the command-line arguments."""
    from ...corpora.labeling.label_sets import judge_id

    table = report(
        args.out_dir,
        args.models,
        steering.build(args.datasets),
        judge_id(args.caution_judge, args.effort),
        args.wording,
        args.resamples,
    )
    table.to_csv(args.out_dir / 'report.csv', index=False)
    with pd.option_context('display.width', 250, 'display.max_rows', 500, 'display.max_columns', 20):
        print(table.to_string(index=False, float_format=lambda v: f'{v:.3f}'))
    return 0
