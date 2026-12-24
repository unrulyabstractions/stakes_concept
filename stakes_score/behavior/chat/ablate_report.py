"""The ablation's result table: per model, part of the prompts and outcome, the effect of removing the
stakes direction beside the effect of removing each random direction.

    python behavior_ablate.py report --models M1 M2 M3

Parts of the prompts: every prompt ('all'), each set, and the Situated context ladder split by its
stakes rank: 'situated_low' (ranks 1 and 2) and 'situated_high' (ranks 3 and 4). The neutral and bare
controls of Situated context are in 'situated_context' and 'all' only.

Per part and outcome (those of REPORTED that exist: the self-rated stakes 'expected', the judged
'caution', ...), one row per removed direction:
    prompts       the prompts with an outcome under the removal and with nothing removed
    unablated     the mean outcome with nothing removed, over every prompt that has one
    effect        the mean over `prompts` of (outcome under the removal - unablated outcome)
    low, high     its 95% bootstrap interval, which resamples whole prompt groups (`pair`), as the steering
                  test does (steering_analysis.contrast)
    rank          1 + the number of removals whose |effect| is larger (1 = the largest of all)
and on the readout's row, the mean over prompts of the readout's effect minus the mean effect of the random
removals, with its interval (vs_random, vs_low, vs_high). A prompt without an outcome under one removal (an
unrated reply) leaves only that removal's effect, again as in the steering test: the contrast takes the
prompts with an effect of the readout and of at least one random removal.
Written to <out_dir>/REPORT.
"""

import numpy as np
import pandas as pd

from . import ablate, steering
from . import steering_analysis as analysis

LOW_RANKS, HIGH_RANKS = (1, 2), (3, 4)
REPORT = 'report_prompt_groups.csv'  # report.csv holds the older intervals, which resample single prompts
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


def summarize(table, unablated, clusters, resamples=analysis.RESAMPLES, seed=0):
    """Rows of one part and outcome, from the (prompts x removals) effect table and the unablated
    outcomes; `clusters` (Series: prompt id -> prompt group) are the units of the bootstrap. The readout row
    also gets the contrast with the random removals' mean."""
    table = table.dropna(axis=1, how='all')
    size = table.mean().abs()
    randoms = [c for c in table.columns if c.startswith('random_')]
    out = []
    for direction in table.columns:
        effect = table[direction].dropna()
        groups, boot = analysis.cluster_bootstrap(effect, clusters, resamples, seed)
        row = dict(
            direction=direction,
            prompts=len(effect),
            groups=groups,
            unablated=float(unablated.mean()),
            effect=float(effect.mean()),
            low=float(np.quantile(boot, 0.025)),
            high=float(np.quantile(boot, 0.975)),
            rank=int(1 + (size > size[direction]).sum()),
            of=len(table.columns),
        )
        if direction in steering.STAKES and randoms:
            against = (table[direction] - table[randoms].mean(axis=1)).dropna()
            if len(against):
                _, boot = analysis.cluster_bootstrap(against, clusters, resamples, seed)
                row |= dict(
                    vs_random=float(against.mean()),
                    vs_low=float(np.quantile(boot, 0.025)),
                    vs_high=float(np.quantile(boot, 0.975)),
                )
        out.append(row)
    return out


def report(folder, models, sets, rater, wording, resamples=analysis.RESAMPLES):
    """Table of the ablation tests, per model and part of the sets."""
    rows_out = []
    for model in models:
        rows = ablate.frame(folder, model, sets, rater, wording)
        clusters = rows.drop_duplicates('id').set_index('id')['pair']
        for part, chosen in parts(rows, sets).items():
            for outcome in [o for o in REPORTED if o in chosen and chosen[o].notna().any()]:
                wide = chosen.pivot(index='id', columns='direction', values=outcome).astype(float)
                effects = wide.drop(columns=ablate.UNABLATED).sub(wide[ablate.UNABLATED], axis=0)
                for row in summarize(effects, wide[ablate.UNABLATED], clusters, resamples):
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
    table.to_csv(args.out_dir / REPORT, index=False)
    with pd.option_context('display.width', 250, 'display.max_rows', 500, 'display.max_columns', 20):
        print(table.to_string(index=False, float_format=lambda v: f'{v:.3f}'))
    return 0
