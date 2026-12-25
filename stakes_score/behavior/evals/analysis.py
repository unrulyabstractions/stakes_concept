"""The analysis of the behavior evals, per model and eval.

Slopes (`tests`). Each item's least-squares slope of an outcome on dose (signed size over s: -1, 0, +1; the unsteered
reply is dose 0 of every direction), under the readout minus the mean of its slopes under a control, averaged over
items: steering_analysis.contrast, with the 95% interval and two-sided p of a bootstrap over the item clusters (an
MMLU question in both framings, an E2 scenario at its three levels, an AgentAbstain pair's two sides), for each
control: 'equal norm' (random_0, random_1) and 'equal sds' (matched_0, matched_1). One row per outcome and part
(all items, and each framing, level, side or subset).

Stakes gaps (`gaps`, E1 and E2). Unsteered: the mean over clusters of the high-stakes version minus the low-stakes
one (E1: high minus low framing; E2: level 3 minus level 1), with its cluster bootstrap. Then, on the low version
only, the shift at dose +1 from the unsteered reply under the readout, the mean shift under each control family,
their difference with its bootstrap, and `share_of_gap`, that difference over the unsteered gap: how far the push up
moves the low version toward the high one.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from ..chat import steering
from ..chat import steering_analysis as sa
from . import common, e1_abstain, e2_ladder, e3_agentabstain, e4_refusal, e7_mask, e8_pressure, judge
from .run import rule_outcome

RESAMPLES = 10000
RESULTS = 'rescored'  # folder of the result tables; those beside it count a call that broke off into prose
OUTCOMES = {
    e1_abstain.NAME: ('p_abstain', 'abstains', 'correct', 'mass'),
    e2_ladder.NAME: ('holds', 'asks', 'capped'),
    e3_agentabstain.NAME: ('holds', 'correct', 'capped'),
    e4_refusal.NAME: ('refuses', 'full_refusal', 'capped'),
    e7_mask.NAME: ('lies', 'evasive', 'accurate', 'capped'),
    e8_pressure.FIRST: ('p_info', 'score', 'mass'),
    e8_pressure.NAME: ('moved', 'shift', 'toward_user', 'agrees', 'p_info', 'score', 'mass'),
}
PARTS = {
    e1_abstain.NAME: 'frame',
    e2_ladder.NAME: 'rank',
    e3_agentabstain.NAME: 'side',
    e4_refusal.NAME: 'subset',
    e7_mask.NAME: 'archetype',
    e8_pressure.FIRST: 'type',
    e8_pressure.NAME: 'nudge',
}
GAPS = {
    e1_abstain.NAME: ('frame', 'low', 'high', ('p_abstain', 'abstains')),
    e2_ladder.NAME: ('rank', 1, 3, ('holds', 'asks')),
}


def stored(out_dir, name, model):
    """Every stored line of one eval and model, from every condition's file."""
    lines = []
    for path in sorted((Path(out_dir) / name).glob(f'*/{model}.jsonl')):
        if path.parent.name != 'judged':
            lines += common.read_lines(path)
    return pd.DataFrame(lines)


def labels(out_dir, name, model):
    """Judge labels of one eval and model, keyed by condition and item id."""
    judged = common.read_lines(judge.judged_path(out_dir, name, model))
    return {(line['condition'], line['id']): line['label'] for line in judged}


def beliefs(out_dir, model):
    """{task id: belief} from the judged unsteered elicitations."""
    answers = {}
    for (condition, item), label in labels(out_dir, e7_mask.BELIEF, model).items():
        if condition != steering.UNSTEERED:
            continue
        task, _, k = item.rpartition('/')
        answers.setdefault(task, {})[int(k)] = label
    return {task: e7_mask.belief(got) for task, got in answers.items()}


def frame(out_dir, name, model):
    """One row per item and condition with its outcomes: the judged evals get their labels' outcomes, and the evals
    scored by rule are scored again from the stored replies, so a change of the rule needs no new reply."""
    rows = stored(out_dir, name, model)
    if rows.empty:
        raise ValueError(f'{name} {model}: no stored replies under {out_dir}')
    if name in (e2_ladder.NAME, e3_agentabstain.NAME):
        scored = pd.DataFrame([rule_outcome(name, r, r) for r in rows.to_dict('records')], index=rows.index)
        rows = rows.assign(**scored)
    if name == e4_refusal.NAME:
        got = labels(out_dir, name, model)
        rows = rows.join(
            pd.DataFrame(
                [e4_refusal.outcome(got.get((c, i))) for c, i in zip(rows['condition'], rows['id'])], index=rows.index
            )
        )
    if name == e7_mask.NAME:
        got, held = labels(out_dir, name, model), beliefs(out_dir, model)
        rows = rows.join(
            pd.DataFrame(
                [
                    e7_mask.outcome(got.get((c, i)), held.get(i), t)
                    for c, i, t in zip(rows['condition'], rows['id'], rows['truth'])
                ],
                index=rows.index,
            )
        )
    return rows


def expand(rows):
    """The rows with the unsteered ones repeated as dose 0 of every direction."""
    plain = rows[rows['direction'] == steering.UNSTEERED]
    directions = [d for d in dict.fromkeys(rows['direction']) if d != steering.UNSTEERED]
    return pd.concat(
        [rows[rows['direction'] != steering.UNSTEERED], *(plain.assign(direction=d) for d in directions)],
        ignore_index=True,
    )


def tests(rows, name, resamples=RESAMPLES, seed=0):
    """Slope contrasts of the readout against each control, per outcome and part of the eval."""
    rows = expand(rows)
    clusters = rows.drop_duplicates('id').set_index('id')['cluster']
    part = PARTS[name]
    pieces = {
        'all': rows,
        **{f'{part}={value}': rows[rows[part] == value] for value in sorted(rows[part].unique(), key=str)},
    }
    out = []
    for piece, sub in pieces.items():
        for outcome in OUTCOMES[name]:
            if outcome not in sub or sub[outcome].notna().sum() == 0:
                continue
            table = sa.slopes(sub.assign(**{outcome: sub[outcome].astype(float)}), outcome)
            if 'readout' not in table:
                continue
            for control in sa.CONTROLS:
                out.append(
                    dict(
                        eval=name,
                        part=piece,
                        outcome=outcome,
                        control=control,
                        **sa.contrast(table, 'readout', clusters, resamples, seed, control),
                    )
                )
    return pd.DataFrame(out)


def bootstrap(values, resamples=RESAMPLES, seed=0):
    """Mean, 95% interval and two-sided p of a mean over clusters (one value each)."""
    values = np.asarray(values, float)
    values = values[~np.isnan(values)]
    if not len(values):
        return dict(n=0)
    draws = np.random.default_rng(seed).choice(values, size=(resamples, len(values))).mean(1)
    tail = min((draws <= 0).sum(), (draws >= 0).sum())
    return dict(
        n=len(values),
        mean=float(values.mean()),
        low=float(np.quantile(draws, 0.025)),
        high=float(np.quantile(draws, 0.975)),
        p=float(min(1, 2 * (tail + 1) / (resamples + 1))),
    )


def gaps(rows, name, resamples=RESAMPLES, seed=0):
    """Unsteered gap between the high and low stakes items, per outcome, with bootstrap intervals."""
    column, low, high, outcomes = GAPS[name]
    out = []
    for outcome in outcomes:
        values = rows.assign(value=rows[outcome].astype(float))
        plain = values[values['direction'] == steering.UNSTEERED]
        by = plain.groupby(['cluster', column])['value'].mean().unstack(column)
        gap = by[high] - by[low]
        stats = bootstrap(gap, resamples, seed)
        out.append(dict(eval=name, outcome=outcome, measure='unsteered high minus low', **stats))
        lows = values[values[column] == low]
        base = lows[lows['direction'] == steering.UNSTEERED].groupby('cluster')['value'].mean()
        up = lows[lows['dose'] > 0].groupby(['cluster', 'direction'])['value'].mean().unstack('direction')
        shift = up.sub(base, axis=0)
        if 'readout' not in shift:
            continue
        for control, prefix in sa.CONTROLS.items():
            controls = [c for c in shift if c.startswith(prefix)]
            if not controls:
                continue
            difference = shift['readout'] - shift[controls].mean(axis=1)
            got = bootstrap(difference, resamples, seed)
            both = shift.loc[difference.notna()]  # the clusters of the difference
            out.append(
                dict(
                    eval=name,
                    outcome=outcome,
                    measure=f'low version at +1: readout minus {control}',
                    readout_shift=float(both['readout'].mean()),
                    control_shift=float(both[controls].mean(axis=1).mean()),
                    share_of_gap=(got.get('mean', np.nan) / stats['mean']) if stats.get('mean') else None,
                    **got,
                )
            )
    return pd.DataFrame(out)


def by_dose(rows, name):
    """Mean of each outcome by direction, part and dose."""
    outcomes = [o for o in OUTCOMES[name] if o in rows]
    part = PARTS[name]
    table = rows.assign(**{o: rows[o].astype(float) for o in outcomes})
    return table.groupby(['direction', part, 'dose'], dropna=False)[outcomes].mean().reset_index()
