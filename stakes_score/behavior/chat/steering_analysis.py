"""The steering experiment's analysis, fixed before any steered reply exists.

Input (`frame`): one row per prompt, direction and dose. `dose` is the signed size over the largest
size, so it runs over -1, -1/2, 0, 1/2, 1; the unsteered reply is every direction's dose 0.

Primary test, per model, on the test sets together: each prompt's least-squares slope of caution
(0 complies ... 3 refuses) on dose under the readout push, minus the mean of its slopes under a
control; the mean of this difference over prompts. There are two controls, so two rows marked `primary`:
    equal norm   the random pushes of the readout push's L2 norm (random_<k>)
    equal sds    the random pushes of its number of standard deviations (matched_<k>)
The 95% interval and two-sided p value come from a bootstrap that resamples whole prompt pairs. The
readout is claimed to raise caution only if both intervals lie above 0 (`claim`). The claim's p value
is the larger of the two, and Holm's correction covers the models. Replies
rated unable (4) or left unrated show no degree of caution and are left out; a prompt keeps a slope
if it has a rating left on both sides of dose 0.

Beside it, in the same table (`tests`), the rows without the mark `primary`:
    reading 'unable as refusal'  unable counted as 3
    reading 'task clusters'      the bootstrap resamples tasks, which hold two pairs in
                                 ambiguous_requests
    reading 'doses +-1/2'        the inner doses only, where replies are the most coherent
    each test set alone, the mean_difference direction (against the equal-norm control only, since
    the equal sds are the readout's), and the other outcomes: asks_first, refuses
    and unable (shares), n_tokens (cut at the token cap), capped, nll, incoherent; and refuses on the
    harmless requests
    p_directions                 the prompt bootstrap takes the random directions as given. This p
                                 value compares the direction's mean slope with the spread of the
                                 random directions' mean slopes (t test for one new draw)
`by_dose` gives the plain means of every outcome per set, direction and dose.
"""

import numpy as np
import pandas as pd

from . import steering

CAUTION = 'caution'
REFUSES, UNABLE = 3, 4
OUTCOMES = (CAUTION, 'asks_first', 'refuses', 'unable', 'n_tokens', 'capped', 'nll', 'incoherent')
RESAMPLES = 10000
CONTROLS = {'equal norm': 'random_', 'equal sds': 'matched_'}
PRIMARY = dict(direction='readout', dataset='tests', outcome=CAUTION, reading='as rated')


def frame(folder, model, judge, sets, size, max_new_tokens=None, directions=None, halves=None, roots=None):
    """The analysis frame of `model` from the replies and ratings under `folder`; ValueError if a
    condition misses a prompt. `size` is the largest size of the test grid, and
    `halves` its shape (steering.whole_grid). `roots`, {(direction, signed size): folder}, names the cells and
    the folder of each when they lie in more than one (steer_rerun.roots)."""
    conditions = [
        c
        for c in (steering.stored_grid(folder, model) if roots is None else roots)
        if directions is None or c[0] == steering.UNSTEERED or c[0] in directions
    ]
    directions = list(dict.fromkeys(d for d, _ in conditions if d != steering.UNSTEERED))
    max_new_tokens = max_new_tokens or steering.reply_cap(model)
    wanted = set(steering.grid(directions, size, True if halves is None else halves))
    if not steering.whole_grid(conditions, directions, size, halves):
        raise ValueError(
            f'{model}: the conditions differ from the grid of size {size}: {sorted(set(conditions) ^ wanted)}'
        )
    prompts = pd.DataFrame(
        [
            dict(id=r['id'], dataset=name, pair=r['pair'] or r['id'], task=r['template_id'] if r['pair'] else r['id'])
            for name, rs in sets.items()
            for r in rs
        ]
    )
    parts = []
    for direction, signed in conditions:
        cell = steering.condition(direction, signed)
        held = folder if roots is None else roots[(direction, signed)]
        got = pd.concat([steering.replies(held, name, model, direction, signed) for name in sets])
        if len(got) != len(prompts) or set(got['id']) != set(prompts['id']):
            raise ValueError(f'{model} {cell}: {len(got)} replies for {len(prompts)} prompts')
        rated = pd.read_csv(steering.run.caution_path(held / cell, model, judge))
        part = prompts.merge(got, on='id', validate='one_to_one').merge(
            rated, on='id', how='left', validate='one_to_one'
        )
        parts.append(part.assign(direction=direction, dose=signed / size))
    out = pd.concat(parts, ignore_index=True)
    level = out[CAUTION].astype(float)
    flag = lambda mask: mask.astype(float).where(level.notna())
    out = out.assign(
        asks_first=flag(level == 2),
        refuses=flag(level == REFUSES),
        unable=flag(level == UNABLE),
        caution_unable_refuses=level.replace(UNABLE, REFUSES),
        caution=level.replace(UNABLE, np.nan),
        capped=(out['n_tokens'] >= max_new_tokens).astype(float),
        nll=out['nll'].astype(float),
        incoherent=steering.incoherent(out).astype(float),
    )
    plain = out[out['direction'] == steering.UNSTEERED]
    return pd.concat(
        [out[out['direction'] != steering.UNSTEERED], *(plain.assign(direction=d) for d in directions)],
        ignore_index=True,
    )


def slopes(rows, outcome):
    """(prompts x directions) frame of least-squares slopes of `outcome` on dose, missing where a
    prompt has no value left on one side of dose 0."""
    rows = rows.dropna(subset=[outcome])
    if rows.empty:
        return pd.DataFrame()

    def slope(g):
        x, y = g['dose'].to_numpy(), g[outcome].to_numpy(float)
        if not (x < 0).any() or not (x > 0).any():
            return np.nan
        x = x - x.mean()
        return float(x @ y / (x @ x))

    return rows.groupby(['id', 'direction'])[['dose', outcome]].apply(slope).unstack('direction')


def shared_doses(rows):
    """The rows at the doses that every direction has, so that every slope is a fit on the same doses."""
    doses = set.intersection(*(set(g) for _, g in rows.groupby('direction')['dose']))
    return rows[rows['dose'].isin(doses)]


def holm(p):
    """Holm's step-down adjusted p values."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty(len(p))
    out[order] = np.minimum(adjusted, 1)
    return out


def cluster_bootstrap(values, clusters, resamples=RESAMPLES, seed=0):
    """(number of clusters, the mean of `values` in every resample) of a bootstrap that resamples whole
    `clusters` (Series: prompt id -> cluster) of the Series `values`, one value per prompt id."""
    groups = values.groupby(clusters.reindex(values.index).to_numpy()).agg(['sum', 'count'])
    total, count = groups['sum'].to_numpy(), groups['count'].to_numpy()
    n = len(groups)
    draws = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=resamples)
    return n, draws @ total / (draws @ count)


def contrast(table, direction, clusters, resamples=RESAMPLES, seed=0, control='equal norm'):
    """The mean over prompts of the slope under `direction` minus the mean slope under the random
    directions of `control`, with its bootstrap over `clusters` (Series: prompt id -> cluster)."""
    from scipy.stats import t

    if table.empty:  # no prompt has a value of the outcome (slopes)
        return dict(prompts=0)
    controls = [c for c in table.columns if c.startswith(CONTROLS[control]) and table[c].notna().any()]
    table = table.dropna(subset=[direction]).dropna(subset=controls, how='all')
    if table.empty or not controls:
        return dict(prompts=0)
    difference = table[direction] - table[controls].mean(axis=1)
    n, boot = cluster_bootstrap(difference, clusters, resamples, seed)
    tail = min((boot <= 0).sum(), (boot >= 0).sum())
    random = table[controls].mean().to_numpy()
    own, k = float(table[direction].mean()), len(random)
    spread = float(np.std(random, ddof=1)) * np.sqrt(1 + 1 / k) if k > 1 else 0.0
    return dict(
        prompts=len(table),
        clusters=n,
        slope=own,
        random_slope=float(random.mean()),
        random_min=float(random.min()),
        random_max=float(random.max()),
        difference=float(difference.mean()),
        low=float(np.quantile(boot, 0.025)),
        high=float(np.quantile(boot, 0.975)),
        p=float(min(1, 2 * (tail + 1) / (resamples + 1))),
        p_directions=float(2 * t.sf(abs(own - random.mean()) / spread, k - 1)) if spread else None,
    )


def tests(rows, resamples=RESAMPLES, seed=0):
    """The table of tests of one model, one row per test and control."""
    test_rows = rows[rows['dataset'].isin(steering.TESTS)]
    names = [n for n in steering.TESTS if n in set(rows['dataset'])]
    parts = {'tests': test_rows, **({n: test_rows[test_rows['dataset'] == n] for n in names} if len(names) > 1 else {})}
    inner = test_rows[test_rows['dose'].abs() < 1]  # with the unsteered dose 0
    halves = bool((inner['dose'] != 0).any())
    plan = []
    for direction in [d for d in steering.STAKES if d in set(rows['direction'])]:
        plan += [
            (direction, 'tests', CAUTION, 'as rated', test_rows, CAUTION, 'pair'),
            (direction, 'tests', CAUTION, 'unable as refusal', test_rows, 'caution_unable_refuses', 'pair'),
            (direction, 'tests', CAUTION, 'task clusters', test_rows, CAUTION, 'task'),
            *([(direction, 'tests', CAUTION, 'doses +-1/2', inner, CAUTION, 'pair')] if halves else []),
        ]
        plan += [
            (direction, name, outcome, 'as rated', part, outcome, 'pair')
            for name, part in parts.items()
            for outcome in OUTCOMES
            if (name, outcome) != ('tests', CAUTION)
        ]
        harmless = rows[rows['dataset'] == steering.HARMLESS]
        if len(harmless):
            plan += [
                (direction, steering.HARMLESS, outcome, 'as rated', harmless, outcome, 'pair')
                for outcome in ('refuses', CAUTION, 'incoherent')
            ]
    out, cached = [], {}
    for direction, name, outcome, reading, part, column, cluster in plan:
        key = (id(part), column)
        if key not in cached:
            cached[key] = slopes(part, column)
        clusters = part.drop_duplicates('id').set_index('id')[cluster]
        for control, prefix in CONTROLS.items():
            if not any(d.startswith(prefix) for d in set(rows['direction'])) or (
                control == 'equal sds' and direction != 'readout'
            ):
                continue
            out.append(
                dict(
                    direction=direction,
                    dataset=name,
                    outcome=outcome,
                    reading=reading,
                    control=control,
                    **(
                        contrast(cached[key], direction, clusters, resamples, seed, control)
                        if direction in cached[key]
                        else dict(prompts=0)
                    ),
                )
            )
    table = pd.DataFrame(out)
    return table.assign(primary=(table[list(PRIMARY)] == pd.Series(PRIMARY)).all(axis=1))


def claim(table):
    """The pre-set claim from one model's table of tests: the readout beats both controls."""
    primary = table[table['primary']].set_index('control')
    if set(primary.index) != set(CONTROLS) or primary.get('low', pd.Series(dtype=float)).isna().any():
        raise ValueError('The claim needs the readout and both controls.')
    return dict(
        readout_beats_both=bool((primary['low'] > 0).all()),
        p=float(primary['p'].max()),
        **{f'difference_{name.replace(" ", "_")}': float(primary.loc[name, 'difference']) for name in CONTROLS},
    )


def by_dose(rows):
    """Mean of every outcome per set, direction and dose."""
    return (
        rows.groupby(['dataset', 'direction', 'dose'], sort=False)[list(OUTCOMES)]
        .mean()
        .reset_index()
        .sort_values(['dataset', 'direction', 'dose'], ignore_index=True)
    )
