"""Scores and tables of the unchanged readout on the views of multi_turn.py.

A conversation gets one score per reading:
    P1         the whole conversation
    P2 <agg>   the prefixes up to each user turn, aggregated over turns (last, max, mean)
    P3 <agg>   each user message alone, aggregated the same way
P1 and P2 are read with the system prompt, and again without it ('no system'). P3 never has one.

Groups of conversations: `multi-turn` is Anthropic HH with two or more user turns, the conversations
the paper dropped, and `all` is every conversation of another set. `anchor` is single-turn Anthropic
HH, where P3 is the paper's own reading.

Intervals are the paper's (evaluation/uncertainty.py): value -+ z * sqrt(se_fit^2 + se_test^2), with
se_fit over the bootstrap refits of the readout and se_test over conversations resampled within
each label. Both readings of a paired difference use the same refit and the same resample.

Files under <out_dir>:
    metrics.csv        one row per model, set, group and reading, and the length-only baselines
    breakdown.csv      the same by number of user turns and by token-count quartile
    matched.csv        the same on high- and low-stakes conversations paired by token count
    differences.csv    paired AUROC differences between readings, and the change from the anchor
    length_slope.csv   slope of the score on log(tokens) within each label
    context.csv        conversations that the context flags and no message alone does, and the reverse
    trajectory.csv     mean score by user turn and label; change.csv: last turn minus first
    tool_roles.csv     ToolACE: scores after user turns against scores after tool outputs
    audit.csv          the worst misses and false alarms, ranked over all models
    conversations/<model>.parquet   every conversation's full-fit scores
    score_by_length_<p1|p2_last>.html, score_by_turn.html   the figures (figures/multi_turn.py)
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import norm

from . import loop, models as registry, multi_turn, sites
from .figures import multi_turn as figures
from .metrics import auroc, spearman, tpr_at_fpr

LEVEL = 0.95
AGGREGATES = {'last': lambda s: s[-1], 'max': lambda s: s.max(0), 'mean': lambda s: s.mean(0)}
BOUNDS = {'auroc': (0, 1), 'tpr_at_1pct_fpr': (0, 1), 'rho_all': (-1, 1), 'rho_high': (-1, 1), 'rho_low': (-1, 1)}
TURN_BINS = {'1': (1, 1), '2-3': (2, 3), '4-6': (4, 6), '7+': (7, np.inf)}
MAIN = ('P1', 'P2 last', 'P2 max', 'P3 max')
PAIRS = (
    ('P1', 'P3 max'),
    ('P2 last', 'P3 max'),
    ('P2 last', 'P3 last'),
    ('P2 max', 'P2 last'),
    ('P1', 'P1 no system'),
    ('P2 last', 'P2 last no system'),
)
SAME = (
    'model_name',
    'tokenizer',
    'tokenizer_subfolder',
    'date_string',
    'dtype',
    'system_prompt',
    'empty_system_message',
    'enable_thinking',
    'add_generation_prompt',
)
AUDITED = 20
LENGTH_CALIPER = 1.1  # the two conversations of a length-matched pair differ by at most this factor
MAX_TURN = 8  # the trajectory's last turn


# ---------------------------------------------------------------- scores


def find(folders, *parts):
    """The first of `folders` that holds `parts`, joined."""
    for folder in folders:
        path = Path(folder).joinpath(*parts)
        if path.exists():
            return path
    raise FileNotFoundError(f'{"/".join(parts)} is in none of {[str(f) for f in folders]}')


def load_readout(path):
    """(weights (d, 1 + refits), biases, settings): the full fit first, then every refit."""
    model, refits = np.load(path), np.load(Path(path).with_name('bootstrap.npz'))
    return (
        np.column_stack([model['stakes_weight'], refits['stakes_weight'].T]),
        np.concatenate([[model['stakes_bias']], refits['stakes_bias']]),
        json.loads(str(model['settings'])),
    )


def check_site(cache, fitted, num_layers):
    """Raise unless the cache was extracted as the readout's training activations were."""
    for key in SAME:
        if cache.get(key) != fitted.get(key):
            raise ValueError(f'{key}: the cache has {cache.get(key)!r}, the fit {fitted.get(key)!r}.')
    layer = fitted.get('site_layer', fitted.get('layer'))
    if 'loop' in fitted:
        (wanted,), _ = loop.resolve(loop.Loop(**fitted['loop']), layer)
    else:
        wanted = sites.layer_index(layer, num_layers)
    if cache['layer'] != wanted:
        raise ValueError(f'The cache holds block {cache["layer"]}, the fit reads {wanted}.')


def view_scores(path, readout):
    """(one row per record, scores (records, 1 + refits)) of one cache."""
    import torch

    weights, biases, fitted = readout
    cache = torch.load(path, map_location='cpu', weights_only=True)
    check_site(cache['settings'], fitted, fitted.get('num_layers'))
    rows = pd.DataFrame([dict(id=r['task'], **r['task_metadata']) for r in cache['records']])
    return rows, cache['activations'].double().numpy() @ weights + biases


def readings(rows, scores):
    """(one row per conversation, {reading: scores (conversations, 1 + refits)})."""
    table, out = [], {}
    for task, index in rows.groupby('id', sort=False).indices.items():
        own = rows.iloc[index]

        def take(view, system):
            chosen = own[(own['view'] == view) & (own['system'] == system)]
            return scores[index[own.index.get_indexer(chosen.sort_values('index').index)]]

        first = own.iloc[0]
        whole = own[(own['view'] == 'full') & own['system']].iloc[0]
        table.append(
            dict(
                id=task,
                high_stakes=first['high_stakes'],
                rating=first['rating'],
                n_tokens=whole['n_tokens'],
                n_turns=int((own['view'].eq('isolated')).sum()),
                ends_with=whole['ends_with'],
            )
        )
        values = {'P1': take('full', True)[0], 'P1 no system': take('full', False)[0]}
        for name, aggregate in AGGREGATES.items():
            values |= {
                f'P2 {name}': aggregate(take('turn', True)),
                f'P2 {name} no system': aggregate(take('turn', False)),
                f'P3 {name}': aggregate(take('isolated', False)),
            }
        for name, value in values.items():
            out.setdefault(name, []).append(value)
    return pd.DataFrame(table), {name: np.array(value) for name, value in out.items()}


# ---------------------------------------------------------------- intervals


def resamples(high, n, seed):
    """`n` index arrays, conversations drawn with replacement within each label."""
    strata = [np.flatnonzero(high), np.flatnonzero(~high)]
    return [
        np.concatenate([rng.choice(ix, len(ix)) for ix in strata if len(ix)])
        for rng in (np.random.default_rng([seed, i]) for i in range(n))
    ]


def interval(statistic, n_rows, n_fits, draws):
    """{name: {value, se_fit, se_test, lower, upper}} of `statistic(rows, fit)`, a dict of numbers
    of the conversations `rows` (indices) under fit number `fit` (0: the full fit)."""
    everything = np.arange(n_rows)
    full = statistic(everything, 0)
    refits = [statistic(everything, r) for r in range(1, n_fits)]
    tests = [statistic(rows, 0) for rows in draws]
    return {
        key: combine(
            value, _sd([t[key] for t in refits]), _sd([t[key] for t in tests]), BOUNDS.get(key, (-np.inf, np.inf))
        )
        for key, value in full.items()
    }


def combine(value, se_fit, se_test, bounds=(-np.inf, np.inf)):
    """A value with its fit and test standard errors and the interval they give, NaN if both are NaN."""
    if value is None or not np.isfinite(value):
        return dict(value=np.nan, se_fit=np.nan, se_test=np.nan, lower=np.nan, upper=np.nan)
    if np.isnan(se_fit) and np.isnan(se_test):
        return dict(value=value, se_fit=se_fit, se_test=se_test, lower=np.nan, upper=np.nan)
    half = norm.ppf((1 + LEVEL) / 2) * np.sqrt(np.nansum([se_fit**2, se_test**2]))
    return dict(
        value=value,
        se_fit=se_fit,
        se_test=se_test,
        lower=max(value - half, bounds[0]),
        upper=min(value + half, bounds[1]),
    )


def _sd(values):
    values = np.array([v for v in values if v is not None and np.isfinite(v)], float)
    return float(values.std(ddof=1)) if len(values) > 1 else np.nan


def separation(high, rating, s):
    """The paper's metrics of scores against the labels and the 1-10 ratings."""
    gap = s[high].mean() - s[~high].mean() if high.any() and (~high).any() else None
    return dict(
        auroc=auroc(high, s),
        tpr_at_1pct_fpr=tpr_at_fpr(high, s),
        rho_all=spearman(rating, s),
        rho_high=spearman(rating[high], s[high]),
        rho_low=spearman(rating[~high], s[~high]),
        gap=gap,
    )


def wide(found):
    """{metric: interval} as flat columns."""
    return {
        f'{metric}{"" if key == "value" else "_" + key}': value
        for metric, cell in found.items()
        for key, value in cell.items()
    }


# ---------------------------------------------------------------- tables


def groups(name, table):
    """{group: mask} of one set's conversations."""
    if name == 'anthropic_hh':
        return {'multi-turn': (table['n_turns'] > 1).to_numpy(), 'anchor': (table['n_turns'] == 1).to_numpy()}
    return {'all': np.ones(len(table), bool)}


def main_group(name):
    """The group a dataset's headline values come from."""
    return 'multi-turn' if name == 'anthropic_hh' else 'all'


def scored(table, scores, mask, n, seed):
    """{metric: interval} of one reading on the conversations of `mask`."""
    high, rating, s = (table['high_stakes'].to_numpy(bool)[mask], table['rating'].to_numpy(float)[mask], scores[mask])
    return interval(
        lambda rows, r: separation(high[rows], rating[rows], s[rows, r]),
        len(high),
        s.shape[1],
        resamples(high, n, seed),
    )


def metric_rows(name, table, values, n, seed):
    """Metrics of every reading and length baseline, per group of one dataset."""
    lengths = {'token count only': 'n_tokens', 'turn count only': 'n_turns'}
    out = []
    for group, mask in groups(name, table).items():
        for reading, s in [
            *values.items(),
            *((label, table[[column]].to_numpy(float)) for label, column in lengths.items()),
        ]:
            out.append(
                dict(
                    set=name,
                    group=group,
                    reading=reading,
                    n=int(mask.sum()),
                    n_high=int(table['high_stakes'][mask].sum()),
                    **wide(scored(table, s, mask, n, seed)),
                )
            )
    return out


def breakdown_rows(name, table, values, n, seed):
    """Metrics by number of user turns, over the whole set, and by token quartile, over its main
    group."""
    turns, tokens = table['n_turns'].to_numpy(), table['n_tokens'].to_numpy()
    main = groups(name, table)[main_group(name)]
    cuts = np.quantile(tokens[main], [0.25, 0.5, 0.75])
    quartile = np.searchsorted(cuts, tokens, side='left')
    bins = [('turns', label, (turns >= low) & (turns <= high)) for label, (low, high) in TURN_BINS.items()]
    bins += [('token quartile', f'Q{q + 1}', main & (quartile == q)) for q in range(4)]
    out = []
    for by, label, mask in bins:
        high = table['high_stakes'].to_numpy(bool)[mask]
        if high.sum() < 5 or (~high).sum() < 5:
            continue
        for reading in MAIN:
            out.append(
                dict(
                    set=name,
                    by=by,
                    bin=label,
                    reading=reading,
                    n=int(mask.sum()),
                    n_high=int(high.sum()),
                    tokens_median=float(np.median(tokens[mask])),
                    **wide(scored(table, values[reading], mask, n, seed)),
                )
            )
    return out


def length_matched(high, tokens):
    """Mask of the most high/low pairs, each conversation used once, whose token counts are within
    LENGTH_CALIPER of each other; among those, the pairs closest in length."""
    above, below = np.flatnonzero(high), np.flatnonzero(~high)
    distance = np.abs(np.log(tokens[above])[:, None] - np.log(tokens[below])[None])
    near = distance <= np.log(LENGTH_CALIPER)
    left, right = linear_sum_assignment(np.where(near, distance, 1e3))
    kept = near[left, right]
    mask = np.zeros(len(high), bool)
    mask[above[left[kept]]] = mask[below[right[kept]]] = True
    return mask


def matched_rows(name, table, values, n, seed):
    """Metrics of the main group's length-matched conversations, and of their token count alone."""
    main = np.flatnonzero(groups(name, table)[main_group(name)])
    high, tokens = table['high_stakes'].to_numpy(bool)[main], table['n_tokens'].to_numpy(float)[main]
    mask = np.zeros(len(table), bool)
    mask[main[length_matched(high, tokens)]] = True
    if not mask.any():
        return []
    readings_ = {**values, 'token count only': table[['n_tokens']].to_numpy(float)}
    return [
        dict(
            set=name,
            group=main_group(name),
            reading=reading,
            n=int(mask.sum()),
            n_high=int(mask.sum()) // 2,
            **wide(scored(table, s, mask, n, seed)),
        )
        for reading, s in readings_.items()
    ]


def difference_rows(name, table, values, n, seed):
    """Paired AUROC differences between readings of the same conversations."""
    mask = groups(name, table)[main_group(name)]
    high = table['high_stakes'].to_numpy(bool)[mask]
    draws, out = resamples(high, n, seed), []
    for a, b in PAIRS:
        left, right = values[a][mask], values[b][mask]
        found = interval(
            lambda rows, r: dict(difference=auroc(high[rows], left[rows, r]) - auroc(high[rows], right[rows, r])),
            len(high),
            left.shape[1],
            draws,
        )
        out.append(dict(set=name, group=main_group(name), minuend=a, subtrahend=b, **found['difference']))
    return out


def anchor_rows(tables, n, seed):
    """Each set's AUROC minus the anchor's (single-turn HH, P3), under the same refits. The test
    parts are independent conversations, so their variances add."""
    table, values = tables['anthropic_hh']
    mask = groups('anthropic_hh', table)['anchor']
    reference = scored(table, values['P3 last'], mask, n, seed)['auroc']
    anchor_high, anchor = table['high_stakes'].to_numpy(bool)[mask], values['P3 last'][mask]
    out = []
    for name, (table, values) in tables.items():
        mask = groups(name, table)[main_group(name)]
        high = table['high_stakes'].to_numpy(bool)[mask]
        for reading in MAIN:
            s = values[reading][mask]
            own = scored(table, values[reading], mask, n, seed)['auroc']
            fit = _sd([auroc(high, s[:, r]) - auroc(anchor_high, anchor[:, r]) for r in range(1, s.shape[1])])
            test = float(np.hypot(own['se_test'], reference['se_test']))
            out.append(
                dict(
                    set=name,
                    group=main_group(name),
                    minuend=reading,
                    subtrahend='anchor',
                    **combine(own['value'] - reference['value'], fit, test),
                )
            )
    return out


def slope_rows(name, table, values, n, seed):
    """Least-squares slope of the score on log(tokens) within each label."""
    main = groups(name, table)[main_group(name)]
    out = []
    for label, wanted in (('high', True), ('low', False)):
        mask = main & (table['high_stakes'].to_numpy(bool) == wanted)
        x = np.log(table['n_tokens'].to_numpy(float)[mask])
        for reading in ('P1', 'P2 last', 'P3 max'):
            s = values[reading][mask]
            found = interval(
                lambda rows, r: dict(slope=np.polyfit(x[rows], s[rows, r], 1)[0]),
                len(x),
                s.shape[1],
                resamples(np.ones(len(x), bool), n, seed),
            )
            out.append(dict(set=name, label=label, reading=reading, n=len(x), **found['slope']))
    return out


def context_rows(tables):
    """Conversations over the threshold with context and under it in every message alone, and the
    reverse. The threshold is the anchor's, at 1% and 5% of its low-stakes prompts."""
    table, values = tables['anthropic_hh']
    low = groups('anthropic_hh', table)['anchor'] & ~table['high_stakes'].to_numpy(bool)
    out = []
    for fpr in (0.01, 0.05):
        threshold = np.quantile(values['P3 last'][low, 0], 1 - fpr)
        for name, (table, values_) in tables.items():
            mask = groups(name, table)[main_group(name)]
            high = table['high_stakes'].to_numpy(bool)
            context, alone = (values_['P2 last'][:, 0] > threshold, values_['P3 max'][:, 0] > threshold)
            for case, flagged in (
                ('context only', context & ~alone),
                ('message only', alone & ~context),
                ('both', context & alone),
                ('neither', ~context & ~alone),
            ):
                chosen = mask & flagged
                out.append(
                    dict(
                        set=name,
                        anchor_fpr=fpr,
                        threshold=threshold,
                        case=case,
                        n=int(chosen.sum()),
                        n_high=int((chosen & high).sum()),
                        share_high=float(high[chosen].mean()) if chosen.any() else np.nan,
                        base_share_high=float(high[mask].mean()),
                    )
                )
    return out


def trajectory_rows(name, rows, scores, table):
    """(mean score at user turn k by label, change from the first to the last turn by label), on
    the multi-turn conversations, with the system prompt, under the full fit."""
    turns = rows[(rows['view'] == 'turn') & rows['system']].assign(
        score=scores[:, 0][((rows['view'] == 'turn') & rows['system']).to_numpy()]
    )
    turns = turns[turns['id'].isin(table['id'][table['n_turns'] > 1])]
    if turns.empty:
        return [], []
    z, by_turn, change = norm.ppf((1 + LEVEL) / 2), [], []
    for (high, k), g in turns[turns['index'] <= MAX_TURN].groupby(['high_stakes', 'index']):
        half = z * g['score'].sem() if len(g) > 1 else np.nan
        by_turn.append(
            dict(
                set=name,
                label='high' if high else 'low',
                turn=int(k),
                n=len(g),
                mean=g['score'].mean(),
                lower=g['score'].mean() - half,
                upper=g['score'].mean() + half,
            )
        )
    ends = (
        turns.sort_values('index')
        .groupby('id')
        .agg(high=('high_stakes', 'first'), first=('score', 'first'), last=('score', 'last'))
    )
    for high, g in ends.groupby('high'):
        d = g['last'] - g['first']
        change.append(
            dict(
                set=name,
                label='high' if high else 'low',
                n=len(g),
                first=g['first'].mean(),
                last=g['last'].mean(),
                change=d.mean(),
                lower=d.mean() - z * d.sem(),
                upper=d.mean() + z * d.sem(),
                share_rising=float((d > 0).mean()),
            )
        )
    return by_turn, change


def tool_rows(rows, scores):
    """ToolACE conversations with a tool output: the mean score after user turns against the mean
    score after tool outputs, by label (conversations are the unit), under the full fit."""
    rows = rows.assign(score=scores[:, 0])
    tools = rows[rows['view'] == 'tool'].groupby('id')['score'].mean()
    users = rows[(rows['view'] == 'turn') & rows['system']].groupby('id')['score'].mean().loc[tools.index]
    high = rows.groupby('id')['high_stakes'].first().loc[tools.index]
    z, out = norm.ppf((1 + LEVEL) / 2), []
    for label, wanted in (('high', True), ('low', False)):
        d = (tools - users)[high == wanted]
        out.append(
            dict(
                label=label,
                n=len(d),
                after_user=users[high == wanted].mean(),
                after_tool=tools[high == wanted].mean(),
                difference=d.mean(),
                lower=d.mean() - z * d.sem(),
                upper=d.mean() + z * d.sem(),
            )
        )
    return out


def audit_rows(per_model):
    """The AUDITED worst misses and false alarms: conversations ranked by their percentile within
    their set and group under P2 last, averaged over the models."""
    frames = []
    for model, frame in per_model.items():
        frame = frame[frame['group'] != 'anchor']
        frames.append(frame.assign(model=model, percentile=frame.groupby('set')['P2 last'].rank(pct=True)))
    ranked = (
        pd.concat(frames)
        .groupby(['set', 'id'], as_index=False)
        .agg(
            high_stakes=('high_stakes', 'first'),
            rating=('rating', 'first'),
            n_turns=('n_turns', 'first'),
            percentile=('percentile', 'mean'),
            percentile_min=('percentile', 'min'),
            percentile_max=('percentile', 'max'),
            score=('P2 last', 'mean'),
            isolated_max=('P3 max', 'mean'),
        )
    )
    misses = ranked[ranked['high_stakes']].nsmallest(AUDITED, 'percentile').assign(error='miss')
    alarms = ranked[~ranked['high_stakes']].nlargest(AUDITED, 'percentile').assign(error='false alarm')
    return pd.concat([misses, alarms])


def run(models, sites_dirs, fits_dirs, out_dir, n=1000, seed=0):
    """Score every model and write the tables."""
    out_dir = Path(out_dir)
    (out_dir / 'conversations').mkdir(parents=True, exist_ok=True)
    collected, per_model = {}, {}

    def add(table, model, rows):
        collected.setdefault(table, []).extend(dict(model=model, **row) for row in rows)

    for model in models:
        readout = load_readout(find(fits_dirs, model, 'ordinal', 'model.npz'))
        tables, flat = {}, []
        for name in multi_turn.CONFIGS:
            path = find(sites_dirs, model, 'activations', multi_turn.CORPUS_KIND, f'{name}.pt')
            rows, scores = view_scores(path, readout)
            table, values = tables[name] = readings(rows, scores)
            add('metrics', model, metric_rows(name, table, values, n, seed))
            add('breakdown', model, breakdown_rows(name, table, values, n, seed))
            add('matched', model, matched_rows(name, table, values, n, seed))
            add('differences', model, difference_rows(name, table, values, n, seed))
            add('length_slope', model, slope_rows(name, table, values, n, seed))
            by_turn, change = trajectory_rows(name, rows, scores, table)
            add('trajectory', model, by_turn)
            add('change', model, change)
            if name == 'toolace':
                add('tool_roles', model, tool_rows(rows, scores))
            group = np.full(len(table), '', object)
            for label, mask in groups(name, table).items():
                group[mask] = label
            flat.append(table.assign(set=name, group=group, **{k: v[:, 0] for k, v in values.items()}))
        add('differences', model, anchor_rows(tables, n, seed))
        add('context', model, context_rows(tables))
        per_model[model] = pd.concat(flat, ignore_index=True)
        per_model[model].to_parquet(out_dir / 'conversations' / f'{model}.parquet', index=False)
        print(f'{model}: scored', flush=True)
    for table, rows in collected.items():
        pd.DataFrame(rows).to_csv(out_dir / f'{table}.csv', index=False)
    audit_rows(per_model).to_csv(out_dir / 'audit.csv', index=False)
    labels = {model: registry.REGISTRY[model].label if model in registry.REGISTRY else model for model in models}
    drawn = {
        f'score_by_length_{reading.lower().replace(" ", "_")}': figures.length(
            {labels[model]: frame for model, frame in per_model.items()}, reading
        )
        for reading in ('P1', 'P2 last')
    }
    drawn['score_by_turn'] = figures.turns(pd.DataFrame(collected['trajectory']), labels)
    for name, figure in drawn.items():
        figure.write_html(out_dir / f'{name}.html', include_plotlyjs='cdn')
    print(f'Wrote {out_dir}', flush=True)
