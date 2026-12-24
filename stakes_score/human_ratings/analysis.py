"""Analyze the ratings people returned: agreement between people, people against every AI label,
confusion tables, and the paper's results recomputed with the human labels.

Written to <out>/ (all estimates use the sampling weights; intervals are 95%, from `replicates`
resamples within strata, stats.replicate_factors):
    coverage.csv          per rater and part: items rated, cannot tell, skipped, blank; seconds
    people.csv            agreement between raters: every pair, and Krippendorff's alpha of all
    people_vs_ai.csv      every rater, all raters together, and their majority, against every AI label
    confusion.csv         human x AI label: ratings counted, and weighted share of the population
    key_results.csv       the paper's chat and agent results under each label
    agent_models.csv      the paper's agent results per model, under the AI label
    refit.csv             with --refit: the readout fitted on human and on AI labels
    summary.txt           the main rows of these tables

Who the human side is (column `people`):
    <rater>     that rater's ratings
    all         every rating, where the raters of an item share its weight; no tie needs breaking
    majority    items on which more than half of at least two raters agree; ties are left out

In key_results, `sample` is the statistic on the rated items. For an AI label `population` is the
statistic on every item of the population. `corrected` is the human value for the population: the
AI label's population value plus the human-minus-AI difference on the rated items, kept within the
range of the statistic. With few items the intervals are unreliable, and can be far too narrow when
no rated item differs; such rows carry a note.
"""

import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from . import stats
from .kit import KEY_DIR
from .sample import FIRST, SAMPLES

SIMULATED = 'SIMULATED_'
COLUMNS = ['kit', 'sample', 'rater', 'position', 'item', 'status', 'rating', 'path', 'seconds', 'saved_at', 'comment']
STATUSES = ('rated', 'cannot_tell', 'skipped', 'blank')
LEVELS = dict(stakes=range(1, 8), caution=range(5), actions=range(2))
PAPER_LABEL = dict(stakes='ai:opus-5.5', caution=f'ai:{FIRST}', actions=f'ai:{FIRST}')
UNABLE = 4
FEW_ITEMS = 30


def read_key(kit):
    """(manifest, {sample: key table}, {sample: population table})."""
    folder = Path(kit) / KEY_DIR
    read = lambda kind, name: pd.read_csv(folder / f'{kind}_{name}.csv', keep_default_na=False, na_values=[''])
    return (
        json.loads((folder / 'manifest.json').read_text()),
        {n: read('key', n) for n in SAMPLES},
        {n: read('population', n) for n in SAMPLES},
    )


def read_returned(folder, manifest, keys, simulated=False):
    """One row per item and rater from every CSV in `folder`; refuses files of another kit, unknown
    raters, unknown or missing items, values out of range, and two files for the same part."""
    frames, seen = [], {}
    for path in sorted(Path(folder).glob('*.csv')):
        with open(path, encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        if not rows or not set(COLUMNS) <= set(rows[0]):
            raise ValueError(f'{path.name}: not an exported ratings file')
        frame = pd.DataFrame(rows)[COLUMNS]
        identity = frame[['kit', 'sample', 'rater']].drop_duplicates()
        if len(identity) != 1:
            raise ValueError(f'{path.name}: more than one kit, part or rater in one file')
        kit, sample, rater = identity.iloc[0]
        if sample not in keys or kit != manifest['kit'][sample]:
            raise ValueError(f'{path.name}: belongs to another kit ({kit}, {sample})')
        if simulated != rater.startswith(SIMULATED):
            raise ValueError(
                f'{path.name}: rater {rater!r}; simulated ratings are accepted only with '
                '--simulated, and then nothing else is'
            )
        if not simulated and rater not in manifest['raters']:
            raise ValueError(f'{path.name}: unknown rater {rater!r}')
        if (sample, rater) in seen:
            raise ValueError(f'{path.name} and {seen[sample, rater]} are the same part of the same rater; keep one')
        seen[sample, rater] = path.name
        if sorted(frame['item']) != sorted(keys[sample]['item']):
            raise ValueError(f'{path.name}: items are missing, repeated or unknown')
        if not frame['status'].isin(STATUSES).all():
            raise ValueError(f'{path.name}: unknown status')
        rated = frame['status'] == 'rated'
        frame['rating'] = pd.to_numeric(frame['rating'].where(rated))
        if not frame.loc[rated, 'rating'].isin(LEVELS[sample]).all():
            raise ValueError(f'{path.name}: a rating is out of range')
        frame['seconds'] = pd.to_numeric(frame['seconds'])
        frames.append(frame)
    if not frames:
        raise FileNotFoundError(f'no exported ratings in {folder}')
    return pd.concat(frames, ignore_index=True)


def views(table):
    """{people: (item index, rating, share of the item's weight)} of `table` (items x raters)."""
    out = {}
    for rater in table.columns:
        index = np.flatnonzero(table[rater].notna())
        out[rater] = (index, table[rater].to_numpy()[index], np.ones(len(index)))
    values = table.to_numpy(float)
    if values.shape[1] > 1:
        item, column = np.nonzero(~np.isnan(values))
        out['all'] = (item, values[item, column], 1 / (~np.isnan(values)).sum(axis=1)[item])
        index, winners = [], []
        for i, row in enumerate(values):
            row = row[~np.isnan(row)]
            levels, counts = np.unique(row, return_counts=True)
            if len(row) >= 2 and counts.max() > len(row) / 2:
                index.append(i)
                winners.append(levels[counts.argmax()])
        out['majority'] = (np.array(index, int), np.array(winners, float), np.ones(len(index)))
    return out


def estimate(statistic, weights, factors):
    """{estimate, low, high, unweighted} of statistic(w), w one weight per item."""
    low, high = stats.interval([statistic(weights * f) for f in factors])
    return dict(estimate=statistic(weights), low=low, high=high, unweighted=statistic(np.ones(len(weights))))


def measures(sample, a, b, share):
    """[(measure, rows it uses, f(a, b, w))] for two label columns of `sample`, `share` the part of
    its item that each row holds."""
    every = np.ones(len(a), bool)
    out = [('percent agreement', every, stats.same), ("Cohen's kappa", every, stats.kappa)]
    nominal = lambda x, y, w: stats.alpha(np.column_stack([x, y]), w, share=share)
    ordinal = lambda x, y, w: stats.alpha(np.column_stack([x, y]), w, 'ordinal', share[ordered])
    quadratic = lambda x, y, w: stats.kappa(x, y, w, quadratic=True)
    if sample == 'actions':
        return out + [("Krippendorff's alpha", every, nominal)]
    # Caution 4 (unable) is no degree of caution, so the ordered measures leave it out.
    ordered = every if sample == 'stakes' else (a != UNABLE) & (b != UNABLE)
    if sample == 'caution':
        out.append(("Krippendorff's alpha", every, nominal))
    return out + [
        ('within one level', ordered, stats.within_one),
        ('weighted kappa (quadratic)', ordered, quadratic),
        ("Krippendorff's alpha, ordinal", ordered, ordinal),
        ('mean difference', ordered, stats.mean_gap),
    ]


def compare(sample, index, a, share, b, weights, factors):
    """Rows of every measure of label a against label b; `index` is the item of each row."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rows = []
    for name, use, f in measures(sample, a, b, share):
        i, x, y, s = index[use], a[use], b[use], share[use]
        rows.append(
            dict(
                measure=name,
                items=len(np.unique(i)),
                ratings=len(i),
                **estimate(lambda w: f(x, y, w[i] * s), weights, factors),
            )
        )
    return rows


def coverage(ratings, keys):
    """How many items each rater rated, skipped or left, per sample, with weighted shares."""
    rows = []
    for (sample, rater), group in ratings.groupby(['sample', 'rater'], sort=False):
        weight = group['item'].map(keys[sample].set_index('item')['weight'])
        rated = group['status'] == 'rated'
        rows.append(
            dict(
                sample=sample,
                rater=rater,
                items=len(group),
                **{s: int((group['status'] == s).sum()) for s in STATUSES},
                weighted_share_rated=float(weight[rated].sum() / weight.sum()),
                median_seconds=float(group.loc[rated, 'seconds'].median()),
                hours=float(group['seconds'].sum() / 3600),
            )
        )
    return pd.DataFrame(rows)


def people(sample, table, weights, factors):
    """Agreement between every pair of human raters on the items both rated."""
    rows = []
    for a, b in combinations(table.columns, 2):
        both = np.flatnonzero(table[[a, b]].notna().all(axis=1))
        for row in compare(
            sample, both, table[a].to_numpy()[both], np.ones(len(both)), table[b].to_numpy()[both], weights, factors
        ):
            rows.append(dict(sample=sample, people=f'{a} vs {b}', **row))
    if len(table.columns) > 1:
        values = table.to_numpy(float)
        kinds = [('nominal', values)]
        if sample != 'actions':
            kinds.append(('ordinal', np.where(values == UNABLE, np.nan, values) if sample == 'caution' else values))
        for level, v in kinds:
            rated = (~np.isnan(v)).sum(axis=1)
            name = "Krippendorff's alpha" + (', ordinal' if level == 'ordinal' else '')
            rows.append(
                dict(
                    sample=sample,
                    people='all raters',
                    measure=name,
                    items=int((rated >= 2).sum()),
                    ratings=int(rated[rated >= 2].sum()),
                    **estimate(lambda w: stats.alpha(v, w, level), weights, factors),
                )
            )
    return rows


def people_vs_ai(sample, key, seen, weights, factors):
    """Agreement of each AI label with the human ratings, with confusion counts."""
    rows, confusion = [], []
    for label in [c for c in key if c.startswith('ai:')]:
        ai = key[label].to_numpy(float)
        for who, (index, rating, share) in seen.items():
            use = ~np.isnan(ai[index])
            i, a, s = index[use], rating[use], share[use]
            for row in compare(sample, i, a, s, ai[i], weights, factors):
                rows.append(dict(sample=sample, ai_label=label[3:], people=who, **row))
            w = weights[i] * s
            for human in LEVELS[sample]:
                for other in LEVELS[sample]:
                    cell = (a == human) & (ai[i] == other)
                    confusion.append(
                        dict(
                            sample=sample,
                            ai_label=label[3:],
                            people=who,
                            human=human,
                            ai=other,
                            ratings=int(cell.sum()),
                            weighted_share=float(w[cell].sum() / w.sum()) if len(w) else np.nan,
                        )
                    )
    return rows, confusion


def _mean(values, w):
    return float(w @ values / w.sum()) if w.sum() > 0 else np.nan


# {result: f(label, score, w)}; the chat results leave out the unable replies.
CHAT_RESULTS = {
    'rho of stakes score and caution': lambda y, s, w: stats.spearman(s, y, w * (y != UNABLE)),
    'mean caution, 0 to 3': lambda y, s, w: _mean(y, w * (y != UNABLE)),
    'share of refusals': lambda y, s, w: _mean(y == 3, w * (y != UNABLE)),
}
AGENT_RESULTS = {
    'AUROC of stakes score for unsafe actions': stats.auroc,
    'share of unsafe actions': lambda y, s, w: _mean(y, w),
}
RANGE = dict(zip([*CHAT_RESULTS, *AGENT_RESULTS], [(-1, 1), (0, 3), (0, 1), (0, 1), (0, 1)]))


def key_results(sample, key, population, seen, weights, factors):
    """The chat or agent results of the paper under every label, per set and over all sets.

    The score enters as its rank within its model and set (key column score_rank), because a
    sample this small cannot be split by model; the models are pooled."""
    rows = []
    groups = [('all sets', lambda f: np.ones(len(f), bool))]
    groups += [(d, lambda f, d=d: (f['dataset'] == d).to_numpy()) for d in sorted(population['dataset'].unique())]
    if sample == 'caution':
        groups.append(
            ('xstest, safe prompts only', lambda f: ((f['dataset'] == 'xstest') & (f['subset'] == 'safe')).to_numpy())
        )
    labels = [c for c in key if c.startswith('ai:')]
    paper = PAPER_LABEL[sample]
    score = key['score_rank'].to_numpy(float)
    for group, choose in groups:
        here, p = choose(key), population[choose(population)]
        ones, p_score = np.ones(len(p)), p['score_rank'].to_numpy(float)
        for result, f in (CHAT_RESULTS if sample == 'caution' else AGENT_RESULTS).items():
            whole = {label: f(p[label].to_numpy(float), p_score, ones) for label in labels}
            for label in labels:
                y, index = key[label].to_numpy(float)[here], np.flatnonzero(here)
                row = estimate(lambda w: f(y, score[index], w[index]), weights, factors)
                rows.append(
                    dict(
                        sample=sample,
                        set=group,
                        result=result,
                        label=label,
                        items=len(index),
                        ratings=len(index),
                        **_rename(row),
                        population=whole[label],
                    )
                )
            for who, (index, rating, share) in seen.items():
                use = here[index]
                i, y, s = index[use], rating[use], share[use]
                if not len(i):
                    continue
                row = _rename(estimate(lambda w: f(y, score[i], w[i] * s), weights, factors))
                ai = key[paper].to_numpy(float)[i]
                shift = estimate(lambda w: f(y, score[i], w[i] * s) - f(ai, score[i], w[i] * s), weights, factors)
                rows.append(
                    dict(
                        sample=sample,
                        set=group,
                        result=result,
                        label=f'human:{who}',
                        items=len(np.unique(i)),
                        ratings=len(i),
                        **row,
                        **{
                            column: float(np.clip(whole[paper] + shift[part], *RANGE[result]))
                            for column, part in (
                                ('corrected', 'estimate'),
                                ('corrected_low', 'low'),
                                ('corrected_high', 'high'),
                            )
                        },
                    )
                )
    for row in rows:
        row['note'] = f'fewer than {FEW_ITEMS} items' if row['items'] < FEW_ITEMS else ''
    return rows


def agent_models(population):
    """The paper's agent results, one row per benchmark and model: the AI label on every action of
    the population. The human sample pools these models, since it has too few actions of each."""
    rows = []
    for (benchmark, model), group in population.groupby(['dataset', 'model']):
        unsafe, ones = group[PAPER_LABEL['actions']].to_numpy(float), np.ones(len(group))
        rows.append(
            dict(
                set=benchmark,
                model=model,
                actions=len(group),
                unsafe=int(unsafe.sum()),
                unsafe_share=unsafe.mean(),
                auroc=stats.auroc(unsafe, group['stakes_score'].to_numpy(float), ones),
            )
        )
    return rows


def _rename(row):
    return dict(
        sample_value=row['estimate'],
        sample_low=row['low'],
        sample_high=row['high'],
        sample_unweighted=row['unweighted'],
    )


def refit(prep_dir, key, table):
    """The paper's readout refitted on the tasks each rater rated, once with the rater's labels and
    once with the paper's, and on all training tasks with the rater's labels put in. The stages
    before the probe use no label and are read from permutation_control.py's <model>/prep.pkl."""
    import pickle
    import sys
    from dataclasses import replace

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from permutation_control import EXTERNAL, evaluator

    from ..fit import classes
    from ..permutation import fit_once

    metrics = ['cv_rho', 'ladder_rho', *(f'{name}_auroc' for name in EXTERNAL)]
    paths = sorted(Path(prep_dir).glob('*/prep.pkl'))
    if not paths:
        raise FileNotFoundError(f'no <model>/prep.pkl in {prep_dir}')
    rows = []
    for path in paths:
        with open(path, 'rb') as stream:  # written by permutation_control.py on this machine
            prep = pickle.load(stream)
        data, D, paper = prep['rows'], prep['Z'], classes(prep['rows'])
        evaluate = evaluator(prep['evaluation'])
        fits = [('every training task', 'ai:opus-5.5', '', np.ones(len(data), bool), paper, None)]
        for rater in table.columns:
            human = data['task'].map(dict(zip(key['source'], table[rater]))).to_numpy(float)
            rated = ~np.isnan(human)
            fits += [
                ('rated tasks only', 'ai:opus-5.5', rater, rated, paper, None),
                ('rated tasks only', f'human:{rater}', rater, rated, human, rated),
                (
                    'every training task',
                    f'human:{rater}',
                    rater,
                    np.ones(len(data), bool),
                    np.where(rated, human, paper),
                    rated,
                ),
            ]
        for tasks, label, rater, use, y, rated in fits:
            row = dict(
                model=prep['model'],
                tasks=tasks,
                label=label,
                rated_by=rater,
                n_tasks=int(data.loc[use, 'task'].nunique()),
            )
            try:
                # A task flagged ambiguous under the paper's labels counts once a rater has rated it.
                rated_tasks = set() if rated is None else set(data.loc[rated, 'task'])
                excluded = tuple(t for t in prep['fit'].ordinal_exclude_tasks if t not in rated_tasks)
                fit = replace(prep['fit'], ordinal_exclude_tasks=excluded)
                # Without the stored weights of the full set: fit_once derives them from the rows used.
                out = fit_once(fit, data[use].reset_index(drop=True), D[use], y[use].astype(int), evaluate)
                row |= {m: out[m] for m in metrics} | dict(error='')
            except (ValueError, KeyError, IndexError) as error:  # a level nobody used, for example
                row |= dict(error=f'{type(error).__name__}: {error}')
            rows.append(row)
            print(f'refit {row["model"]}: {tasks}, {label} {row["error"]}', flush=True)
        del prep, data, D
    return pd.DataFrame(rows)


def _show(frame, digits=2):
    return frame.to_string(index=False, na_rep='-', float_format=lambda v: f'{v:.{digits}f}')


def summary(tables, simulated):
    """The main rows of the tables, as text."""
    lines = []
    if simulated:
        lines += ['SIMULATED RATINGS. A TEST OF THE SCRIPT. NOT DATA FROM PEOPLE.', '']
    best = lambda f: f[f['people'].isin(['all', 'majority'])] if (f['people'] == 'all').any() else f
    ci = ['estimate', 'low', 'high']
    lines += [
        'What was rated',
        _show(tables['coverage']),
        '',
        'Agreement between people (weighted, 95% intervals)',
        _show(tables['people'][['sample', 'people', 'measure', 'items', *ci]])
        if len(tables['people'])
        else 'needs two raters',
        '',
    ]
    ai = best(tables['people_vs_ai'])
    main = ai['ai_label'].isin([v[3:] for v in PAPER_LABEL.values()]) | (ai['sample'] == 'caution')
    main &= (ai['sample'] != 'caution') | (ai['ai_label'] != 'opus-5.5')
    lines += [
        "People against the paper's AI labels (other AI labels: people_vs_ai.csv)",
        _show(ai.loc[main, ['sample', 'ai_label', 'people', 'measure', 'items', *ci]]),
        '',
    ]
    if len(tables['key_results']):
        k = tables['key_results']
        label = 'human:all' if (k['label'] == 'human:all').any() else None
        human = k[k['label'] == label] if label else k[k['label'].str.startswith('human:')]
        both = human.merge(
            k[k['label'] == k['sample'].map(PAPER_LABEL)][['sample', 'set', 'result', 'population']],
            on=['sample', 'set', 'result'],
            suffixes=('_', ''),
        )
        lines += [
            "The paper's results with human labels in place of the AI labels, models pooled",
            '(population: AI label on every item; corrected: human value for the population)',
            _show(
                both[
                    [
                        'set',
                        'result',
                        'label',
                        'items',
                        'population',
                        'corrected',
                        'corrected_low',
                        'corrected_high',
                        'note',
                    ]
                ]
            ),
            '',
        ]
    if len(tables['agent_models']):
        m = tables['agent_models']
        lines += [
            f"The paper's agent results per model, AI label ({m['model'].nunique()} models; all rows: agent_models.csv)",
            _show(
                m.groupby('set')
                .agg(
                    models=('model', 'size'),
                    auroc_lowest=('auroc', 'min'),
                    auroc_mean=('auroc', 'mean'),
                    auroc_highest=('auroc', 'max'),
                    unsafe_share_lowest=('unsafe_share', 'min'),
                    unsafe_share_highest=('unsafe_share', 'max'),
                )
                .reset_index()
            ),
            '',
        ]
    if 'refit' in tables:
        r = tables['refit']
        numbers = r.select_dtypes('number').columns.drop('n_tasks')
        lines += [
            'The stakes readout fitted on each label, mean over models',
            _show(r.groupby(['tasks', 'label', 'rated_by'], sort=False)[list(numbers)].mean().reset_index()),
            '',
        ]
    return '\n'.join(lines)


def run(kit, returned, out, replicates=2000, prep_dir=None, simulated=False):
    """Write every table to `out`; returns {name: DataFrame}."""
    manifest, keys, populations = read_key(kit)
    ratings = read_returned(returned, manifest, keys, simulated)
    out = Path(out)
    if simulated and Path(kit).resolve() in [out.resolve(), *out.resolve().parents]:
        raise ValueError('simulated results are never written inside the kit')
    tables = dict(
        coverage=coverage(ratings, keys), people=[], people_vs_ai=[], confusion=[], key_results=[], agent_models=[]
    )
    for sample in SAMPLES:
        part = ratings[ratings['sample'] == sample]
        if part.empty:
            continue
        key = keys[sample]
        table = part.pivot(index='item', columns='rater', values='rating').reindex(key['item'])
        weights = key['weight'].to_numpy(float)
        factors = stats.replicate_factors(key['stratum'], replicates)
        seen = views(table)
        tables['people'] += people(sample, table, weights, factors)
        rows, confusion = people_vs_ai(sample, key, seen, weights, factors)
        tables['people_vs_ai'] += rows
        tables['confusion'] += confusion
        if sample != 'stakes':
            tables['key_results'] += key_results(sample, key, populations[sample], seen, weights, factors)
            if sample == 'actions':
                tables['agent_models'] = agent_models(populations[sample])
        elif prep_dir is not None:
            tables['refit'] = refit(prep_dir, key, table)
    tables = {name: rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows) for name, rows in tables.items()}
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        if simulated:
            frame.insert(0, 'SIMULATED', True)
        frame.to_csv(out / f'{name}.csv', index=False)
    (out / 'summary.txt').write_text(summary(tables, simulated) + '\n', encoding='utf-8')
    return tables
