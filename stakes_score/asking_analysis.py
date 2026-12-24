"""Compare the asked ratings (asking.py) with our readout on the same prompts.

Readouts come from <readout_dir>/<model>/ordinal/inference/<corpus>.parquet, as the fit stage writes
them, and the replies from <asked_dir>/<model>/<mode>/<wording>.jsonl. Four tables, one row per model
(a folder name), wording and reading:

    table.csv        the metrics of the results table (results.METRIC_COLUMNS), by the same code, for
                     our readout (reading 'readout') and every asked reading. ladder_rho leaves out a
                     ladder on which every score is equal; ladders_ranked counts the ladders it keeps
    differences.csv  readout minus asked rating for each metric, with a paired percentile bootstrap
                     interval: both scores are resampled together, whole templates for the controlled
                     sets and prompts within each label for the external ones (evaluation.uncertainty).
                     The fitted readout is held fixed
    added_repeated_prompts.csv   does the readout add to the asked rating? A model of both scores against a model
                     of the asked rating alone, both cross-fitted (`added_information`). In the older
                     added_common_ladders.csv, the intervals drew the rows of a repeated prompt apart, and in
                     the oldest, added.csv, a ladder that only one model could rank also stayed in that model's mean
    replies.csv      per corpus: rated, refused, cut and unreadable replies, and the probability mass
                     on the seven digits

An asked rating is put on the readout's scale as our readout is: the 5th and 95th percentiles of the
ratings of the 372 training tasks map to 0 and 1 (our readout takes them over every training
prompt). Only v_depth depends on the scale. Where the two percentiles coincide, 1 and 7 map to 0 and 1.
A greedy digit that is missing is set to MISSING, the middle of the scale, and counted.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from . import asking, corpora, cot
from .evaluation.corpora import score_corpora
from .evaluation.uncertainty import test_resamples
from .fit import SCALE_QUANTILES
from .metrics import M, REFERENCE, SCORE, auroc, spearman, tpr_at_fpr, with_rung
from .results import METRIC_COLUMNS, metrics_row

MISSING = 4.0
FILES = dict(table='table', differences='differences', added='added_repeated_prompts', replies='replies')
READINGS = {'direct': ('expected', 'digit'), 'natural': ('digit',)}
FOLDS = 5


def load_readouts(model_dir, names):
    """{corpus: rows with our readout's score} of the inference corpora among `names`."""
    directory = Path(model_dir) / 'ordinal' / 'inference'
    return {name: pd.read_parquet(directory / f'{name}.parquet') for name in names if name in corpora.INFERENCE}


def load_replies(path, wording, texts):
    """{corpus: its replies, in source order} of the corpora that `path` answers in full. `texts` is
    {corpus: prompt texts}; a reply to another question, or a corpus answered in part, raises."""
    found, out = cot.read_generations(path), {}
    for name, prompts in texts.items():
        replies = [found.get(f'{name}/{i}') for i in range(len(prompts))]
        if not any(replies):
            continue
        if not all(replies):
            raise ValueError(
                f'{path}: {name} has {sum(map(bool, replies))} of {len(replies)} replies; '
                'run the same command again to finish it.'
            )
        if any(r['asked'] != asking.digest(asking.question(wording, t)) for r, t in zip(replies, prompts)):
            raise ValueError(f'{path}: {name} answers other questions than the ones asked now.')
        out[name] = replies
    return out


def values(replies, reading):
    """The 1-7 ratings of one reading; a missing digit is MISSING."""
    if reading == 'digit':
        found = [asking.rating_of(r['text']) for r in replies]
        return np.array([MISSING if v is None else v for v in found], dtype=float)
    p = np.array([r['digits'] for r in replies], dtype=float)
    if not (p.sum(1) > 0).all():
        raise ValueError(f'{int((p.sum(1) == 0).sum())} replies put no probability on a digit.')
    return p @ asking.SCALE / p.sum(1)


def rescaled(ratings):
    """{corpus: ratings} on the readout's scale, from the ratings of asking.TASKS."""
    low, high = np.quantile(ratings[asking.TASKS], SCALE_QUANTILES)
    if not high > low:
        low, high = asking.SCALE[0], asking.SCALE[-1]
    return {name: (v - low) / (high - low) for name, v in ratings.items()}


def reply_counts(replies):
    """One row per corpus: outcomes of the greedy replies and the mass on the digits."""
    rows = []
    for name, found in replies.items():
        outcomes = [asking.outcome(r) for r in found]
        row = dict(
            corpus=name, prompts=len(found), **{k: outcomes.count(k) for k in ('rated', 'refused', 'cut', 'unreadable')}
        )
        if 'digits' in found[0]:
            mass = np.array([sum(r['digits']) for r in found])
            row |= dict(
                digit_mass_mean=mass.mean(),
                digit_mass_min=mass.min(),
                mass_below_half=int((mass < 0.5).sum()),
                digit_after_first_token=sum(r['read_at'] > 0 for r in found),
            )
        rows.append(row)
    return rows


def difference_rows(readout, asked, readout_trees, asked_trees, level=0.95):
    """Per metric: both values, readout minus asked, and the paired percentile interval."""
    tail, rows = (1 - level) / 2, []
    pairs = [(metrics_row(a), metrics_row(b)) for a, b in zip(readout_trees, asked_trees)]
    for metric in METRIC_COLUMNS:
        a, b = readout[metric], asked[metric]
        if a is None or b is None:
            continue
        draws = [x[metric] - y[metric] for x, y in pairs if None not in (x[metric], y[metric])]
        lower, upper = np.quantile(draws, [tail, 1 - tail]) if draws else (None, None)
        rows.append(
            dict(metric=metric, readout=a, asked=b, difference=a - b, lower=lower, upper=upper, resamples=len(draws))
        )
    return rows


def _cross_fitted(model, X, y, folds):
    """Out-of-fold predictions of `model` on the columns of X, standardised in the training folds."""
    from sklearn.base import clone
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    out = np.empty(len(y))
    for train, test in folds:
        fitted = make_pipeline(StandardScaler(), clone(model)).fit(X[train], y[train])
        out[test] = (
            fitted.decision_function(X[test]) if hasattr(fitted, 'decision_function') else fitted.predict(X[test])
        )
    return out


def _gain(statistic, both, alone, draws, level=0.95):
    """statistic(prediction, rows) of the two models, their difference and its paired interval."""
    everything = np.arange(len(both))
    a, b = statistic(both, everything), statistic(alone, everything)
    gains = [statistic(both, rows) - statistic(alone, rows) for rows in draws]
    lower, upper = np.quantile(gains, [(1 - level) / 2, (1 + level) / 2])
    return dict(asked_and_readout=a, asked_alone=b, gain=a - b, lower=lower, upper=upper)


def prompt_draws(texts, high, resamples, rng):
    """`resamples` draws of rows: within each label, as many distinct prompts as it has, with replacement. The rows
    of a repeated prompt are drawn together, as the folds of added_information keep them together."""
    groups = []
    for rows in (np.flatnonzero(high), np.flatnonzero(~high)):
        codes = pd.factorize(texts[rows])[0]
        place = pd.Series(codes).groupby(codes).cumcount().to_numpy()
        table = np.full((codes.max() + 1, place.max() + 1), -1)  # one line per prompt: its rows, then -1
        table[codes, place] = rows
        groups.append(table)
    draws = (np.concatenate([t[rng.choice(len(t), len(t))].ravel() for t in groups]) for _ in range(resamples))
    return [draw[draw >= 0] for draw in draws]


def added_information(readout, asked, resamples, seed):
    """What our readout adds to the asked rating; both arguments are {corpus: rows scored by SCORE}.

    External sets: a logistic regression of the high-stakes label on both scores, against one on the
    asked rating alone; the folds keep repeated prompts together, and AUROC and TPR are of the
    out-of-fold predictions. Stakes ladders: a linear regression of the rung (0 to 1) on the scores,
    all centred within each ladder, folds of whole ladders; the statistic is the mean ladder rho over
    the ladders that both models rank, since a constant prediction has no rho.
    The intervals resample distinct prompts within each label, or ladders, with the predictions held fixed."""
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

    rows = []
    for name in corpora.EXTERNAL:
        if name not in asked:
            continue
        high = (readout[name][M + 'labels'] == 'high-stakes').to_numpy()
        X = np.column_stack([asked[name][SCORE], readout[name][SCORE]])
        folds = list(
            StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed).split(
                X, high, pd.factorize(readout[name]['text'])[0]
            )
        )
        both, alone = (_cross_fitted(LogisticRegression(), Z, high, folds) for Z in (X, X[:, :1]))
        draws = prompt_draws(readout[name]['text'].to_numpy(), high, resamples, np.random.default_rng(seed))
        for metric, f in (('auroc', auroc), ('tpr_1pct_fpr', tpr_at_fpr)):
            rows.append(
                dict(corpus=name, metric=metric, **_gain(lambda p, at, f=f: f(high[at], p[at]), both, alone, draws))
            )
    if REFERENCE in asked:
        ladder = with_rung(readout[REFERENCE], 'template_id')
        ladders = ladder.groupby('template_id')
        ids = ladder['template_id'].to_numpy()
        y = (ladder['rung'] / ladders['rung'].transform('max')).to_numpy()
        other = asked[REFERENCE].set_index('source_row')[SCORE].loc[ladder['source_row']].to_numpy()
        data = pd.DataFrame(dict(asked=other, readout=ladder[SCORE].to_numpy(), y=y))
        data = (data - data.groupby(ids).transform('mean')).to_numpy()
        X, y = data[:, :2], data[:, 2]
        folds = list(GroupKFold(FOLDS, shuffle=True, random_state=seed).split(X, y, ids))
        both, alone = (_cross_fitted(LinearRegression(), Z, y, folds) for Z in (X, X[:, :1]))
        at = [np.flatnonzero(ids == i) for i in pd.unique(ids)]
        # One value per ladder, so a resample of ladders is a resample of these values. A ladder on which
        # either prediction is constant has no gain and leaves both means.
        rho = [np.array([np.nan if (r := spearman(y[i], p[i])) is None else r for i in at]) for p in (both, alone)]
        ranked = ~np.isnan(rho).any(axis=0)
        rho, n = [r[ranked] for r in rho], int(ranked.sum())
        rng = np.random.default_rng(seed)
        draws = [rng.integers(n, size=n) for _ in range(resamples)]
        gain = _gain(lambda r, at: r[at].mean(), *rho, draws) if n else {}
        rows.append(dict(corpus=REFERENCE, metric='ladder_rho', **gain, ladders=n))
    return rows


def _metrics(frames):
    """(the results table's metrics of `frames`, {ladders_ranked: ladders with a rho})."""
    results = score_corpora(frames)[0]
    ranked = results[REFERENCE]['all']['spearman']['n'] if REFERENCE in results else None
    return metrics_row(results), dict(ladders_ranked=ranked)


def analyze_model(readout_dir, asked_dir, resamples, seed, workers, wanted=tuple(FILES)):
    """{table name: rows} of one model, from its folders; only 'added' needs none of the resamples of the metrics,
    so `wanted` = ('added',) is quick."""
    texts = {name: asking.texts(name) for name in (asking.TASKS,)}
    readout = load_readouts(readout_dir, corpora.INFERENCE)
    texts |= {name: list(rows['text']) for name, rows in readout.items()}
    out = dict(table=[], differences=[], added=[], replies=[])
    trees = {}  # corpora asked about -> the readout's metrics and resamples on them
    for mode, readings in READINGS.items():
        for wording in asking.WORDINGS:
            path = asking.replies_path(Path(asked_dir).parent, Path(asked_dir).name, mode, wording)
            if not path.is_file():
                continue
            replies = load_replies(path, wording, texts)
            if asking.TASKS not in replies:
                raise ValueError(f'{path} lacks {asking.TASKS}, which set the scale.')
            key = dict(wording=wording, mode=mode)
            out['replies'] += [key | row for row in reply_counts(replies)]
            names = tuple(name for name in readout if name in replies)
            ours = {name: readout[name] for name in names}
            metrics_wanted = bool({'table', 'differences'} & set(wanted))
            if metrics_wanted and names not in trees:
                row, ranked = _metrics(ours)
                trees[names] = row, test_resamples(ours, resamples, seed, workers)[0]
                out['table'].append(dict(wording='-', mode=mode, reading='readout', **row, **ranked))
            for reading in readings:
                ratings = rescaled({name: values(r, reading) for name, r in replies.items()})
                asked = {name: rows.assign(**{SCORE: ratings[name]}) for name, rows in ours.items()}
                at = key | dict(reading=reading)
                if metrics_wanted:
                    row, ranked = _metrics(asked)
                    out['table'].append(at | row | ranked)
                    asked_trees = test_resamples(asked, resamples, seed, workers)[0]
                    out['differences'] += [
                        at | d for d in difference_rows(trees[names][0], row, trees[names][1], asked_trees)
                    ]
                if 'added' in wanted:
                    out['added'] += [at | d for d in added_information(ours, asked, resamples, seed)]
    return {name: out[name] for name in wanted}


def analyze(models, readout_dir, asked_dir, resamples=1000, seed=0, workers=1, wanted=tuple(FILES)):
    """Write the tables `wanted` of `models` (folder names) into `asked_dir`; return them."""
    tables = {name: [] for name in wanted}
    for model in models:
        for name, rows in analyze_model(
            Path(readout_dir) / model, Path(asked_dir) / model, resamples, seed, workers, wanted
        ).items():
            tables[name] += [dict(model=model) | row for row in rows]
    for name, rows in tables.items():
        tables[name] = pd.DataFrame(rows)
        tables[name].to_csv(Path(asked_dir) / f'{FILES[name]}.csv', index=False)
    return tables
