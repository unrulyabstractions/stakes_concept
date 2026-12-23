"""Cross-fitted s_hat of every training task, and a sample of tasks spread uniformly over it.

s_hat is the ordinal probe's eta. The full fit has seen every task's label, so its eta is
in-sample. Here the probe is refitted on each of the cross-validation folds that chose lambda
(ordinal.task_folds: grouped by task, stratified by class, same seed), at the lambda of the full
fit, and each row is scored by the fit that left its task out. A task's s_hat is the mean of its
rows' out-of-fold eta under the register weights of every stage (fitting.weights). The PCA is
still the full fit's: it uses no labels.

The tasks in fit.ordinal.exclude_tasks get a cross-fitted s_hat too, but are never sampled.

Every model draws its own sample from its own cross-fitted s_hat. The range of s_hat over the
eligible tasks is cut into `bins` equal-width bins. The n_tasks draws are shared out across bins
as evenly as their task counts allow: each draw goes to the bin with the fewest so far among
those with tasks left (ties at random), so a bin with too few tasks gives all of them and its
shortfall goes to the others. Within a bin, each pick takes the stakes label picked least so far
in the bin among those with tasks left (ties at random), then a random task of that label.

The sampling strata are therefore the (bin, stakes label) cells: a task's inverse_probability is
its cell's eligible task count over the cell's sampled count, the weight that maps the sample
back to the task distribution. A cell with no task sampled (possible only when a bin's draws are
fewer than its labels) cannot be represented; sample.json counts its tasks.
"""

import json

import numpy as np
import pandas as pd

from ..fit import N_CLASSES, classes, ordinal_weights, scaled
from ..fitting import ordinal
from ..fitting.weights import register_weights


def load_fit(model_dir):
    """(rows, Z, model) of one model's full fit: training keys, principal coordinates and the
    arrays of ordinal/model.npz."""
    table = pd.read_parquet(model_dir / 'pca' / 'training.parquet')
    pcs = [c for c in table.columns if c.startswith('PC_')]
    rows = table.drop(columns=pcs)
    rows['template'] = rows['register'] + '--' + rows['template_id']
    with np.load(model_dir / 'ordinal' / 'model.npz') as stored:
        model = {key: stored[key] for key in ('lam', 'scale_low', 'scale_high', 'coef', 'intercept')}
    return rows, table[pcs].to_numpy(np.float64), model


def cross_fitted_eta(fit, rows, Z, lam):
    """Out-of-fold eta of every row, at `lam`, on the folds of ordinal.task_folds."""
    y = classes(rows)
    fold = ordinal.task_folds(y, rows['task'])
    eta = np.empty(len(rows))
    for k in range(int(fold.max()) + 1):
        test = fold == k
        probe = ordinal.path(Z, y, ordinal_weights(fit, rows, mask=~test), [lam], N_CLASSES)[lam]
        if not probe.converged:
            print(f'warning: the fold {k} fit did not converge', flush=True)
        eta[test] = probe.score(Z[test])
    return eta


def task_means(rows, values):
    """{column: per-task mean} of `values` ({column: per-row array}) under register weights."""
    w = register_weights(rows)
    frame = pd.DataFrame({'task': rows['task'], 'w': w, **{name: v * w for name, v in values.items()}})
    sums = frame.groupby('task', sort=True).sum()
    return sums[list(values)].div(sums['w'], axis=0)


def task_s_hat(fit, model_dir):
    """One row per training task: stakes, cross-fitted and full-fit eta and stakes_score, and
    whether it may be sampled."""
    rows, Z, model = load_fit(model_dir)
    lam = float(model['lam'])
    print(f'{model_dir.name}: cross-fitting the ordinal probe at lambda {lam:.3g}', flush=True)
    eta_cv = cross_fitted_eta(fit, rows, Z, lam)
    eta_full = model['intercept'] + Z @ model['coef']
    out = task_means(rows, dict(eta_cv=eta_cv, eta_full=eta_full))
    out['s_hat_cv'] = scaled(out['eta_cv'].to_numpy(), model)
    out['s_hat_full'] = scaled(out['eta_full'].to_numpy(), model)
    out['stakes'] = rows.groupby('task', sort=True)['stakes'].first()
    out['eligible'] = ~out.index.isin(fit.ordinal_exclude_tasks)
    return out.reset_index()


def allocate(capacity, total, rng):
    """Draws per bin: each of `total` draws to the bin with the fewest so far among those with
    capacity left, ties at random."""
    capacity = np.asarray(capacity)
    if total > capacity.sum():
        raise ValueError(f'Cannot sample {total} tasks from {capacity.sum()}.')
    quota = np.zeros(len(capacity), int)
    for _ in range(total):
        open_bins = np.flatnonzero(quota < capacity)
        least = open_bins[quota[open_bins] == quota[open_bins].min()]
        quota[rng.choice(least)] += 1
    return quota


def balanced_pick(stakes, k, rng):
    """Positions of k items of `stakes`, each pick from the label picked least so far among
    those with items left (ties at random), then a random item of it."""
    pools = {label: list(rng.permutation(np.flatnonzero(stakes == label))) for label in np.unique(stakes)}
    picked, counts = [], dict.fromkeys(pools, 0)
    for _ in range(k):
        open_labels = [label for label, pool in pools.items() if pool]
        fewest = min(counts[label] for label in open_labels)
        label = rng.choice([label for label in open_labels if counts[label] == fewest])
        picked.append(pools[label].pop())
        counts[label] += 1
    return picked


def strata(eligible, sample):
    """One row per (bin, stakes) cell of the eligible tasks: tasks (eligible count) and sampled."""
    cells = eligible.groupby(['bin', 'stakes']).size().rename('tasks').to_frame()
    cells['sampled'] = sample.groupby(['bin', 'stakes']).size().reindex(cells.index, fill_value=0)
    return cells.reset_index()


def draw(tasks, n_tasks, bins, seed):
    """(sample, bin edges, tasks per bin, draws per bin, strata) from the eligible rows of
    `tasks` (task_s_hat)."""
    eligible = tasks.loc[tasks['eligible']].sort_values('task', ignore_index=True)
    s = eligible['s_hat_cv'].to_numpy()
    edges = np.linspace(s.min(), s.max(), bins + 1)
    index = np.clip(np.floor((s - edges[0]) / (edges[-1] - edges[0]) * bins), 0, bins - 1)
    eligible['bin'] = index.astype(int)
    rng = np.random.default_rng(seed)
    capacity = np.bincount(eligible['bin'], minlength=bins)
    quota = allocate(capacity, n_tasks, rng)
    chosen = []
    for b in range(bins):
        members = eligible.loc[eligible['bin'] == b]
        picks = balanced_pick(members['stakes'].to_numpy(), quota[b], rng)
        chosen.append(members.iloc[picks])
    sample = pd.concat(chosen).sort_values('s_hat_cv', ignore_index=True)
    sample['bin_tasks'] = capacity[sample['bin']]
    sample['bin_sampled'] = quota[sample['bin']]
    cells = strata(eligible, sample)
    sample = sample.merge(
        cells.rename(columns=dict(tasks='stratum_tasks', sampled='stratum_sampled')), on=['bin', 'stakes'], how='left'
    )
    sample['inverse_probability'] = sample['stratum_tasks'] / sample['stratum_sampled']
    return sample, edges, capacity, quota, cells


def write(settings, fit, model_dir, folder):
    """Write one model's s_hat.csv, sample.csv and sample.json to `folder` from its fit in `model_dir`; return the
    sample."""
    tasks = task_s_hat(fit, model_dir)
    sample, edges, capacity, quota, cells = draw(tasks, settings.n_tasks, settings.bins, settings.sample_seed)
    unrepresented = cells.loc[cells['sampled'] == 0]
    folder.mkdir(parents=True, exist_ok=True)
    tasks.to_csv(folder / 's_hat.csv', index=False)
    sample.drop(columns='eligible').to_csv(folder / 'sample.csv', index=False)
    summary = dict(
        model=folder.name,
        n_tasks=settings.n_tasks,
        bins=settings.bins,
        seed=settings.sample_seed,
        s_hat='s_hat_cv of this model',
        edges=edges.tolist(),
        bin_tasks=capacity.tolist(),
        bin_sampled=quota.tolist(),
        stakes_sampled=sample['stakes'].value_counts().to_dict(),
        strata=cells.to_dict(orient='records'),
        unrepresented_tasks=int(unrepresented['tasks'].sum()),
        excluded=tasks.loc[~tasks['eligible'], 'task'].tolist(),
    )
    (folder / 'sample.json').write_text(json.dumps(summary, indent=2, default=int) + '\n', encoding='utf-8')
    print(
        f'{folder.name}: {len(sample)} of {int(tasks["eligible"].sum())} tasks; per bin {quota.tolist()}; '
        f'{summary["unrepresented_tasks"]} tasks in (bin, stakes) cells with none sampled',
        flush=True,
    )
    return sample
