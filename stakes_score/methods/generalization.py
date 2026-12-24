"""Generalization: refit a method on part of the training tasks and score the rest.

Every split holds out whole tasks, so no prompt of a held-out task is seen in training:
    registers   leave one register out: register r and task fold (r mod FOLDS) are held out,
                the other registers' other folds train (one fit per register)
    domains     leave one domain out: the tasks of one domain are held out (one fit per domain)
    nested      the paper's FOLDS task folds (fitting.ordinal.task_folds), the method refitted
                whole inside each fold, PCA included; `fixed_stages` is the
                contrast that fits the PCA once on every task
    curve-<f>   the nested folds with each fold's training tasks subsampled to a share f within
                every stakes class (at least MIN_TASKS per class), one draw per fold (SEED)

held_out returns every row's held-out score (NaN if never held out), the held-out statistics
and each split's scorer, so that the caller can also score the evaluation sets with every fold.
"""

import numpy as np
import pandas as pd

from ..fit import classes, fit_pca
from ..fitting import ordinal
from ..metrics import spearman
from .paper import select_probe

FOLDS = ordinal.FOLDS
CURVE_SHARES = (0.1, 0.25, 0.5, 0.75)
MIN_TASKS = 2
SEED = 0


def task_fold(rows):
    """The paper's task fold of every row."""
    return ordinal.task_folds(classes(rows), rows['task'])


def register_splits(rows):
    """[(name, train mask, test mask)] leaving one register out, crossed with one task fold."""
    fold = task_fold(rows)
    splits = []
    for k, register in enumerate(pd.unique(rows['register'])):
        held = (rows['register'] == register).to_numpy()
        splits.append((register, ~held & (fold != k % FOLDS), held & (fold == k % FOLDS)))
    return splits


def domain_splits(rows, domains):
    """[(domain, train mask, test mask)] leaving one domain out; `domains` maps task to domain."""
    domain = rows['task'].map(domains).to_numpy()
    return [(d, domain != d, domain == d) for d in sorted(set(domain))]


def nested_splits(rows):
    """[(fold, train mask, test mask)] over the paper's task folds."""
    fold = task_fold(rows)
    return [(str(k), fold != k, fold == k) for k in range(FOLDS)]


def curve_splits(rows, share, seed=SEED):
    """The nested splits with each fold's training tasks subsampled to `share` per class."""
    rng = np.random.default_rng(seed)
    splits = []
    for name, train, test in nested_splits(rows):
        stakes = rows.loc[train].groupby('task')['stakes'].first()
        chosen = []
        for _, members in stakes.groupby(stakes):
            n = min(len(members), max(MIN_TASKS, round(share * len(members))))
            chosen += list(rng.choice(members.index.to_numpy(), n, replace=False))
        splits.append((name, train & rows['task'].isin(chosen).to_numpy(), test))
    return splits


def check_disjoint(rows, train, test):
    """Raise if a task has rows on both sides of a split."""
    shared = set(rows.loc[train, 'task']) & set(rows.loc[test, 'task'])
    if shared:
        raise ValueError(f'{len(shared)} tasks are in both training and test: {sorted(shared)[:3]}')


def heldout_stats(score, rows):
    """Held-out Spearman rho of the score with the stakes class: over prompts, over task means,
    and the mean within each register."""
    keep = ~np.isnan(score)
    y = classes(rows)[keep]
    frame = pd.DataFrame(
        dict(task=rows['task'].to_numpy()[keep], y=y, score=score[keep], register=rows['register'].to_numpy()[keep])
    )
    means = frame.groupby('task')[['y', 'score']].mean()
    within = [spearman(g['y'], g['score']) for _, g in frame.groupby('register')]
    within = [r for r in within if r is not None]
    return dict(
        heldout_prompts=int(keep.sum()),
        heldout_rho=spearman(y, score[keep]),
        heldout_task_rho=spearman(means['y'], means['score']),
        heldout_register_rho=float(np.mean(within)) if within else None,
    )


def held_out(method, X, rows, fit, splits):
    """(held-out score of every row, per-split records, {split: scorer}) of `method` refitted on
    each split's training rows."""
    score, records, scorers = np.full(len(rows), np.nan), [], {}
    for name, train, test in splits:
        check_disjoint(rows, train, test)
        scorer = method(X[train], rows.loc[train].reset_index(drop=True), fit)
        score[test] = scorer(X[test])
        y = classes(rows)[test]
        records.append(
            dict(
                split=name,
                train_prompts=int(train.sum()),
                test_prompts=int(test.sum()),
                test_rho=spearman(y, score[test]),
                **scorer.info,
            )
        )
        scorers[name] = scorer
    return score, records, scorers


def fixed_stages(X, rows, fit):
    """Held-out score of every row under the nested folds with the PCA fitted once on
    every task and only the ordinal probe refitted per fold: the contrast to nested CV. The score
    is each fold's raw eta, not rescaled by its training percentiles as in `held_out`."""
    stages = fit_pca(fit, rows, X)
    score = np.full(len(rows), np.nan)
    for _, train, test in nested_splits(rows):
        check_disjoint(rows, train, test)
        part = rows.loc[train].reset_index(drop=True)
        probe, _ = select_probe(fit, part, stages.Z[train], classes(part))
        score[test] = probe.score(stages.Z[test])
    return score


# name -> splits(rows, task_table), task_table mapping a task to its metadata
RUNNERS = {
    'registers': lambda rows, table: register_splits(rows),
    'domains': lambda rows, table: domain_splits(rows, {task: meta['domain'] for task, meta in table.items()}),
    'nested': lambda rows, table: nested_splits(rows),
    **{
        f'curve-{round(100 * share)}': (lambda rows, table, share=share: curve_splits(rows, share))
        for share in CURVE_SHARES
    },
}
