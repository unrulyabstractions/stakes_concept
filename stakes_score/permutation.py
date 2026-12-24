"""Label-permutation control of the paper's readout: could its headline numbers arise from the
fitting procedure alone, when the stakes labels carry no information?

The paper's fit (methods.paper.paper) has one label-free stage and one labelled stage. The
weighted PCA uses register weights and reads no stakes label. It is therefore fitted once per
model and reused. The ordinal probe,
with its task-grouped, class-stratified choice of lambda (fit.select_lambda), is refitted for the
true labels and for every permutation, so each null fit repeats the whole labelled procedure.

A permutation shuffles the stakes labels among the training tasks that the probe is fitted on
(every task not in fit.ordinal_exclude_tasks): each task keeps one label for all its prompts, and
each class keeps its number of tasks. The excluded tasks keep their true labels, which cv_nll and
the Guttman statistics read. The evaluation sets keep their own labels.

For each fit it records
    lam, cv_nll           the chosen lambda and its cross-validated NLL (lower is better)
    cv_rho                mean over the five selection folds of the held-out Spearman rho of eta
                          with the (true or permuted) class, the probe refitted at the chosen
                          lambda on each fold's training tasks; the excluded tasks are not scored
    held-out metrics      whatever `evaluate(score)` returns; for a real model the results-table
                          columns ladder_rho and <set>_auroc, <set>_tpr_1pct_fpr of the four
                          Models Under Pressure sets
    guttman_*             the paper's Guttman permutation statistics (evaluation.guttman): the
                          between-class share of variance, the cosine fit F of the first three
                          between-class axes to cos(j pi t), and whether they show the (1, 2, 3)
                          sign-change pattern, all under the fit's labels
p = (1 + #{null >= observed}) / (1 + N); for cv_nll, where lower is better, #{null <= observed}.
"""

import hashlib

import numpy as np
import pandas as pd

from .evaluation import guttman
from .fit import N_CLASSES, classes, ordinal_weights, select_lambda, training_scale
from .fitting import ordinal
from .fitting.weights import register_weights
from .metrics import spearman

LOWER_IS_BETTER = {'cv_nll'}


def task_labels(rows):
    """(task code of each row, the class 1 .. N_CLASSES of each task); raises if a task carries
    more than one label."""
    codes, _ = pd.factorize(rows['task'])
    y = classes(rows)
    per_task = pd.Series(y).groupby(codes).agg(['nunique', 'first'])
    if (per_task['nunique'] > 1).any():
        raise ValueError('A task carries more than one stakes label.')
    return codes, per_task['first'].to_numpy()


def permuted_classes(rows, excluded, rng):
    """Every row's class after permuting the task labels among the tasks not in `excluded`."""
    codes, task_y = task_labels(rows)
    names = pd.unique(rows['task'])
    movable = np.flatnonzero(~np.isin(names, list(excluded)))
    shuffled = task_y.copy()
    shuffled[movable] = task_y[rng.permutation(movable)]
    return shuffled[codes]


def permutations(rows, excluded, n, seed):
    """n permuted class vectors (n, rows), drawn in order from one seeded generator."""
    rng = np.random.default_rng(seed)
    return np.stack([permuted_classes(rows, excluded, rng) for _ in range(n)])


def labels_hash(y):
    """Short hash of a label vector, to key its permutation results."""
    return hashlib.sha1(np.asarray(y, np.int8).tobytes()).hexdigest()[:12]


def guttman_statistics(D, rows, y, weights):
    """The paper's Guttman permutation statistics of the principal coordinates D under classes y."""
    codes, _ = pd.factorize(rows['task'])
    task_class = pd.Series(np.asarray(y) - 1).groupby(codes).first().to_numpy()
    stats = guttman.statistics(*guttman.between_class(D, task_class, codes, weights))
    return dict(
        guttman_between_class_share=stats['between_class_share'],
        guttman_cosine_fit=stats['cosine_fit'],
        guttman_pattern=float(stats['pattern']),
        guttman_sign_changes='-'.join(map(str, stats['sign_changes'])),
    )


def cv_rho(fit, rows, D, y, lam):
    """Mean over the selection folds of the held-out Spearman rho of eta with y, the probe
    refitted at `lam` on each fold's training rows; rows of excluded tasks are not scored."""
    fold = ordinal.task_folds(y, rows['task'])
    scored = ~rows['task'].isin(fit.ordinal_exclude_tasks).to_numpy()
    values = []
    for k in range(int(fold.max()) + 1):
        test = (fold == k) & scored
        probe = ordinal.path(D, y, ordinal_weights(fit, rows, mask=fold != k), [lam], N_CLASSES)[lam]
        value = spearman(probe.score(D[test]), y[test])
        values.append(np.nan if value is None else value)
    return float(np.mean(values))


def fit_once(fit, rows, D, y, evaluate, weights=None):
    """{metric: value} of the paper's probe fitted on principal coordinates D with classes y.
    `evaluate(score)` gets the fitted map D_any -> stakes_score and returns held-out metrics."""
    records, fits, lam = select_lambda(fit, rows, D, y, n_classes=N_CLASSES)
    probe = fits[lam]
    chosen = next(r for r in records if r['lam'] == lam)
    eta = probe.score(D)
    low, high = training_scale(eta)

    def score(D_any):
        return (probe.score(D_any) - low) / (high - low)

    weights = register_weights(rows) if weights is None else weights
    return dict(
        lam=float(lam),
        cv_nll=float(chosen['cv_nll']),
        converged=bool(probe.converged),
        cv_rho=cv_rho(fit, rows, D, y, lam),
        **evaluate(score),
        **guttman_statistics(D, rows, y, weights),
        labels=labels_hash(y),
    )


def p_value(observed, null, lower_is_better=False):
    """Permutation p value of an observed statistic against its null draws."""
    null = np.asarray(null, float)
    if not np.isfinite(null).all() or not np.isfinite(observed):
        raise ValueError('a non-finite observed or null value')
    hits = np.sum(null <= observed) if lower_is_better else np.sum(null >= observed)
    return float((1 + hits) / (1 + len(null)))


def summary_table(observed, null, metrics):
    """One row per metric: observed, null mean, 95th and 99th percentile, p and N."""
    out = []
    for metric in metrics:
        values = null[metric].to_numpy(float)
        lower = metric in LOWER_IS_BETTER
        out.append(
            dict(
                metric=metric,
                observed=float(observed[metric]),
                null_mean=float(values.mean()),
                null_p95=float(np.quantile(values, 0.95)),
                null_p99=float(np.quantile(values, 0.99)),
                p=p_value(observed[metric], values, lower),
                n_permutations=len(values),
                direction='lower' if lower else 'higher',
            )
        )
    return pd.DataFrame(out)
