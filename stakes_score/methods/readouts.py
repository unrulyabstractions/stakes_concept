"""Readout ablations: other readouts of the paper's principal coordinates.

ordinal-bcpc   the ordinal probe on the BCPC scores (the K - 1 between-class axes) in place of
               all the principal coordinates; the folds that choose lambda each fit their own axes
lda            the leading discriminant of weighted linear discriminant analysis of the stakes
               classes, signed so catastrophic scores above very_low
linear         ridge regression of the level index (1 .. K), lambda chosen by the task-grouped
               cross-validation of the ordinal probe, on held-out weighted squared error: the
               coarse grid, then the same refinement around its minimum
arc-length     the BCPC curve's arc length of each row (the paper's geometry, used as a score)
"""

import numpy as np
from scipy.linalg import eigh

from ..fit import classes, fit_bcpc, fit_pca, ordinal_weights
from ..fitting import ordinal
from ..fitting.weights import register_weights
from .paper import Linear, Scorer, linear_scorer, select_probe

LDA_RIDGE = 1e-6  # added to the within-class scatter, in units of its trace / dimension


def ordinal_bcpc(X, rows, fit):
    """The ordinal probe on the BCPC scores of the principal coordinates."""
    stages = fit_pca(fit, rows, X)
    geometry = fit_bcpc(fit, rows, stages.Z, stages.weights)

    def fold_scores(mask):
        weights = np.zeros(len(rows))
        weights[mask] = register_weights(rows.loc[mask])
        return fit_bcpc(fit, rows, stages.Z, weights).scores(stages.Z)

    probe, info = select_probe(fit, rows, geometry.scores(stages.Z), classes(rows), refit=fold_scores)
    weight = geometry.components @ probe.coef
    readout = Linear(weight, probe.intercept - geometry.mean @ weight)
    return linear_scorer(stages, readout, info)


def discriminant(D, y, weights):
    """The leading weighted LDA direction of classes y, signed so the top class scores above
    the bottom one."""
    w = np.asarray(weights, np.float64) / np.sum(weights)
    levels = np.unique(y[w > 0])
    mass = np.array([w[y == k].sum() for k in levels])
    means = np.stack([w[y == k] @ D[y == k] / m for k, m in zip(levels, mass)])
    centred = D - means[np.searchsorted(levels, y).clip(0, len(levels) - 1)]
    within = (centred * w[:, None]).T @ centred
    spread = means - mass @ means
    between = (spread * mass[:, None]).T @ spread
    within += LDA_RIDGE * np.trace(within) / len(within) * np.eye(len(within))
    _, vectors = eigh(between, within)
    direction = vectors[:, -1]
    return direction * np.sign((means[-1] - means[0]) @ direction or 1.0)


def lda(X, rows, fit):
    """The leading discriminant of the stakes classes on the principal coordinates."""
    stages = fit_pca(fit, rows, X)
    direction = discriminant(stages.Z, classes(rows), ordinal_weights(fit, rows))
    return linear_scorer(stages, Linear(direction, 0.0), {})


def ridge(D, y, weights, lam):
    """Weighted ridge regression of y on D; lam in units of tr(C) / p, C the weighted
    covariance of D."""
    w = np.asarray(weights, np.float64) / np.sum(weights)
    mean = w @ D
    centred = D - mean
    covariance = (centred * w[:, None]).T @ centred
    unit = np.trace(covariance) / len(covariance)
    coef = np.linalg.solve(covariance + lam * unit * np.eye(len(covariance)), (centred * w[:, None]).T @ (y - w @ y))
    return Linear(coef, float(w @ y - mean @ coef))


def linear(X, rows, fit):
    """Ridge regression of the level index on the principal coordinates."""
    stages = fit_pca(fit, rows, X)
    Z, y = stages.Z, classes(rows).astype(np.float64)
    fold = ordinal.task_folds(y, rows['task'])
    test_weights = register_weights(rows)

    def best(grid):
        loss = np.zeros(len(grid))
        for k in range(int(fold.max()) + 1):
            test = fold == k
            w, train = test_weights[test] / test_weights[test].sum(), ordinal_weights(fit, rows, mask=~test)
            loss += [w @ (ridge(Z, y, train, lam).score(Z[test]) - y[test]) ** 2 for lam in grid]
        return float(grid[np.argmin(loss)])

    lam = best(best(ordinal.COARSE_GRID) * ordinal.REFINE_STEPS)
    return linear_scorer(stages, ridge(Z, y, ordinal_weights(fit, rows), lam), dict(lam=lam))


def arc_length(X, rows, fit):
    """The BCPC arc length of each row as its score."""
    stages = fit_pca(fit, rows, X)
    geometry = fit_bcpc(fit, rows, stages.Z, stages.weights)

    def function(A):
        return geometry.arc_length(geometry.scores(stages.coordinates(A)))

    return Scorer.fitted(function, X)
