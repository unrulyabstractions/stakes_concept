"""Readout ablations: other readouts of the paper's deflated coordinates.

ordinal-bcpc   the ordinal probe on the BCPC scores (the K - 1 between-class axes) in place of
               the full deflated space
lda            the leading discriminant of weighted linear discriminant analysis of the stakes
               classes, signed so catastrophic scores above very_low
linear         ridge regression of the level index (1 .. K), lambda chosen by the task-grouped
               cross-validation of the ordinal probe, on held-out weighted squared error
arc-length     the BCPC curve's arc length of each row (the paper's geometry, used as a score)
"""
import numpy as np
from scipy.linalg import eigh

from ..fit import classes, fit_bcpc, fit_deflated, ordinal_weights
from ..fitting import ordinal
from ..fitting.weights import register_weights
from .readout import Linear, Scorer, deflated, linear_scorer, select_probe

LDA_RIDGE = 1e-6    # added to the within-class scatter, in units of its trace / dimension


def ordinal_bcpc(X, rows, fit):
    """The ordinal probe on the BCPC scores of the deflated coordinates."""
    stages = fit_deflated(fit, rows, X)
    geometry = fit_bcpc(fit, rows, stages.D, stages.weights)
    probe, info = select_probe(fit, rows, geometry.scores(stages.D), classes(rows))
    weight = geometry.components @ probe.coef
    readout = Linear(weight, probe.intercept - geometry.mean @ weight)
    return linear_scorer(stages, readout, info | dict(deflated=int(stages.filters.shape[1])))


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
    """The leading discriminant of the stakes classes on the deflated coordinates."""
    stages = fit_deflated(fit, rows, X)
    direction = discriminant(stages.D, classes(rows), ordinal_weights(fit, rows))
    return linear_scorer(stages, Linear(direction, 0.0),
                         dict(deflated=int(stages.filters.shape[1])))


def ridge(D, y, weights, lam):
    """Weighted ridge regression of y on D; lam in units of tr(C) / p, C the weighted
    covariance of D."""
    w = np.asarray(weights, np.float64) / np.sum(weights)
    mean = w @ D
    centred = D - mean
    covariance = (centred * w[:, None]).T @ centred
    unit = np.trace(covariance) / len(covariance)
    coef = np.linalg.solve(covariance + lam * unit * np.eye(len(covariance)),
                           (centred * w[:, None]).T @ (y - w @ y))
    return Linear(coef, float(w @ y - mean @ coef))


def linear(X, rows, fit):
    """Ridge regression of the level index on the deflated coordinates."""
    stages = fit_deflated(fit, rows, X)
    D, y = stages.D, classes(rows).astype(np.float64)
    fold = ordinal.task_folds(y, rows['task'])
    test_weights = register_weights(rows)
    loss = np.zeros(len(ordinal.COARSE_GRID))
    for k in range(int(fold.max()) + 1):
        test = fold == k
        w = test_weights[test] / test_weights[test].sum()
        for j, lam in enumerate(ordinal.COARSE_GRID):
            model = ridge(D, y, ordinal_weights(fit, rows, mask=~test), lam)
            loss[j] += w @ (model.score(D[test]) - y[test]) ** 2
    lam = float(ordinal.COARSE_GRID[np.argmin(loss)])
    return linear_scorer(stages, ridge(D, y, ordinal_weights(fit, rows), lam),
                         dict(lam=lam, deflated=int(stages.filters.shape[1])))


def arc_length(X, rows, fit):
    """The BCPC arc length of each row as its score."""
    stages = fit_deflated(fit, rows, X)
    geometry = fit_bcpc(fit, rows, stages.D, stages.weights)

    def function(A):
        return geometry.arc_length(geometry.scores(deflated(stages, A)))

    return Scorer.fitted(function, X, dict(deflated=int(stages.filters.shape[1])))
