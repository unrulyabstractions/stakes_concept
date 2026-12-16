"""The pieces every method shares: the scorer, the paper's fit with its parts exchangeable, and
the readouts made linear on raw activations.

A scorer maps raw activations X (N, hidden) to one stakes_score per row: a function of X
rescaled so that the training prompts' SCALE_QUANTILES of it map to 0 and 1, as the paper's
readout is. Its `info` holds what the fit chose (lambda, deflated components, label merges, ...).
"""
from dataclasses import dataclass, field

import numpy as np

from ..fit import classes, fit_deflated, ordinal_weights, readout_model, training_scale
from ..fitting import deflation, ordinal, pca
from ..fitting.weights import register_weights


@dataclass
class Scorer:
    """stakes_score = (function(X) - low) / (high - low)."""
    function: object
    low: float
    high: float
    info: dict = field(default_factory=dict)

    def __call__(self, X):
        return (self.function(np.asarray(X, np.float64)) - self.low) / (self.high - self.low)

    @classmethod
    def fitted(cls, function, X_train, info=None):
        """A scorer whose scale comes from the training activations X_train."""
        low, high = training_scale(function(np.asarray(X_train, np.float64)))
        return cls(function, low, high, info or {})


@dataclass
class Linear:
    """A linear readout of the deflated coordinates: eta = D @ coef + intercept."""
    coef: np.ndarray
    intercept: float

    def score(self, D):
        return self.intercept + D @ self.coef


def affine(weight, bias):
    """The function X -> X @ weight + bias."""
    return lambda X: X @ weight + bias


def linear_scorer(stages, readout, info):
    """Scorer of a linear readout of the deflated coordinates, mapped through the PCA and the
    deflation onto raw activations (fit.readout_model)."""
    model = readout_model(stages, readout)
    return Scorer(affine(model['weight'], float(model['bias'])), float(model['scale_low']),
                  float(model['scale_high']), info)


def deflated(stages, X):
    """Deflated coordinates of raw activations X under the fitted PCA and deflation."""
    Z = pca.transform(np.asarray(X, np.float64), stages.pca_mean, stages.pca_components)
    return deflation.transform(Z, stages.filters, stages.patterns)


def uniform_weights(rows, multiplicity=None):
    """Equal weight per row (times its multiplicity), summing to one: no register balancing."""
    count = np.ones(len(rows)) if multiplicity is None else np.asarray(multiplicity, np.float64)
    return count / count.sum()


def select_probe(fit, rows, D, y, weigh=register_weights):
    """(ordinal probe at the cross-validated lambda, info) of classes y (1 .. K) on D, as the
    paper selects it (fitting.ordinal.select, folds grouped by task)."""
    n_classes = int(np.max(y))
    fold = ordinal.task_folds(y, rows['task'])
    records, fits, lam = ordinal.select(
        D, y, fold, lambda mask: ordinal_weights(fit, rows, mask=mask, weigh=weigh),
        weigh(rows, None), n_classes)
    return fits[lam], dict(lam=float(lam), converged=bool(fits[lam].converged),
                           n_classes=n_classes)


def paper(X, rows, fit, labels=None, weigh=register_weights, n_removed=None):
    """The paper's readout: weighted PCA, template deflation and the ordinal probe at the
    cross-validated lambda. `labels` (1 .. K per row) replace the stakes classes, `weigh`
    replaces the register weights and `n_removed` fixes the deflated component count."""
    stages = fit_deflated(fit, rows, X, n_removed=n_removed, weigh=weigh)
    y = classes(rows) if labels is None else np.asarray(labels)
    probe, info = select_probe(fit, rows, stages.D, y, weigh)
    return linear_scorer(stages, probe, info | dict(deflated=int(stages.filters.shape[1])))
