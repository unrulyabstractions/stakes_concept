"""The paper's readout and the pieces every method shares: the scorer, the paper's fit with its
parts exchangeable, and the readouts made linear on raw activations.

A scorer maps raw activations X (N, hidden) to one stakes_score per row: a function of X
rescaled so that the training prompts' SCALE_QUANTILES of it map to 0 and 1, as the paper's
readout is. Its `info` holds what the fit chose (lambda, label merges, ...).
"""

from dataclasses import dataclass, field

import numpy as np

from ..fit import classes, fit_pca, readout_model, select_lambda, training_scale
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
    """A linear readout of the principal coordinates: eta = Z @ coef + intercept."""

    coef: np.ndarray
    intercept: float

    def score(self, Z):
        return self.intercept + Z @ self.coef


def affine(weight, bias):
    """The function X -> X @ weight + bias."""
    return lambda X: X @ weight + bias


def linear_scorer(stages, readout, info):
    """Scorer of a linear readout of the principal coordinates, mapped through the PCA
    onto raw activations (fit.readout_model)."""
    model = readout_model(stages, readout)
    return Scorer(
        affine(model['weight'], float(model['bias'])), float(model['scale_low']), float(model['scale_high']), info
    )


def uniform_weights(rows, multiplicity=None):
    """Equal weight per row (times its multiplicity), summing to one: no register balancing."""
    count = np.ones(len(rows)) if multiplicity is None else np.asarray(multiplicity, np.float64)
    return count / count.sum()


def select_probe(fit, rows, Z, y, weigh=register_weights, refit=None):
    """(ordinal probe at the cross-validated lambda, info) of classes y (1 .. K) on Z, as the
    paper selects it (fit.select_lambda); `refit` as there."""
    _, fits, lam = select_lambda(fit, rows, Z, y, weigh, refit=refit)
    return fits[lam], dict(lam=float(lam), converged=bool(fits[lam].converged), n_classes=int(np.max(y)))


def paper(X, rows, fit, labels=None, weigh=register_weights):
    """The paper's readout: weighted PCA and the ordinal probe at the cross-validated
    lambda. `labels` (1 .. K per row) replace the stakes classes and `weigh` replaces the
    register weights."""
    stages = fit_pca(fit, rows, X, weigh=weigh)
    y = classes(rows) if labels is None else np.asarray(labels)
    probe, info = select_probe(fit, rows, stages.Z, y, weigh)
    return linear_scorer(stages, probe, info)
