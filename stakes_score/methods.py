"""Stakes readout methods by name.

A method is a function fit(X_train, rows, fit_config) -> scorer, registered with @register(name).
X_train is the (N, hidden) float64 training activations, `rows` the training rows of
fit.training_rows (register, task, stakes, template, ...) with the run's labels, and fit_config a
config.FitConfig. scorer(X) returns one score per row of X, higher meaning higher stakes.
"""
import numpy as np

from . import fit

METHODS = {}


def register(name):
    """Decorator: add a method's fit function to METHODS under `name`."""
    def add(function):
        if name in METHODS:
            raise ValueError(f'Method {name!r} is already registered.')
        METHODS[name] = function
        return function
    return add


@register('paper')
def paper(X_train, rows, fit_config):
    """The paper's readout: register-weighted PCA, template deflation and the ordinal probe at
    the cross-validated lambda; scores are its stakes_score."""
    stages, _, fits, lam = fit.fit_readout(fit_config, rows, X_train)
    probe = fits[lam]
    model = fit.readout_model(stages, probe)

    def scorer(X):
        return fit.scaled(probe.score(stages.coordinates(np.asarray(X, np.float64))[1]), model)
    return scorer
