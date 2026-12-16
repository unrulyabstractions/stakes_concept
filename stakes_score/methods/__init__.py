"""Stakes readout methods by name: the paper's and every ablation of it.

A method is a function fit(X_train, rows, fit_config) -> scorer, in METHODS under its name (add
one with @register(name)). X_train is the (N, hidden) float64 training activations, `rows` the
training rows of fit.training_rows (register, task, stakes, template, ...) with the run's labels,
and fit_config a config.FitConfig. scorer(X) returns one score per row of X, higher meaning
higher stakes. The methods here return a readout.Scorer, whose `info` holds what the fit chose;
each rescales its score so the training prompts' 5th and 95th percentiles map to 0 and 1, as the
paper's stakes_score does.

    paper                       weighted PCA, template deflation, ordinal probe (the paper)
    labels-binary, labels-3, labels-4, labels-5
                                coarser labels (labels.MERGES)
    leave-out-<class>           one interior class left out of every stage (labels.leave_out)
    confounds-erased            the four confounds LEACE-erased before the probe
    shuffled                    stakes labels permuted among tasks
    no-deflation                no template deflation
    deflation-80 .. -99         deflation keeping 80, 90, 95 (the paper) or 99% of the
                                between-task variance
    pca-64 .. pca-512           64, 128, 256 (the paper) or 512 principal components
    unweighted                  every row weighted equally in every stage
    ordinal-bcpc, lda, linear, arc-length
                                other readouts of the deflated coordinates (readouts)

A runner (RUNNERS, generalization.py) is not one fit but the paper's method refitted on each
split of the training tasks: registers, domains, nested, curve-10 .. curve-75. evaluate.py takes
a runner's name as its method too; its row holds the mean over splits of each split's metrics.
"""
from dataclasses import replace
from functools import partial

from . import confounds, generalization, labels, readouts
from .readout import paper, uniform_weights


def _with(**changes):
    """The paper's readout with these FitConfig fields changed."""
    return lambda X, rows, fit: paper(X, rows, replace(fit, **changes))


def register(name):
    """Decorator: add a method's fit function to METHODS under `name`."""
    def add(function):
        if name in METHODS:
            raise ValueError(f'Method {name!r} is already registered.')
        METHODS[name] = function
        return function
    return add


RUNNERS = generalization.RUNNERS

METHODS = {
    'paper': paper,
    **{f'labels-{name.removeprefix("levels-")}': partial(labels.coarse, merge=name)
       for name in labels.MERGES},
    **{f'leave-out-{level}': partial(labels.leave_out, level=level) for level in labels.INTERIOR},
    'confounds-erased': confounds.erased,
    'shuffled': confounds.shuffled,
    'no-deflation': partial(paper, n_removed=0),
    **{f'deflation-{share}': _with(min_between_task=share / 100) for share in (80, 90, 95, 99)},
    **{f'pca-{k}': _with(pca_components=k) for k in (64, 128, 256, 512)},
    'unweighted': partial(paper, weigh=uniform_weights),
    'ordinal-bcpc': readouts.ordinal_bcpc,
    'lda': readouts.lda,
    'linear': readouts.linear,
    'arc-length': readouts.arc_length,
}
