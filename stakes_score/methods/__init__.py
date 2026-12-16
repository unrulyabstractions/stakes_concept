"""Readout methods by name: the paper's and every ablation of it.

A method is fit(X_train, rows, fit_config) -> scorer, with X_train (N, hidden) raw training
activations, rows the training rows of fit.load_training (register, template, task, stakes, ...)
and fit_config a config.FitConfig; scorer(X) gives one stakes_score per row of raw activations
and scorer.info what the fit chose. Every method rescales its score so the training prompts' 5th
and 95th percentiles map to 0 and 1, as the paper's does.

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
"""
from dataclasses import replace
from functools import partial

from . import confounds, labels, readouts
from .readout import paper, uniform_weights


def _with(**changes):
    """The paper's readout with these FitConfig fields changed."""
    return lambda X, rows, fit: paper(X, rows, replace(fit, **changes))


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
