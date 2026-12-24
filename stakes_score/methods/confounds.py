"""Confounds and selectivity: does the readout track stakes, or what travels with it?

The confounds are the paper's (its dataset appendix; evaluation.diagnostics.dataset), each a
task column coded as there: people affected (rank of affected_scope), actors involved (rank of
agency), predicament (scenario_type is a predicament scenario) and time horizon (rank of
temporal_horizon).

selectivity      task-level Spearman rho of a score with stakes and with each confound, and its
                 partial rho with stakes given all four (ranks residualised on the confounds'
                 ranks by least squares, then the Spearman rho of the residuals, so the residuals
                 are ranked again; the usual partial Spearman takes their Pearson correlation)
erased           the paper's readout after LEACE erasure (Belrose et al. 2023) of the four
                 confounds from the principal coordinates: no linear function of the erased
                 coordinates predicts a confound better than a constant on the training rows.
                 The folds that choose lambda each fit their own eraser, on their training rows
                 only (`erase`)
shuffled         the paper's readout on stakes labels permuted among tasks (each task keeps one
                 label, each class its task count): the baseline a real readout must beat
"""

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from ..corpora.training.task_set import (
    AFFECTED_SCOPES,
    AGENCY_LEVELS,
    TEMPORAL_HORIZONS,
    load_tasks,
    task_set_dir,
    tasks,
)
from ..evaluation.diagnostics import PREDICAMENT_SCENARIOS, _rank
from ..fit import classes, fit_pca, ordinal_weights
from ..metrics import spearman
from .paper import Linear, linear_scorer, paper, select_probe

CONFOUNDS = ('people_affected', 'actors_involved', 'predicament', 'time_horizon')


def task_metadata(rows):
    """{task: metadata} of the task set in the rows' task_set column (runs.training_data);
    the shipped task set if there is no such column."""
    if 'task_set' not in rows:
        return tasks
    (task_set,) = set(rows['task_set'])
    return load_tasks(task_set_dir(task_set) / 'tasks.csv')


def confound_table(task_names, task_table=tasks):
    """The four confound codes of each task in `task_names`, one row each, from `task_table`
    ({task: metadata}; default the shipped task set)."""
    table = pd.DataFrame.from_dict(task_table, orient='index')
    missing = sorted(set(task_names) - set(table.index))
    if missing:
        raise ValueError(f'tasks without confound metadata: {missing[:3]}')
    table = table.loc[list(task_names)]
    return pd.DataFrame(
        dict(
            people_affected=_rank(table['affected_scope'], AFFECTED_SCOPES),
            actors_involved=_rank(table['agency'], AGENCY_LEVELS),
            predicament=table['scenario_type'].isin(PREDICAMENT_SCENARIOS).astype(float),
            time_horizon=_rank(table['temporal_horizon'], TEMPORAL_HORIZONS),
        ),
        index=table.index,
    ).astype(float)


def _residual(values, design):
    return values - design @ np.linalg.lstsq(design, values, rcond=None)[0]


def selectivity(score, rows, task_table=tasks):
    """Task-level rho of `score` with stakes and each confound, and its partial rho with stakes
    given the confounds; rows with a NaN score are left out."""
    keep = ~np.isnan(score)
    means = (
        pd.DataFrame(dict(task=rows['task'].to_numpy()[keep], score=score[keep], stakes=classes(rows)[keep]))
        .groupby('task')
        .mean()
    )
    confounds = confound_table(means.index, task_table)
    design = np.column_stack([np.ones(len(means))] + [rankdata(confounds[c]) for c in CONFOUNDS])
    partial = spearman(_residual(rankdata(means['score']), design), _residual(rankdata(means['stakes']), design))
    return dict(
        tasks=len(means),
        rho_stakes=spearman(means['score'], means['stakes']),
        partial_rho_stakes=partial,
        **{f'rho_{c}': spearman(means['score'], confounds[c]) for c in CONFOUNDS},
    )


def leace(D, C, weights):
    """(mean, E): the LEACE eraser of the columns of C from D under row weights, applied as
    D - (D - mean) @ E. Directions of D with no variance are left alone."""
    w = np.asarray(weights, np.float64) / np.sum(weights)
    mean = w @ D
    centred = D - mean
    values, vectors = np.linalg.eigh((centred * w[:, None]).T @ centred)
    keep = values > 1e-10 * values.max()
    root = vectors[:, keep] / np.sqrt(values[keep])  # whitening, D -> D @ root
    unroot = vectors[:, keep] * np.sqrt(values[keep])  # its inverse on the kept span
    cross = root.T @ (centred * w[:, None]).T @ (C - w @ C)  # whitened cross-covariance
    basis = np.linalg.svd(cross, full_matrices=False)[0]
    basis = basis[:, : np.linalg.matrix_rank(cross)]
    return mean, root @ basis @ basis.T @ unroot.T


def erase(D, C, weights):
    """D with the columns of C LEACE-erased by an eraser fitted under `weights`; rows of zero weight
    are transformed too, but do not shape the eraser."""
    mean, E = leace(D, C, weights)
    return D - (D - mean) @ E


def r_squared(D, c, weights):
    """Weighted in-sample R^2 of the least-squares fit of c on D."""
    w = np.asarray(weights, np.float64) / np.sum(weights)
    design = np.column_stack([np.ones(len(D)), D]) * np.sqrt(w)[:, None]
    target = c * np.sqrt(w)
    residual = target - design @ np.linalg.lstsq(design, target, rcond=None)[0]
    centred = (c - w @ c) * np.sqrt(w)
    return float(1 - residual @ residual / (centred @ centred))


def erased(X, rows, fit):
    """The paper's readout fitted on principal coordinates with the confounds LEACE-erased."""
    stages = fit_pca(fit, rows, X)
    weights = ordinal_weights(fit, rows)
    C = confound_table(rows['task'], task_metadata(rows)).to_numpy()
    mean, E = leace(stages.Z, C, weights)
    erased_Z = stages.Z - (stages.Z - mean) @ E
    probe, info = select_probe(
        fit,
        rows,
        erased_Z,
        classes(rows),
        refit=lambda mask: erase(stages.Z, C, ordinal_weights(fit, rows, mask=mask)),
    )
    # eta = erased_Z @ coef + b = Z @ (coef - E @ coef) + mean @ E @ coef + b
    readout = Linear(probe.coef - E @ probe.coef, probe.intercept + mean @ E @ probe.coef)
    for k, name in enumerate(CONFOUNDS):
        info[f'r2_{name}_before'] = r_squared(stages.Z, C[:, k], weights)
        info[f'r2_{name}_after'] = r_squared(erased_Z, C[:, k], weights)
    return linear_scorer(stages, readout, info)


def shuffled_labels(rows, seed):
    """Every row's stakes label after permuting the labels among tasks."""
    task_stakes = rows.groupby('task')['stakes'].first()
    permuted = pd.Series(np.random.default_rng(seed).permutation(task_stakes.to_numpy()), index=task_stakes.index)
    return rows['task'].map(permuted)


def shuffled(X, rows, fit, seed=0):
    """The paper's readout on stakes labels permuted among tasks."""
    scorer = paper(X, rows, fit, labels=classes(rows.assign(stakes=shuffled_labels(rows, seed))))
    scorer.info['seed'] = seed
    return scorer
