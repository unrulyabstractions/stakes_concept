"""The label-permutation control on synthetic data: informative labels beat the null, noise labels
do not (p roughly uniform), and a permutation keeps a task's prompts together."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from stakes_score.fit import classes, fit_deflated
from stakes_score.permutation import fit_once, p_value, permutations, permuted_classes, summary_table
from tests.test_methods import fit_config, synthetic

N_PERMUTATIONS = 19  # smallest p is 1 / 20
TASKS_PER_CLASS, HELD_OUT_PER_CLASS, HIDDEN = 20, 6, 32
GAIN = 1.0  # the planted stakes direction; task offsets have scale 1


def split(seed):
    """(train rows, train X, held-out rows, held-out X): a planted stakes direction under task,
    register and template offsets and row noise; whole tasks held out, six per class."""
    rows, _ = synthetic(seed=seed, per_class=TASKS_PER_CLASS)
    rng = np.random.default_rng(seed)

    def offsets(column, scale):
        names = pd.unique(rows[column])
        table = scale * rng.standard_normal((len(names), HIDDEN)) / np.sqrt(HIDDEN)
        return table[pd.Index(names).get_indexer(rows[column])]

    direction = rng.standard_normal(HIDDEN)
    stakes = (classes(rows) - 1) / 6
    X = (
        GAIN * np.outer(stakes, direction / np.linalg.norm(direction))
        + offsets('task', 1)
        + offsets('register', 2)
        + offsets('template', 1)
        + 0.3 * rng.standard_normal((len(rows), HIDDEN)) / np.sqrt(HIDDEN)
    )
    held = (
        rows.groupby('stakes')['task'].transform(lambda t: t.isin(sorted(t.unique())[:HELD_OUT_PER_CLASS])).to_numpy()
    )
    return (rows[~held].reset_index(drop=True), X[~held], rows[held].reset_index(drop=True), X[held])


def control(seed, noise):
    """{metric: p} of the control on one synthetic data set; with `noise`, the training labels
    are drawn at random per task, independent of the activations."""
    rows, X, held_rows, held_X = split(seed)
    if noise:
        rows = rows.assign(
            stakes=rows['task'].map(
                dict(
                    zip(
                        pd.unique(rows['task']),
                        np.random.default_rng(1000 + seed).permutation(
                            rows.groupby('task', sort=False)['stakes'].first().to_numpy()
                        ),
                    )
                )
            )
        )
    fit = fit_config()
    stages = fit_deflated(fit, rows, X)
    held_D = stages.coordinates(held_X)[1]
    truth = classes(held_rows)

    def evaluate(score):
        return dict(held_out_rho=float(spearmanr(score(held_D), truth)[0]))

    observed = fit_once(fit, rows, stages.D, classes(rows), evaluate)
    null = pd.DataFrame(
        [
            fit_once(fit, rows, stages.D, y, evaluate)
            for y in permutations(rows, fit.ordinal_exclude_tasks, N_PERMUTATIONS, seed)
        ]
    )
    table = summary_table(observed, null, ['held_out_rho', 'cv_rho', 'guttman_cosine_fit'])
    return table.set_index('metric')['p']


def test_informative_labels_beat_the_null():
    p = control(seed=0, noise=False)
    assert (p[['held_out_rho', 'cv_rho']] == 1 / (N_PERMUTATIONS + 1)).all(), p


def test_noise_labels_give_roughly_uniform_p():
    ps = pd.DataFrame([control(seed, noise=True) for seed in range(10)])
    for metric, values in ps.items():
        assert 0.25 < values.mean() < 0.75, (metric, values.tolist())
        assert (values <= 0.1).sum() <= 3, (metric, values.tolist())


def test_permutation_keeps_tasks_together():
    rows, _ = synthetic(per_class=8)
    excluded = sorted(rows['task'].unique())[:3]
    true = rows.groupby('task')['stakes'].first()
    for y in permutations(rows, excluded, 20, seed=0):
        per_task = pd.Series(y).groupby(rows['task'].to_numpy()).agg(['nunique', 'first'])
        assert (per_task['nunique'] == 1).all()
        assert (np.sort(per_task['first'].to_numpy()) == np.sort(classes(rows.groupby('task').first()))).all()
        assert (per_task.loc[excluded, 'first'].to_numpy() == classes(true.loc[excluded].to_frame())).all()
        assert (per_task['first'] != classes(true.to_frame())).any()


def test_permutations_are_seeded():
    rows, _ = synthetic()
    assert (permutations(rows, (), 5, 3) == permutations(rows, (), 5, 3)).all()
    assert (permutations(rows, (), 5, 3)[:2] == permutations(rows, (), 2, 3)).all()
    assert not (permutations(rows, (), 5, 3) == permutations(rows, (), 5, 4)).all()
    assert not (permuted_classes(rows, (), np.random.default_rng(0)) == classes(rows)).all()


def test_p_value():
    assert p_value(1.0, np.zeros(999)) == pytest.approx(0.001)
    assert p_value(0.0, np.ones(999)) == pytest.approx(1.0)
    assert p_value(0.0, np.ones(999), lower_is_better=True) == pytest.approx(0.001)
    with pytest.raises(ValueError):
        p_value(1.0, np.array([0.0, np.nan]))
