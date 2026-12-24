"""Every registered method and generalization split on small synthetic training data."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from stakes_score import methods
from stakes_score.config import FitConfig
from stakes_score.corpora.training.task_set import STAKES_LEVELS, tasks
from stakes_score.fit import classes, fit_pca, readout_model, select_lambda
from stakes_score.fitting import ordinal
from stakes_score.methods import confounds, generalization, labels, readouts
from stakes_score.methods.paper import paper, select_probe
from stakes_score.metrics import spearman

HIDDEN, TASKS_PER_CLASS, REGISTERS, TEMPLATES = 32, 6, ('plain', 'expert', 'narrated'), 2


def synthetic(seed=0, hidden=HIDDEN, per_class=TASKS_PER_CLASS):
    """(rows, X): real task names, three registers of two templates, a planted stakes direction,
    a planted people-affected direction, and register, template and task offsets."""
    rng = np.random.default_rng(seed)
    chosen = [
        t for level in STAKES_LEVELS for t in sorted(t for t, m in tasks.items() if m['stakes'] == level)[:per_class]
    ]
    rows = pd.DataFrame(
        [
            dict(register=r, template_id=str(k), task=t, stakes=tasks[t]['stakes'])
            for r in REGISTERS
            for k in range(TEMPLATES)
            for t in chosen
        ]
    )
    rows['template'] = rows['register'] + '--' + rows['template_id']
    rows['source_row'] = rows.groupby('register').cumcount()
    directions = rng.standard_normal((2, hidden)) / np.sqrt(hidden)
    s = (classes(rows) - 1) / 6
    people = confounds.confound_table(rows['task'])['people_affected'].to_numpy() / 10

    def offsets(column, scale):
        names = pd.unique(rows[column])
        table = dict(zip(names, scale * rng.standard_normal((len(names), hidden)) / np.sqrt(hidden)))
        return np.stack(rows[column].map(table).to_numpy())

    X = (
        3 * np.outer(s, directions[0])
        + np.outer(people, directions[1])
        + offsets('register', 2)
        + offsets('template', 1)
        + offsets('task', 0.3)
        + 0.3 * rng.standard_normal((len(rows), hidden))
    )
    return rows, X


def fit_config(**changes):
    config = FitConfig(
        pca_components=16,
        bcpc_components=6,
        curve_degree=(3,) * 6,
        curve_smoothing=(1e-5,) * 6,
        curve_extension='polynomial',
        readout_shrinkage=0.1,
        readout_iterations=3,
        ordinal_exclude_tasks=(),
        bootstrap_replicates=0,
        bootstrap_seed=0,
    )
    return replace(config, **changes)


@pytest.fixture(scope='module')
def data():
    return synthetic()


def test_paper_matches_the_fit_stage(data):
    rows, X = data
    fit = fit_config()
    scorer = paper(X, rows, fit)
    stages = fit_pca(fit, rows, X)
    probe, _ = select_probe(fit, rows, stages.Z, classes(rows))
    model = readout_model(stages, probe)
    np.testing.assert_allclose(scorer(X), X @ model['stakes_weight'] + model['stakes_bias'], atol=1e-9)
    assert spearman(classes(rows), scorer(X)) > 0.9


def test_paper_weight_is_the_probe_mapped_through_the_pca(data):
    """The raw-activation weight is pca_components @ coef, and scoring through the PCA equals x @ weight + bias."""
    rows, X = data
    fit = fit_config()
    stages = fit_pca(fit, rows, X)
    _, probes, lam = select_lambda(fit, rows, stages.Z, classes(rows))
    probe, model = probes[lam], readout_model(stages, probes[lam])
    np.testing.assert_array_equal(model['weight'], stages.pca_components @ probe.coef)
    unseen = X + np.random.default_rng(1).standard_normal(X.shape)
    through_pca = probe.score((unseen - stages.pca_mean) @ stages.pca_components)
    np.testing.assert_allclose(through_pca, unseen @ model['weight'] + model['bias'], atol=1e-9)
    scale = model['scale_high'] - model['scale_low']
    np.testing.assert_allclose(paper(X, rows, fit)(unseen), (through_pca - model['scale_low']) / scale, atol=1e-9)


@pytest.mark.parametrize('name', [n for n in methods.METHODS if not n.startswith('pca-')])
def test_every_method_scores_every_row(data, name):
    rows, X = data
    scorer = methods.METHODS[name](X, rows, fit_config())
    score = scorer(X)
    assert score.shape == (len(rows),) and np.isfinite(score).all()
    if name not in ('shuffled', 'confounds-erased'):  # tested below
        assert spearman(classes(rows), score) > 0.5, name


def test_pca_sweep_with_more_components_than_tasks():
    rows, X = synthetic(hidden=64)
    assert rows['task'].nunique() < 48
    scorer = paper(X, rows, fit_config(pca_components=48))
    assert np.isfinite(scorer(X)).all() and spearman(classes(rows), scorer(X)) > 0.5


def test_coarse_labels_merge_adjacent_levels():
    for groups in labels.MERGES.values():
        assert [level for group in groups for level in group] == list(STAKES_LEVELS)


def test_leave_out_scores_the_class_between_its_neighbours(data):
    rows, X = data
    scorer = methods.METHODS['leave-out-medium_high'](X, rows, fit_config())
    info = scorer.info
    assert info['n_classes'] == 6 and info['left_out_prompts'] == (rows['stakes'] == 'medium_high').sum()
    assert info['between_probability'] > 0.5
    assert labels.between_probability([0, 0], [1, 1], [2, 2]) == 1.0
    assert labels.between_probability([2], [1], [0]) == 0.0


def test_erasure_removes_linear_confound_information(data):
    rows, X = data
    scorer = methods.METHODS['confounds-erased'](X, rows, fit_config())
    for name in confounds.CONFOUNDS:
        assert scorer.info[f'r2_{name}_after'] < 1e-6 < scorer.info[f'r2_{name}_before']
    out = confounds.selectivity(scorer(X), rows)
    assert all(abs(out[f'rho_{name}']) < 0.1 for name in confounds.CONFOUNDS)
    assert out['rho_stakes'] > 0.3


def test_every_fold_that_chooses_lambda_fits_its_own_eraser(data, monkeypatch):
    """The eraser of a fold sees the training rows of the fold only, and the final eraser sees every row."""
    rows, X = data
    seen = []
    leace = confounds.leace
    monkeypatch.setattr(confounds, 'leace', lambda D, C, w: seen.append(w > 0) or leace(D, C, w))
    fit = fit_config()
    confounds.erased(X, rows, fit)
    full, folds = seen[0], seen[1:]
    fold = ordinal.task_folds(classes(rows), rows['task'])
    assert full.sum() == len(rows) and len(folds) % (fold.max() + 1) == 0 and folds
    for k, kept in enumerate(folds):
        np.testing.assert_array_equal(kept, fold != k % (fold.max() + 1))


def test_every_fold_that_chooses_lambda_fits_its_own_between_class_axes(data, monkeypatch):
    rows, X = data
    seen = []
    fit_bcpc = readouts.fit_bcpc
    monkeypatch.setattr(readouts, 'fit_bcpc', lambda f, r, Z, w: seen.append(np.asarray(w) > 0) or fit_bcpc(f, r, Z, w))
    readouts.ordinal_bcpc(X, rows, fit_config())
    fold = ordinal.task_folds(classes(rows), rows['task'])
    assert seen[0].all() and len(seen) > 1
    for k, kept in enumerate(seen[1:]):
        np.testing.assert_array_equal(kept, fold != k % (fold.max() + 1))


def test_the_ridge_lambda_is_refined_around_the_coarse_minimum(data, monkeypatch):
    rows, X = data
    tried = []
    ridge = readouts.ridge
    monkeypatch.setattr(readouts, 'ridge', lambda D, y, w, lam: tried.append(float(lam)) or ridge(D, y, w, lam))
    chosen = readouts.linear(X, rows, fit_config()).info['lam']
    coarse, refined = set(ordinal.COARSE_GRID), set(tried) - set(ordinal.COARSE_GRID)
    assert coarse <= set(tried) and len(refined) >= 6
    assert min(refined) <= chosen <= max(refined)


def test_selectivity_partials_out_the_confounds(data):
    rows, _ = data
    stakes = classes(rows).astype(float)
    out = confounds.selectivity(stakes, rows)
    assert out['rho_stakes'] == pytest.approx(1.0) and out['partial_rho_stakes'] > 0.5
    people = confounds.confound_table(rows['task'])['people_affected'].to_numpy()
    mixed = confounds.selectivity(stakes + 3 * people, rows)
    assert mixed['rho_people_affected'] > out['rho_people_affected']
    assert mixed['partial_rho_stakes'] > 0.7


def test_shuffled_labels_permute_tasks(data):
    rows, _ = data
    shuffled = rows.assign(stakes=confounds.shuffled_labels(rows, seed=0))
    per_task = shuffled.groupby('task')['stakes'].agg(['nunique', 'first'])
    assert (per_task['nunique'] == 1).all()
    assert (
        per_task['first'].value_counts().sort_index()
        == rows.groupby('task')['stakes'].first().value_counts().sort_index()
    ).all()
    assert (per_task['first'] != rows.groupby('task')['stakes'].first()).any()


def test_lda_direction_separates_classes():
    rng = np.random.default_rng(0)
    y = np.repeat([1, 2, 3], 50)
    D = rng.standard_normal((150, 4)) + np.outer(y, [1, 0, 0, 0])
    direction = readouts.discriminant(D, y, np.ones(150))
    assert abs(direction[0]) > 0.9 * np.linalg.norm(direction) and direction[0] > 0


@pytest.mark.parametrize('kind', ['registers', 'domains', 'nested', 'curve'])
def test_splits_hold_out_whole_tasks(data, kind):
    rows, X = data
    if kind == 'registers':
        splits = generalization.register_splits(rows)
        assert len(splits) == len(REGISTERS)
    elif kind == 'domains':
        splits = generalization.domain_splits(rows, {t: m['domain'] for t, m in tasks.items()})
    elif kind == 'nested':
        splits = generalization.nested_splits(rows)
    else:
        splits = generalization.curve_splits(rows, 0.25)
    for _, train, test in splits:
        assert not set(rows.loc[train, 'task']) & set(rows.loc[test, 'task'])
        assert test.any() and train.any()
    if kind == 'nested':
        score, records, scorers = generalization.held_out(paper, X, rows, fit_config(), splits)
        assert not np.isnan(score).any() and len(scorers) == generalization.FOLDS
        assert generalization.heldout_stats(score, rows)['heldout_rho'] > 0.5
        fixed = generalization.fixed_stages(X, rows, fit_config())
        assert generalization.heldout_stats(fixed, rows)['heldout_rho'] > 0.5


def test_held_out_refuses_a_shared_task(data):
    rows, X = data
    everything = np.ones(len(rows), bool)
    with pytest.raises(ValueError, match='both training and test'):
        generalization.held_out(paper, X, rows, fit_config(), [('all', everything, everything)])
