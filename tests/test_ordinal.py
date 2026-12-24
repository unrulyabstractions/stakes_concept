"""The choice of lambda when a class has a single task, so one fold trains without it."""

import numpy as np
import pytest

from stakes_score.fitting import ordinal


def _data(rare_tasks):
    """Three classes over 41 tasks of 5 rows; the first coordinate carries the class, the rest is noise."""
    rng = np.random.default_rng(0)
    level = np.r_[np.ones(20, int), np.full(20, 2), np.full(rare_tasks, 3)]
    y, tasks = np.repeat(level, 5), np.repeat(np.arange(len(level)), 5)
    X = rng.normal(size=(len(y), 12))
    X[:, 0] += y
    return X, y, tasks


def _select(X, y, tasks):
    return ordinal.select(X, y, ordinal.task_folds(y, tasks), lambda mask: mask / mask.sum(), np.ones(len(y)), 3)


def test_a_class_with_one_task_still_gets_a_chosen_lambda():
    X, y, tasks = _data(rare_tasks=1)
    records, fits, lam = _select(X, y, tasks)
    assert all(np.isfinite([r['cv_nll'], r['cv_se']]).all() for r in records)
    assert lam == min(records, key=lambda r: r['cv_nll'])['lam'] and lam > min(ordinal.COARSE_GRID)
    fold = ordinal.task_folds(y, tasks)
    loss, _ = ordinal.cross_validate(X, y, fold, lambda mask: mask / mask.sum(), np.ones(len(y)), [1.0], 3)
    assert len(loss) == ordinal.FOLDS - 1


def test_a_loss_that_is_not_finite_is_refused(monkeypatch):
    X, y, tasks = _data(rare_tasks=10)
    monkeypatch.setattr(ordinal.Ordinal, 'loss', lambda self, X, y: np.full(len(y), np.nan))
    with pytest.raises(ValueError, match='not finite'):
        _select(X, y, tasks)


@pytest.mark.filterwarnings('ignore:divide by zero')
@pytest.mark.parametrize('level', [1, 2, 3])
def test_a_class_without_weight_is_refused(level):
    X, y, _ = _data(rare_tasks=10)
    with pytest.raises(ValueError, match=rf'without a row of positive weight: \[{level}\]'):
        ordinal.path(X, y, (y != level).astype(float), [1.0], 3)
