import numpy as np
import pandas as pd
import pytest

import text_baselines as tb
from stakes_score.config import FitConfig
from stakes_score.metrics import auroc, spearman, tpr_at_fpr
from stakes_score.permutation import cv_rho


def test_auroc_tpr_match_the_paper_metrics_with_ties():
    rng = np.random.default_rng(0)
    high, S = rng.random(300) < 0.4, np.round(rng.normal(size=(300, 3)), 1)
    S[high] += 0.5
    area, tpr = tb.auroc_tpr(high, S)
    for j in range(3):
        assert area[j] == pytest.approx(auroc(high, S[:, j]))
        assert tpr[j] == pytest.approx(tpr_at_fpr(high, S[:, j]))


def test_ranks_rho_matches_spearman_and_is_zero_for_a_constant():
    rng = np.random.default_rng(1)
    y, s = rng.integers(0, 7, 100), rng.normal(size=100)
    rho = tb.ranks_rho(y, np.column_stack([s, -s, np.ones(100)]))
    assert rho[0] == pytest.approx(spearman(y, s)) and rho[1] == pytest.approx(-rho[0])
    assert rho[2] == 0


def test_resample_keeps_every_stratum_size():
    strata = np.array([0] * 5 + [2] * 7 + [1] * 3)
    index = tb.resample(strata, np.random.default_rng(0))
    assert (np.bincount(strata[index]) == [5, 3, 7]).all()


def test_null_rise_is_the_median_over_frames_of_the_summed_ratio():
    reference = np.array([[1.0], [3.0]])
    null = np.array([[[0.4], [0.4]], [[0.0], [0.4]], [[4.0], [0.0]], [[0.0], [0.0]]])
    assert tb.null_rise(null, reference) == pytest.approx([0.15])  # ratios .2 .1 1 0


def test_differences_are_paired_and_signed(monkeypatch):
    monkeypatch.setattr(tb, 'HEADLINE', ['cv_rho', 'null_rise'])
    noise = np.random.default_rng(0).normal(0, 1, 500)
    draws = {m: np.column_stack([noise + 0.2, noise, noise]) for m in tb.HEADLINE}
    point = {m: np.array([0.2, 0.0, 0.0]) for m in tb.HEADLINE}
    d = tb.differences(point, draws, ['m'], ['a', 'b']).set_index(['metric', 'baseline'])
    assert d.loc[('cv_rho', 'a'), 'lower'] == pytest.approx(0.2)  # shared noise cancels
    assert d.loc[('cv_rho', 'a'), 'favours'] == 'model'
    assert d.loc[('null_rise', 'a'), 'favours'] == 'text'  # lower is better
    draws['cv_rho'][:, 0] -= 0.2
    d = tb.differences(point, draws, ['m'], ['a', 'b']).set_index(['metric', 'baseline'])
    assert d.loc[('cv_rho', 'a'), 'favours'] == 'undecided'


def _training(rng):
    from stakes_score.corpora.training.task_set import STAKES_LEVELS

    rows = pd.DataFrame(
        [
            dict(
                register=f'r{t % 2}',
                template=f'r{t % 2}--{t}',
                task=f'task{k}',
                stakes=STAKES_LEVELS[k % len(STAKES_LEVELS)],
            )
            for k in range(70)
            for t in range(4)
        ]
    )
    y = np.arange(70).repeat(4) % len(STAKES_LEVELS)
    D = rng.normal(size=(len(rows), 5))
    D[:, 0] += y
    return rows, D


def test_fit_baseline_out_of_fold_rho_is_the_papers_cv_rho():
    import inspect

    rows, D = _training(np.random.default_rng(0))
    fields = {k: 0 for k in inspect.signature(FitConfig).parameters}
    fit = FitConfig(**fields | dict(ordinal_exclude_tasks=('task3',)))
    out = tb.fit_baseline(fit, rows, D, [D[:8], np.vstack([D[0], D[0]])])
    fold = tb.ordinal.task_folds(tb.classes(rows), rows['task'])
    keep, y = (rows['task'] != 'task3').to_numpy(), tb.classes(rows)
    mine = np.mean([spearman(out['oof'][(fold == k) & keep], y[(fold == k) & keep]) for k in range(5)])
    assert mine == pytest.approx(cv_rho(fit, rows, D, y, out['lam']), abs=1e-6)
    assert mine > 0.5
    assert out['scores'][1][0] == out['scores'][1][1]  # equal texts tie


def test_word_counts_and_tfidf_see_only_the_text(monkeypatch):
    monkeypatch.setattr(tb, 'DIMENSIONS', 2)
    train = ['save one person', 'save a whole city', 'book a table', 'book a whole city']
    assert tb.word_counts(train).ravel().tolist() == [3, 4, 3, 4]
    X, (same,) = tb.tfidf(train, [train], 'word', (1, 2))
    assert np.allclose(X, same) and X.shape == (4, 2)


def test_length_matched_auroc_drops_pairs_of_other_lengths():
    high = np.array([True, True, False, False])
    words, S = [10, 100, 10, 101], np.array([[1.0, 0], [3, 0], [2, 0], [2, 0]])
    area, pairs, draws = tb.length_matched_auroc(high, words, S)
    assert len(draws) == 0
    assert pairs == 2 and area.tolist() == [0.5, 0.5]  # (1 < 2) and (3 > 2); ties
