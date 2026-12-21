import importlib.util
from pathlib import Path

import numpy as np
import pytest

from stakes_score.metrics import auroc

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'shuffled_explained.py'


@pytest.fixture(scope='module')
def se():
    spec = importlib.util.spec_from_file_location('shuffled_explained', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_participation_ratio_counts_equal_axes(se):
    assert se.participation_ratio([1, 1, 1, 1]) == pytest.approx(4)
    assert se.participation_ratio([5, 0, 0]) == pytest.approx(1)


def test_auroc_columns_matches_the_paper_metric(se):
    rng = np.random.default_rng(0)
    positive = rng.random(200) < 0.4
    scores = rng.normal(size=(200, 3)) + positive[:, None] * np.array([0.0, 1.0, -1.0])
    scores[:5, 0] = scores[5:10, 0]  # ties
    got = se.auroc_columns(positive, scores)
    for k in range(3):
        assert got[k] == pytest.approx(auroc(positive, scores[:, k]))


def test_axis_variance_sums_to_the_score_variance(se):
    rng = np.random.default_rng(1)
    D = rng.normal(size=(500, 6)) * np.array([5, 3, 2, 1, 0.5, 0.1])
    D[:, 5] = 0  # a direction without variance
    w = rng.random(500)
    mean, evals, Q = se.eigenbasis(D, w)
    assert len(evals) == 5 and np.all(np.diff(evals) <= 0)
    coef = rng.normal(size=6)
    wn = w / w.sum()
    s = (D - mean) @ coef
    assert se.axis_variance(coef, evals, Q).sum() == pytest.approx(wn @ s**2)


def test_whitened_random_directions_spread_variance_evenly(se):
    rng = np.random.default_rng(2)
    D = rng.normal(size=(2000, 20)) * np.geomspace(10, 0.1, 20)
    w = np.ones(len(D))
    _, evals, Q = se.eigenbasis(D, w)
    g = rng.normal(size=(len(evals), 500))
    white = Q @ (g / np.sqrt(evals)[:, None])
    raw = rng.normal(size=(20, 500))
    pr_white = np.median([se.participation_ratio(se.axis_variance(white[:, k], evals, Q)) for k in range(500)])
    pr_raw = np.median([se.participation_ratio(se.axis_variance(raw[:, k], evals, Q)) for k in range(500)])
    assert pr_white > 5 and pr_raw < 3  # iid chi-square(1) shares give about n / 3
