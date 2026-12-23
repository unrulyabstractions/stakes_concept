"""The label-noise check: the swaps, their seeding, and a run on a small synthetic fit."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from stakes_score import fit, stability
from stakes_score.config import StabilityConfig, load_config
from stakes_score.metrics import REFERENCE

from . import synthetic

ROOT = stability.ROOT


@pytest.fixture(scope='module')
def labels():
    return pd.Series(np.repeat(np.arange(1, 8), 40), index=[f'task {i}' for i in range(280)])


@pytest.mark.parametrize('scheme', stability.SCHEMES)
@pytest.mark.parametrize('share', (0.1, 0.4))
def test_swaps_keep_the_levels_sizes_and_change_the_stated_share(labels, scheme, share):
    noisy, achieved = stability.noisy_labels(labels, share, scheme, 0)
    assert achieved == pytest.approx(share)
    assert (noisy != labels).mean() == pytest.approx(share)
    assert noisy.value_counts().sort_index().equals(labels.value_counts().sort_index())
    moved = (noisy - labels).abs()[noisy != labels]
    assert moved.max() == 1 if scheme == 'adjacent' else moved.max() > 1


def test_a_draw_depends_on_scheme_share_and_replicate_alone(labels):
    first, _ = stability.noisy_labels(labels, 0.2, 'decaying', 3)
    again, _ = stability.noisy_labels(labels, 0.2, 'decaying', 3)
    other, _ = stability.noisy_labels(labels, 0.2, 'decaying', 4)
    assert first.equals(again) and not first.equals(other)


def test_the_decaying_scheme_follows_its_weights():
    # From the lowest level every partner level is above it: weights 1, e^-1, ..., e^-5.
    labels = pd.Series([1] + [k for k in range(2, 8) for _ in range(5)])
    rng, counts = np.random.default_rng(0), np.zeros(8)
    for _ in range(6000):
        noisy, _ = stability.swap_labels(labels, 2 / len(labels), 'decaying', rng)
        counts[noisy[0]] += noisy[0] != 1
    assert counts[3] / counts[2] == pytest.approx(np.exp(-1), abs=0.12)


def test_an_unknown_scheme_is_refused(labels):
    with pytest.raises(ValueError, match='Unknown scheme'):
        stability.swap_labels(labels, 0.1, 'random', np.random.default_rng(0))


def test_the_config_holds_the_noise_levels():
    config = load_config(ROOT / 'config.yaml').stability
    assert config == StabilityConfig((0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4), 1.0, 5)


@pytest.fixture(scope='module')
def fitted(tmp_path_factory):
    model_dir = tmp_path_factory.mktemp('stability') / 'synthetic'
    synthetic.write_caches(model_dir)
    config = synthetic.fit_config()
    fit.run_model(config, model_dir)
    return config, model_dir


def test_a_run_reproduces_the_fit_and_scores_every_draw(fitted):
    config, model_dir = fitted
    model = stability.Model(config, model_dir)
    settings = SimpleNamespace(curve_noise_levels=(0.2,), tau=1.0, replicates=2)
    table = pd.DataFrame(stability.run_model(settings, model, workers=1))
    assert len(table) == 2 * (1 + 2)
    clean = table[table['p'] == 0]
    assert (clean['rho_curve'] > 0.8).all() and (clean['centroid_rho'] == 1).all()
    summary = stability.summarise(table)
    assert set(summary['model']) == {'synthetic', stability.MEAN}
    assert (summary.loc[summary['p'] > 0, 'draws'] == 2).all()


def test_a_fit_folder_of_another_fit_is_refused(fitted):
    config, model_dir = fitted
    model = stability.Model(config, model_dir)
    model.saved_centroids = model.saved_centroids * 1.01
    with pytest.raises(ValueError, match='misses the saved centroids'):
        model.check_clean(model.refit(model.y))
    assert (model_dir / 'pca' / 'inference' / f'{REFERENCE}.parquet').is_file()
