"""Shared fixtures: fake activation caches (tests/synthetic.py), with and without the paper's fit."""

import pytest

from tests import synthetic


@pytest.fixture(scope='session')
def synthetic_caches(tmp_path_factory):
    """A model folder holding a legacy fake cache of every corpus; do not write into it."""
    model_dir = tmp_path_factory.mktemp('synthetic') / 'model'
    synthetic.write_caches(model_dir)
    return model_dir


@pytest.fixture(scope='session')
def synthetic_fit(tmp_path_factory):
    """A model folder with fake caches and the paper's fit (fit.run_model) written; read only."""
    from stakes_score import fit

    model_dir = tmp_path_factory.mktemp('synthetic_fit') / 'model'
    synthetic.write_caches(model_dir)
    fit.run_model(synthetic.fit_config(), model_dir)
    return model_dir
