"""Fitting from multi-site caches in another models dir: fit.run_model reads the model's site,
writes only into its own folder, and matches a fit on a legacy cache of that same site."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch

from stakes_score import activations, corpora, fit, models, sites
from stakes_score.config import load_config
from tests import synthetic

LAYERS = [3, 7]                 # '0.7' of NUM_LAYERS = 10 is block 7
POSITIONS = ['last', 'mean']


def _legacy_copy(source, target, layer):
    """Legacy caches under `target` holding the site (`layer`, 'last') of the caches of `source`."""
    for name, kind in corpora.KINDS.items():
        records, X = sites.load(source, kind, name, layer, 'last')
        path = activations.cache_path(target, kind, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(settings=synthetic.SETTINGS, records=records,
                        activations=torch.from_numpy(X), fingerprint='x'), path)


def test_fit_reads_the_site_of_a_multi_site_cache(tmp_path):
    source = tmp_path / 'sites_layers' / 'model'
    synthetic.write_caches(source, layers=LAYERS, positions=POSITIONS)
    before = sorted(p.relative_to(source) for p in source.rglob('*'))

    out = tmp_path / 'paper_tables' / 'model'
    fit.run_model(synthetic.fit_config(), out, source, '0.7')
    assert sorted(p.relative_to(source) for p in source.rglob('*')) == before
    assert not (out / 'activations').exists()
    with np.load(out / 'ordinal' / 'model.npz') as saved:
        assert '"site_layer": "0.7"' in str(saved['settings'])

    legacy = tmp_path / 'legacy' / 'model'
    _legacy_copy(source, legacy, '0.7')
    fit.run_model(synthetic.fit_config(), legacy)
    for name in corpora.INFERENCE:
        a = pd.read_parquet(out / 'ordinal' / 'inference' / f'{name}.parquet')
        b = pd.read_parquet(legacy / 'ordinal' / 'inference' / f'{name}.parquet')
        np.testing.assert_allclose(a['stakes_score'], b['stakes_score'], rtol=1e-6, atol=1e-8)


def test_multi_site_cache_needs_a_layer(tmp_path):
    synthetic.write_caches(tmp_path / 'model', layers=LAYERS, positions=POSITIONS)
    with pytest.raises(ValueError, match='multi-site'):
        fit.load_training(tmp_path / 'model')


def test_activations_dir_searches_the_models_dirs_in_order(tmp_path):
    config = load_config(synthetic_config_path())
    spec = models.select(['Olmo-3.1-32B-Instruct'])[0]
    assert config.activations_dir(spec) == config.model_dir(spec)
    first, second = tmp_path / 'a', tmp_path / 'b'
    (second / spec.slug / 'activations').mkdir(parents=True)
    config = replace(config, activations_dirs=(first, second))
    assert config.activations_dir(spec) == second / spec.slug
    (first / spec.slug / 'activations').mkdir(parents=True)
    assert config.activations_dir(spec) == first / spec.slug
    other = models.select(['Qwen4-35B-A3B'])[0]
    with pytest.raises(FileNotFoundError):
        config.activations_dir(other)


def test_reproduce_needs_skip_cache_with_activations_dir(tmp_path):
    import reproduce

    with pytest.raises(SystemExit):
        reproduce.main(['--activations-dir', str(tmp_path)])


def synthetic_config_path():
    from pathlib import Path

    return Path(__file__).resolve().parents[1] / 'config.yaml'


def test_existing_fits(synthetic_fit, tmp_path):
    from types import SimpleNamespace

    config = load_config(synthetic_config_path())
    spec = SimpleNamespace(name='m', ref='m', slug=synthetic_fit.name)
    found = replace(config, output_dir=synthetic_fit.parent)
    assert fit.existing(found.without_bootstrap(), [spec]) == {'m': 'complete'}
    assert 'bootstrap.npz' in fit.existing(found, [spec])['m']
    empty = replace(config, output_dir=tmp_path)
    assert fit.existing(empty, [spec])['m'].startswith('missing fit outputs')
