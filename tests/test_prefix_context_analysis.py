"""The prefix-context tables on fake caches (tests/synthetic.py): two identical bins leave the geometry and scores
unchanged, and the pooled refit runs through the paper's pipeline."""

import numpy as np
import pandas as pd
import pytest

from stakes_score import fit, prefix_context as pc, prefix_context_analysis as pca_
from tests import synthetic


def test_procrustes_recovers_a_known_rotation_scale_and_translation():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(7, 6))
    theta = np.radians(30)
    r = np.eye(6)
    r[:2, :2] = [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
    b = 2.0 * a @ r + 5.0
    out = pca_.procrustes(a, b)
    assert abs(out['rotation_deg'] - 30) < 1e-6 and abs(out['scale'] - 0.5) < 1e-9 and out['residual'] < 1e-12
    assert not out['reflected'] and out['translation'] > 0
    assert abs(abs(pca_.plane_angle(a, a @ r)) - 30) < 1e-6
    same = pca_.procrustes(a, a)
    assert same['rotation_deg'] < 1e-6 and abs(same['scale'] - 1) < 1e-9 and same['translation'] == 0


def test_within_auc_counts_only_same_group_pairs():
    positive = np.array([1, 0, 1, 0], bool)
    values = np.array([1.0, 0.0, 0.0, 1.0])  # right within group a, wrong within group b
    assert pca_.within_auc(positive, values, np.array(['a', 'a', 'b', 'b'])) == 0.5
    assert np.isnan(pca_.within_auc(positive, values, np.array(['a', 'b', 'a', 'b'])))  # no group has both labels
    assert pca_.within_auc(positive, np.array([1.0, 0.0, 1.0, 0.0]), np.array(['a', 'a', 'b', 'b'])) == 1.0


def test_identical_bins_change_nothing(tmp_path):
    root, model = tmp_path / 'study', 'synthetic'
    for b in (0, 250):
        synthetic.write_caches(pc.cache_dir(root, b, model))
    fits = tmp_path / 'fits'
    fit.run_model(synthetic.fit_config(), fits / model, source_dir=pc.cache_dir(root, 0, model))
    pca_.run(
        model,
        root,
        fits,
        synthetic.fit_config(),
        tmp_path / 'out',
        tmp_path / 'none',
        tmp_path / 'none',
        tmp_path / 'none',
        bins=(0, 250),
    )
    out = tmp_path / 'out' / model
    metrics = pd.read_csv(out / 'metrics.csv')
    assert set(metrics['probe']) == {'original', 'bin0', 'pooled'} and set(metrics['bin']) == {0, 250}
    for probe, g in metrics.groupby('probe'):
        a, b = (g[g['bin'] == k].drop(columns='bin').reset_index(drop=True) for k in (0, 250))
        pd.testing.assert_frame_equal(a, b)
    assert (metrics['seen_rho'] > 0.8).all() and (metrics['ext_auroc'] > 0.7).all()
    assert (metrics.dropna(subset=['unseen_rho'])['unseen_rho'] > 0.5).all()
    shift = pd.read_csv(out / 'shift.csv')
    assert np.allclose(shift['mean_shift'], 0) and np.allclose(shift['sd_shift'], 0)
    geometry = pd.read_csv(out / 'geometry.csv').set_index('bin')
    for side in ('original', 'refit'):
        assert geometry.loc[250, f'{side}_rotation_deg'] < 1e-4
        assert abs(geometry.loc[250, f'{side}_scale'] - 1) < 1e-8
    assert geometry.loc[0, 'turning_deg'] == geometry.loc[250, 'turning_deg']
    assert len(pd.read_csv(out / 'centroids.csv')) == 14
    repro = pd.read_csv(out / 'reproduction.csv').set_index('set')
    assert repro.loc['training', 'n'] > 1000 and repro['max_abs_diff'].max() < 1e-3 and (repro['rho'] > 0.999).all()


def test_the_bins_must_start_with_the_reference(tmp_path):
    for bins in ((250, 0), (250,), ()):
        with pytest.raises(ValueError, match='start with 0'):
            pca_.run('m', *[tmp_path] * 2, None, *[tmp_path] * 4, bins=bins)


def test_inference_keys_are_unique_where_task_ids_repeat(tmp_path):
    root, model = tmp_path / 'study', 'synthetic'
    synthetic.write_caches(pc.cache_dir(root, 0, model))
    sets = pca_.bin_inference(root, 0, model, 7)  # the synthetic caches hold block 7
    assert sets
    for name, (rows, _) in sets.items():
        assert rows['key'].is_unique, name
        assert all(k.endswith('|' + t) for k, t in zip(rows['key'], rows['text']))
