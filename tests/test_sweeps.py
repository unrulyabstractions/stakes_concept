"""The layer and position sweeps through evaluate.py on fake multi-site caches, and their figures."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from stakes_score import results, sweeps
from stakes_score.sweeps import figures
from tests import synthetic

BLOCKS = [4, 6, 7, 8]  # of 10: the depths 0.4, 0.6, 0.7 and 0.8
POSITIONS = ['last', 'end-1']
CONFIG = Path(__file__).resolve().parents[1] / 'configs' / 'smoke.yaml'


@pytest.fixture(scope='module')
def swept(tmp_path_factory):
    """(layers table, positions table, out_dir) of both sweeps of a fake 10-block model."""
    models_dir = tmp_path_factory.mktemp('sweeps') / 'models'
    synthetic.write_caches(models_dir / 'fake', layers=BLOCKS, positions=POSITIONS)
    (models_dir / 'fake' / 'activations' / 'model.json').write_text(
        json.dumps(dict(name='fake', num_layers=10)), encoding='utf-8'
    )
    out_dir, results_dir = models_dir.parent / 'sweeps', models_dir.parent / 'results'
    tables = {}
    for sweep in sweeps.SWEEPS:
        tables[sweep], complete = sweeps.run(sweep, 'fake', models_dir, results_dir, out_dir, CONFIG)
        assert complete
    return tables['layers'], tables['positions'], out_dir


def test_specs_cover_every_block_and_every_position_at_four_depths():
    assert [s.layer for s in sweeps.specs('layers', 'm', [0, 1, 2], POSITIONS)] == ['L0', 'L1', 'L2']
    grid = sweeps.specs('positions', 'm', BLOCKS, POSITIONS)
    assert [(s.layer, s.position) for s in grid] == [(d, p) for d in sweeps.DEPTHS for p in POSITIONS]


def test_a_looped_model_sweeps_its_block_applications():
    assert [s.layer for s in sweeps.specs('layers', 'm', [5, 6, 18, 30], POSITIONS, looped=True)] == [
        'a5',
        'a6',
        'a18',
        'a30',
    ]
    inkling = sweeps.loop.Loop(24, 6, 18, 3)
    read = {name: sweeps.loop.resolve(inkling, name)[0][-1] for name in ('a5', 'a6', 'a18', 'a30', 'a47', '0.7')}
    assert read == {'a5': 5, 'a6': 6, 'a18': 18, 'a30': 30, 'a47': 47, '0.7': 40}
    assert [inkling.block(a) for a in (5, 6, 18, 30, 47)] == [(5, 1), (6, 1), (6, 2), (6, 3), (23, 1)]


def test_sweeps_write_one_results_row_per_site(swept):
    layers, positions, out_dir = swept
    assert layers['layer'].tolist() == [f'L{b}' for b in BLOCKS]
    assert layers['block'].tolist() == BLOCKS
    assert np.allclose(layers['depth'], [b / 10 for b in BLOCKS])
    assert positions['block'].tolist() == [4, 4, 6, 6, 7, 7, 8, 8]
    assert positions['label'].tolist() == positions['position'].tolist()
    for table, sweep in ((layers, 'layers'), (positions, 'positions')):
        assert list(table.columns[: len(results.COLUMNS)]) == results.COLUMNS
        assert (table['errors'].fillna('') == '').all()
        assert (out_dir / f'fake__{sweep}.csv').is_file()
    # The planted direction grows with depth and is strongest at the first position.
    assert layers['ladder_rho'].iloc[-1] > 0.5
    deepest = positions[positions['layer'] == '0.8'].set_index('position')
    assert deepest.loc['last', 'ladder_rho'] >= deepest.loc['end-1', 'ladder_rho'] - 0.05


def test_the_paper_site_matches_across_sweeps(swept):
    layers, positions, _ = swept
    paper = positions[(positions['layer'] == '0.7') & (positions['position'] == 'last')]
    same_block = layers[layers['block'] == 7]
    assert np.isclose(paper['ladder_rho'].iloc[0], same_block['ladder_rho'].iloc[0])


def test_figures_have_a_panel_per_metric(swept):
    layers, positions, _ = swept
    lines = figures.depth_lines({'fake': layers, 'other': layers.assign(model='other')})
    assert len(lines.data) == 2 * len(figures.METRICS)
    assert {trace.name for trace in lines.data} == {'fake', 'other'}
    heat = figures.position_heatmap(positions)
    assert len(heat.data) == len(figures.METRICS)
    assert heat.data[0].z.shape == (len(POSITIONS), len(sweeps.DEPTHS))


def test_depth_lines_tell_the_nine_paper_models_apart(swept):
    layers, _, _ = swept
    lines = figures.depth_lines({f'model-{i}': layers for i in range(9)})
    styles = {(trace.line.color, trace.marker.symbol) for trace in lines.data}
    assert len(styles) == 9


def test_a_looped_models_depth_counts_its_applications(tmp_path, monkeypatch):
    inkling = sweeps.loop.Loop(24, 6, 18, 3)
    monkeypatch.setattr(sweeps, 'cached_sites', lambda model_dir: ([16, 28, 40], ['last'], 24, inkling))
    monkeypatch.setattr(sweeps.subprocess, 'run', lambda *args, **kwargs: SimpleNamespace(returncode=0))
    for spec in sweeps.specs('layers', 'looped', [16, 28, 40], ['last'], looped=True):
        results.write_row(tmp_path / 'results', results.make_row(spec, {}, {}, 1, 1, {}))
    table, complete = sweeps.run('layers', 'looped', tmp_path, tmp_path / 'results', tmp_path / 'sweeps')
    assert complete and table['block'].tolist() == [16, 16, 16]
    assert np.allclose(table['depth'], [16 / 48, 28 / 48, 40 / 48])


def test_unknown_model_has_no_position_labels():
    assert sweeps.position_labels('fake') == {}
