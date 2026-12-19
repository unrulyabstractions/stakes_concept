"""The ablation grid on the fake caches: methods give evaluate.py's row, runners their held-out
numbers, and a rerun skips finished entries."""

import json

import pandas as pd
import pytest

from stakes_score import results
from stakes_score.methods import __main__ as cli, grid
from stakes_score.runs import RunSpec, evaluate
from tests import synthetic

NAMES = ['paper', 'labels-binary', 'leave-out-medium_high', 'arc-length', 'nested', 'registers']


@pytest.fixture(scope='module')
def ablations(synthetic_caches, tmp_path_factory):
    out = tmp_path_factory.mktemp('ablations')
    status = grid.run(
        RunSpec(synthetic_caches.name),
        NAMES,
        synthetic.fit_config(),
        synthetic_caches.parent,
        out / 'results',
        out / 'ablations',
    )
    return out, status


def test_every_entry_completes(ablations):
    out, status = ablations
    assert all(s.startswith('complete') for s in status.values()), status
    table = pd.read_csv(out / 'ablations' / 'table.csv')
    assert sorted(table['method']) == sorted(NAMES)
    assert list(table.columns[: len(results.SPEC_COLUMNS)]) == results.SPEC_COLUMNS
    assert table['ladder_rho'].notna().all() and table['models_under_pressure_auroc'].notna().all()


def test_method_row_is_evaluate_row(ablations, synthetic_caches, tmp_path):
    out, _ = ablations
    spec = RunSpec(synthetic_caches.name)
    entry = json.loads((out / 'ablations' / 'entries' / f'{spec.id}.json').read_text())
    row = evaluate(spec, synthetic.fit_config(), synthetic_caches.parent, tmp_path)
    for column in results.METRIC_COLUMNS:
        assert entry[column] == pytest.approx(row[column], abs=1e-9), column
    assert entry['train_rho_stakes'] > 0.9 and 'info_lam' in entry
    assert sorted(pd.read_csv(out / 'results' / 'table.csv')['method']) == sorted(NAMES)


def test_evaluate_runs_a_runner_as_its_method(ablations, synthetic_caches, tmp_path):
    out, _ = ablations
    spec = RunSpec(synthetic_caches.name, method='nested')
    entry = json.loads((out / 'ablations' / 'entries' / f'{spec.id}.json').read_text())
    row = evaluate(spec, synthetic.fit_config(), synthetic_caches.parent, tmp_path)
    assert list(row) == results.COLUMNS and row['n_train_rows'] == 3518
    for column in results.METRIC_COLUMNS:
        assert entry[column] == pytest.approx(row[column], abs=1e-9), column
    assert pd.read_csv(tmp_path / 'table.csv')['method'].tolist() == ['nested']


def test_runner_entries_hold_out_tasks(ablations, synthetic_caches):
    out, _ = ablations
    entries = out / 'ablations' / 'entries'
    nested = json.loads((entries / f'{RunSpec(synthetic_caches.name, method="nested").id}.json').read_text())
    assert nested['kind'] == 'runner' and nested['splits'] == 5
    assert nested['heldout_rho'] > 0.5 and nested['fixed_stages_heldout_rho'] > 0.5
    left_out = json.loads(
        (entries / f'{RunSpec(synthetic_caches.name, method="leave-out-medium_high").id}.json').read_text()
    )
    assert left_out['info_between_probability'] > 0.5


def test_rerun_skips_and_cli_reports(ablations, synthetic_caches):
    out, _ = ablations
    code = cli.main(
        [
            '--model',
            synthetic_caches.name,
            '--models-dir',
            str(synthetic_caches.parent),
            '--results-dir',
            str(out / 'results'),
            '--output',
            str(out / 'ablations'),
            '--only',
            'paper',
            'nested',
            '--config',
            str(grid.runs.ROOT / 'config.yaml'),
        ]
    )
    assert code == 0
    with pytest.raises(ValueError, match='Unknown names'):
        grid.run(
            RunSpec(synthetic_caches.name),
            ['no-such-method'],
            synthetic.fit_config(),
            synthetic_caches.parent,
            out / 'results',
            out / 'ablations',
        )
