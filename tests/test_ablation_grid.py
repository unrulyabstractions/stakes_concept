"""scripts/ablation_grid.py: its grids name every method, judge and Appendix L option, and
evaluate.py runs them into the tables."""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest
import yaml

import evaluate
from stakes_score import loop, methods, results
from stakes_score.runs import RunSpec
from tests import synthetic

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location('ablation_grid', ROOT / 'scripts' / 'ablation_grid.py')
ablation_grid = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ablation_grid)


def test_methods_grid_names_every_method_and_runner(tmp_path):
    out = tmp_path / 'grid.yaml'
    ablation_grid.main(['methods', '--model', 'M', '--out', str(out)])
    specs = evaluate.grid_specs(out)
    assert sorted(s.method for s in specs) == sorted({*methods.METHODS, *methods.RUNNERS})
    assert {(s.model, s.layer, s.position, s.judge) for s in specs} == {('M', '0.7', 'last',
                                                                          'opus-5.5')}


def test_judges_lists_label_files_without_declined_sidecars(tmp_path):
    for name in ['opus-5.5__b.csv', 'opus-5.5__a.csv', 'opus-5.5__a.declined.csv',
                 'other__c.csv']:
        (tmp_path / name).write_text('task,stakes,ambiguous\n')
    assert ablation_grid.judges(tmp_path) == ['opus-5.5', 'a', 'b']
    grid = ablation_grid.judges_grid(['M', 'N'], labels_dir=tmp_path)
    path = tmp_path / 'g.yaml'
    path.write_text(yaml.safe_dump(grid))
    assert len(evaluate.grid_specs(path)) == 6


def test_appendix_l_grid_reads_the_loop(monkeypatch, tmp_path):
    inkling = loop.Loop(24, 6, 18, 3)
    monkeypatch.setattr(ablation_grid, 'model_loop', lambda _: inkling)
    out = tmp_path / 'grid.yaml'
    ablation_grid.main(['appendix-l', '--model-dir', str(tmp_path / 'Inkling'), '--out', str(out)])
    assert [s.layer for s in evaluate.grid_specs(out)] == [
        'a16', 'a28', 'a40', 'a33', 'a38', 'L16-mean', 'L16-concat']


def test_judge_table_from_evaluated_rows(synthetic_caches, tmp_path):
    specs = [RunSpec(synthetic_caches.name, judge=j) for j in ('opus-5.5', 'opus-5.5+drop-ambiguous')]
    status = evaluate.run_grid(specs, synthetic.fit_config(), synthetic_caches.parent, tmp_path)
    assert all(s == 'complete' for s in status.values()), status
    table = ablation_grid.judge_table(tmp_path)
    assert table['judge'].tolist() == ['opus-5.5', 'opus-5.5+drop-ambiguous']
    assert list(table.columns) == ['judge', 'n_declined'] + [
        f'model__{c}' for c in results.METRIC_COLUMNS]
    assert table['model__ladder_rho'].notna().all()


def test_appendix_l_table_leaves_missing_runs_empty(monkeypatch, tmp_path):
    monkeypatch.setattr(ablation_grid, 'model_loop', lambda _: loop.Loop(24, 6, 18, 3))
    row = {c: None for c in results.COLUMNS} | dict(
        id='x', model='Inkling', generator='opus-5.5', judge='opus-5.5', layer='a28',
        position='last', method='paper', ladder_rho=0.5)
    results.write_row(tmp_path, row)
    table = ablation_grid.appendix_l_table(tmp_path / 'Inkling', tmp_path)
    assert table['option'].tolist()[:3] == ['physical-pass1', 'physical-pass2', 'physical-pass3']
    assert table['ladder_rho'].tolist()[:2] == pytest.approx([float('nan'), 0.5], nan_ok=True)
    assert isinstance(table, pd.DataFrame) and len(table) == 7
