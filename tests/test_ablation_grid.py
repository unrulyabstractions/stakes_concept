"""scripts/ablation_grid.py: its grids name every method, judge and Appendix L option, and
evaluate.py runs them into the tables."""

import importlib.util
import json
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
    assert {(s.model, s.layer, s.position, s.judge) for s in specs} == {('M', '0.7', 'last', 'opus-5.5')}


def test_judges_lists_label_files_without_declined_sidecars(tmp_path):
    for name in ['opus-5.5__b.csv', 'opus-5.5__a.csv', 'opus-5.5__a.declined.csv', 'other__c.csv']:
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
    assert [s.layer for s in evaluate.grid_specs(out)] == ['a16', 'a28', 'a40', 'a33', 'a38', 'L16-mean', 'L16-concat']


def test_judge_table_from_evaluated_rows(synthetic_caches, tmp_path):
    specs = [RunSpec(synthetic_caches.name, judge=j) for j in ('opus-5.5', 'opus-5.5+drop-ambiguous')]
    status = evaluate.run_grid(specs, synthetic.fit_config(), synthetic_caches.parent, tmp_path)
    assert all(s == 'complete' for s in status.values()), status
    table = ablation_grid.judge_table(tmp_path)
    assert table['judge'].tolist() == ['opus-5.5', 'opus-5.5+drop-ambiguous']
    assert list(table.columns) == ['judge', 'n_declined'] + [f'model__{c}' for c in results.METRIC_COLUMNS]
    assert table['model__ladder_rho'].notna().all()


def test_appendix_l_table_leaves_missing_runs_empty(monkeypatch, tmp_path):
    monkeypatch.setattr(ablation_grid, 'model_loop', lambda _: loop.Loop(24, 6, 18, 3))
    row = {c: None for c in results.COLUMNS} | dict(
        id='x',
        model='Inkling',
        generator='opus-5.5',
        judge='opus-5.5',
        layer='a28',
        position='last',
        method='paper',
        ladder_rho=0.5,
    )
    results.write_row(tmp_path, row)
    table = ablation_grid.appendix_l_table(tmp_path / 'Inkling', tmp_path)
    assert table['option'].tolist()[:3] == ['physical-pass1', 'physical-pass2', 'physical-pass3']
    assert table['ladder_rho'].tolist()[:2] == pytest.approx([float('nan'), 0.5], nan_ok=True)
    assert isinstance(table, pd.DataFrame) and len(table) == 7


def write_rows(folder, rows):
    for i, row in enumerate(rows):
        path = folder / f'deep/{i}/row.json'
        path.parent.mkdir(parents=True)
        path.write_text(
            json.dumps(
                {c: 0.5 for c in ablation_grid.results.METRIC_COLUMNS}
                | dict(
                    judge='opus-5.5', generator='opus-5.5', method='paper', layer='0.7', position='last', n_declined=0
                )
                | row
            ),
            encoding='utf-8',
        )


def test_generator_table_puts_the_reference_first(tmp_path):
    write_rows(tmp_path / 'r0', [dict(model=m, ladder_rho=0.9) for m in 'AB'])
    write_rows(
        tmp_path / 'r',
        [
            dict(model=m, generator=g, judge=j, ladder_rho=0.1, n_declined=3)
            for m in 'AB'
            for g in ('g2', 'g1')
            for j in ('j2', 'j1')
        ],
    )
    table = ablation_grid.generator_table(tmp_path / 'r', tmp_path / 'r0')
    assert list(zip(table.generator, table.judge)) == [
        ('opus-5.5', 'opus-5.5'),
        ('g1', 'j1'),
        ('g1', 'j2'),
        ('g2', 'j1'),
        ('g2', 'j2'),
    ]
    assert list(table['A__ladder_rho']) == [0.9] + [0.1] * 4 == list(table['B__ladder_rho'])
    assert list(table.n_declined) == [0, 3, 3, 3, 3]


def test_the_tables_keep_the_rows_of_one_site(tmp_path):
    """A judge read only at another layer or position is no row of the table, and a site without rows raises."""
    write_rows(
        tmp_path,
        [
            dict(model='A', ladder_rho=0.9),
            dict(model='A', judge='j1', ladder_rho=0.8),
            dict(model='A', judge='j1', layer='0.5', ladder_rho=0.1),
            dict(model='A', judge='j2', position='mean', ladder_rho=0.1),
        ],
    )
    table = ablation_grid.judge_table(tmp_path)
    assert list(table.judge) == ['opus-5.5', 'j1'] and list(table['A__ladder_rho']) == [0.9, 0.8]
    assert list(ablation_grid.judge_table(tmp_path, '0.5')['A__ladder_rho']) == [0.1]
    with pytest.raises(ValueError, match='none of the 4 rows'):
        ablation_grid.method_table(tmp_path, '0.3')


def test_method_table_lists_paper_first_and_refuses_duplicates(tmp_path):
    names = ['shuffled', 'paper', 'lda']
    write_rows(tmp_path / 'r', [dict(model='A', method=m) for m in names])
    table = ablation_grid.method_table(tmp_path / 'r')
    assert table.method[0] == 'paper' and set(table.method) == set(names)
    write_rows(tmp_path / 'r' / 'again', [dict(model='A', method='lda')])
    with pytest.raises(ValueError, match='More than one row'):
        ablation_grid.method_table(tmp_path / 'r')
