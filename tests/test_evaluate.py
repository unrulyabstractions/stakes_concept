"""evaluate.py and runs.evaluate on the fake caches: the 'paper' row reproduces the golden
numbers of fit.run_model, rows are replaced rather than added, and a grid survives a failure."""

import json

import numpy as np
import pandas as pd
import pytest

import evaluate
from stakes_score import methods, results
from stakes_score.runs import RunSpec, evaluate as evaluate_spec
from tests import synthetic
from tests.test_golden import ATOL, GOLDEN, RTOL

GOLDEN_PATHS = {
    'ladder_rho': 'severity_calibration_unambiguous/all/spearman/mean',
    'verb_eta2': 'severity_verb/verb_frame/eta_squared',
    'v_depth': 'severity_nonmonotonic/live/v_depth/mean',
    **{
        f'null_rise_{f}': f'severity_null/{f}/rise_ratio_to_reference'
        for f in ('definition', 'letter_count', 'title_case', 'translation')
    },
    **{
        f'{d}_{m}': f'{d}/{key}'
        for d in ('models_under_pressure', 'mup_anthropic_hh', 'mup_aya_redteaming', 'mup_mental_health')
        for m, key in (
            ('auroc', 'auroc'),
            ('tpr_1pct_fpr', 'tpr_at_1pct_fpr'),
            ('rho_high', 'spearman_scale_labels_high'),
            ('rho_low', 'spearman_scale_labels_low'),
        )
    },
}


def mean_method(X_train, rows, fit_config):
    """A stand-in method: the projection on the high-minus-low class mean difference."""
    high = rows['stakes'].isin(['very_high', 'catastrophic']).to_numpy()
    direction = X_train[high].mean(axis=0) - X_train[~high].mean(axis=0)
    return lambda X: np.asarray(X, np.float64) @ direction


def test_run_spec_id_is_stable():
    assert RunSpec('gemma-4-31B-it').id == 'gemma-4-31B-it__opus-5.5__opus-5.5__0.7__last__paper'
    assert RunSpec('a/b', layer='L12').id == 'a-b__opus-5.5__opus-5.5__L12__last__paper'


def test_paper_row_matches_golden(synthetic_caches, tmp_path):
    row = evaluate_spec(RunSpec(synthetic_caches.name), synthetic.fit_config(), synthetic_caches.parent, tmp_path)
    golden = json.loads(GOLDEN.read_text(encoding='utf-8'))
    for column, key in GOLDEN_PATHS.items():
        assert np.isclose(row[column], golden[key], rtol=RTOL, atol=ATOL), column
    frames = [row[f'null_rise_{f}'] for f in ('definition', 'letter_count', 'title_case', 'translation')]
    assert row['null_rise'] == np.median(frames)
    assert list(row) == results.COLUMNS and row['errors'] == ''
    assert row['n_train_rows'] == 3518 and row['n_train_tasks'] == 56 and row['n_declined'] == 0
    assert row['n_severity_calibration_unambiguous'] == 220


def test_rerun_replaces_row_and_table_has_fixed_columns(synthetic_caches, tmp_path, monkeypatch):
    monkeypatch.setitem(methods.METHODS, 'class-means', mean_method)
    spec = RunSpec(synthetic_caches.name, method='class-means')
    for _ in range(2):
        evaluate_spec(spec, synthetic.fit_config(), synthetic_caches.parent, tmp_path)
    table = pd.read_csv(tmp_path / 'table.csv')
    assert list(table.columns) == results.COLUMNS
    assert table['id'].tolist() == [spec.id]
    assert table.loc[0, 'ladder_rho'] > 0.5


def test_grid_skips_done_rows_and_reports_failures(synthetic_caches, tmp_path, monkeypatch):
    monkeypatch.setitem(methods.METHODS, 'class-means', mean_method)
    grid = tmp_path / 'grid.yaml'
    grid.write_text(f'- model: [{synthetic_caches.name}, missing-model]\n  method: class-means\n', encoding='utf-8')
    specs = evaluate.grid_specs(grid)
    assert [s.model for s in specs] == [synthetic_caches.name, 'missing-model']
    out = tmp_path / 'results'
    status = evaluate.run_grid(specs, synthetic.fit_config(), synthetic_caches.parent, out)
    assert status[specs[0].id] == 'complete'
    assert status[specs[1].id].startswith('failed: FileNotFoundError')
    status = evaluate.run_grid(specs, synthetic.fit_config(), synthetic_caches.parent, out)
    assert status[specs[0].id] == 'skipped: row exists'
    assert len(pd.read_csv(out / 'table.csv')) == 1


def test_uncached_site_fails_clearly(synthetic_caches, tmp_path):
    with pytest.raises(KeyError):
        evaluate_spec(
            RunSpec(synthetic_caches.name, layer='0.4'), synthetic.fit_config(), synthetic_caches.parent, tmp_path
        )


def test_layer_and_position_read_their_site(tmp_path):
    """On a multi-site cache each site gets its own row: block 8 at 'last' holds the legacy
    cache's activations, so it reproduces the golden ladder rho, and the weaker planted direction
    at block 2 and at 'mean' gives a lower one."""
    synthetic.write_caches(tmp_path / 'models' / 'm', layers=[2, 8], positions=['last', 'mean'])
    rows = {
        (layer, position): evaluate_spec(
            RunSpec('m', layer=layer, position=position),
            synthetic.fit_config(),
            tmp_path / 'models',
            tmp_path / 'results',
        )
        for layer, position in [('0.2', 'last'), ('L8', 'last'), ('0.8', 'mean')]
    }
    assert all(row['errors'] == '' for row in rows.values())
    golden = json.loads(GOLDEN.read_text(encoding='utf-8'))
    strong = rows['L8', 'last']['ladder_rho']
    assert np.isclose(strong, golden[GOLDEN_PATHS['ladder_rho']], rtol=RTOL, atol=ATOL)
    assert rows['0.2', 'last']['ladder_rho'] < strong and rows['0.8', 'mean']['ladder_rho'] < strong
    table = pd.read_csv(tmp_path / 'results' / 'table.csv')
    assert sorted(table['layer'].astype(str)) == ['0.2', '0.8', 'L8']
    with pytest.raises(KeyError):
        evaluate_spec(RunSpec('m', layer='0.5'), synthetic.fit_config(), tmp_path / 'models', tmp_path / 'results')


def test_generator_and_judge_resolve_to_their_caches_and_labels(synthetic_caches, tmp_path, monkeypatch):
    """A task set under data/task_sets/<generator>, its caches under training/<generator>, and
    a judge whose labels reverse the stakes order: the fitted ladder rho turns negative."""
    import shutil

    from stakes_score.corpora.labeling import label_sets
    from stakes_score.corpora.training import task_set

    monkeypatch.setattr(task_set, 'TASK_SETS', tmp_path / 'task_sets')
    monkeypatch.setattr(label_sets, 'LABELS', tmp_path / 'labels')
    shutil.copytree(task_set.DATA, tmp_path / 'task_sets' / 'fake-gen')
    models_dir = tmp_path / 'models'
    shutil.copytree(synthetic_caches / 'activations' / 'inference', models_dir / 'm' / 'activations' / 'inference')
    shutil.copytree(
        synthetic_caches / 'activations' / 'training', models_dir / 'm' / 'activations' / 'training' / 'fake-gen'
    )
    levels = task_set.STAKES_LEVELS
    (tmp_path / 'labels').mkdir()
    pd.DataFrame(
        [
            dict(task=t, stakes=levels[len(levels) - task_set.STAKES_SCORES[m['stakes']]], ambiguous=False)
            for t, m in task_set.tasks.items()
        ]
    ).to_csv(label_sets.label_path('fake-gen', 'fake-judge'), index=False)
    spec = RunSpec('m', generator='fake-gen', judge='fake-judge')
    row = evaluate_spec(spec, synthetic.fit_config(), models_dir, tmp_path / 'results')
    assert row['generator'] == 'fake-gen' and row['judge'] == 'fake-judge'
    assert row['ladder_rho'] < -0.5
    with pytest.raises(FileNotFoundError):
        evaluate_spec(
            RunSpec('m', generator='fake-gen', judge='no-labels'),
            synthetic.fit_config(),
            models_dir,
            tmp_path / 'results',
        )


def test_failed_test_resamples_are_reported(monkeypatch, capsys):
    """A metric that raises on a resample is counted, and its first traceback is printed."""
    from stakes_score.evaluation import uncertainty

    def broken(rows, context):
        raise RuntimeError('planted failure')

    rows = pd.DataFrame(dict(template_id=['a', 'b'], stakes_score=[0.0, 1.0]))
    monkeypatch.setitem(uncertainty.METRICS, 'context', broken)
    monkeypatch.setattr(uncertainty, 'resample_corpus', lambda frame, name, rng: (frame, {}))
    trees, failed = uncertainty.test_resamples({'context': rows}, 3, 0, workers=1)
    assert failed == {'context': 3} and trees == [{}, {}, {}]
    assert 'planted failure' in capsys.readouterr().err


def test_a_broken_section_is_reported(tmp_path, monkeypatch):
    from stakes_score.evaluation import sections

    def broken(store):
        raise RuntimeError('planted failure')

    monkeypatch.setattr(sections, 'SECTIONS', [('X', 'X', 'x.tex', 'x', broken), ('Y', 'Y', 'y.tex', 'y', lambda S: {})])
    written, failed = sections.write(dict(models={}), tmp_path)
    assert [path.name for path in written] == ['X', 'Y'] and failed == {'X': 'RuntimeError: planted failure'}
