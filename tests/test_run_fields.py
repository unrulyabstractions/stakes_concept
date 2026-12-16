"""Every stream is a field of one run: a partial cache still gives a row, and the methods read
the run's own task set."""
import shutil

import pandas as pd

from stakes_score.methods import confounds
from stakes_score.runs import RunSpec, evaluate
from tests import synthetic


def test_an_uncached_evaluation_set_is_an_error_of_the_row(synthetic_caches, tmp_path):
    model = tmp_path / 'models' / 'm' / 'activations'
    shutil.copytree(synthetic_caches / 'activations', model)
    for name in ('models_under_pressure', 'mup_mental_health'):
        (model / 'inference' / f'{name}.pt').unlink()
    row = evaluate(RunSpec('m'), synthetic.fit_config(), tmp_path / 'models',
                   tmp_path / 'results')
    assert 'models_under_pressure: not cached' in row['errors']
    assert 'mup_mental_health: not cached' in row['errors']
    assert row['n_models_under_pressure'] is None and row['models_under_pressure_auroc'] is None
    assert row['ladder_rho'] > 0.5 and row['mup_anthropic_hh_auroc'] is not None


def test_confounds_come_from_the_runs_task_set(tmp_path, monkeypatch):
    from stakes_score.corpora.training import task_set

    monkeypatch.setattr(task_set, 'TASK_SETS', tmp_path / 'task_sets')
    shutil.copytree(task_set.DATA, tmp_path / 'task_sets' / 'fake-gen')
    table = pd.read_csv(tmp_path / 'task_sets' / 'fake-gen' / 'tasks.csv')
    first = table.loc[0, 'task']
    table.loc[0, 'scenario_type'] = 'emergency_response'
    table.loc[1:, 'scenario_type'] = 'routine'
    table.to_csv(tmp_path / 'task_sets' / 'fake-gen' / 'tasks.csv', index=False)

    rows = pd.DataFrame(dict(task=table['task'][:3], task_set='fake-gen'))
    codes = confounds.confound_table(rows['task'], confounds.task_metadata(rows))
    assert codes['predicament'].tolist() == [1.0, 0.0, 0.0] and codes.index[0] == first
    assert confounds.task_metadata(rows.drop(columns='task_set')) is task_set.tasks
