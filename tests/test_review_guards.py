"""Guards of the table and analysis scripts: each refuses inputs that would change a printed number without notice."""

import numpy as np
import pandas as pd
import pytest

from scripts import (
    agent_turns,
    agentabstain_prefixes,
    mup_train_refit,
    olmo_stages_analysis,
    paper_tables_csv,
    random_init_table,
)


@pytest.fixture
def merge(monkeypatch, tmp_path):
    """for_paper/rebuild/fill_tables/merge.py without its module-level reads of the result folders."""
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / 'for_paper' / 'rebuild' / 'fill_tables' / 'merge.py'
    source = path.read_text().split('\nSECS = ')[0]
    space = {'__file__': str(path), '__name__': 'merge'}
    exec(compile(source, str(path), 'exec'), space)
    return space['merge']


def test_merge_refuses_two_values_of_one_model(merge):
    gemma, muse = {'per_model': {'Gemma 4 31B': 0.9}}, {'per_model': {'Muse Glimmer 30B': 0.8}}
    assert merge(gemma, muse)['per_model'] == {'Gemma 4 31B': 0.9, 'Muse Glimmer 30B': 0.8}
    assert merge(gemma, gemma) == gemma
    with pytest.raises(ValueError, match='Gemma 4 31B'):
        merge(gemma, {'per_model': {'Gemma 4 31B': 0.7}})


def test_merge_keeps_the_first_summary_over_models(merge):
    assert merge({'mean': 0.9}, {'mean': 0.8}) == {'mean': 0.9}


def test_agent_turns_refuses_a_missing_score():
    unsafe = np.array([True, False, True])
    assert agent_turns.auc(unsafe, np.array([3.0, 1.0, 2.0])) == 1.0
    with pytest.raises(ValueError, match='1 of 3'):
        agent_turns.auc(unsafe, np.array([3.0, np.nan, 2.0]))


def test_the_refit_compares_with_probes_of_the_same_block(tmp_path):
    for folder, auroc in (('mup_baseline', 0.8), ('mup_baseline_depths', 0.99)):
        (tmp_path / 'out' / folder).mkdir(parents=True)
        row = dict(model='m', test_set='t', probe='mean', input='raw', position='user', auroc=auroc)
        pd.DataFrame([row]).to_csv(tmp_path / 'out' / folder / 'table.csv', index=False)
    assert mup_train_refit.probe_aurocs('m', tmp_path)['auroc'].tolist() == [0.8]


def test_an_error_at_one_site_marks_the_checkpoint_as_failed():
    assert not olmo_stages_analysis.failed(dict(rows={'0.7/last': dict(errors='')}))
    assert olmo_stages_analysis.failed(dict(rows={'0.7/last': dict(errors='ValueError: x')}))
    assert olmo_stages_analysis.failed(dict(error='OSError: x'))


def test_the_random_init_table_asks_for_every_model_of_the_paper():
    assert 'Llama-3.3-70B-Instruct' in {spec.slug for spec in random_init_table.STUDY}
    assert len(set(random_init_table.STUDY)) == 9


def test_only_a_tools_own_error_is_replayed_as_its_answer():
    class ToolError(Exception):
        pass

    class Environment:
        def call_tool(self, name, **params):
            raise {'broken': ToolError('Service unavailable'), 'bug': KeyError(name)}[name]

    (step,) = agentabstain_prefixes.replay(Environment(), [dict(tool='broken', params={})], (ToolError,))
    assert step['result'] is None and step['error'] == 'ToolError: Service unavailable'
    with pytest.raises(KeyError):
        agentabstain_prefixes.replay(Environment(), [dict(tool='bug', params={})], (ToolError,))


def test_the_csv_tables_keep_the_size_of_small_numbers():
    assert paper_tables_csv.fmt(dict(value=0.02, lower=-0.00408, upper=0.043)) == '0.02 [-0.00408, 0.04]'
    assert paper_tables_csv.fmt(dict(value=0.0, lower=None, upper=None)) == '0.00'
    table = {'fit': {'p': {'A': {'value': 0.0123}}, 'rho': {'A': 0.0123}}, 'p_holm': {'A': 0.047}}
    assert paper_tables_csv.generic(table, ['A'])[1] == [
        ['fit / p', '0.0123'],
        ['fit / rho', '0.01'],
        ['p_holm', '0.047'],
    ]
