import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'direction_across_depth.py'


@pytest.fixture(scope='module')
def dad():
    spec = importlib.util.spec_from_file_location('direction_across_depth', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cosine_matrix_is_symmetric_with_a_unit_diagonal(dad):
    vectors = np.random.default_rng(0).normal(size=(5, 40))
    matrix = dad.cosine_matrix(vectors)
    assert np.allclose(matrix, matrix.T)
    assert np.allclose(np.diag(matrix), 1)
    assert matrix[1, 3] == pytest.approx(dad.cosine(vectors[1], vectors[3]))
    assert dad.cosine(vectors[0], -3 * vectors[0]) == pytest.approx(-1)


def test_nearest_takes_the_last_block_for_depth_one(dad):
    xs = np.arange(40) / 40
    assert dad.nearest(xs, 1.0) == 39
    assert dad.nearest(xs, 0.55) == 22
    assert dad.nearest(xs, 0.2) == 8


def test_pair_table_holds_every_ordered_pair(dad):
    rng = np.random.default_rng(1)
    weight, difference = rng.normal(size=(3, 8)), rng.normal(size=(3, 8))
    table = dad.pair_table('M', ['L0', 'L1', 'L2'], [0, 1 / 3, 2 / 3], weight, difference)
    assert len(table) == 9
    same = table[table['layer_a'] == table['layer_b']]
    assert np.allclose(same['cosine'], 1) and np.allclose(same['cosine_mean_difference'], 1)
    one = table[(table['layer_a'] == 'L0') & (table['layer_b'] == 'L2')].iloc[0]
    assert one['cosine'] == pytest.approx(dad.cosine(weight[0], weight[2]))
    assert one['cosine_mean_difference'] == pytest.approx(dad.cosine(difference[0], difference[2]))
    assert one['x_b'] == pytest.approx(2 / 3)


def _tables(dad, model, shift):
    n = 20
    x = np.arange(n) / n
    transfer = pd.DataFrame(
        dict(
            model=model,
            layer=[f'L{i}' for i in range(n)],
            x=x,
            is_read=np.arange(n) == 14,
            cosine_to_read=1 - np.abs(x - 0.7) + shift,
            cosine_mean_difference_to_read=1 - np.abs(x - 0.7) / 2,
            rho_refit=0.9,
            auroc_refit=0.95,
            rho_transfer=0.9 - np.abs(x - 0.7),
            auroc_transfer=0.95 - np.abs(x - 0.7) / 2,
        )
    )
    ceiling = pd.DataFrame(
        dict(
            model=model,
            layer=['L4', 'L14', 'L19'],
            x=[0.2, 0.7, 0.95],
            cosine_halves=[0.3, 0.5, 0.4],
            cosine_resamples=[0.5, 0.7, 0.6],
            cosine_mean_difference_halves=0.9,
            cosine_mean_difference_resamples=0.95,
            chance=0.01,
        )
    )
    return transfer, ceiling


def test_summary_takes_the_nearest_block_and_ceiling_and_the_median_over_models(dad):
    parts = [_tables(dad, 'A', 0.0), _tables(dad, 'B', -0.1), _tables(dad, 'C', -0.4)]
    transfer = pd.concat([p[0] for p in parts], ignore_index=True)
    ceiling = pd.concat([p[1] for p in parts], ignore_index=True)
    summary = dad.summarize(transfer, ceiling)
    assert len(summary) == 4 * len(dad.DEPTHS)
    row = summary[(summary['model'] == 'A') & (summary['depth'] == 0.2)].iloc[0]
    assert row['layer'] == 'L4' and row['cosine_to_read'] == pytest.approx(0.5)
    assert row['ceiling_halves'] == pytest.approx(0.3) and row['ceiling_resamples'] == pytest.approx(0.5)
    assert row['rho_transfer'] == pytest.approx(0.4) and row['rho_refit'] == pytest.approx(0.9)
    last = summary[(summary['model'] == 'A') & (summary['depth'] == 1.0)].iloc[0]
    assert last['layer'] == 'L19' and last['ceiling_halves'] == pytest.approx(0.4)
    median = summary[(summary['model'] == 'median') & (summary['depth'] == 0.2)].iloc[0]
    assert median['cosine_to_read'] == pytest.approx(0.4)  # the middle of 0.5, 0.4, 0.1


def test_every_paper_model_names_its_block(dad):
    assert len(dad.MODELS) == 9
    assert {short for short, _ in dad.MODELS.values()} >= {'Gemma', 'Inkling', 'Qwen4'}
    assert dad.MODELS['Inkling-2-Mini'][1] == 'a40'


def _rows():
    from stakes_score.corpora.training.task_set import STAKES_LEVELS

    tasks = [(f'{level}-{k}', level) for level in STAKES_LEVELS for k in range(5)]
    return pd.DataFrame([dict(task=task, stakes=level) for task, level in tasks for _ in range(3)])


def test_halves_split_the_tasks_of_every_class_without_overlap(dad):
    rows = _rows()
    first, second = dad.halves(rows)
    assert set(first) | set(second) == {0.0, 1.0} and np.all(first + second == 1)
    for _, group in rows.assign(first=first).groupby('task'):
        assert group['first'].nunique() == 1  # a task sits whole in one half
    per_class = rows.assign(first=first).drop_duplicates('task').groupby('stakes')['first'].sum()
    assert (per_class == 3).all()  # five tasks a class: three and two


def test_resamples_keep_the_task_count_of_every_class(dad):
    rows = _rows()
    first, second = dad.resamples(rows)
    assert not np.array_equal(first, second)
    for counts in (first, second):
        per_task = rows.assign(count=counts).drop_duplicates('task')
        assert (per_task.groupby('stakes')['count'].sum() == 5).all()


def test_run_around_stops_at_the_first_break_on_each_side(dad):
    assert dad.run_around([True, False, True, True, True, False, True], 3) == (2, 4)
    assert dad.run_around([True, True, True], 0) == (0, 2)
    with pytest.raises(ValueError):
        dad.run_around([True, False, True], 1)


def test_ranges_give_the_depths_around_the_paper_block(dad):
    transfer, ceiling = _tables(dad, 'A', 0.0)
    spans = dad.ranges(transfer, ceiling)
    row = spans[spans['model'] == 'A'].iloc[0]
    assert row['x_read'] == pytest.approx(0.7)
    # cosine 1 - |x - 0.7| stays at or above the 0.5 of the paper block's halves from 0.2 to the last block
    assert (row['cosine_from'], row['cosine_to']) == (pytest.approx(0.2), pytest.approx(0.95))
    # the carried rho is 0.9 - |x - 0.7| against a refit of 0.9: within 0.05 only one block either side
    assert (row['rho_from'], row['rho_to']) == (pytest.approx(0.65), pytest.approx(0.75))
    assert row['rho_blocks'] == 3
    assert spans.iloc[-1]['model'] == 'median'


def test_combine_refuses_a_missing_model(dad, tmp_path, monkeypatch):
    monkeypatch.setattr(dad, 'OUT', tmp_path)
    monkeypatch.setattr(dad, 'MODELS', {'a': ('A', 'L1'), 'b': ('B', 'L1')})
    (tmp_path / 'models').mkdir()
    (tmp_path / 'models' / 'a.npz').write_bytes(b'')
    with pytest.raises(FileNotFoundError, match=': b$'):
        dad.combine()
    assert not list(tmp_path.glob('*.csv'))
