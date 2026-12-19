"""cot: the sample, the teacher-forced capture against a plain forward pass of a tiny random Qwen3,
the trajectory phases, the CoT sites and the analyses, on hand-built stores."""

import numpy as np
import pandas as pd
import pytest

from stakes_score import cot


def test_sample_takes_an_equal_share_per_stratum():
    records = [dict(task_metadata=dict(labels=label)) for label in ['high-stakes'] * 30 + ['low-stakes'] * 10]
    picked = cot.sample(records, 5, 'task_metadata.labels', seed=1)
    labels = [records[i]['task_metadata']['labels'] for i in picked]
    assert picked == sorted(picked)
    assert labels.count('high-stakes') == labels.count('low-stakes') == 5
    assert cot.sample(records) == list(range(40))
    assert picked == cot.sample(records, 5, 'task_metadata.labels', seed=1)
    assert len(cot.sample(records, 20, 'task_metadata.labels')) == 30


def test_capture_matches_the_hidden_states_of_a_plain_forward_pass(tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=97,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
    )
    model = Qwen3ForCausalLM(config).eval()
    sequences = [list(range(5, 16)), list(range(20, 26))]
    steps = [4, 3]  # the last 4 and last 3 positions
    layers = [0, 1]  # hidden_states[-1] is after the final norm, so not the last block
    names = [f'model.layers.{k}' for k in layers]
    out = np.zeros((sum(steps), len(layers), 32), dtype=np.float16)
    monkeypatch.setenv('STAKES_PROGRESS_FILE', str(tmp_path / 'progress.tsv'))
    cot.capture(model, names, sequences, steps, out, max_batch_tokens=1000, max_batch_size=8)
    assert [line.split('\t')[1:] for line in (tmp_path / 'progress.tsv').read_text().splitlines()] == [['2', '17']]
    start = 0
    for sequence, n in zip(sequences, steps):
        with torch.inference_mode():
            hidden = model(torch.tensor([sequence]), output_hidden_states=True).hidden_states
        for j, layer in enumerate(layers):
            expected = hidden[layer + 1][0, -n:].numpy()
            np.testing.assert_allclose(out[start : start + n, j], expected, atol=2e-2, rtol=1e-2)
        start += n


def store(hidden=4):
    """Two records with a closed CoT and one without: record 0 opens the CoT at step 2 and closes
    it at step 5 of 7, record 1 has its CoT from step 1 to the close at step 3 of 5, record 2 has
    no CoT. Every stored vector is the step index times the first unit vector, plus the record."""
    n_tokens = [6, 4, 2]
    bounds = cot.offsets(n_tokens)
    acts = np.zeros((bounds[-1], 1, hidden), dtype=np.float16)
    for i in range(3):
        for step in range(n_tokens[i] + 1):
            acts[bounds[i] + step, 0, 0] = step
            acts[bounds[i] + step, 0, 1] = i
    records = [dict(task_metadata=dict(stakes=s)) for s in ('very_low', 'catastrophic', 'low')]
    return dict(
        settings=dict(model_name='tiny'),
        records=records,
        rows=[0, 1, 2],
        layers=[7],
        offsets=bounds.tolist(),
        prompt_tokens=[3, 3, 3],
        n_tokens=n_tokens,
        cot_start=[2, 1, -1],
        cot_end=[5, 3, -1],
        closed=[True, True, False],
        activations=acts,
    )


def first_coordinate(X):
    return X[:, 0]


def test_trajectories_mark_each_phase():
    traj = cot.trajectories(store(), first_coordinate, 7)
    phases = traj.groupby('record')['phase'].apply(list).to_dict()
    assert phases[0] == ['last', 'open', 'cot', 'cot', 'cot', 'close', 'answer']
    assert phases[1] == ['last', 'cot', 'cot', 'close', 'answer']
    assert phases[2] == ['last', 'answer', 'answer']
    assert traj['score'].tolist() == traj['step'].tolist()
    first = traj[traj['record'] == 0]
    assert first['cot_fraction'].tolist()[2:5] == pytest.approx([0, 1 / 3, 2 / 3])


def test_site_vectors_read_the_close_the_last_cot_token_and_the_mean():
    records, X = cot.site_vectors(store(), 7)
    assert len(records) == 2 and records[1]['task_metadata']['stakes'] == 'catastrophic'
    assert X['last'][:, 0].tolist() == [0, 0]
    assert X['think-close'][:, 0].tolist() == [5, 3]
    assert X['cot-last'][:, 0].tolist() == [4, 2]
    assert X['cot-mean'][:, 0].tolist() == [3, 1.5]
    assert X['cot-mean'][:, 1].tolist() == [0, 1]


def test_write_sites_is_a_multi_site_cache(tmp_path):
    torch = pytest.importorskip('torch')
    path = cot.write_sites(store(), tmp_path, 'inference', 'toy', num_layers=10)
    payload = torch.load(path, weights_only=True)
    acts = np.load(path.with_suffix('.npy'))
    assert payload['positions'] == list(cot.SITE_POSITIONS) and payload['layers'] == [7]
    assert payload['settings']['num_layers'] == 10 and len(payload['records']) == 2
    assert acts.shape == (2, 1, 4, 4) and acts.dtype == np.float16
    assert acts[:, 0, cot.SITE_POSITIONS.index('think-close'), 0].tolist() == [5, 3]


def test_analyses_align_and_rank_the_levels():
    traj = cot.trajectories(store(), first_coordinate, 7)
    start = cot.aligned(traj, 'start')
    assert start[start['level'] == 'very_low']['x'].tolist() == [0, 1, 2]
    end = cot.aligned(traj, 'end')
    assert end[end['level'] == 'catastrophic'][['x', 'mean']].values.tolist() == [[-2, 1], [-1, 2], [0, 3]]
    fraction = cot.aligned(traj, 'fraction', bins=2)
    assert set(fraction['x']) == {0, 0.5}
    signal = cot.signal_by_fraction(traj, bins=2)
    assert set(signal['x']) == {-1, 0, 0.5, 1}
    found = cot.peaks(traj)
    assert found['peak_fraction'].tolist() == pytest.approx([2 / 3, 0.5])
    assert found['rise'].tolist() == [4, 2]


def test_level_groups_keep_each_level_scale_apart():
    traj = cot.trajectories(store(), first_coordinate, 7)
    traj['corpus'] = np.where(traj['record'] == 2, 'models_under_pressure', 'bare')
    groups = cot.level_groups(traj)
    assert set(groups) == {'training', 'models_under_pressure'}
    assert set(groups['training']['record']) == {0, 1}


def test_write_sites_skips_a_store_without_a_closed_cot(tmp_path):
    empty = store()
    empty['closed'] = [False, False, False]
    assert cot.write_sites(empty, tmp_path, 'inference', 'toy', num_layers=10) is None
    assert not any(tmp_path.iterdir())


def test_sites_load_reads_the_cot_sites(tmp_path):
    from stakes_score import sites

    cot.write_sites(store(), tmp_path, 'inference', 'toy', num_layers=10)
    records, X = sites.load(tmp_path, 'inference', 'toy', 'L7', 'cot-last')
    assert len(records) == 2 and X[:, 0].tolist() == [4, 2] and X.dtype == np.float32


def test_results_at_sites_writes_one_row_per_site(tmp_path):
    from stakes_score import corpora, runs

    records = corpora.build('severity_calibration_unambiguous')
    n = len(records)
    rng = np.random.default_rng(0)
    acts = rng.normal(size=(3 * n, 1, 4)).astype(np.float16)
    model_dir = tmp_path / 'model'
    cot.write_sites(
        dict(
            settings={},
            records=records,
            rows=list(range(n)),
            layers=[7],
            offsets=list(range(0, 3 * n + 1, 3)),
            n_tokens=[2] * n,
            cot_start=[1] * n,
            cot_end=[2] * n,
            closed=[True] * n,
            activations=acts,
        ),
        model_dir,
        'inference',
        'severity_calibration_unambiguous',
        num_layers=10,
    )
    spec = runs.RunSpec(model='toy', layer='L7')
    train = pd.DataFrame(dict(task=['a', 'b']))
    scorers = {position: (first_coordinate, train) for position in cot.SITE_POSITIONS}
    rows = cot.results_at_sites(scorers, spec, model_dir, tmp_path / 'results')
    assert [row['position'] for row in rows] == list(cot.SITE_POSITIONS)
    assert all(row['ladder_rho'] is not None and row['n_train_tasks'] == 2 for row in rows)
    assert (tmp_path / 'results' / 'table.csv').is_file()


def test_capture_splits_a_batch_that_runs_out_of_memory():
    torch = pytest.importorskip('torch')
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=97,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
    )
    model = Qwen3ForCausalLM(config).eval()
    sequences = [list(range(k, k + 6)) for k in range(5, 10)]
    steps, names, sizes = [3] * 5, ['model.layers.0', 'model.layers.1'], []
    shape = (15, 2, 32)
    whole, split = np.zeros(shape, np.float16), np.zeros(shape, np.float16)
    cot.capture(model, names, sequences, steps, whole, 1000, 8)

    def refuse_large(_module, _args, kwargs):
        sizes.append(len(kwargs['input_ids']))
        if sizes[-1] > 2:
            raise torch.cuda.OutOfMemoryError('test')

    handle = model.register_forward_pre_hook(refuse_large, with_kwargs=True)
    cot.capture(model, names, sequences, steps, split, 1000, 8)
    handle.remove()
    assert sizes == [5, 2, 3, 1, 2] and np.abs(whole).sum() > 0
    assert np.allclose(whole, split, atol=2e-3)
