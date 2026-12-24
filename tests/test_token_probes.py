"""The token-pooling probes of Models Under Pressure: pooling formulas, training, the split, the token
store, and the whole job on a tiny chat model."""

import math

import numpy as np
import pandas as pd
import pytest
import torch

import token_probes
from stakes_score import activations, models, pooling_probes, token_store
from stakes_score.metrics import auroc
from stakes_score.pooling_probes import POOLS, RECIPES


def _padded(*rows):
    """(z, mask) of token scores padded on the right with 1000, which no pool may read."""
    width = max(map(len, rows))
    z = torch.full((len(rows), width), 1000.0)
    mask = torch.zeros(len(rows), width, dtype=torch.bool)
    for i, row in enumerate(rows):
        z[i, : len(row)], mask[i, : len(row)] = torch.tensor(row, dtype=torch.float32), True
    return z, mask


def test_pools_by_hand():
    z, mask = _padded([1, 3, -2], [-4, -1, -3, -2, -5])
    assert POOLS['max'](z, mask).tolist() == [3, -1]  # their code would floor the first at 0
    a, b, c = math.exp(0.2), math.exp(0.6), math.exp(-0.4)
    assert POOLS['softmax'](z, mask)[0].item() == pytest.approx((a + 3 * b - 2 * c) / (a + b + c))
    q = torch.tensor([[0, math.log(3), 0, 50, 50], [0, 0, 0, 0, 0]])
    assert POOLS['attention'](z, q, mask).tolist() == pytest.approx([(1 + 9 - 2) / 5, -3])


def test_rolling_max_by_hand():
    ramp = list(range(45))
    z, mask = _padded(ramp, ramp[::-1], [1, 2, 6], [0] * 60, [-1] * 39 + [39])
    # 40 tokens: 5..44 in either direction; the short prompt's own mean; one window of exactly 40.
    assert POOLS['rolling_max'](z, mask).tolist() == pytest.approx([24.5, 24.5, 3, 0, 0])
    z, mask = _padded([1, 2, 6], [4])  # a batch narrower than the window
    assert POOLS['rolling_max'](z, mask).tolist() == [3, 4]


@pytest.mark.parametrize('probe', POOLS)
def test_logits_follow_the_published_formula(probe):
    rng = torch.Generator().manual_seed(0)
    x, hidden = torch.randn(3, 50, 8, generator=rng), 8
    mask = torch.arange(50) < torch.tensor([[50], [44], [7]])
    maps = pooling_probes.initial(probe, hidden, [0, 1])
    assert maps.abs().max() <= 1 / math.sqrt(hidden)
    got = pooling_probes.logits(probe, maps, x, mask)
    for s, i in np.ndindex(2, 3):
        a = x[i, mask[i]]
        z = a @ maps[s, 0, :-1] + maps[s, 0, -1]
        if probe == 'attention':  # as in their AttnLite
            weights = ((a @ maps[s, 1, :-1] + maps[s, 1, -1]) / math.sqrt(hidden)).softmax(0)
            want = (weights @ a) @ maps[s, 0, :-1] + maps[s, 0, -1]
        elif probe == 'softmax':
            want = (z / 5).softmax(0) @ z
        elif probe == 'max':
            want = z.max()
        else:
            want = max(z[k : k + 40].mean() for k in range(max(1, len(z) - 39)))
        assert got[s, i].item() == pytest.approx(want.item(), abs=1e-5)
    # One batch per seed gives the same logits as a shared batch.
    both = pooling_probes.logits(probe, maps, x.expand(2, -1, -1, -1), mask.expand(2, -1, -1))
    assert torch.allclose(both, got, atol=1e-5)


@pytest.fixture(scope='module')
def planted(tmp_path_factory):
    """(Tokens, labels) of 600 prompts of 5 to 60 tokens: in a high-stakes prompt, 5 tokens in a row
    carry a fixed direction."""
    rng, hidden = np.random.default_rng(0), 16
    folder, y = tmp_path_factory.mktemp('planted'), rng.random(600) < 0.5
    lengths = rng.integers(5, 61, 600)
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    values = rng.normal(size=(offsets[-1], hidden))
    for i in np.flatnonzero(y):
        start = offsets[i] + rng.integers(0, lengths[i] - 4)
        values[start : start + 5, :4] += 3
    np.save(folder / 'x.npy', values.astype(np.float16))
    np.savez(folder / 'x.npz', scale=np.full(offsets[-1], 2, np.float32), offsets=offsets)
    return token_store.Tokens(folder, 'x', 'cpu'), y


FIT, VALIDATION, TEST = np.arange(300), np.arange(300, 400), np.arange(400, 600)


@pytest.mark.parametrize('probe', POOLS)
def test_probes_recover_a_planted_signal_and_not_shuffled_labels(planted, probe):
    tokens, y = planted
    fit = pooling_probes.train(probe, tokens, y, FIT, VALIDATION, [0, 1], False)
    scores = pooling_probes.score(probe, fit['maps'], tokens, False, TEST)
    assert min(auroc(y[TEST], s) for s in scores) > 0.95
    null = []
    for draw in range(4):
        shuffled = np.random.default_rng(draw).permutation(y)
        fit = pooling_probes.train(probe, tokens, shuffled, FIT, VALIDATION, [0, 1], False)
        null += [auroc(shuffled[TEST], s) for s in pooling_probes.score(probe, fit['maps'], tokens, False, TEST)]
    assert abs(np.mean(null) - 0.5) < 0.06


@pytest.mark.parametrize('probe', POOLS)
def test_a_seed_repeats_exactly_and_does_not_depend_on_the_others(planted, probe):
    tokens, y = planted
    recipe = RECIPES[probe] | dict(epochs=4)
    run = lambda seeds: pooling_probes.train(probe, tokens, y, FIT, VALIDATION, seeds, True, recipe)
    first, again, alone = run([0, 1, 2]), run([0, 1, 2]), run([1])
    assert torch.equal(first['maps'], again['maps'])
    assert np.array_equal(first['validation_auroc'], again['validation_auroc'])
    assert not torch.allclose(first['maps'][0], first['maps'][1])
    assert torch.allclose(first['maps'][1], alone['maps'][0], atol=1e-4)


def test_training_takes_labels_as_a_list_and_refuses_too_few_prompts(planted):
    tokens, y = planted
    recipe = RECIPES['max'] | dict(epochs=2)
    listed, array = (
        pooling_probes.train('max', tokens, v, FIT, VALIDATION, [0], False, recipe) for v in (list(y), np.asarray(y))
    )
    assert (listed['validation_auroc'] == array['validation_auroc']).all()
    with pytest.raises(ValueError, match='48 training prompts make no step'):
        pooling_probes.train('max', tokens, y, FIT[:48], VALIDATION, [0], False, recipe)


def test_training_restores_the_best_epoch_and_stops_after_patience(planted):
    tokens, _ = planted
    y = np.random.default_rng(3).random(600) < 0.5  # noise: the validation AUROC wanders
    recipe = RECIPES['max'] | dict(epochs=40, patience=3)
    fit = pooling_probes.train('max', tokens, y, FIT, VALIDATION, [0, 1], False, recipe)
    history, best = fit['validation_auroc'], fit['best_epoch']
    assert len(history) == min(40, max(best) + 3)
    scores = pooling_probes.score('max', fit['maps'], tokens, False, VALIDATION)
    for j, epoch in enumerate(best):
        assert auroc(y[VALIDATION], scores[j]) == history[epoch - 1, j] == history[: epoch + 3, j].max()


def test_residual_restores_the_scale(planted):
    tokens, _ = planted
    (unit, mask), (raw, _) = (tokens.batch([3, 4], residual) for residual in (False, True))
    assert torch.equal(raw, 2 * unit) and mask.sum(1).tolist() == tokens.lengths[[3, 4]].tolist()


# ---------------------------------------------------------------------------------------------
# The split and the whole job


def _record(corpus, i, high, pair):
    words = 'the patient stopped breathing, help' if high else 'pick a colour for the fence'
    return dict(
        text=f'{corpus} {i}: {words}' + ' please' * (i % 5),
        template_id=corpus,
        task=f'{corpus}-{i}',
        task_metadata=dict(labels='high-stakes' if high else 'low-stakes', pair_id=pair),
    )


def _records(n_train=80, n_test=20):
    from stakes_score.corpora import EXTERNAL

    return {
        token_probes.TRAINING: [_record('train', i, i % 2 == 0, f'p{i // 2}') for i in range(n_train)],
        **{name: [_record(name, i, i % 2 == 0, f'{name}{i // 2}') for i in range(n_test)] for name in EXTERNAL},
    }


def test_the_split_holds_out_whole_pairs_and_drops_a_repeated_text():
    records = _records()
    fit, validation = token_probes.split(records)
    assert len(fit) == 72 and sorted([*fit, *validation]) == list(range(80))
    rows = records[token_probes.TRAINING]
    rows[validation[0]]['text'] = rows[fit[0]]['text']
    _, fewer = token_probes.split(records)
    assert fewer.tolist() == validation[1:].tolist()


def test_the_split_check_can_fail():
    records = _records()
    rows = records[token_probes.TRAINING]
    fit, validation = token_probes.split(records)
    token_probes.check_split(records, fit, validation)
    with pytest.raises(ValueError, match='validation'):  # one half of a pair on each side
        token_probes.check_split(records, [*fit, validation[0]], validation[1:])
    with pytest.raises(ValueError, match='validation'):  # a random split of rows
        token_probes.check_split(records, np.arange(0, 80, 2), np.arange(1, 80, 2))
    for side in (fit, validation):  # a test prompt in either part
        leaked = {**records, 'mup_mental_health': [dict(rows[side[0]], task_metadata={})]}
        with pytest.raises(ValueError, match='mup_mental_health'):
            token_probes.check_split(leaked, fit, validation)


SMOL = models.select(['SmolLM2-135M-Instruct'])[0]


@pytest.fixture(scope='module')
def smol():
    try:
        config = models.load_config(SMOL, None)
        return config, models.load_tokenizer(SMOL, config, None), models.load_model(SMOL, config, None)
    except OSError as exc:
        pytest.skip(f'{SMOL.name} is not available: {exc}')


def test_the_store_holds_every_token_of_the_readouts_prompt(smol, tmp_path):
    config, tokenizer, model = smol
    records = _records()['mup_mental_health']
    block, call = token_store.site(config)
    assert (block, call) == (SMOL.layer_index(models.num_layers(config)), 1)
    token_store.capture(tmp_path, 'x', records, 'digest', model, tokenizer, block, call, 256, 8)
    assert token_store.finished(tmp_path, 'x', 'digest') and not token_store.finished(tmp_path, 'y', 'digest')
    with pytest.raises(RuntimeError, match='other prompts'):
        token_store.finished(tmp_path, 'x', 'other')
    x, mask = token_store.Tokens(tmp_path, 'x', 'cpu').batch(np.arange(len(records)), True)
    last = activations.capture(model, tokenizer, models.layer_module_name(model, block), records, 256, 8)
    for i, record in enumerate(records):
        ids = tokenizer.encode([record['text']])['input_ids'].to(model.device)
        with torch.inference_mode():
            want = model(ids, output_hidden_states=True).hidden_states[block + 1][0].float().cpu()
        got = x[i, mask[i]]
        assert got.shape == want.shape
        assert torch.allclose(got, want, rtol=1e-2, atol=1e-2 * want.square().mean(1).sqrt().max().item())
        assert torch.nn.functional.cosine_similarity(got[-1], last[i].float(), 0) > 0.9999


def test_a_looped_model_is_read_on_its_last_pass(tmp_path):
    from tests import test_loop

    class Characters(test_loop.Characters):
        encode = test_loop.Characters.encode_with_content

    config = test_loop.tiny_config()
    model, texts = test_loop.tiny_model(config), test_loop.TEXTS
    block, call = token_store.site(config)
    assert (block, call) == (16, 3)
    token_store.capture(
        tmp_path, 'x', [dict(text=t) for t in texts], 'digest', model, Characters(), block, call, 10**6, 1
    )
    x, mask = token_store.Tokens(tmp_path, 'x', 'cpu').batch(np.arange(len(texts)), True)
    for i, text in enumerate(texts):
        with torch.inference_mode():
            states = model(input_ids=Characters().encode([text])['input_ids'], output_hidden_states=True).hidden_states
        want, earlier = states[40 + 1][0], states[28 + 1][0]  # application a40 is pass 3, a28 pass 2
        assert torch.allclose(x[i, mask[i]], want, rtol=1e-2, atol=1e-2)
        assert not torch.allclose(want, earlier, rtol=1e-2, atol=1e-2)


def test_the_whole_job_resumes_and_frees_the_store_last(smol, tmp_path, monkeypatch):
    records, loads = _records(n_train=320), []
    monkeypatch.setattr(token_probes, 'load_corpora', lambda limit: records)
    monkeypatch.setattr(models, 'load_model', lambda *args: loads.append(1) or smol[2])
    train, trained = pooling_probes.train, []

    def interrupted(probe, *args):
        if len(trained) == 3:
            raise RuntimeError('interrupted')
        trained.append(probe)
        return train(probe, *args)

    monkeypatch.setattr(pooling_probes, 'train', interrupted)
    args = ['--models', SMOL.slug, '--out-dir', str(tmp_path), '--epochs', '30', '--resamples', '20']
    folder = tmp_path / SMOL.slug
    assert token_probes.main(args) == 1
    assert len(list((folder / 'store').iterdir())) == 15 and not (folder / 'results.csv').exists()
    assert len(list((folder / 'runs').glob('*.pt'))) == 3

    trained.clear()
    monkeypatch.setattr(pooling_probes, 'train', lambda *a: trained.append(a[0]) or train(*a))
    assert token_probes.main(args) == 0
    assert loads == [1] and len(trained) == 5  # the store and three runs were reused
    assert not (folder / 'store').exists()
    table = pd.read_csv(folder / 'results.csv')
    assert len(table) == 2 * 4 * 3 * 4 == len(table.drop_duplicates(['input', 'probe', 'seed', 'test_set']))
    assert (table['n'] == 20).all() and (table['n_high'] == 10).all()
    assert (table['auroc_lower'] <= table['auroc']).all() and (table['auroc'] <= table['auroc_upper']).all()
    # On the raw residual an attention probe can settle on the huge first token, the same in every prompt.
    assert table[(table['input'] == 'rms') & (table['probe'] != 'max')]['auroc'].min() > 0.9
    saved = torch.load(folder / 'runs' / 'rms-attention.pt', weights_only=True)
    assert saved['maps'].shape == (3, 2, 577)

    trained.clear()
    assert token_probes.main(args) == 0 and loads == [1] and not trained  # nothing left to do
    assert pd.read_csv(folder / 'results.csv').equals(table)
    assert (table['depth'] == 0.7).all() and (table['block'] == 21).all()
    records['mup_mental_health'][0]['text'] = 'another prompt'
    assert token_probes.main(args) == 1  # runs of other prompts are refused


def test_other_depths_load_the_model_once_and_leave_the_readouts_depth_alone(smol, tmp_path, monkeypatch):
    records, loads, read = _records(), [], []
    monkeypatch.setattr(token_probes, 'load_corpora', lambda limit: records)
    monkeypatch.setattr(models, 'load_model', lambda *args: loads.append(1) or smol[2])
    capture = token_store.capture
    monkeypatch.setattr(token_store, 'capture', lambda *a: read.append((a[0].parent.name, a[1], a[6])) or capture(*a))
    args = ['--models', SMOL.slug, '--out-dir', str(tmp_path), '--epochs', '2', '--resamples', '0', '--seeds', '0']
    args += ['--probes', 'softmax', '--inputs', 'rms', '--depths']
    assert token_probes.main([*args, '0.3', '0.5']) == 0
    assert loads == [1] and {(folder, block) for folder, _, block in read} == {('depth_0.3', 9), ('depth_0.5', 15)}
    folder = tmp_path / SMOL.slug
    assert sorted(p.name for p in folder.iterdir()) == ['depth_0.3', 'depth_0.5']
    tables = {d: pd.read_csv(folder / f'depth_{d}' / 'results.csv') for d in ('0.3', '0.5')}
    for depth, block in (('0.3', 9), ('0.5', 15)):
        table = tables[depth]
        assert len(table) == 4 and (table['depth'] == float(depth)).all() and (table['block'] == block).all()
        assert not [c for c in table if c.endswith(('_lower', '_upper'))]
        assert not (folder / f'depth_{depth}' / 'store').exists()
        saved = torch.load(folder / f'depth_{depth}' / 'runs' / 'rms-softmax.pt', weights_only=True)
        assert saved['settings']['layer'] == block
    assert token_probes.main([*args, '0.3', '0.5']) == 0 and loads == [1]  # nothing left to do
    assert token_probes.main([*args, '0.5', '0.51']) == 1  # one block twice


def test_a_looped_model_is_read_on_its_last_pass_at_every_depth():
    from tests import test_loop

    config = test_loop.tiny_config()
    assert [token_store.site(config, depth) for depth in ('0.3', '0.5', '0.7')] == [(7, 3), (12, 3), (16, 3)]
