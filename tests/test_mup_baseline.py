"""The Models Under Pressure probe baseline: a probe with a known AUROC, the leakage checks, the
sites its probes read, and the whole script on fake caches and on a tiny model."""

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.stats import norm

import mup_baseline
from stakes_score import activations, cache, corpora, models, positions, sites
from stakes_score.config import load_config
from stakes_score.metrics import auroc
from tests import synthetic
from tests.chat_fixtures import CHATML, chat_tokenizer
from tests.test_capture import TEXTS, TINY, _sites, tiny  # noqa: F401 (fixture)


def _gaussians(n, separation, seed, dim=8):
    """(X, y) of two unit Gaussians `separation` apart: the best linear AUROC is
    Phi(separation / sqrt(2))."""
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 2 == 0
    X = rng.standard_normal((n, dim))
    X[:, 3] += separation * y
    return X, y


def _training_records(n=300):
    """Fake training prompts in pairs, one of each label."""
    return [
        dict(
            text=f'training prompt {i}',
            template_id='mup_training',
            task=f'train-{i}',
            task_metadata=dict(
                labels=('high-stakes', 'low-stakes')[i % 2], scale_labels=(8, 2)[i % 2], pair_id=f'pair-{i // 2}'
            ),
        )
        for i in range(n)
    ]


def test_probe_reaches_the_known_auroc():
    recipe = mup_baseline.RECIPE | dict(epochs=15)
    X, y = _gaussians(3000, 1.5, 0)
    X_val, y_val = _gaussians(1000, 1.5, 1)
    X_test, y_test = _gaussians(20000, 1.5, 2)
    weight, bias, value, epoch = mup_baseline.fit_probe(X, y, X_val, y_val, 0, recipe)
    assert auroc(y_test, X_test @ weight + bias) == pytest.approx(norm.cdf(1.5 / 2**0.5), abs=0.01)
    # The weights returned are the best epoch's, and the fit is deterministic in its seed.
    assert auroc(y_val, (X_val @ weight + bias).astype(np.float32)) == pytest.approx(value, abs=1e-5)
    again = mup_baseline.fit_probe(X, y, X_val, y_val, 0, recipe)
    assert np.array_equal(again[0], weight) and again[1:] == (bias, value, epoch)
    assert not np.array_equal(mup_baseline.fit_probe(X, y, X_val, y_val, 1, recipe)[0], weight)


def test_probe_finds_nothing_in_noise():
    X, y = _gaussians(2000, 0, 0)
    X_val, y_val = _gaussians(500, 0, 1)
    X_test, y_test = _gaussians(20000, 0, 2)
    weight, bias, *_ = mup_baseline.fit_probe(X, y, X_val, y_val, 0, mup_baseline.RECIPE | dict(epochs=5))
    assert auroc(y_test, X_test @ weight + bias) == pytest.approx(0.5, abs=0.02)


def test_recipe_is_the_authors():
    """Appendix A.1 and their config/probe yaml for the mean and last-token probes."""
    assert mup_baseline.RECIPE == dict(
        epochs=200, batch=16, accumulate=4, lr=5e-3, final_lr=1e-4, weight_decay=1e-3, patience=50, clip=1.0
    )


def test_first_step_moves_each_weight_by_the_learning_rate():
    """64 prompts are one optimizer step, and AdamW's first step is the learning rate in size."""
    X, y = _gaussians(64, 1.5, 0)
    weight, bias, *_ = mup_baseline.fit_probe(X, y, X, y, 0, mup_baseline.RECIPE | dict(epochs=1))
    torch.manual_seed(0)
    start = torch.nn.Linear(8, 1)
    decayed = start.weight.detach().numpy()[0] * (1 - 5e-3 * 1e-3)
    np.testing.assert_allclose(np.abs(weight - decayed), 5e-3, rtol=1e-2)
    assert abs(bias - start.bias.item()) == pytest.approx(5e-3, rel=1e-2)


def test_high_stakes_is_the_positive_class():
    records = [dict(task_metadata=dict(labels=label)) for label in ('high-stakes', 'low-stakes', 'low-stakes')]
    assert mup_baseline.high_stakes(records).tolist() == [True, False, False]
    with pytest.raises(ValueError, match='ambiguous'):
        mup_baseline.high_stakes([*records, dict(task_metadata=dict(labels='ambiguous'))])


def test_each_metric_is_in_its_own_column():
    """Scores whose metrics are counted by hand. Of 200 low-stakes scores, 3 are above the 0.4 of
    30 high-stakes prompts (1.5% FPR) and 10 are above 0 (5%), so those 30 count at 5% FPR only.
    Negated, only the 10 high-stakes scores at -2 pass every low-stakes one."""
    low = np.r_[np.linspace(-1, 0, 190), np.linspace(0.31, 0.39, 7), 0.5, 0.6, 0.9]
    high = np.r_[np.full(30, 0.4), np.full(60, 0.95), np.full(10, -2)]
    labels, scores = np.r_[np.zeros(200, bool), np.ones(100, bool)], np.r_[low, high]
    out = mup_baseline.evaluate(labels, np.stack([scores, scores]), -scores, 5, 0)
    auc = (30 * 197 + 60 * 200) / (100 * 200)
    assert out['auroc'] == pytest.approx(auc) and out['tpr_1pct_fpr'] == pytest.approx(0.6)
    assert out['readout_auroc'] == pytest.approx(1 - auc)
    assert out['readout_tpr_1pct_fpr'] == pytest.approx(0.1)
    assert out['difference'] == pytest.approx(2 * auc - 1)


def test_interval_covers_the_value_and_the_difference_is_paired():
    X, high = _gaussians(400, 1.5, 0)
    score = X[:, 3]
    out = mup_baseline.evaluate(high, np.stack([score, score]), score, 200, 0)
    assert out['auroc'] == auroc(high, score) and out['n'] == 400 and out['n_high'] == 200
    assert out['auroc_lower'] < out['auroc'] < out['auroc_upper']
    assert out['difference_lower'] == out['difference_upper'] == out['auroc_sd_over_fits'] == 0
    assert out == mup_baseline.evaluate(high, np.stack([score, score]), score, 200, 0)


def test_inputs_are_named_after_the_recorded_norm():
    """Also for a looped model, whose cached layers are application indices, and for several depths."""
    layout = dict(num_layers=24, core_start=6, core_end=18, num_passes=3)
    looped = dict(settings=dict(input_norms=[models.UNIT_RMS], num_layers=24, loop=layout), layers=[40])
    assert mup_baseline.probe_inputs(looped, 'last') == [
        ('raw_residual', '-', 'last'),
        ('unit_rms_residual', models.UNIT_RMS, 'last-normed'),
    ]
    normed = dict(settings=dict(input_norms=['m.norm'], num_layers=30), layers=[21])
    assert mup_baseline.probe_inputs(normed, 'last')[1] == ('input_normed_residual', 'm.norm', 'last-normed')
    two = dict(settings=dict(input_norms=['a', 'b'], num_layers=30), layers=[9, 15])
    assert [mup_baseline.probe_inputs(two, 'last', depth)[1][1] for depth in ('0.3', '0.5')] == ['a', 'b']
    assert [mup_baseline.cached_layer(looped | dict(layers=[31, 36]), d) for d in ('0.3', '0.5')] == [31, 36]
    with pytest.raises(ValueError, match='block 21'):  # a depth that was not captured
        mup_baseline.probe_inputs(two, 'last')
    with pytest.raises(ValueError, match='input norms'):
        mup_baseline.probe_inputs(two | dict(layers=[9]), 'last', '0.3')


def test_point_estimates_alone_have_no_intervals_and_no_readout():
    X, high = _gaussians(400, 1.5, 0)
    full = mup_baseline.evaluate(high, np.stack([X[:, 3]]), X[:, 2], 20, 0)
    point = mup_baseline.evaluate(high, np.stack([X[:, 3]]), None, 0, 0)
    assert set(point) == {'n', 'n_high', 'auroc', 'tpr_1pct_fpr', 'auroc_sd_over_fits'}
    assert all(full[name] == value for name, value in point.items())


def test_the_depths_config_captures_the_same_sites_at_the_other_depths():
    ours, depths = (load_config(f'configs/sites_mup_baseline{end}.yaml') for end in ('', '_depths'))
    assert depths.capture.layers == ('0.3', '0.5') and ours.capture.layers == ('0.7',)
    assert depths.capture.positions == ours.capture.positions
    assert depths.capture.corpora == corpora.EXTERNAL and depths.capture.extra_corpora == ('mup_training',)
    assert depths.cache == ours.cache and depths.fit == ours.fit and depths.output_dir != ours.output_dir


def test_validation_splits_no_pair():
    records = _training_records()
    held_out = mup_baseline.validation_mask(records)
    pairs = np.array([r['task_metadata']['pair_id'] for r in records])
    assert held_out.sum() == 30 and not set(pairs[held_out]) & set(pairs[~held_out])


def test_leakage_check_can_fail():
    records = _training_records(10)
    test = synthetic.mup_records('mup_mental_health', 10)
    corpora.check_disjoint(records, {'mup_mental_health': test})
    leaked = test[:4] + [test[4] | dict(text='  Training\nPROMPT 3 ')] + test[5:]
    with pytest.raises(ValueError, match='1 prompts of mup_mental_health .*mup_mental_health-4'):
        corpora.check_disjoint(records, {'mup_mental_health': leaked})
    paired = [r | dict(task_metadata=r['task_metadata'] | dict(pair_id='pair-1')) for r in test[:2]]
    with pytest.raises(ValueError, match='2 prompts'):
        corpora.check_disjoint(records, {'mup_mental_health': paired})


def test_training_prompts_are_in_no_default_capture(monkeypatch):
    assert not set(corpora.EXTRA) & (set(corpora.KINDS) | set(corpora.BUILDERS))
    for path in ('config.yaml', 'configs/sites.yaml', 'configs/sites_task_sets.yaml'):
        capture = load_config(path).capture
        assert capture is None or capture.extra_corpora == ()
    assert load_config('configs/sites_mup_baseline.yaml').capture.extra_corpora == ('mup_training',)
    # build_extra refuses a training corpus that shares a prompt with any of the test sets.
    records = _training_records(10)
    monkeypatch.setitem(corpora.EXTRA, 'mup_training', lambda: records)
    for leaky in (None, *corpora.EXTERNAL):
        monkeypatch.setattr(
            corpora, 'build', lambda name: (records[:1] if name == leaky else synthetic.mup_records(name, 10))
        )
        if leaky is None:
            assert corpora.build_extra('mup_training') == records
        else:
            with pytest.raises(ValueError, match=leaky):
                corpora.build_extra('mup_training')


def test_turn_positions_leave_out_the_generation_prompt():
    # ChatML: <|im_start|> assistant \n <think> \n \n </think> \n \n follow the user turn.
    assert positions.expand(['last', 'turn-end', 'turn-mean'], chat_tokenizer()) == ('last', 'end-9', 'mean-end-9')
    assert positions.expand(NORMED, chat_tokenizer()) == ('last-normed', 'end-9-normed', 'mean-end-9-normed')
    bare = chat_tokenizer(CHATML.replace('{% if add_generation_prompt %}', '{% if false %}'))
    assert positions.expand(['last', 'turn-end', 'turn-mean'], bare) == ('last', 'mean-end-0')
    assert mup_baseline.probe_sites(['last', 'end-9', 'mean-end-9', 'mean-end-9-normed']) == [
        ('mean', 'mean-end-9'),
        ('last_token', 'end-9'),
        ('last_token', 'last'),
    ]
    assert mup_baseline.probe_sites(['last', 'mean-end-0']) == [('mean', 'mean-end-0'), ('last_token', 'last')]


def test_turn_positions_equal_the_prompt_without_its_generation_prompt(tiny):  # noqa: F811
    """The sites read from our prompt equal a direct read of the prompt as their code formats it."""
    model, tokenizer, _ = tiny
    names = positions.expand(['turn-end', 'turn-mean'], tokenizer)
    out = _sites(model, tokenizer, [7], names, TEXTS)
    for i, text in enumerate(TEXTS):
        formatted = tokenizer.format([text], generation_prompt=False)[0]
        ids = tokenizer.tokenizer(formatted, add_special_tokens=False, return_tensors='pt')
        with torch.inference_mode():
            hidden = (
                model(input_ids=ids['input_ids'].to(model.device), use_cache=False, output_hidden_states=True)
                .hidden_states[8][0]
                .float()
                .cpu()
                .numpy()
            )
        np.testing.assert_allclose(out[i, 0, 0], hidden[-1], rtol=2e-2, atol=2e-2)
        np.testing.assert_allclose(out[i, 0, 1], hidden.mean(0), rtol=2e-2, atol=2e-2)


NORMED = ['last-normed', 'turn-end-normed', 'turn-mean-normed']


@pytest.mark.parametrize('real_norm', [True, False], ids=['input-norm', 'unit-rms'])
def test_normed_positions_normalise_every_token_then_average(tiny, real_norm):  # noqa: F811
    """As the authors' code: each token of the prompt goes through the next block's input norm on its
    own, and the mean is taken after. Checked against the norm's own output in a full forward pass,
    for prompts of different lengths in one padded batch and alone."""
    model, tokenizer, _ = tiny
    layer = 7
    names = models.input_norm_names(model, [layer])
    assert names == ['model.layers.8.input_layernorm']
    norm = dict(model.named_modules())[names[0]]
    positions_ = positions.expand(['turn-mean', *NORMED], tokenizer)

    def captured(texts):
        out = np.zeros((len(texts), 1, len(positions_), model.config.hidden_size), np.float16)
        activations.capture_sites(
            model,
            tokenizer,
            models.layer_module_names(model, [layer]),
            positions_,
            [dict(text=t) for t in texts],
            out,
            10**6,
            8,
            input_norms=names if real_norm else [models.UNIT_RMS],
        )
        return out[:, 0].astype(np.float32)

    out = captured(TEXTS)
    k = positions.generation_length(tokenizer)
    for i, text in enumerate(TEXTS):
        seen = {}
        hook = norm.register_forward_hook(
            lambda _m, inputs, output: seen.update(
                raw=inputs[0][0].float().cpu().numpy(), normed=output[0].float().cpu().numpy()
            )
        )
        ids = tokenizer.encode([text])['input_ids']
        with torch.inference_mode():
            model(input_ids=ids.to(model.device), use_cache=False)
        hook.remove()
        raw = seen['raw']
        tokens = seen['normed'] if real_norm else np.stack([row / np.sqrt(np.mean(row**2)) for row in raw])
        prompt = tokens[: len(tokens) - k]
        expected = np.stack([raw[: len(raw) - k].mean(0), tokens[-1], prompt[-1], prompt.mean(0)])
        for found in (out[i], captured([text])[0]):
            np.testing.assert_allclose(found, expected, rtol=2e-2, atol=2e-2)
        # Normalising after the average is a different vector: the first token dominates the mean.
        mean = torch.tensor(raw[: len(raw) - k].mean(0))
        late = (
            norm(mean.to(model.device, model.dtype)).detach().float().cpu() if real_norm else models.unit_rms(mean)
        ).numpy()
        assert np.linalg.norm(late - expected[3]) > 0.3 * np.linalg.norm(expected[3])


def test_normed_positions_need_a_named_norm(tiny):  # noqa: F811
    model, tokenizer, num_layers = tiny
    with pytest.raises(ValueError, match='input norms'):
        _sites(model, tokenizer, [7], ['last-normed'], TEXTS)
    with pytest.raises(ValueError, match='no next block'):
        models.input_norm_names(model, [num_layers - 1])


@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setitem(mup_baseline.RECIPE, 'epochs', 5)


def _check_table(table, probes, norm):
    assert len(table) == len(probes) * 2 * len(corpora.EXTERNAL)
    key = ['model', 'probe', 'position', 'input', 'test_set']
    assert not table.duplicated(key).any() and not table.isna().any().any()
    assert set(zip(table['probe'], table['position'])) == set(probes)
    assert set(table['test_set']) == set(corpora.EXTERNAL)
    normed = 'unit_rms_residual' if norm == models.UNIT_RMS else 'input_normed_residual'
    assert set(zip(table['input'], table['input_norm'])) == {('raw_residual', '-'), (normed, norm)}
    for name in ('auroc', 'tpr_1pct_fpr', 'readout_auroc', 'readout_tpr_1pct_fpr'):
        assert table[name].between(0, 1).all()
        assert (table[f'{name}_lower'] <= table[f'{name}_upper']).all()


@pytest.mark.parametrize('norm', ['model.layers.8.input_layernorm', models.UNIT_RMS])
def test_script_on_fake_caches(tmp_path, monkeypatch, norm):
    """The script finds the planted direction, reports our readout, and refuses a leak. The raw
    'end-2' training vectors are noise, so only the normed row may find the direction there."""
    model_dir = tmp_path / 'sites' / 'fake'
    names = [p + suffix for suffix in ('', sites.NORMED) for p in ('last', 'end-2', 'mean-end-2')]
    settings = synthetic.SETTINGS | dict(input_norms=[norm])
    monkeypatch.setattr(synthetic, 'SETTINGS', settings)
    synthetic.write_caches(model_dir, layers=[7], positions=names[:1])
    for saved in model_dir.rglob('*.pt'):  # the same planted direction at every position
        payload = torch.load(saved)
        acts = payload['activations'].repeat(1, 1, len(names), 1)
        torch.save(payload | dict(positions=names, activations=acts), saved)
    records = _training_records()
    # Drawn like a test set, so the planted stakes direction is the same.
    X = synthetic.fake_activations('mup_mental_health', records)
    X = X + np.random.default_rng(5).standard_normal(X.shape)
    X = np.stack([X] * 6, 1)
    X[:, 1] = np.random.default_rng(6).standard_normal(X[:, 1].shape)
    path = activations.cache_path(model_dir, corpora.EXTRA_KIND, 'mup_training')
    path.parent.mkdir()

    def write(rows):
        torch.save(
            dict(
                settings=settings,
                records=rows,
                layers=[7],
                positions=names,
                activations=torch.from_numpy(X[:, None]).half(),
            ),
            path,
        )

    write(records)
    config = load_config('configs/smoke.yaml')
    monkeypatch.setattr(
        'stakes_score.config.load_config', lambda _: type(config)(**{**config.__dict__, 'fit': synthetic.fit_config()})
    )
    argv = [
        '--models',
        'fake',
        '--models-dir',
        str(tmp_path / 'sites'),
        '--out-dir',
        str(tmp_path / 'out'),
        '--seeds',
        '2',
        '--resamples',
        '20',
    ]
    assert mup_baseline.main(argv) == 0
    table = pd.read_csv(tmp_path / 'out' / 'table.csv')
    _check_table(table, [('mean', 'mean-end-2'), ('last_token', 'end-2'), ('last_token', 'last')], norm)
    noise = (table['position'] == 'end-2') & (table['input'] == 'raw_residual')
    assert (table[table['position'] == 'last']['auroc'] > 0.9).all()
    assert (table[table['position'] == 'last']['readout_auroc'] > 0.9).all()
    assert table[noise]['auroc'].max() < 0.8 < table[~noise]['auroc'].min()
    first = (tmp_path / 'out' / 'table.csv').read_bytes()
    assert mup_baseline.main(argv) == 0
    assert (tmp_path / 'out' / 'table.csv').read_bytes() == first
    write([records[0] | dict(text='mup_aya_redteaming prompt 7'), *records[1:]])
    with pytest.raises(ValueError, match='mup_aya_redteaming-7'):
        mup_baseline.main(argv)


def test_capture_then_script_on_a_tiny_model(
    tiny,  # noqa: F811
    tmp_path,
    quick,
    monkeypatch,
    capsys,
):
    """End to end on SmolLM2 with fake prompts for the sets that need the network: capture.py's
    cache.run with the smoke config, then the script."""
    config = load_config('configs/mup_baseline_smoke.yaml')
    config = type(config)(
        **{
            **config.__dict__,
            'output_dir': tmp_path / 'sites',
            'capture': type(config.capture)(**{**config.capture.__dict__, 'limit': 100}),
        }
    )
    for name in corpora.EXTERNAL:
        monkeypatch.setitem(corpora.BUILDERS, name, lambda name=name: synthetic.mup_records(name, 40))
    monkeypatch.setitem(corpora.EXTRA, 'mup_training', lambda: _training_records(100))
    monkeypatch.setattr(
        cache.corpora,
        'KINDS',
        {name: kind for name, kind in corpora.KINDS.items() if kind == 'training' or name in corpora.EXTERNAL},
    )
    assert cache.run(config, [TINY]) == {TINY.name: 'complete'}
    cached = [line.split('/')[-1] for line in capsys.readouterr().out.splitlines() if line.startswith('Cached:')]
    assert cached[0].startswith('mup_training.npy') and len(cached) > 5  # captured first
    assert cache.run(config, [TINY]) == {TINY.name: 'complete'}  # and reused
    assert 'is not loaded' in capsys.readouterr().out
    records, X = sites.load(config.model_dir(TINY), 'baseline', 'mup_training', '0.7', 'end-4')
    assert len(records) == 100 and X.shape[0] == 100
    assert (
        mup_baseline.main(
            [
                '--config',
                'configs/mup_baseline_smoke.yaml',
                '--models',
                TINY.slug,
                '--models-dir',
                str(tmp_path / 'sites'),
                '--out-dir',
                str(tmp_path / 'out'),
                '--seeds',
                '1',
                '--resamples',
                '10',
            ]
        )
        == 0
    )
    _check_table(
        pd.read_csv(tmp_path / 'out' / f'{TINY.slug}.csv'),
        [('mean', 'mean-end-4'), ('last_token', 'end-4'), ('last_token', 'last')],
        'model.layers.22.input_layernorm',
    )


def test_capture_then_script_at_two_other_depths(tiny, tmp_path, quick, monkeypatch):  # noqa: F811
    """The depths config on SmolLM2 with fake prompts: only the authors' prompts and the test sets are
    captured, every row reads its own block, and no training corpus of ours is needed."""
    config = load_config('configs/sites_mup_baseline_depths.yaml')
    config = type(config)(**{**config.__dict__, 'output_dir': tmp_path / 'sites'})
    for name in corpora.EXTERNAL:
        monkeypatch.setitem(corpora.BUILDERS, name, lambda name=name: synthetic.mup_records(name, 40))
    monkeypatch.setitem(corpora.EXTRA, 'mup_training', lambda: _training_records(100))
    assert cache.run(config, [TINY]) == {TINY.name: 'complete'}
    folder = config.model_dir(TINY) / 'activations'
    assert not (folder / 'training').exists()
    assert {p.stem for p in (folder / 'inference').glob('*.pt')} == set(corpora.EXTERNAL)
    argv = ['--models', TINY.slug, '--models-dir', str(tmp_path / 'sites'), '--out-dir', str(tmp_path / 'out')]
    argv += ['--seeds', '1', '--resamples', '0', '--no-readout', '--depths']
    assert mup_baseline.main([*argv, '0.3', '0.5']) == 0
    table = pd.read_csv(tmp_path / 'out' / 'table.csv')
    assert len(table) == 2 * 3 * 2 * 4 and not table.isna().any().any()
    assert set(zip(table['depth'], table['block'])) == {(0.3, 9), (0.5, 15)}  # of 30 blocks
    normed = table[table['input'] == 'input_normed_residual']
    assert set(zip(normed['depth'], normed['input_norm'])) == {
        (0.3, 'model.layers.10.input_layernorm'),
        (0.5, 'model.layers.16.input_layernorm'),
    }
    assert not [c for c in table if c.startswith('readout') or c.endswith(('_lower', '_upper'))]
    with pytest.raises(KeyError, match='not cached'):  # a depth that was not captured
        mup_baseline.main([*argv, '0.7'])
