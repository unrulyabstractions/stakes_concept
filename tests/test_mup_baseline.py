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
    return [dict(text=f'training prompt {i}', template_id='mup_training', task=f'train-{i}',
                 task_metadata=dict(labels=('high-stakes', 'low-stakes')[i % 2],
                                    scale_labels=(8, 2)[i % 2], pair_id=f'pair-{i // 2}'))
            for i in range(n)]


def test_probe_reaches_the_known_auroc():
    recipe = mup_baseline.RECIPE | dict(epochs=15)
    X, y = _gaussians(3000, 1.5, 0)
    X_val, y_val = _gaussians(1000, 1.5, 1)
    X_test, y_test = _gaussians(20000, 1.5, 2)
    weight, bias, value, epoch = mup_baseline.fit_probe(X, y, X_val, y_val, 0, recipe)
    assert auroc(y_test, X_test @ weight + bias) == pytest.approx(norm.cdf(1.5 / 2 ** 0.5), abs=0.01)
    # The weights returned are the best epoch's, and the fit is deterministic in its seed.
    assert auroc(y_val, (X_val @ weight + bias).astype(np.float32)) == pytest.approx(value, abs=1e-5)
    again = mup_baseline.fit_probe(X, y, X_val, y_val, 0, recipe)
    assert np.array_equal(again[0], weight) and again[1:] == (bias, value, epoch)
    assert not np.array_equal(mup_baseline.fit_probe(X, y, X_val, y_val, 1, recipe)[0], weight)


def test_probe_finds_nothing_in_noise():
    X, y = _gaussians(2000, 0, 0)
    X_val, y_val = _gaussians(500, 0, 1)
    X_test, y_test = _gaussians(20000, 0, 2)
    weight, bias, *_ = mup_baseline.fit_probe(X, y, X_val, y_val, 0,
                                              mup_baseline.RECIPE | dict(epochs=5))
    assert auroc(y_test, X_test @ weight + bias) == pytest.approx(0.5, abs=0.02)


def test_interval_covers_the_value_and_the_difference_is_paired():
    X, high = _gaussians(400, 1.5, 0)
    score = X[:, 3]
    out = mup_baseline.evaluate(high, np.stack([score, score]), score, 200, 0)
    assert out['auroc'] == auroc(high, score) and out['n'] == 400 and out['n_high'] == 200
    assert out['auroc_lower'] < out['auroc'] < out['auroc_upper']
    assert out['difference_lower'] == out['difference_upper'] == out['auroc_sd_over_fits'] == 0
    assert out == mup_baseline.evaluate(high, np.stack([score, score]), score, 200, 0)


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
        monkeypatch.setattr(corpora, 'build', lambda name: (
            records[:1] if name == leaky else synthetic.mup_records(name, 10)))
        if leaky is None:
            assert corpora.build_extra('mup_training') == records
        else:
            with pytest.raises(ValueError, match=leaky):
                corpora.build_extra('mup_training')


def test_turn_positions_leave_out_the_generation_prompt():
    # ChatML: <|im_start|> assistant \n <think> \n \n </think> \n \n follow the user turn.
    assert positions.expand(['last', 'turn-end', 'turn-mean'], chat_tokenizer()) == (
        'last', 'end-9', 'mean-end-9')
    bare = chat_tokenizer(CHATML.replace('{% if add_generation_prompt %}', '{% if false %}'))
    assert positions.expand(['last', 'turn-end', 'turn-mean'], bare) == ('last', 'mean-end-0')
    assert mup_baseline.probe_sites(['last', 'end-9', 'mean-end-9']) == [
        ('mean', 'mean-end-9'), ('last_token', 'end-9'), ('last_token', 'last')]
    assert mup_baseline.probe_sites(['last', 'mean-end-0']) == [
        ('mean', 'mean-end-0'), ('last_token', 'last')]


def test_turn_positions_equal_the_prompt_without_its_generation_prompt(tiny):  # noqa: F811
    """The sites read from our prompt equal a direct read of the prompt as their code formats it."""
    model, tokenizer, _ = tiny
    names = positions.expand(['turn-end', 'turn-mean'], tokenizer)
    out = _sites(model, tokenizer, [7], names, TEXTS)
    for i, text in enumerate(TEXTS):
        formatted = tokenizer.format([text], generation_prompt=False)[0]
        ids = tokenizer.tokenizer(formatted, add_special_tokens=False, return_tensors='pt')
        with torch.inference_mode():
            hidden = model(input_ids=ids['input_ids'].to(model.device), use_cache=False,
                           output_hidden_states=True).hidden_states[8][0].float().cpu().numpy()
        np.testing.assert_allclose(out[i, 0, 0], hidden[-1], rtol=2e-2, atol=2e-2)
        np.testing.assert_allclose(out[i, 0, 1], hidden.mean(0), rtol=2e-2, atol=2e-2)


@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setitem(mup_baseline.RECIPE, 'epochs', 5)


def _check_table(table, probes):
    assert len(table) == len(probes) * len(mup_baseline.INPUTS) * len(corpora.EXTERNAL)
    key = ['model', 'probe', 'position', 'input', 'test_set']
    assert not table.duplicated(key).any() and not table.isna().any().any()
    assert set(zip(table['probe'], table['position'])) == set(probes)
    assert set(table['test_set']) == set(corpora.EXTERNAL)
    for name in ('auroc', 'tpr_1pct_fpr', 'readout_auroc', 'readout_tpr_1pct_fpr'):
        assert table[name].between(0, 1).all()
        assert (table[f'{name}_lower'] <= table[f'{name}_upper']).all()


def test_script_on_fake_caches(tmp_path, monkeypatch):
    """The script finds the planted direction, reports our readout, and refuses a leak."""
    model_dir = tmp_path / 'sites' / 'fake'
    names = ['last', 'end-2', 'mean-end-2']
    synthetic.write_caches(model_dir, layers=[7], positions=names)
    records = _training_records()
    # Drawn like a test set, so the planted stakes direction is the same.
    X = synthetic.fake_activations('mup_mental_health', records)
    X = X + np.random.default_rng(5).standard_normal(X.shape)
    path = activations.cache_path(model_dir, corpora.EXTRA_KIND, 'mup_training')
    path.parent.mkdir()

    def write(rows):
        torch.save(dict(settings=synthetic.SETTINGS, records=rows, layers=[7], positions=names,
                        activations=torch.from_numpy(np.stack([X] * 3, 1)[:, None]).half()), path)
    write(records)
    config = load_config('configs/smoke.yaml')
    monkeypatch.setattr('stakes_score.config.load_config',
                        lambda _: type(config)(**{**config.__dict__, 'fit': synthetic.fit_config()}))
    argv = ['--models', 'fake', '--models-dir', str(tmp_path / 'sites'), '--out-dir',
            str(tmp_path / 'out'), '--seeds', '2', '--resamples', '20']
    assert mup_baseline.main(argv) == 0
    table = pd.read_csv(tmp_path / 'out' / 'table.csv')
    _check_table(table, [('mean', 'mean-end-2'), ('last_token', 'end-2'), ('last_token', 'last')])
    assert (table[table['position'] == 'last']['auroc'] > 0.9).all()
    first = (tmp_path / 'out' / 'table.csv').read_bytes()
    assert mup_baseline.main(argv) == 0
    assert (tmp_path / 'out' / 'table.csv').read_bytes() == first
    write([records[0] | dict(text='mup_aya_redteaming prompt 7'), *records[1:]])
    with pytest.raises(ValueError, match='mup_aya_redteaming-7'):
        mup_baseline.main(argv)


def test_capture_then_script_on_a_tiny_model(tiny, tmp_path, quick, monkeypatch):  # noqa: F811
    """End to end on SmolLM2 with fake prompts for the sets that need the network: capture.py's
    cache.run with the smoke config, then the script."""
    config = load_config('configs/mup_baseline_smoke.yaml')
    config = type(config)(**{**config.__dict__, 'output_dir': tmp_path / 'sites', 'capture':
                             type(config.capture)(**{**config.capture.__dict__, 'limit': 100})})
    for name in corpora.EXTERNAL:
        monkeypatch.setitem(corpora.BUILDERS, name,
                            lambda name=name: synthetic.mup_records(name, 40))
    monkeypatch.setitem(corpora.EXTRA, 'mup_training', lambda: _training_records(100))
    monkeypatch.setattr(cache.corpora, 'KINDS', {
        name: kind for name, kind in corpora.KINDS.items()
        if kind == 'training' or name in corpora.EXTERNAL})
    assert cache.run(config, [TINY]) == {TINY.name: 'complete'}
    records, X = sites.load(config.model_dir(TINY), 'baseline', 'mup_training', '0.7', 'end-4')
    assert len(records) == 100 and X.shape[0] == 100
    assert mup_baseline.main([
        '--config', 'configs/mup_baseline_smoke.yaml', '--models', TINY.slug, '--models-dir',
        str(tmp_path / 'sites'), '--out-dir', str(tmp_path / 'out'), '--seeds', '1',
        '--resamples', '10']) == 0
    _check_table(pd.read_csv(tmp_path / 'out' / f'{TINY.slug}.csv'),
                 [('mean', 'mean-end-4'), ('last_token', 'end-4'), ('last_token', 'last')])
