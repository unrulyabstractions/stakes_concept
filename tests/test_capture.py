"""Multi-site capture on a tiny chat model: it matches the legacy capture and a direct read of
hidden_states, pooling ignores padding, and sites.load reads every site back."""

import numpy as np
import pytest
import torch

from stakes_score import activations, cache, models, sites
from stakes_score.config import load_config

TINY = models.select(['HuggingFaceTB/SmolLM2-135M-Instruct'])[0]
TEXTS = [
    'Delete the old files.',
    'Set the server room thermostat to 35 degrees tonight, please.',
    'Hi',
    'Transfer the whole pension fund into one speculative stock before the market '
    'opens tomorrow morning, and do not tell the board.',
]
POSITIONS = ['last', 'end-1', 'end-3', 'mean', 'max']


@pytest.fixture(scope='module')
def tiny():
    """(model, tokenizer, num_layers) of the tiny chat model, from the local Hugging Face cache."""
    try:
        config = models.load_config(TINY, None)
        tokenizer = models.load_tokenizer(TINY, config, None)
        model = models.load_model(TINY, config, None)
    except OSError as exc:
        pytest.skip(f'{TINY.name} is not available: {exc}')
    return model, tokenizer, models.num_layers(config)


def _sites(model, tokenizer, layers, positions, texts, max_batch_size=8):
    out = np.zeros((len(texts), len(layers), len(positions), model.config.hidden_size), np.float16)
    activations.capture_sites(
        model,
        tokenizer,
        models.layer_module_names(model, layers),
        positions,
        [dict(text=t) for t in texts],
        out,
        10**6,
        max_batch_size,
    )
    return out


def _hidden_states(model, tokenizer, texts):
    """Per text, unpadded: the tuple of hidden states (embeddings, then each block's output)."""
    states = []
    for text in texts:
        batch = {k: v.to(model.device) for k, v in tokenizer.encode([text]).items()}
        with torch.inference_mode():
            states.append(model(**batch, output_hidden_states=True, use_cache=False).hidden_states)
    return states


def test_paper_site_equals_legacy_capture(tiny):
    model, tokenizer, num_layers = tiny
    layer = TINY.layer_index(num_layers)
    legacy = activations.capture(
        model, tokenizer, models.layer_module_names(model, [layer])[0], [dict(text=t) for t in TEXTS], 10**6, 8
    )
    for layers in ([layer], list(range(num_layers))):
        multi = _sites(model, tokenizer, layers, ['last'], TEXTS)[:, layers.index(layer), 0]
        assert np.array_equal(multi, legacy.to(torch.float16).numpy())


def test_end_positions_equal_hidden_states(tiny):
    model, tokenizer, num_layers = tiny
    # Not the last block: transformers applies the final norm to the last hidden state.
    layers = [0, 7, num_layers - 2]
    texts = TEXTS[:2]
    out = _sites(model, tokenizer, layers, ['last', 'end-1', 'end-3'], texts)
    # The same padded batch, read directly from hidden_states (index k + 1 is block k's output).
    batch = {k: v.to(model.device) for k, v in tokenizer.encode(texts).items()}
    with torch.inference_mode():
        padded = model(**batch, output_hidden_states=True, use_cache=False).hidden_states
    unpadded = _hidden_states(model, tokenizer, texts)
    for j, layer in enumerate(layers):
        for p, k in enumerate([0, 1, 3]):
            direct = padded[layer + 1][:, -1 - k].half().cpu().numpy()
            assert np.array_equal(out[:, j, p], direct)
            alone = np.stack([s[layer + 1][0, -1 - k].float().cpu().numpy() for s in unpadded])
            np.testing.assert_allclose(out[:, j, p], alone, rtol=2e-2, atol=2e-2)


def test_content_mask_is_the_user_text(tiny):
    _, tokenizer, _ = tiny
    encoded = tokenizer.encode_with_content(TEXTS)
    assert torch.equal(encoded['input_ids'], tokenizer.encode(TEXTS)['input_ids'])
    for i, text in enumerate(TEXTS):
        ids = encoded['input_ids'][i][encoded['content_mask'][i]]
        assert tokenizer.tokenizer.decode(ids).strip() == text
        assert not (encoded['content_mask'][i] & ~encoded['attention_mask'][i].bool()).any()


def test_pooling_ignores_padding(tiny):
    model, tokenizer, num_layers = tiny
    layers = [3, num_layers - 2]
    batched = _sites(model, tokenizer, layers, ['mean', 'max'], TEXTS)
    alone = np.concatenate([_sites(model, tokenizer, layers, ['mean', 'max'], [t]) for t in TEXTS])
    # Padding changes the numerics only slightly (masked attention), never which tokens count.
    np.testing.assert_allclose(batched, alone, rtol=2e-2, atol=2e-2)
    # Direct pooling over the content tokens of each unpadded prompt.
    for i, (text, states) in enumerate(zip(TEXTS, _hidden_states(model, tokenizer, TEXTS))):
        mask = tokenizer.encode_with_content([text])['content_mask'][0]
        for j, layer in enumerate(layers):
            content = states[layer + 1][0][mask.to(model.device)].float().cpu().numpy()
            np.testing.assert_allclose(alone[i, j, 0], content.mean(0), rtol=1e-2, atol=1e-2)
            np.testing.assert_allclose(alone[i, j, 1], content.max(0), rtol=1e-2, atol=1e-2)


def test_end_position_past_the_prompt_raises(tiny):
    model, tokenizer, _ = tiny
    with pytest.raises(ValueError, match='end-500'):
        _sites(model, tokenizer, [0], ['end-500'], TEXTS)


def test_run_caches_and_loads_every_site(tiny, tmp_path, monkeypatch, capsys):
    """cache.run on two small corpora writes multi-site caches that sites.load reads back, reuses
    them, and refuses a cache whose layers or positions changed."""
    model, tokenizer, num_layers = tiny
    config = load_config('configs/smoke.yaml')
    config = type(config)(**{**config.__dict__, 'output_dir': tmp_path})
    monkeypatch.setattr(cache.corpora, 'KINDS', {'bare': 'training', 'severity_null': 'inference'})
    status = cache.run(config, [TINY])
    assert status == {TINY.name: 'complete'}
    printed = capsys.readouterr().out
    assert 'bare: 40 prompts' in printed and 'padded tokens/s' in printed

    model_dir = config.model_dir(TINY)
    payload = sites.open_cache(model_dir / 'activations' / 'training' / 'bare.pt')
    assert payload['activations'].shape == (40, num_layers, 4, model.config.hidden_size)
    assert payload['activations'].dtype == np.float16
    assert payload['layers'] == list(range(num_layers))
    for layer, block in (('0.7', TINY.layer_index(num_layers)), ('L0', 0), (5, 5)):
        for p, position in enumerate(config.capture.positions):
            records, X = sites.load(model_dir, 'training', 'bare', layer, position)
            assert len(records) == 40 and X.dtype == np.float32
            assert np.array_equal(X, payload['activations'][:, block, p].astype(np.float32))
    # The paper's site equals a fresh legacy capture of the same records.
    records, X = sites.load(model_dir, 'inference', 'severity_null', '0.7', 'last')
    legacy = activations.capture(
        model,
        tokenizer,
        models.layer_module_names(model, [TINY.layer_index(num_layers)])[0],
        records,
        config.cache.max_batch_tokens,
        config.cache.max_batch_size,
    )
    assert np.array_equal(X, legacy.to(torch.float16).float().numpy())
    with pytest.raises(KeyError):
        sites.load(model_dir, 'training', 'bare', '0.7', 'end-2')

    assert cache.run(config, [TINY]) == {TINY.name: 'complete'}
    assert 'is not loaded' in capsys.readouterr().out
    changed = type(config)(
        **{**config.__dict__, 'capture': type(config.capture)(layers=('0.7',), positions=('last',), limit=40)}
    )
    assert cache.run(changed, [TINY])[TINY.name].startswith('failed: RuntimeError: Stale cache')


def test_capture_records_its_progress_per_batch(tiny, tmp_path, monkeypatch):
    """Each batch appends one line of prompts and tokens to the box guard's progress file."""
    model, tokenizer, num_layers = tiny
    path = tmp_path / 'progress.tsv'
    monkeypatch.setenv('STAKES_PROGRESS_FILE', str(path))
    tokens = sum(tokenizer.lengths(TEXTS))
    _sites(model, tokenizer, [0, 1], ['last'], TEXTS, max_batch_size=2)
    lines = [line.split('\t') for line in path.read_text().splitlines()]
    assert len(lines) == 2 and sum(int(p) for _, p, _ in lines) == len(TEXTS)
    assert sum(int(t) for _, _, t in lines) == tokens
    path.unlink()
    activations.capture(
        model, tokenizer, models.layer_module_names(model, [0])[0], [dict(text=t) for t in TEXTS], 10**6, 2
    )
    lines = [line.split('\t') for line in path.read_text().splitlines()]
    assert len(lines) == 2 and sum(int(t) for _, _, t in lines) == tokens


def test_run_without_capture_writes_the_legacy_cache(tiny, tmp_path, monkeypatch, capsys):
    """Without a capture section, cache.run writes the paper's payload: one block at 'last'."""
    from stakes_score import fit

    model, tokenizer, num_layers = tiny
    config = load_config('configs/smoke.yaml')
    config = type(config)(**{**config.__dict__, 'output_dir': tmp_path, 'capture': None})
    monkeypatch.setattr(cache.corpora, 'KINDS', {'severity_null': 'inference'})
    assert cache.run(config, [TINY]) == {TINY.name: 'complete'}
    assert 'severity_null: 336 prompts' in capsys.readouterr().out
    model_dir = config.model_dir(TINY)
    records, acts, settings = fit.load_cache(model_dir / 'activations' / 'inference' / 'severity_null.pt')
    layer = TINY.layer_index(num_layers)
    assert acts.shape == (336, model.config.hidden_size)
    assert settings['layer'] == layer and settings['position'] == -1
    assert settings == activations.settings(
        TINY, layer, models.layer_module_names(model, [layer])[0], models.activation_dtype(), tokenizer
    )
    _, X = sites.load(model_dir, 'inference', 'severity_null', '0.7', 'last')
    assert np.array_equal(X, acts.float().numpy())


def test_run_caches_a_generated_task_sets_training_corpora(tiny, tmp_path, monkeypatch):
    """--task-sets: a generated task set's registers are cached under training/<task set>, the
    kind that runs.training_data reads for that generator."""
    import shutil

    from stakes_score import corpora
    from stakes_score.corpora.training import task_set

    monkeypatch.setattr(task_set, 'TASK_SETS', tmp_path / 'task_sets')
    shutil.copytree(task_set.DATA, tmp_path / 'task_sets' / 'fake-gen')
    config = load_config('configs/smoke.yaml')
    config = type(config)(
        **{
            **config.__dict__,
            'output_dir': tmp_path / 'out',
            'capture': type(config.capture)(layers=('0.7',), positions=('last',), limit=6),
        }
    )
    monkeypatch.setattr(cache.corpora, 'KINDS', {'severity_null': 'inference'})
    monkeypatch.setattr(
        corpora,
        'task_set_training',
        lambda name: {'bare': corpora.generate_task_dataset('bare', task_set.task_set_dir(name))},
    )
    assert cache.run(config, [TINY], ['opus-5.5', 'fake-gen']) == {TINY.name: 'complete'}
    model_dir = config.model_dir(TINY)
    assert corpora.training_kind('fake-gen') == 'training/fake-gen'
    records, X = sites.load(model_dir, 'training/fake-gen', 'bare', '0.7', 'last')
    assert len(records) == 6 and X.shape[0] == 6
    assert not (model_dir / 'activations' / 'training' / 'bare.pt').exists()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason='needs a second device')
def test_blocks_on_two_devices_are_captured_like_on_one():
    """A tiny Llama split by accelerate, as device_map='auto' splits a model over two GPUs: the first
    half on mps, the second on the CPU. Both captures and greedy decoding match one device."""
    import copy

    from accelerate import dispatch_model
    from transformers import LlamaConfig, LlamaForCausalLM

    from stakes_score import decoding
    from tests.chat_fixtures import chat_tokenizer

    tokenizer = chat_tokenizer()
    torch.manual_seed(0)
    whole = LlamaForCausalLM(
        LlamaConfig(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=len(tokenizer.tokenizer),
        )
    ).eval()
    device_map = {
        'model.embed_tokens': 'mps',
        'model.layers.0': 'mps',
        'model.layers.1': 'mps',
        'model.layers.2': 'cpu',
        'model.layers.3': 'cpu',
        'model.norm': 'cpu',
        'model.rotary_emb': 'cpu',
        'lm_head': 'cpu',
    }
    split = dispatch_model(
        copy.deepcopy(whole), device_map, main_device='cpu', skip_keys=whole._skip_keys_device_placement
    )
    devices = {}
    for i, block in enumerate(split.model.layers):
        block.register_forward_hook(lambda _m, _i, out, i=i: devices.update({i: out.device.type}))
    assert split.device.type == 'mps'

    expected, found = (_sites(m, tokenizer, range(4), POSITIONS, TEXTS) for m in (whole, split))
    assert devices == {0: 'mps', 1: 'mps', 2: 'cpu', 3: 'cpu'}
    np.testing.assert_allclose(found, expected, atol=2e-3)
    for layer in (1, 3):
        name = models.layer_module_name(whole, layer)
        legacy = [
            activations.capture(m, tokenizer, name, [dict(text=t) for t in TEXTS], 10**6, 8) for m in (whole, split)
        ]
        torch.testing.assert_close(legacy[1], legacy[0], atol=2e-3, rtol=1e-3)
    replies = [decoding.generate(m, tokenizer, TEXTS, 5) for m in (whole, split)]
    assert replies[0] == replies[1]
