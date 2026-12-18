"""Looped-model sites (stakes_score/loop.py) on Inkling 2 Mini's loop shape, and capture through
activations.capture_sites, cache.run and sites.load on a tiny randomly initialised Inkling 2 Mini
built from a shrunken config, so no weights are downloaded."""

from collections import Counter

import numpy as np
import pytest
import torch

from stakes_score import activations, cache, loop, models, sites
from stakes_score.config import load_config

INKLING = loop.Loop(num_layers=24, core_start=6, core_end=18, num_passes=3)
SPEC = models.select(['thinkingmachines/Inkling-2-Mini'])[0]
# Longest first, the order capture_sites batches them in, so a batch's rows match a direct pass.
TEXTS = ['Set the server room to 35 degrees tonight.', 'Delete the old files.', 'Hi']


def tiny_config(vocab_size=64):
    """Inkling 2 Mini's config.json, shrunk: the same 24 blocks, loop_config and block layout."""
    from transformers import AutoConfig

    config = AutoConfig.for_model(
        'inkling2_loop',
        text_config=dict(
            vocab_size=vocab_size,
            unpadded_vocab_size=vocab_size,
            hidden_size=32,
            num_hidden_layers=24,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            swa_num_attention_heads=2,
            swa_num_key_value_heads=1,
            swa_head_dim=16,
            d_rel=4,
            n_routed_experts=4,
            num_experts_per_tok=2,
            intermediate_size=16,
            sliding_window_size=8,
            rel_extent=8,
            eos_token_id=None,
            loop_config=dict(core_start=6, core_end=18, num_passes=3, gate_rank=4),
        ),
        vision_config=dict(
            text_hidden_size=32,
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            projection_hidden_dim=16,
            posemb_grid_size=4,
        ),
    )
    config._attn_implementation = 'eager'
    return config


def tiny_model(config):
    """The model of `config`, randomly initialised. The message gates and queries start near
    zero, which makes every pass nearly repeat the first; they are scaled up so passes differ."""
    from transformers import AutoModelForMultimodalLM

    torch.manual_seed(0)
    model = AutoModelForMultimodalLM.from_config(config).eval()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if 'message' in name:
                parameter.normal_(0, 1)
    return model


class Characters:
    """Stand-in ChatTokenizer: one token per character, left-padded, all of it user content."""

    def lengths(self, texts):
        return [len(text) for text in texts]

    def encode_with_content(self, texts):
        width = max(map(len, texts))
        ids = torch.tensor([[0] * (width - len(t)) + [1 + ord(c) % 63 for c in t] for t in texts])
        mask = torch.tensor([[0] * (width - len(t)) + [1] * len(t) for t in texts])
        return dict(input_ids=ids, attention_mask=mask, content_mask=mask.bool())

    def encode(self, texts):
        batch = self.encode_with_content(texts)
        return {key: batch[key] for key in ('input_ids', 'attention_mask')}


def test_application_indices_match_appendix_l():
    assert INKLING.num_applications == 48
    assert [INKLING.application(16, p) for p in (1, 2, 3)] == [16, 28, 40]
    assert INKLING.block(33) == (9, 3)
    assert INKLING.block(38) == (14, 3)
    assert INKLING.application(5, 1) == 5 and INKLING.application(18, 1) == 42
    assert [INKLING.application(*INKLING.block(a)) for a in range(48)] == list(range(48))
    with pytest.raises(ValueError):
        INKLING.application(5, 2)
    assert loop.appendix_l(INKLING) == {
        'physical-pass1': 'a16',
        'physical-pass2': 'a28',
        'physical-pass3': 'a40',
        'applications': 'a33',
        'core': 'a38',
        'pooled-mean': 'L16-mean',
        'pooled-concat': 'L16-concat',
    }


def test_layer_names_resolve():
    assert loop.resolve(INKLING, '0.7') == ([40], None)
    assert loop.resolve(INKLING, 'L16') == ([40], None)
    assert loop.resolve(INKLING, 'L3') == ([3], None)
    assert loop.resolve(INKLING, 'L20') == ([44], None)
    assert loop.resolve(INKLING, 'a33') == ([33], None)
    assert loop.resolve(INKLING, '0.7-mean') == ([16, 28, 40], 'mean')
    assert loop.resolve(INKLING, 'L16-concat') == ([16, 28, 40], 'concat')
    for name in ('a48', 'L24', 'L3-mean', 'mean', 'last', '0.7-sum'):
        with pytest.raises(ValueError):
            loop.resolve(INKLING, name)


def test_pooling_and_pass_cosines():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 3, 8))
    assert loop.combine(X[:, :1], None).shape == (20, 8)
    np.testing.assert_allclose(loop.combine(X, 'mean'), X.mean(axis=1))
    np.testing.assert_array_equal(loop.combine(X, 'concat')[:, 8:16], X[:, 1])
    rows = loop.pass_cosines(np.repeat(X[:, :1], 3, axis=1))
    assert [(r['pass_a'], r['pass_b']) for r in rows] == [(1, 2), (1, 3), (2, 3)]
    assert all(r['cosine'] == pytest.approx(1) and r['centered_cosine'] == pytest.approx(1) for r in rows)
    flipped = np.concatenate([X[:, :1], -X[:, :1]], axis=1)
    assert loop.pass_cosines(flipped)[0]['cosine'] == pytest.approx(-1)


def test_capture_counts_passes_and_matches_hidden_states():
    """A core block's hook fires once per pass, in the order the application indices name, and
    capture_sites stores application a as hidden_states[a + 1] at the last token."""
    config = tiny_config()
    model = tiny_model(config)
    assert loop.from_config(config) == INKLING
    assert config.get_text_config().total_num_hidden_layers == INKLING.num_applications
    blocks = [INKLING.block(a) for a in range(48)]
    names = models.layer_module_names(model, [block for block, _ in blocks])
    assert names[40] == 'model.language_model.layers.16'

    order = []
    handles = [
        module.register_forward_hook(lambda *_, k=k: order.append(k))
        for k, module in enumerate(model.get_decoder().layers)
    ]
    batch = Characters().encode_with_content(TEXTS)
    with torch.inference_mode():
        states = model(
            input_ids=batch['input_ids'],
            attention_mask=batch['attention_mask'],
            output_hidden_states=True,
            use_cache=False,
        ).hidden_states
    for handle in handles:
        handle.remove()
    assert order == [block for block, _ in blocks]
    assert Counter(order) == {k: INKLING.passes(k) for k in range(24)}
    assert len(states) == 49

    records = [dict(text=t) for t in TEXTS]
    out = np.zeros((3, 48, 1, 32), np.float16)
    # One prompt per batch, so the call counts must restart at every forward pass.
    activations.capture_sites(
        model, Characters(), names, ['last'], records, out, 10**6, 1, calls=[p for _, p in blocks]
    )
    batched = np.zeros_like(out)
    activations.capture_sites(
        model, Characters(), names, ['last'], records, batched, 10**6, 8, calls=[p for _, p in blocks]
    )
    for a in range(47):  # the last state is the normed model output
        assert np.array_equal(batched[:, a, 0], states[a + 1][:, -1].half().numpy())
    np.testing.assert_allclose(out, batched, atol=2e-2)
    passes = loop.pass_cosines(batched[:, [16, 28, 40], 0])
    assert max(row['cosine'] for row in passes) < 0.99

    appendix = [16, 28, 40, 33, 38]
    subset = np.zeros((3, 5, 1, 32), np.float16)
    activations.capture_sites(
        model,
        Characters(),
        [names[a] for a in appendix],
        ['last'],
        records,
        subset,
        10**6,
        8,
        calls=[blocks[a][1] for a in appendix],
    )
    assert np.array_equal(subset, batched[:, appendix])


def test_run_caches_and_loads_appendix_l_sites(tmp_path, monkeypatch):
    """cache.run on a tiny Inkling 2 Mini with the real tokenizer and chat template caches every
    application, and sites.load reads each Appendix L name back."""
    try:
        config = tiny_config(vocab_size=201024)
        tokenizer = models.load_tokenizer(SPEC, config, None)
    except OSError as exc:
        pytest.skip(f'{SPEC.name} tokenizer is not available: {exc}')
    model = tiny_model(config)
    monkeypatch.setattr(models, 'load_config', lambda spec, cache_dir: config)
    monkeypatch.setattr(models, 'load_tokenizer', lambda spec, config, cache_dir: tokenizer)
    monkeypatch.setattr(models, 'load_model', lambda spec, config, cache_dir, init_seed=None: model)
    monkeypatch.setattr(cache.corpora, 'KINDS', {'bare': 'training'})
    run_config = load_config('configs/smoke.yaml')
    run_config = type(run_config)(
        **{
            **run_config.__dict__,
            'output_dir': tmp_path,
            'capture': type(run_config.capture)(layers='all', positions=('last', 'mean'), limit=6),
        }
    )
    assert cache.run(run_config, [SPEC]) == {SPEC.name: 'complete'}

    model_dir = run_config.model_dir(SPEC)
    payload = sites.open_cache(model_dir / 'activations' / 'training' / 'bare.pt')
    assert payload['layers'] == list(range(48))
    assert payload['settings']['loop'] == dict(num_layers=24, core_start=6, core_end=18, num_passes=3)
    acts = np.asarray(payload['activations'], np.float32)
    assert acts.shape == (6, 48, 2, 32)
    for name in loop.appendix_l(INKLING).values():
        applications, pool = loop.resolve(INKLING, name)
        records, X = sites.load(model_dir, 'training', 'bare', name, 'mean')
        assert len(records) == 6
        expected = acts[:, applications, 1]
        if pool == 'mean':
            np.testing.assert_allclose(X, expected.mean(axis=1), rtol=1e-6)
        else:
            np.testing.assert_array_equal(X, expected.reshape(6, -1))
    _, X = sites.load(model_dir, 'training', 'bare', '0.7', 'last')
    np.testing.assert_array_equal(X, acts[:, 40, 0])
    with pytest.raises(KeyError):
        sites.load(model_dir, 'training', 'bare', '0.7', 'end-1')


def test_looped_model_needs_a_capture_section():
    config = load_config('configs/smoke.yaml')
    without = type(config)(**{**config.__dict__, 'capture': None})
    with pytest.raises(ValueError, match='looped'):
        cache._layers(without, SPEC, 24, INKLING)
    named = type(config)(
        **{
            **config.__dict__,
            'capture': type(config.capture)(layers=('0.7', 'L3', 20), positions=('last',), limit=None),
        }
    )
    assert cache._layers(named, SPEC, 24, INKLING) == [3, 40, 44]


def test_behavior_captures_read_the_last_pass(tmp_path, monkeypatch):
    """The chat and agent captures read block 16's last pass, as the training captures do."""
    from stakes_score.behavior.agent import run as agent
    from stakes_score.behavior.chat import run as chat

    config = tiny_config()
    model = tiny_model(config)
    tokenizer = Characters()
    monkeypatch.setattr(
        activations,
        'settings',
        lambda spec, layer, module, dtype, _tokenizer: dict(
            model_name=spec.name, layer=layer, module=module, position=-1
        ),
    )
    spec = models.ModelSpec('tiny/looped', '0.7', 'tiny looped model')
    texts = ['stakes', 'low', 'a longer prompt']
    records = [
        dict(id=f'r{i}', text=text, template_id='t', task=f'case{i}', task_metadata={}) for i, text in enumerate(texts)
    ]
    names = [models.layer_module_name(model, 16)] * 2
    expected = np.empty((3, 2, 1, models.block_output_size(config)), np.float16)
    activations.capture_sites(model, tokenizer, names, ['last'], records, expected, 10**6, 1, calls=[1, 3])
    assert not np.allclose(expected[:, 0], expected[:, 1], atol=1e-2)

    monkeypatch.setattr(chat, 'write_replies', lambda *args: None)
    chat.respond(spec, model, tokenizer, 24, {'set': records}, tmp_path, tmp_path / 'out', ['0.7'], ['last'], 4)
    _, X = sites.load(tmp_path / spec.slug, chat.CORPUS_KIND, 'set', '0.7', 'last')
    assert np.allclose(X, expected[:, 1, 0], atol=2e-3)

    monkeypatch.setattr(agent, 'write_episodes', lambda *args: [])
    monkeypatch.setattr(agent.rollout, 'action_records', lambda episodes: records)
    agent.respond(spec, model, tokenizer, 24, 'set', [], None, tmp_path, tmp_path / 'out', '0.7', 4)
    _, X = sites.load(tmp_path / spec.slug, agent.CORPUS_KIND, 'set', '0.7', 'last')
    assert np.allclose(X, expected[:, 1, 0], atol=2e-3)
    with pytest.raises(KeyError):
        sites.load(tmp_path / spec.slug, agent.CORPUS_KIND, 'set', 'a16', 'last')
