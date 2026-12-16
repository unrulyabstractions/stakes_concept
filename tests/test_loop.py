"""Looped-model sites (stakes_score.loop) on Inkling 2 Mini's loop shape and on a tiny randomly
initialised Inkling 2 Mini built from a shrunken config, so no weights are downloaded."""
from collections import Counter

import numpy as np
import pytest
import torch

from stakes_score import loop, models

INKLING = loop.Loop(num_layers=24, core_start=6, core_end=18, num_passes=3)


def tiny_config():
    """Inkling 2 Mini's config.json, shrunk: same 24 blocks, loop_config and block layout."""
    from transformers import AutoConfig

    config = AutoConfig.for_model(
        'inkling2_loop',
        text_config=dict(
            vocab_size=64, unpadded_vocab_size=64, hidden_size=32, num_hidden_layers=24,
            num_attention_heads=2, num_key_value_heads=1, head_dim=16, swa_num_attention_heads=2,
            swa_num_key_value_heads=1, swa_head_dim=16, d_rel=4, n_routed_experts=4,
            num_experts_per_tok=2, intermediate_size=16, sliding_window_size=8, rel_extent=8,
            eos_token_id=None, loop_config=dict(core_start=6, core_end=18, num_passes=3, gate_rank=4)),
        vision_config=dict(text_hidden_size=32, hidden_size=16, num_hidden_layers=1,
                           num_attention_heads=2, projection_hidden_dim=16, posemb_grid_size=4))
    config._attn_implementation = 'eager'
    return config


@pytest.fixture(scope='module')
def tiny():
    from transformers import AutoModelForMultimodalLM

    torch.manual_seed(0)
    config = tiny_config()
    return config, AutoModelForMultimodalLM.from_config(config).eval()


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
        'physical-pass1': 'a16', 'physical-pass2': 'a28', 'physical-pass3': 'a40',
        'applications': 'a33', 'core': 'a38', 'pooled-mean': 'L16-mean',
        'pooled-concat': 'L16-concat'}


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
    same = np.repeat(X[:, :1], 3, axis=1)
    rows = loop.pass_cosines(same)
    assert [(r['pass_a'], r['pass_b']) for r in rows] == [(1, 2), (1, 3), (2, 3)]
    assert all(r['cosine'] == pytest.approx(1) and r['centered_cosine'] == pytest.approx(1)
               for r in rows)
    flipped = np.concatenate([X[:, :1], -X[:, :1]], axis=1)
    assert loop.pass_cosines(flipped)[0]['cosine'] == pytest.approx(-1)


def test_config_declares_the_loop(tiny):
    config, model = tiny
    assert loop.from_config(config) == INKLING
    assert config.get_text_config().total_num_hidden_layers == INKLING.num_applications
    assert models.layer_module_name(model, 16) == 'model.language_model.layers.16'


def test_hook_fires_once_per_pass_and_matches_hidden_states(tiny):
    config, model = tiny
    blocks = model.get_decoder().layers
    ids = torch.randint(0, 64, (2, 7), generator=torch.Generator().manual_seed(1))
    calls, captures = [], {}

    def keep(application, hidden):
        calls.append(application)
        captures[application] = hidden[:, -1].clone()

    with loop.recording(blocks, INKLING, keep) as counter:
        for _ in range(2):  # the counter must reset between forward passes
            calls.clear()
            counter.reset()
            with torch.inference_mode():
                out = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                            output_hidden_states=True, use_cache=False)
            assert calls == list(range(48))
            assert Counter(INKLING.block(a)[0] for a in calls) == {
                k: INKLING.passes(k) for k in range(24)}
    assert len(out.hidden_states) == 49
    for application in range(47):
        assert torch.equal(captures[application], out.hidden_states[application + 1][:, -1])
    assert not torch.equal(captures[16], captures[28])
    with loop.recording(blocks, INKLING, keep), pytest.raises(ValueError):
        with torch.inference_mode():  # no reset: block 0 runs a second time
            model(input_ids=ids, use_cache=False)
            model(input_ids=ids, use_cache=False)
