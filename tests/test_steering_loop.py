"""Steering a looped model (loop.py), on the CPU: a tiny random Inkling 2 loop model whose core blocks 2-3
run three times per forward pass. A push and its reading act at the one block call the probe was fitted at,
and a model that does not loop is hooked as before."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from stakes_score import loop, sites
from stakes_score.behavior.chat import steer_probe, steering
from stakes_score.behavior.evals import common, plan
from tests.test_steering import HIDDEN, tiny_model

VOCAB = 64
LOOP = loop.Loop(num_layers=6, core_start=2, core_end=4, num_passes=3)  # 10 block calls a0..a9
SITE = loop.Call(block=2, call=3, application=6)  # '0.4': block floor(2.4) = 2 on its last pass


def tiny_looped():
    from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM

    config = Inkling2LoopTextConfig(
        vocab_size=VOCAB,
        unpadded_vocab_size=VOCAB,
        hidden_size=HIDDEN,
        num_hidden_layers=LOOP.num_layers,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        swa_num_attention_heads=2,
        swa_num_key_value_heads=1,
        swa_head_dim=16,
        sliding_window_size=8,
        d_rel=4,
        rel_extent=16,
        moe_intermediate_size=16,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_layers_per_attn_res_block=2,
        loop_layer_index_start=LOOP.core_start,
        loop_layer_index_end=LOOP.core_end,
        loop_num_passes=LOOP.num_passes,
        loop_gate_rank=4,
        eos_token_id=1,
        pad_token_id=0,
    )
    config._attn_implementation = 'eager'  # as models.ModelSpec loads Inkling 2 Mini
    torch.manual_seed(0)
    return Inkling2LoopForCausalLM(config).eval()


@pytest.fixture(scope='module')
def looped():
    return tiny_looped()


IDS = torch.tensor([[5, 9, 14, 3, 22, 7], [11, 4, 30, 2, 8, 19]])


def some_push(scale=3.0):
    return scale * np.random.default_rng(0).standard_normal(HIDDEN).astype(np.float32)


def applications(model, ids=IDS):
    """[(block, output)] of every block call of one forward pass, in call order, and the final hidden state."""
    seen = []
    handles = [
        block.register_forward_hook(lambda _m, _i, out, k=k: seen.append((k, out.detach().clone())))
        for k, block in enumerate(model.get_decoder().layers)
    ]
    try:
        with torch.inference_mode():
            final = model.get_decoder()(input_ids=ids, use_cache=False).last_hidden_state
    finally:
        for handle in handles:
            handle.remove()
    return seen, final


class Tokenizer:
    """The one method last_outputs uses."""

    def encode(self, texts):
        return dict(input_ids=IDS[: len(texts)], attention_mask=torch.ones_like(IDS[: len(texts)]))


def test_the_tiny_model_calls_its_blocks_in_application_order(looped):
    assert loop.from_config(looped.config) == LOOP
    seen, _ = applications(looped)
    assert [block for block, _ in seen] == [LOOP.block(a)[0] for a in range(LOOP.num_applications)]


def test_block_site_is_the_application_the_probe_reads():
    from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig

    tiny = SimpleNamespace(get_text_config=lambda: SimpleNamespace(**vars(LOOP_CONFIG)))
    assert steering.block_site(tiny, '0.4') == SITE
    assert steering.block_site(tiny, 'a4') == loop.Call(2, 2, 4)
    assert steering.block_site(tiny, 'L4') == loop.Call(4, 1, 8)  # a coda block runs once
    with pytest.raises(ValueError, match='pools'):
        steering.block_site(tiny, 'L2-mean')
    # Inkling 2 Mini's own layout and the paper's layer: block 16 on its third pass, as its training cache holds
    assert steering.block_site(Inkling2LoopTextConfig(), '0.7') == loop.Call(16, 3, 40)


LOOP_CONFIG = SimpleNamespace(
    num_hidden_layers=LOOP.num_layers,
    loop_layer_index_start=LOOP.core_start,
    loop_layer_index_end=LOOP.core_end,
    loop_num_passes=LOOP.num_passes,
)


def test_a_model_that_does_not_loop_gets_the_block_index_as_before():
    model = tiny_model('qwen3', VOCAB)
    for name in ('0.7', 'L2', '0.25'):
        site = steering.block_site(model.config, name)
        assert type(site) is int and site == sites.layer_index(name, 4)


def test_the_push_acts_at_exactly_one_block_call(looped):
    added = some_push()
    plain, plain_final = applications(looped)
    with steering.push(looped, SITE, added):
        moved, moved_final = applications(looped)
    for a, ((_, before), (_, after)) in enumerate(zip(plain, moved)):
        if a < SITE.application:  # every call before the pushed one, the same block's first two passes included
            assert torch.equal(before, after), a
        elif a == SITE.application:  # the pushed call: changed by exactly the vector, at every position
            torch.testing.assert_close(after, before + torch.tensor(added), rtol=0, atol=1e-5)
    later = [a for a in range(SITE.application + 1, LOOP.num_applications) if not torch.equal(plain[a][1], moved[a][1])]
    assert later == list(range(SITE.application + 1, LOOP.num_applications))  # the calls after it see the push
    assert not torch.allclose(plain_final, moved_final)
    after, final = applications(looped)  # nothing stays behind
    assert all(torch.equal(x, y) for (_, x), (_, y) in zip(after, plain)) and torch.equal(final, plain_final)


def test_a_push_at_the_second_pass_changes_nothing_before_it(looped):
    added = some_push()
    plain, _ = applications(looped)
    with steering.push(looped, loop.Call(3, 2, 5), added):
        moved, _ = applications(looped)
    assert all(torch.equal(plain[a][1], moved[a][1]) for a in range(5))
    torch.testing.assert_close(moved[5][1], plain[5][1] + torch.tensor(added), rtol=0, atol=1e-5)


def test_a_bare_block_index_of_a_looped_block_is_refused(looped):
    with pytest.raises(ValueError, match='runs 3 times'):
        with steering.push(looped, SITE.block, some_push()):
            pass
    with steering.push(looped, 0, some_push()):  # a prelude block runs once: its index is one call
        pass


def test_last_outputs_reads_the_pushed_call(looped):
    plain, _ = applications(looped)
    read = steering.last_outputs(looped, Tokenizer(), SITE, ['a', 'b'])
    np.testing.assert_array_equal(read, plain[SITE.application][1][:, -1].float().numpy())
    fitted = dict(
        names=np.array(['readout']),
        vectors=np.eye(HIDDEN, dtype=np.float32)[:1],
        sd=np.ones(1),
        scale=np.ones(1),
        norm=np.asarray(10.0),
        stakes_weight=np.eye(HIDDEN)[0],
    )
    table = steering.push_table(looped, Tokenizer(), SITE, fitted, ['a', 'b'], sizes=(0.1,))
    assert (table['error'] < 1e-5).all()
    np.testing.assert_allclose(table['measured_score_change'], table['score_change'], atol=1e-4)


def test_a_push_during_cached_generation_acts_once_per_forward_pass(looped):
    added, forwards, calls = some_push(), [], []

    def by_hand(_m, _i, out):  # the push written out: the third call of block 2 in each forward pass
        calls.append(1)
        if len(calls) % LOOP.num_passes == 0:
            return out + torch.tensor(added)

    def generate():
        with torch.inference_mode():
            return looped.generate(input_ids=IDS, max_new_tokens=5, do_sample=False, min_new_tokens=5)

    handle = looped.get_decoder().layers[SITE.block].register_forward_hook(by_hand)
    expected = generate()
    handle.remove()
    counter = looped.get_decoder().register_forward_pre_hook(lambda *_: forwards.append(1))
    with steering.push(looped, SITE, added):
        got = generate()
    counter.remove()
    assert len(forwards) == 5 and len(calls) == 15
    assert torch.equal(got, expected)
    with steering.push(looped, SITE, added, where='prompt'):  # the prompt's pass only
        prompt_only = generate()
    assert prompt_only.shape == got.shape


def test_the_probe_reading_and_its_prompt_push_act_at_the_one_call(looped):
    added = some_push()
    plain, _ = applications(looped)
    pushed = torch.zeros_like(IDS, dtype=torch.bool)
    pushed[:, :3] = True
    with steer_probe.prompt_push(looped, SITE, added, pushed):
        moved, _ = applications(looped)
    assert all(torch.equal(plain[a][1], moved[a][1]) for a in range(SITE.application))
    expected = plain[SITE.application][1] + pushed.unsqueeze(-1).float() * torch.tensor(added)
    torch.testing.assert_close(moved[SITE.application][1], expected, rtol=0, atol=1e-5)


def test_the_evals_size_of_a_model_outside_sizes_comes_from_its_pilot(tmp_path):
    assert common.size_of('gemma-4-31B-it', pilot_dir=tmp_path) == 0.1
    assert common.size_of('Inkling-2-Mini', 0.15, pilot_dir=tmp_path) == 0.15
    with pytest.raises(ValueError, match='Inkling-2-Mini.json.*--size'):
        common.size_of('Inkling-2-Mini', pilot_dir=tmp_path)
    (tmp_path / 'Inkling-2-Mini.json').write_text(json.dumps(dict(size=0.075, incoherent={})))
    assert common.size_of('Inkling-2-Mini', pilot_dir=tmp_path) == 0.075


def test_the_box_driver_gives_evals_the_pilot_size_and_a_rate(tmp_path):
    from scripts.box import wave

    model = 'thinkingmachines/Inkling-2-Mini'
    assert wave.evals_size_words(model, folder=tmp_path) == []  # the box reads the pilot steer wrote there
    assert wave.evals_size_words(model, 0.2, folder=tmp_path) == ['--size', '0.2']
    (tmp_path / 'pilot').mkdir()
    (tmp_path / 'pilot' / 'Inkling-2-Mini.json').write_text(json.dumps(dict(size=0.05)))
    assert wave.evals_size_words(model, folder=tmp_path) == ['--size', '0.05']
    assert wave.evals_size_words('google/gemma-4-31B-it', 0.2, folder=tmp_path) == []  # the paper's size stands
    row = plan.price(['Inkling-2-Mini']).iloc[0]
    assert row['rate_per_min'] == min(rate for rate, _ in plan.RATES.values()) and 'no rate' in row['rate_from']
