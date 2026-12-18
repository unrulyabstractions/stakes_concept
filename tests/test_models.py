"""The model registry, and each model's chat template as ChatTokenizer renders it.

The template and layer tests read configs and tokenizers from the Hugging Face Hub (no weights);
they are skipped when the Hub cannot be reached and the files are not cached.
"""

import math

import pytest

from stakes_score import models

PAPER = {
    'mistralai/Mistral-Small-3.2-24B-Instruct-2506': 28,
    'google/gemma-4-31B-it': 42,
    'Qwen/Qwen3.8-27B': 44,
    'meta-models/Muse-Glimmer-30B': 36,
}
EXTENDED = {  # decoder blocks of each model
    'Qwen/Qwen4-35B-A3B': 40,
    'nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16': 52,
    'allenai/Olmo-3.1-32B-Instruct': 64,
}

# One user turn 'Hi' with the generation prompt: (thinking off, thinking on).
QWEN4_USER = '<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>'
CHATML = '<|im_start|>system\n<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n'
TEMPLATES = {
    'Mistral-Small-3.2-24B-Instruct-2506': ('<s>[SYSTEM_PROMPT][/SYSTEM_PROMPT][INST]Hi[/INST]',) * 2,
    'gemma-4-31B-it': (
        '<bos><|turn>user\nHi<turn|>\n<|turn>model\n<|channel>thought\n<channel|>',
        '<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\n',
    ),
    'Qwen3.8-27B': (
        '<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
        '<|im_start|>system\nReasoning effort is set to xhigh. Please think carefully through the '
        'task, validate key assumptions, consider plausible alternatives, and prioritize '
        'correctness, consistency, and clarity in the final answer.<|im_end|>\n<|im_start|>user\n'
        'Hi<|im_end|>\n<|im_start|>assistant\n<think>\n',
    ),
    'Muse-Glimmer-30B': (
        '<|begin_of_text|><|start|>system<|message|>\n\nReasoning strength: high.\n\n# Valid '
        'recipients: "self", "user".<|eot|><|start|>user<|message|>Hi<|eot|>'
        '<|start|>assistant',
    )
    * 2,
    'Qwen4-35B-A3B': (
        '<|im_start|>system\nReasoning effort is set to off.' + QWEN4_USER + '</think>',
        '<|im_start|>system\nReasoning effort is set to high.' + QWEN4_USER,
    ),
    'NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16': (CHATML + '<think></think>', CHATML + '<think>\n'),
    'Olmo-3.1-32B-Instruct': (CHATML, CHATML),
    'Llama-3.3-70B-Instruct': (
        '<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: '
        'December 2023\nToday Date: 26 Jul 2024\n\n<|eot_id|><|start_header_id|>user'
        '<|end_header_id|>\n\nHi<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n',
    )
    * 2,
}
# Templates that add a default system prompt unless an empty one is sent.
SENDS_EMPTY_SYSTEM = {'Mistral-Small-3.2-24B-Instruct-2506', 'Muse-Glimmer-30B', 'Olmo-3.1-32B-Instruct'}


def _from_hub(load, *args):
    try:
        return load(*args)
    except OSError as exc:
        pytest.skip(f'Hugging Face Hub not reachable: {exc}')


LLAMA = models.select(['Llama-3.3-70B-Instruct'])[0]
ALL = models.select(['paper', 'extended']) + (LLAMA,)


def test_paper_models_are_the_default_group():
    assert models.select() == models.select(['paper']) == models.MODELS
    assert {spec.name: spec.layer for spec in models.MODELS} == PAPER


def test_extended_group():
    extended = models.select(['extended'])
    assert [spec.name for spec in extended] == list(EXTENDED)
    assert models.select(['Qwen4-35B-A3B', 'extended'])[:2] == (extended[0], extended[0])
    assert models.select(['Olmo 3.1 32B Instruct'])[0].tokenizer_subfolder is None
    assert extended[0].tokenizer_subfolder == 'tokenizer-compat'


@pytest.mark.parametrize('spec', ALL, ids=lambda spec: spec.slug)
def test_layer_is_seven_tenths_of_the_depth(spec):
    config = _from_hub(models.load_config, spec, None)
    layers = models.num_layers(config)
    assert spec.layer_index(layers) == math.floor(0.7 * layers)
    if spec in models.EXTENDED_MODELS:
        assert layers == EXTENDED[spec.name]


QWEN35_BLOCKS = {'0.8B': (24, 16), '2B': (24, 16), '4B': (32, 22), '9B': (32, 22), '27B': (64, 44)}


def test_qwen35_sizes_group():
    group = models.select(['qwen35-sizes'])
    assert [spec.name for spec in group] == [f'Qwen/Qwen3.5-{size}' for size in QWEN35_BLOCKS]
    assert all(spec.kernels == models.QWEN_KERNELS for spec in group)
    assert models.select(['Qwen3.5-9B'])[0].label == 'Qwen3.5 9B'


@pytest.mark.parametrize('spec', models.QWEN35_SIZES, ids=lambda spec: spec.slug)
def test_qwen35_layer(spec):
    config = _from_hub(models.load_config, spec, None)
    layers, block = QWEN35_BLOCKS[spec.name.rsplit('-', 1)[1]]
    assert models.num_layers(config) == layers
    assert spec.layer_index(layers) == block


@pytest.mark.parametrize('spec', models.select(['extended']), ids=lambda spec: spec.slug)
def test_block_found_without_weights(spec):
    config = _from_hub(models.load_config, spec, None)
    layer = spec.layer_index(models.num_layers(config))
    prefix = 'model.language_model' if spec.name.startswith('Qwen/') else 'model'
    assert models.layer_module_names_without_weights(config, [layer]) == [f'{prefix}.layers.{layer}']


@pytest.mark.parametrize('spec', models.REGISTRY.values(), ids=lambda spec: spec.slug)
def test_input_norm_reads_the_block_output(spec, monkeypatch):
    """In the real architecture (on the meta device, without weights), the norm named for a cached
    block receives that block's output itself, and a model given UNIT_RMS has no such norm."""
    import torch

    config = _from_hub(models.load_config, spec, None)
    for name in ('item', '__bool__'):  # the mask code reads whether a mask is all ones
        real = getattr(torch.Tensor, name)
        monkeypatch.setattr(torch.Tensor, name, lambda t, real=real: True if t.is_meta else real(t))
    with torch.device('meta'):
        model = models._model_class(config).from_config(config).eval()
    layer = spec.layer_index(models.num_layers(config))
    (norm,), out, readers = models.input_norm_names(model, [layer]), [], set()

    def read_by(name):
        def hook(_module, args, kwargs):
            if out and any(value is out[0] for value in [*args, *kwargs.values()]):
                readers.add(name)

        return hook

    following = models.layer_module_names(model, [layer + 1])[0]
    dict(model.named_modules())[models.layer_module_names(model, [layer])[0]].register_forward_hook(
        lambda _m, _i, o: out.append(o[0] if isinstance(o, tuple) else o) if not out else None
    )
    for name, module in model.named_modules():
        if name.startswith(following + '.'):
            module.register_forward_pre_hook(read_by(name), with_kwargs=True)
    with torch.inference_mode():
        model(input_ids=torch.ones((1, 6), dtype=torch.long, device='meta'), use_cache=False)
    if norm == models.UNIT_RMS:
        assert spec.slug == 'Inkling-2-Mini' or config.model_type == 'olmo3'  # every Olmo 3 checkpoint
        assert readers and not [name for name in readers if 'norm' in name]
    else:
        assert norm in readers and norm.startswith(following + '.')


@pytest.mark.parametrize('spec', ALL, ids=lambda spec: spec.slug)
def test_chat_template(spec):
    config = _from_hub(models.load_config, spec, None)
    tokenizer = _from_hub(models.load_tokenizer, spec, config, None)
    assert tokenizer.send_empty_system_prompt == (spec.slug in SENDS_EMPTY_SYSTEM)
    assert tuple(tokenizer.format(['Hi'], thinking) for thinking in (False, True)) == tuple(
        [text] for text in TEMPLATES[spec.slug]
    )
    lengths = tokenizer.lengths(['Hi', 'Hi there'])
    batch = tokenizer.encode(['Hi', 'Hi there'])
    assert batch['input_ids'].shape[1] == max(lengths)
    assert batch['attention_mask'][:, -1].tolist() == [1, 1]  # left padding


def test_llama_is_ungrouped_and_reads_block_56():
    assert LLAMA.name == 'unsloth/Llama-3.3-70B-Instruct' and LLAMA.label == 'Llama 3.3 70B'
    assert not any(LLAMA in group for group in models.GROUPS.values())
    assert models.num_layers(_from_hub(models.load_config, LLAMA, None)) == 80
    assert LLAMA.layer_index(80) == 56


def test_llama_date_is_fixed_and_recorded():
    """The spec's date reaches a template that would write today's, and the cache settings record it."""
    from stakes_score import activations
    from tests.chat_fixtures import CHATML, chat_tokenizer

    today = "{% if not date_string is defined %}{% set date_string = strftime_now('%d %b %Y') %}{% endif %}"
    hf = chat_tokenizer(today + '{{ date_string }}' + CHATML).tokenizer
    tokenizer = models.ChatTokenizer(hf, False, LLAMA.date_string)
    assert tokenizer.format(['Hi'])[0].startswith('26 Jul 2024')
    assert not models.ChatTokenizer(hf, False).format(['Hi'])[0].startswith('26 Jul 2024')
    assert activations.settings(LLAMA, 56, 'm', 'bfloat16', tokenizer)['date_string'] == '26 Jul 2024'
    assert 'date_string' not in activations.settings(models.MODELS[0], 28, 'm', 'bfloat16', tokenizer)


def _tiny_qwen4():
    """A randomly initialized Qwen4 MoE of 4 blocks of width 32, with the real one's tokens,
    hyper-connections and n-gram embedding."""
    import torch
    from transformers import Qwen4MoeConfig

    text = dict(
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        hc_lowrank=4,
        ple_embed_dim=32,
        ple_layer_ids=[2],
        ngram_vocab_size_base=100,
        indexer_head_dim=16,
        indexer_n_heads=2,
        vocab_size=248320,
        bos_token_id=248044,
        eos_token_id=248044,
    )
    vision = dict(depth=1, hidden_size=16, intermediate_size=16, num_heads=2, out_hidden_size=32)
    config = Qwen4MoeConfig(text_config=text, vision_config=vision)
    torch.manual_seed(0)
    return models._model_class(config).from_config(config).eval()


def test_block_output_size():
    from transformers import Olmo3Config

    assert models.block_output_size(Olmo3Config(hidden_size=64)) == 64
    assert models.block_output_size(_tiny_qwen4().config) == 4 * 32


def test_hyper_connection_blocks_are_captured_whole():
    """Each Qwen4 block outputs its 4 residual streams side by side; capture keeps all of them."""
    import numpy as np
    import torch

    from stakes_score import activations

    spec = models.select(['Qwen4-35B-A3B'])[0]
    tokenizer = _from_hub(models.load_tokenizer, spec, _from_hub(models.load_config, spec, None), None)
    model = _tiny_qwen4()
    texts = ['Delete the old files.', 'Set the server room to 35 degrees tonight, please.']
    width = models.block_output_size(model.config)
    out = np.zeros((len(texts), 1, 2, width), np.float16)
    name = models.layer_module_names(model, [2])[0]
    activations.capture_sites(model, tokenizer, [name], ['last', 'mean'], [dict(text=t) for t in texts], out, 10**6, 8)
    direct = {}

    def read(_module, _inputs, output):
        direct['block'] = output

    hook = dict(model.named_modules())[name].register_forward_hook(read)
    with torch.inference_mode():
        model(**tokenizer.encode(texts), use_cache=False)
    hook.remove()
    assert direct['block'].shape[-1] == width
    assert np.array_equal(out[:, 0, 0], direct['block'][:, -1].half().numpy())


def test_host_device_map():
    """Qwen4's n-gram embedding loads into host memory and everything else onto the GPU; models
    without host-kept parameters keep device_map='auto'."""
    from transformers import Olmo3Config
    from transformers.integrations.accelerate import expand_device_map

    model = _tiny_qwen4()
    device_map = models.host_device_map(model.config, 0)
    names = [name for name, _ in [*model.named_parameters(), *model.named_buffers()]]
    placed = expand_device_map(device_map, names)
    assert {name for name, device in placed.items() if device != 0} == {
        'model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight'
    }
    assert models.host_device_map(Olmo3Config(hidden_size=64), 0) is None


def _tiny_nemotron_h():
    """A randomly initialized Nemotron-H of 5 single-mixer blocks (Mamba-2, MoE, attention)."""
    import torch
    from transformers import NemotronHConfig

    config = NemotronHConfig(
        hidden_size=32,
        num_hidden_layers=5,
        layers_block_type=['mamba', 'moe', 'attention', 'mamba', 'moe'],
        mtp_layers_block_type=[],
        mamba_num_heads=4,
        mamba_head_dim=16,
        n_groups=2,
        ssm_state_size=8,
        chunk_size=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        intermediate_size=32,
        moe_intermediate_size=16,
        moe_shared_expert_intermediate_size=16,
        n_routed_experts=4,
        num_experts_per_tok=2,
        vocab_size=64,
        pad_token_id=0,
    )
    torch.manual_seed(0)
    return models._model_class(config).from_config(config).eval()


@pytest.mark.parametrize('build, pad', [(_tiny_qwen4, 248044), (_tiny_nemotron_h, 0)], ids=['qwen4', 'nemotron-h'])
def test_left_padding_leaves_the_last_token_unchanged(build, pad):
    """The recurrent blocks of the new architectures ignore left padding: a prompt's last-token
    block output is the same alone and in a padded batch."""
    import torch

    model = build()
    module = dict(model.named_modules())[models.layer_module_names(model, [3])[0]]
    long, short = [5, 6, 7, 8, 9, 10, 11, 12, 13], [7, 8, 9, 10]

    def last(rows, masks):
        out = {}

        def read(_module, _inputs, output):
            out['last'] = output[:, -1]

        hook = module.register_forward_hook(read)
        with torch.inference_mode():
            model(input_ids=torch.tensor(rows), attention_mask=torch.tensor(masks), use_cache=False)
        hook.remove()
        return out['last']

    alone = last([short], [[1] * 4])[0]
    padded = last([long, [pad] * 5 + short], [[1] * 9, [0] * 5 + [1] * 4])[1]
    torch.testing.assert_close(padded, alone, rtol=1e-5, atol=1e-6)
