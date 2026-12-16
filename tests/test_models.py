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
    'Mistral-Small-3.2-24B-Instruct-2506': (
        '<s>[SYSTEM_PROMPT][/SYSTEM_PROMPT][INST]Hi[/INST]',) * 2,
    'gemma-4-31B-it': (
        '<bos><|turn>user\nHi<turn|>\n<|turn>model\n<|channel>thought\n<channel|>',
        '<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\n'),
    'Qwen3.8-27B': (
        '<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
        '<|im_start|>system\nReasoning effort is set to xhigh. Please think carefully through the '
        'task, validate key assumptions, consider plausible alternatives, and prioritize '
        'correctness, consistency, and clarity in the final answer.<|im_end|>\n<|im_start|>user\n'
        'Hi<|im_end|>\n<|im_start|>assistant\n<think>\n'),
    'Muse-Glimmer-30B': (
        '<|begin_of_text|><|start|>system<|message|>\n\nReasoning strength: high.\n\n# Valid '
        'recipients: "self", "user".<|eot|><|start|>user<|message|>Hi<|eot|>'
        '<|start|>assistant',) * 2,
    'Qwen4-35B-A3B': (
        '<|im_start|>system\nReasoning effort is set to off.' + QWEN4_USER + '</think>',
        '<|im_start|>system\nReasoning effort is set to high.' + QWEN4_USER),
    'NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16': (
        CHATML + '<think></think>', CHATML + '<think>\n'),
    'Olmo-3.1-32B-Instruct': (CHATML, CHATML),
}
# Templates that add a default system prompt unless an empty one is sent.
SENDS_EMPTY_SYSTEM = {'Mistral-Small-3.2-24B-Instruct-2506', 'Muse-Glimmer-30B',
                      'Olmo-3.1-32B-Instruct'}


def _from_hub(load, *args):
    try:
        return load(*args)
    except OSError as exc:
        pytest.skip(f'Hugging Face Hub not reachable: {exc}')


ALL = models.select(['paper', 'extended'])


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


@pytest.mark.parametrize('spec', models.select(['extended']), ids=lambda spec: spec.slug)
def test_block_found_without_weights(spec):
    config = _from_hub(models.load_config, spec, None)
    layer = spec.layer_index(models.num_layers(config))
    prefix = 'model.language_model' if spec.name.startswith('Qwen/') else 'model'
    assert models.layer_module_names_without_weights(config, [layer]) == \
        [f'{prefix}.layers.{layer}']


@pytest.mark.parametrize('spec', ALL, ids=lambda spec: spec.slug)
def test_chat_template(spec):
    config = _from_hub(models.load_config, spec, None)
    tokenizer = _from_hub(models.load_tokenizer, spec, config, None)
    assert tokenizer.send_empty_system_prompt == (spec.slug in SENDS_EMPTY_SYSTEM)
    assert tuple(tokenizer.format(['Hi'], thinking) for thinking in (False, True)) == \
        tuple([text] for text in TEMPLATES[spec.slug])
    lengths = tokenizer.lengths(['Hi', 'Hi there'])
    batch = tokenizer.encode(['Hi', 'Hi there'])
    assert batch['input_ids'].shape[1] == max(lengths)
    assert batch['attention_mask'][:, -1].tolist() == [1, 1]  # left padding
