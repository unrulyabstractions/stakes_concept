"""Fact sheet of the target models, from Hugging Face metadata, configs and tokenizers alone.

    python scripts/model_facts.py                       # the paper's four and the extended group
    python scripts/model_facts.py --models Qwen4-35B-A3B

Prints one Markdown table, a column per model. No weights are downloaded: sizes come from the
safetensors headers and from the model built on the meta device. "Fits" compares the weights
that load_model puts on the GPU, plus a fixed headroom for the CUDA context and one batch's
activations, with the GPU's nominal memory.
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stakes_score import models  # noqa: E402

GiB = 2**30
HEADROOM_GIB = 8          # CUDA context and one batch of max_batch_tokens (config.yaml) tokens
GPUS_GIB = (80, 96)
DTYPE_BYTES = {'BF16': 2, 'F16': 2, 'F32': 4, 'I64': 8, 'I32': 4, 'F8_E4M3': 1, 'U8': 1}
THINKING_SWITCHES = ('enable_thinking', 'reasoning_effort', 'reasoning_strength')


def _hub(spec):
    """Gating, license, and checkpoint parameter count and bytes (safetensors headers)."""
    from huggingface_hub import HfApi, get_safetensors_metadata

    info = HfApi().model_info(spec.name)
    card = info.card_data or {}
    license_ = card.get('license_name') or card.get('license')
    metadata = get_safetensors_metadata(spec.name)
    counts = metadata.parameter_count
    return dict(gated=info.gated or 'no', license=license_,
                checkpoint_params=sum(counts.values()),
                checkpoint_bytes=sum(n * DTYPE_BYTES[dtype] for dtype, n in counts.items()),
                separate_lm_head=any(name.endswith('lm_head.weight')
                                     for name in metadata.weight_map))


def _structure(config, separate_lm_head):
    """Concrete class, loaded parameters, and the parameters kept in host memory.

    A config may tie the output layer to the input embedding while the checkpoint holds both;
    transformers then loads them untied (Mistral Small 3.2), so the output layer counts too.
    """
    import torch

    model_class = models._model_class(config)._model_mapping[type(config)]
    with torch.device('meta'):
        model = model_class(config)
    kept = tuple(getattr(model_class, '_no_placement_params', None) or ())
    params = dict(model.named_parameters())
    host = sum(p.numel() for name, p in params.items() if kept and name.endswith(kept))
    output = model.get_output_embeddings().weight
    tied = output is model.get_input_embeddings().weight
    untied = output.numel() if separate_lm_head and tied else 0
    return dict(model_class=model_class.__name__,
                loaded_params=sum(p.numel() for p in params.values()) + untied, host_params=host)


def _remote_code(spec, config):
    """Which of the repo's config and tokenizer ask for remote code (an auto_map)."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(spec.tokenizer or spec.name, 'tokenizer_config.json')
    needs = [part for part, auto_map in (('config', getattr(config, 'auto_map', None)),
                                         ('tokenizer', json.loads(Path(path).read_text())
                                          .get('auto_map'))) if auto_map]
    if not needs:
        return 'no'
    if spec.tokenizer_subfolder and needs == ['tokenizer']:
        return f'tokenizer only; read from {spec.tokenizer_subfolder}/ without it'
    return ', '.join(needs)


def _template(spec, config):
    tokenizer = models.load_tokenizer(spec, config, None)
    prefix, suffix = tokenizer.content_affixes()
    ids = tokenizer.tokenizer(tokenizer.format([models.SENTINEL])[0], add_special_tokens=False)
    n_suffix = len(tokenizer.tokenizer(suffix, add_special_tokens=False)['input_ids'])
    tail = [repr(tokenizer.tokenizer.decode([i])) for i in ids['input_ids'][-n_suffix:]]
    switches = [name for name in THINKING_SWITCHES
                if re.search(rf'\b{name}\b', tokenizer.tokenizer.chat_template or '')]
    return dict(prefix=prefix, suffix=suffix, tail=tail, switches=switches,
                empty_system=tokenizer.send_empty_system_prompt)


def _experts(text):
    routed = getattr(text, 'num_experts', None) or getattr(text, 'n_routed_experts', None)
    if not routed:
        return 'dense'
    return f'{text.num_experts_per_tok} of {routed} routed per token'


def facts(spec):
    """{fact: value} of one model."""
    import transformers

    config = models.load_config(spec, None)
    text = config.get_text_config()
    blocks = models.num_layers(config)
    layer = spec.layer_index(blocks)
    types = getattr(text, 'layer_types', None) or getattr(text, 'layers_block_type', None)
    hub, template = _hub(spec), _template(spec, config)
    structure = _structure(config, hub['separate_lm_head'])
    gpu_gib = (structure['loaded_params'] - structure['host_params']) * 2 / GiB
    return {
        'Hugging Face repo': spec.name,
        'gated': hub['gated'],
        'license': hub['license'],
        'checkpoint parameters (B)': f"{hub['checkpoint_params'] / 1e9:.2f}",
        'checkpoint size (GB)': f"{hub['checkpoint_bytes'] / 1e9:.1f}",
        'transformers class': structure['model_class'],
        f'config loads in transformers {transformers.__version__}': 'yes',
        'remote code needed': _remote_code(spec, config),
        'loaded parameters (B)': f"{structure['loaded_params'] / 1e9:.2f}",
        'loaded bf16 weights (GiB)': f"{structure['loaded_params'] * 2 / GiB:.1f}",
        'of which in host memory (GiB)': f"{structure['host_params'] * 2 / GiB:.1f}",
        'on the GPU (GiB)': f'{gpu_gib:.1f}',
        **{f'fits one {gpu} GB GPU': 'yes' if gpu_gib + HEADROOM_GIB <= gpu else 'no'
           for gpu in GPUS_GIB},
        'experts': _experts(text),
        'decoder blocks L': blocks,
        'read block floor(0.7 L)': layer,
        'its type': types[layer] if types else 'attention + MLP',
        'its module': models.layer_module_names_without_weights(config, [layer])[0],
        'hidden size': text.hidden_size,
        'block output width': models.block_output_size(config),
        'empty system message sent': template['empty_system'],
        'text before the user content': repr(template['prefix']),
        'text after the user content (thinking off)': repr(template['suffix']),
        'tokens after the user content': ' '.join(template['tail']),
        'thinking switches in the template': ', '.join(template['switches']) or 'none',
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--models', nargs='+', default=['paper', 'extended'],
                        help='names, slugs, labels or groups (default: paper extended)')
    specs = models.select(parser.parse_args(argv).models)
    columns = [facts(spec) for spec in specs]
    cell = lambda value: str(value).replace('|', '\\|').replace('\n', ' ')  # noqa: E731
    print('| | ' + ' | '.join(spec.label for spec in specs) + ' |')
    print('|---' * (len(specs) + 1) + '|')
    for fact in columns[0]:
        print(f'| {fact} | ' + ' | '.join(cell(column[fact]) for column in columns) + ' |')


if __name__ == '__main__':
    main()
