"""Read the size and the shape of the nine models from Hugging Face, for make.py in this folder.

Per model: the revision, the number of elements of the tensors in the safetensors headers by dtype, the parameter
count that the Hub reports, the number of blocks, how often a looped model runs its middle blocks, and the
experts per token and in total. No weights are downloaded.
A tensor element is one parameter unless the checkpoint is quantized: a packed 4-bit tensor holds two weights in each
U8 element, and the headers also count the quantization scales. The Hub's own count unpacks these tensors and leaves
the scales out. Its count of Nemotron is the `total_parameters` of the checkpoint's index, which leaves out the
multi-token prediction layers (the tensors under `mtp.`, 1.3B) and the buffers of the expert router.

Run (network):  .venv/bin/python for_paper/rebuild/models_table/facts.py
Writes model_facts.json beside this script.
"""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from stakes_score import models

OUT = Path(__file__).with_name('model_facts.json')
SLUGS = (
    'gemma-4-31B-it',
    'Inkling-2-Mini',
    'Llama-3.3-70B-Instruct',
    'Mistral-Small-3.2-24B-Instruct-2506',
    'Muse-Glimmer-30B',
    'NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16',
    'Olmo-3.1-32B-Instruct',
    'Qwen3.8-27B',
    'Qwen4-35B-A3B',
)


def facts(spec):
    from huggingface_hub import HfApi, get_safetensors_metadata, hf_hub_download

    info = HfApi().model_info(spec.name, expand=['safetensors', 'sha'])
    config = json.loads(Path(hf_hub_download(spec.name, 'config.json', revision=info.sha)).read_text(encoding='utf-8'))
    text = config.get('text_config', config)
    elements = get_safetensors_metadata(spec.name, revision=info.sha).parameter_count
    return dict(
        repo=spec.name,
        revision=info.sha,
        checkpoint_elements=dict(sorted(elements.items())),
        hub_parameters=info.safetensors.total,
        quantized='quantization_config' in config,
        blocks=text['num_hidden_layers'],
        passes=text.get('loop_config', {}).get('num_passes', 1),
        experts=text.get('num_experts') or text.get('n_routed_experts'),
        experts_per_token=text.get('num_experts_per_tok'),
    )


def main():
    table = {slug: facts(models.REGISTRY[slug]) for slug in SLUGS}
    OUT.write_text(json.dumps(table, indent=1) + '\n', encoding='utf-8')
    print(f'wrote {OUT}')


if __name__ == '__main__':
    main()
