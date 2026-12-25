"""Check that masked left padding does not change the hidden states at the real token positions.

Every capture pads a batch on the left and masks the padding. Qwen3.8, Qwen4 and Nemotron have layers
with a recurrent state and a convolution, which could carry padding into the real positions. This check
builds a small random-weight copy of each model class from the model's own config, with every weight and
bias nonzero, and compares a sequence run alone with the same sequence padded and masked in a batch, at
every hidden state. A control leaves the padding visible.

    python -P scripts/check_padding_is_hidden.py <Hugging Face hub cache folder>

Result of 2026-12-24 (transformers 5.27.1, float32): the masked runs differ from the unpadded run by
rounding only, for pad id 0 and another id alike, and the control differs by the size of the states.

Limit of this check: its sequences have 40 tokens. Qwen4's indexed attention keeps at most
`indexer_budget` tokens (2,048 in the released model) and picks them with `topk`. In small copies, a
sequence longer than the budget has tied scores at the cut, and the padding width then changes which
tied tokens are kept, so a padded run differs from the run alone by up to 6e-2. A stable sort removes
the difference.

The released weights, tested on a GPU on 2026-12-24 (scripts/qwen4_pad_check.py and
scripts/qwen4_batch_shape_check.py, bfloat16): the stable sort changes nothing there. The activations at
the site change by 0.1 to 0.3 of their norm with the shape of the batch, as much for two identical rows
without padding as under padding, and as much below the budget as above it. Padding is not needed for
the change; a contribution of padding is not excluded.
"""
import sys, glob, json, copy
import torch
from transformers import AutoConfig
sys.path.insert(0, '.')
from stakes_score.models import _model_class

HUB = sys.argv[1]
SMALL = dict(hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
             vocab_size=2000, linear_key_head_dim=16, linear_num_key_heads=4, linear_num_value_heads=4,
             linear_value_head_dim=16, moe_intermediate_size=32, shared_expert_intermediate_size=32,
             num_experts=8, num_experts_per_tok=2, hc_lowrank=8, indexer_head_dim=8, indexer_budget=64,
             ple_embed_dim=64, ngram_vocab_size_base=5000, make_ngram_vocab_size_divisible_by=8, split_ngram_parts=4,
             mamba_head_dim=8, mamba_num_heads=16, ssm_state_size=16, n_routed_experts=8, n_groups=4,
             moe_shared_expert_intermediate_size=64, sliding_window=8, max_position_embeddings=4096,
             bos_token_id=1, eos_token_id=2, chunk_size=16)

def tiny(repo, n_layers):
    path = sorted(glob.glob(f'{HUB}/models--{repo}/snapshots/*/config.json'))[0]
    config = AutoConfig.from_pretrained(path.rsplit('/', 1)[0])
    text = config.get_text_config()
    for key, value in SMALL.items():
        try:
            present = getattr(text, key, None) is not None
        except Exception:
            present = False
        if present:
            setattr(text, key, value)
    for key in ('layer_types', 'layers_block_type', 'layer_rope_theta'):
        if getattr(text, key, None):
            setattr(text, key, list(getattr(text, key))[:n_layers])
    text.num_hidden_layers = n_layers
    if getattr(text, 'ple_layer_ids', None):
        text.ple_layer_ids = [2]
    return config

def run(name, repo, n_layers):
    torch.manual_seed(0)
    config = tiny(repo, n_layers)
    cls = _model_class(config)._model_mapping[type(config)]
    model = cls(config).eval().float()
    with torch.no_grad():
        for p in model.parameters():           # every weight and bias nonzero
            p.add_(0.05 * torch.randn_like(p))
    text = config.get_text_config()
    kinds = getattr(text, 'layer_types', None) or getattr(text, 'layers_block_type', None)
    L = 40
    seq = torch.randint(10, 1900, (L,))
    other = torch.randint(10, 1900, (L + 37,))
    with torch.inference_mode():
        alone = model(input_ids=seq[None], attention_mask=torch.ones(1, L, dtype=torch.long), use_cache=False,
                      output_hidden_states=True).hidden_states
    scale = max(float(h.abs().mean()) for h in alone)
    out = {}
    for pads, pad in ((1, 0), (3, 0), (37, 0), (37, 5)):
        width = L + pads
        ids = torch.full((2, width), pad, dtype=torch.long)
        mask = torch.zeros((2, width), dtype=torch.long)
        ids[0, pads:] = seq; mask[0, pads:] = 1
        ids[1] = other[:width]; mask[1] = 1
        with torch.inference_mode():
            hs = model(input_ids=ids, attention_mask=mask, use_cache=False, output_hidden_states=True).hidden_states
        diffs = [float((h[0, pads:] - a[0]).abs().max()) for h, a in zip(hs, alone)]
        first = next((i for i, d in enumerate(diffs) if d > 1e-4 * scale), None)
        out[f'{pads} pads of id {pad}'] = (max(diffs), first)
    # control: the same 37 pads with the mask left at one (the pads are visible)
    ids = torch.full((1, L + 37), 0, dtype=torch.long); ids[0, 37:] = seq
    with torch.inference_mode():
        hs = model(input_ids=ids, attention_mask=torch.ones(1, L + 37, dtype=torch.long), use_cache=False,
                   output_hidden_states=True).hidden_states
    out['control, 37 visible pads'] = (max(float((h[0, 37:] - a[0]).abs().max()) for h, a in zip(hs, alone)), None)
    print(f'== {name} ({cls.__name__}), layers: {kinds}')
    print(f'   mean |hidden| {scale:.3g}')
    for k, (d, first) in out.items():
        print(f'   {k}: largest change at a real position {d:.3g}' + ('' if first is None else f', first at hidden state {first}'))

for name, repo, n in (('Qwen3.8', 'Qwen--Qwen3.8-27B', 8), ('Qwen4', 'Qwen--Qwen4-35B-A3B', 8),
                      ('Nemotron', 'nvidia--NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16', 8),
                      ('Muse', 'meta-models--Muse-Glimmer-30B', 8)):
    try:
        run(name, repo, n)
    except Exception as error:
        import traceback; print(f'== {name}: FAILED {type(error).__name__}: {error}'); traceback.print_exc(limit=3)
