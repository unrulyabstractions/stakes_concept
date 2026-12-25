"""On a GPU box, from the repository root: python qwen4_pad_check.py SEQUENCES.json OUT_DIR
scripts/qwen4_pad_check_sequences.py writes SEQUENCES.json on a machine that holds the stored agent runs.

Does the padding width change Qwen4's activations on inputs longer than its indexer budget?
Result of 2026-12-24 on 39 agent prompts: the activations change as much under padding as in a batch of two
identical rows without padding (scripts/qwen4_batch_shape_check.py), below the budget as well as above it, and the
stable sort changes nothing. The change occurs without padding, so padding is not needed for it; a contribution of
padding is not excluded, and no run in higher precision was made.

For each stored token sequence: the paper's site (block 0.7, last token) run alone twice, then left-padded and
masked with several widths, then in a batch with a longer partner; the same with the stable sort of the index
selection. Counts ties at the cut of the selection. Writes vectors.npy, runs.json and ties.json under OUT.
"""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
import transformers.models.qwen4_moe.modeling_qwen4_moe as M
from stakes_score import models, progress

SEQ, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
spec = models.select(['Qwen4-35B-A3B'])[0]
config = models.load_config(spec, None)
t0 = time.time()
model = models.load_model(spec, config, None)
text = config.get_text_config()
layer = spec.layer_index(models.num_layers(config))
name = models.layer_module_name(model, layer)
module = dict(model.named_modules())[name]
budget = text.indexer_budget
print(
    f'loaded in {time.time() - t0:.0f}s; site {name} (block {layer}); indexer budget {budget}; '
    f'dtype {next(model.parameters()).dtype}; cuda {torch.cuda.is_available()}',
    flush=True,
)
seqs = json.loads(SEQ.read_text())
longest = max(seqs, key=lambda r: r['n'])

ORIG = M.select_topk_indices
ties = []
state = dict(stable=False, spy=False)


def select(scores, k, deterministic=False):
    if state['spy'] and scores.shape[-1] > k:
        s = scores.float().sort(-1, descending=True).values
        cut_in, cut_out = s[..., k - 1], s[..., k]
        finite = torch.isfinite(cut_out)
        tied = (cut_in == cut_out) & finite
        ties.append((int(finite.sum()), int(tied.sum()), int((tied & (cut_out == 0)).sum())))
    return ORIG(scores, k, deterministic=deterministic or state['stable'])


M.select_topk_indices = select


def site(rows, pads, pad_id=0):
    """Site vectors (float32) of the rows of one batch; rows are token lists, each left-padded to one width."""
    width = max(len(r) + p for r, p in zip(rows, pads))
    ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for k, r in enumerate(rows):
        ids[k, width - len(r):] = torch.tensor(r)
        mask[k, width - len(r):] = 1
    got = []

    def hook(_m, _i, output):
        hidden = output[0] if isinstance(output, (tuple, list)) else output
        got.append(hidden[:, -TAIL:, :].float().cpu().numpy())

    handle = module.register_forward_hook(hook)
    try:
        with torch.inference_mode():
            model(input_ids=ids.to(model.device), attention_mask=mask.to(model.device), use_cache=False)
    finally:
        handle.remove()
    progress.record(len(rows), int(mask.sum()))
    return got[0]  # (rows, up to TAIL last positions, hidden)


TAIL = 256  # last positions compared; a chain-of-thought capture reads many positions of a sequence
eos = text.eos_token_id
vectors, runs, tie_rows = [], [], []
for i, r in enumerate(seqs):
    ids = r['ids']
    plans = [('alone', False, lambda: site([ids], [0])[0]),
             ('alone_again', False, lambda: site([ids], [0])[0]),
             ('pad1', False, lambda: site([ids], [1])[0]),
             ('pad64', False, lambda: site([ids], [64])[0]),
             ('pad1024', False, lambda: site([ids], [1024])[0]),
             ('pad1024_eos', False, lambda: site([ids], [1024], eos)[0]),
             ('with_longest', False, lambda: site([ids, longest['ids']], [0, 0])[0]),
             ('stable_alone', True, lambda: site([ids], [0])[0]),
             ('stable_pad64', True, lambda: site([ids], [64])[0]),
             ('stable_pad1024', True, lambda: site([ids], [1024])[0])]
    for label, stable, run in plans:
        state['stable'] = stable
        state['spy'] = label == 'alone'
        ties.clear()
        tail = run()
        tail = tail[-min(TAIL, r['n']):]
        v = tail[-1]
        if label == 'alone':
            base = tail
        gap = np.linalg.norm(tail - base, axis=1) / np.linalg.norm(base, axis=1)
        if label == 'alone':
            tie_rows.append(dict(seq=i, n=r['n'], calls=len(ties), over_budget=sum(t[0] for t in ties),
                                 tied_at_cut=sum(t[1] for t in ties), tied_at_zero=sum(t[2] for t in ties)))
        runs.append(dict(seq=i, dataset=r['dataset'], case=r['case'], n=r['n'], run=label,
                         tail_max=float(gap.max()), tail_median=float(np.median(gap)), last=float(gap[-1])))
        vectors.append(v)
    shown = {x['run']: f"{x['last']:.1e}/{x['tail_max']:.1e}" for x in runs[-len(plans):]}
    print(i, r['dataset'], r['n'], tie_rows[-1], 'last/tail max:', shown, flush=True)
    np.save(OUT / 'vectors.npy', np.stack(vectors))
    (OUT / 'runs.json').write_text(json.dumps(runs))
    (OUT / 'ties.json').write_text(json.dumps(tie_rows))
print('DONE', len(seqs), 'sequences', f'{time.time() - t0:.0f}s', flush=True)
