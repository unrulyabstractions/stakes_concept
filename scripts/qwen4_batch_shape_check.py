"""Run on a GPU box from the repository root, after scripts/qwen4_pad_check.py has left its sequences there.
Prints only: is the change under padding a leak from padded positions or numerical sensitivity?
Per sequence and depth: relative L2 at the last real token against the sequence run alone, for a batch of two
identical rows (no padding at all), an unpadded row beside a padded partner, left and right padding, two pad ids."""
import json, time
import numpy as np, torch
from stakes_score import models

spec = models.select(['Qwen4-35B-A3B'])[0]
config = models.load_config(spec, None)
t0 = time.time(); model = models.load_model(spec, config, None)
L = models.num_layers(config); site_layer = spec.layer_index(L)
depths = sorted({0, 1, 2, 4, 8, site_layer // 2, site_layer, L - 1})
mods = dict(model.named_modules()); hooks = {d: mods[models.layer_module_name(model, d)] for d in depths}
print(
    f'loaded {time.time() - t0:.0f}s layers {L} site {site_layer} depths {depths} '
    f'dtype {next(model.parameters()).dtype}',
    flush=True,
)
seqs = json.load(open('/workspace/stakes/out/pad_check/sequences.json'))
by_n = sorted(seqs, key=lambda r: r['n'])
pick = [by_n[1], by_n[10], by_n[22], by_n[32]]
short = by_n[0]['ids']


def run(rows, pads, side='left', pad_id=0):
    """{depth: (rows, hidden) at each row's last real token}."""
    width = max(len(r) + p for r, p in zip(rows, pads))
    ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    last = []
    for k, r in enumerate(rows):
        a = width - len(r) if side == 'left' else 0
        ids[k, a:a + len(r)] = torch.tensor(r); mask[k, a:a + len(r)] = 1; last.append(a + len(r) - 1)
    got, handles = {}, []
    for d, m in hooks.items():
        def hook(_m, _i, out, d=d):
            h = out[0] if isinstance(out, (tuple, list)) else out
            got[d] = np.stack([h[k, last[k]].float().cpu().numpy() for k in range(len(rows))])
        handles.append(m.register_forward_hook(hook))
    try:
        with torch.inference_mode():
            model(input_ids=ids.to(model.device), attention_mask=mask.to(model.device), use_cache=False)
    finally:
        for h in handles: h.remove()
    return got


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


for r in pick:
    x = r['ids']; base = run([x], [0])
    tests = {
        'alone_again': lambda: run([x], [0]),
        'two_identical_rows': lambda: run([x, x], [0, 0]),
        'beside_padded_short_partner': lambda: run([x, short], [0, 0]),
        'left_pad1': lambda: run([x], [1]),
        'left_pad1_other_id': lambda: run([x], [1], pad_id=1000),
        'left_pad64': lambda: run([x], [64]),
        'right_pad64': lambda: run([x], [64], side='right'),
    }
    for name, f in tests.items():
        g = f()
        gaps = {f'd{d}': float(f'{rel(g[d][0], base[d][0]):.2e}') for d in depths}
        print(json.dumps(dict(n=r['n'], test=name, **gaps)), flush=True)
    g = run([x, x], [0, 0])
    gaps = {f'd{d}': float(f'{rel(g[d][0], g[d][1]):.2e}') for d in depths}
    print(json.dumps(dict(n=r['n'], test='row0_vs_row1_in_one_batch', **gaps)), flush=True)
print('DONE', f'{time.time() - t0:.0f}s')
