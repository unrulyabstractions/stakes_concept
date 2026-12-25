"""Summary tables of the Qwen4 batch check (scripts/qwen4_pad_check.py and scripts/qwen4_batch_shape_check.py).

    python -P scripts/qwen4_batch_shape_summary.py RESULT_DIR DEPTH_LOG OUT_DIR

RESULT_DIR holds runs.json and vectors.npy of the first script, and DEPTH_LOG holds the printed lines of the
second. Writes OUT_DIR/pad_check.csv, one row per prompt and run with the relative L2 distance of the activation
to the prompt run alone and the stakes score, and OUT_DIR/batch_shape_by_depth.csv. Prints the numbers that the
paper states.

The private datasets hold the inputs: runs.json under ablations/box_files/vast-67823476/pad_check/result/,
vectors.npy under other_captures/vast-67823476/pad_check/result/ of the activations dataset, and the printed
lines of the second script as ablations/box_files/qwen4_batch_shape/batch_shape_by_depth.txt.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

RESULT, DEPTH_LOG, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
PROBE = Path('data/steering_nodefl/Qwen4-35B-A3B.npz')
PADDED = ('pad1', 'pad64', 'pad1024', 'pad1024_eos', 'with_longest')
BUDGET = 2048  # tokens that Qwen4's indexed attention keeps
COLUMNS = ['seq', 'dataset', 'case', 'n_tokens', 'run']
COLUMNS += ['rel_l2_last', 'rel_l2_tail_max', 'rel_l2_tail_median', 'stakes_score']

runs = json.loads((RESULT / 'runs.json').read_text())
vectors = np.load(RESULT / 'vectors.npy').astype(np.float64)
probe = np.load(PROBE, allow_pickle=True)
scores = vectors @ probe['stakes_weight'].astype(np.float64) + float(probe['stakes_bias'])
assert len(runs) == len(vectors)

names = list(dict.fromkeys(r['run'] for r in runs))
seqs = list(dict.fromkeys(r['seq'] for r in runs))
row = {(r['seq'], r['run']): k for k, r in enumerate(runs)}
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / 'pad_check.csv', 'w', newline='') as fh:
    out = csv.writer(fh)
    out.writerow(COLUMNS)
    for k, r in enumerate(runs):
        base = vectors[row[r['seq'], 'alone']]
        again = np.linalg.norm(vectors[k] - base) / np.linalg.norm(base)
        assert abs(again - r['last']) <= 1e-3 * max(r['last'], 1e-6) + 1e-9, (r, again)  # the box's own figure
        identity = [r['seq'], r['dataset'], r['case'], r['n'], r['run']]
        out.writerow(identity + [f'{again:.6g}', r['tail_max'], r['tail_median'], f'{scores[k]:.6f}'])

n_tokens = np.array([runs[row[s, 'alone']]['n'] for s in seqs])
score = {name: np.array([scores[row[s, name]] for s in seqs]) for name in names}
rel = {name: np.array([runs[row[s, name]]['last'] for s in seqs]) for name in names}
sd = score['alone'].std(ddof=1)
change = np.abs(np.stack([score[name] - score['alone'] for name in PADDED], axis=1)) / sd
over = int((n_tokens > BUDGET).sum())
print(f'{len(seqs)} prompts, {n_tokens.min()} to {n_tokens.max()} tokens, {over} over {BUDGET}')
same = bool((score['alone_again'] == score['alone']).all())
print('repeated alone: largest relative L2', rel['alone_again'].max(), '; scores equal', same)
stable = all(bool((score['stable_' + a] == score[a]).all()) for a in ('pad64', 'pad1024'))
print('stable sort equal to the default:', stable)
for name in PADDED:
    short, long_ = rel[name][n_tokens <= BUDGET], rel[name][n_tokens > BUDGET]
    print(
        f'{name:13s} relative L2 median {np.median(rel[name]):.3f} '
        f'(range {rel[name].min():.3f} to {rel[name].max():.3f}; '
        f'up to {BUDGET} tokens {np.median(short):.3f}, over {np.median(long_):.3f}); '
        f'score change {np.abs(score[name] - score["alone"]).mean() / sd:.3f} SD; '
        f'Spearman {spearmanr(score["alone"], score[name]).statistic:.3f}'
    )
print(f'score SD over the prompts {sd:.4f}; mean absolute change over the padded runs {change.mean():.3f} SD')
far = int((change.max(1) > 0.5).sum())
print(f'largest change {change.max():.3f} SD; prompts over half an SD in some padded run: {far}')

depth_rows = [json.loads(line) for line in DEPTH_LOG.read_text().splitlines() if line.startswith('{')]
depths = [key for key in depth_rows[0] if key.startswith('d')]
with open(OUT / 'batch_shape_by_depth.csv', 'w', newline='') as fh:
    out = csv.writer(fh)
    out.writerow(['n_tokens', 'test'] + ['block_' + key[1:] for key in depths])
    for r in depth_rows:
        out.writerow([r['n'], r['test']] + [r[key] for key in depths])
tests = {(r['n'], r['test']): r for r in depth_rows}
prompts = list(dict.fromkeys(r['n'] for r in depth_rows))
changed = [r for r in depth_rows if r['test'] not in ('alone_again', 'row0_vs_row1_in_one_batch')]
first = max(r[depths[0]] for r in changed)
print(f'{len(prompts)} prompts by depth; largest change after the first block {first}')
print('two identical rows without padding, block 28:', [tests[n, 'two_identical_rows']['d28'] for n in prompts])
print('smallest change at block 28 over the tests:', min(r['d28'] for r in changed))
for a, b in (('left_pad1', 'left_pad1_other_id'), ('two_identical_rows', 'beside_padded_short_partner')):
    print(f'{a} against {b} at block 28:', [(tests[n, a]['d28'], tests[n, b]['d28']) for n in prompts])
