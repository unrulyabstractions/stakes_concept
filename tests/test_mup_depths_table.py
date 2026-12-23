"""The table of the Models Under Pressure baselines by depth, on small fake result files."""

import pandas as pd

from for_paper import mup_depths_table as t
from stakes_score import corpora


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def _values(auroc):
    return {f'{name}_{m}': auroc for name in corpora.EXTERNAL for m in t.METRICS}


def test_each_depth_reads_its_block_and_new_depths_are_picked_up(tmp_path):
    for model in t.MODELS:
        names = [f'a{k}' for k in range(48)] if model in t.LOOPED else [f'L{k}' for k in range(40)]
        _write(tmp_path / 'sweeps' / f'{model}__layers.csv', [{'layer': n} | _values(int(n[1:]) / 100) for n in names])
    _write(tmp_path / 'text_baselines' / 'metrics.csv', [{'scorer': p} | _values(0.6) for p in t.TEXT])
    probe = dict(model=t.MODELS[0], probe='mean', position='mean-end-1', input='raw_residual', tpr_1pct_fpr=0.1)
    tests = [dict(test_set=name) for name in corpora.EXTERNAL]
    _write(tmp_path / 'mup_baseline' / 'a.csv', [probe | s | dict(auroc=0.8) for s in tests])
    pooled = dict(model=t.MODELS[0], input='rms', probe='attention', tpr_1pct_fpr=0.2)
    seeds = [pooled | s | dict(seed=k, auroc=0.7 + k / 10) for s in tests for k in range(3)]
    _write(tmp_path / 'token_probes' / t.MODELS[0] / 'results.csv', seeds)

    table = t.build(tmp_path)
    ours = table[table['probe'] == 'stakes_probe'].set_index(['model', 'depth', 'test_set'])['auroc']
    blocks = [round(100 * ours[t.MODELS[0], d, 'mup_mental_health']) for d in (0.3, 0.5, 0.7)]
    looped = [round(100 * ours['Inkling-2-Mini', d, 'mup_mental_health']) for d in (0.3, 0.5, 0.7)]
    assert blocks == [12, 20, 28] and looped == [31, 36, 40]
    attention = table[table['probe'] == 'attention']
    assert len(attention) == 4 and (attention['depth'] == 0.7).all() and attention['auroc'].round(6).eq(0.8).all()
    assert (t.MODELS[0], '0.3') in t.untrained(table) and (t.MODELS[0], '0.7') not in t.untrained(table)

    _write(tmp_path / 'mup_baseline_depths' / 'a.csv', [probe | s | dict(depth=0.3, auroc=0.75) for s in tests])
    _write(tmp_path / 'token_probes' / t.MODELS[0] / 'depth_0.5' / 'results.csv', [r | dict(depth=0.5) for r in seeds])
    left = t.untrained(t.build(tmp_path))
    assert len(left) == 24 and not {(t.MODELS[0], d) for d in t.DEPTHS} & set(left)
