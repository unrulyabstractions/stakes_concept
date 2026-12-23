"""The baselines of Models Under Pressure by depth, as one table of point estimates.

Reads, under --out-root (default: out/):
    mup_baseline*/<model>.csv                       their mean and last-token probes (mup_baseline.py)
    token_probes/<model>/results.csv                their token-pooling probes at depth 0.7
    token_probes/<model>/depth_<d>/results.csv      the same at another depth (token_probes.py --depths)
    sweeps/<model>__layers.csv                      our stakes probe at every block, at the final prompt token
    text_baselines/metrics.csv                      the probes that see only the text
Writes for_paper/mup_baseline_depths.csv: one row per model, depth, probe, position, input and test set, with
AUROC and the true-positive rate at 1% false positives, each a mean over the training seeds. The text-only rows
have no model and no depth. A model and depth whose probes are not trained yet has rows of the stakes probe only;
the script prints them.

Run:  PYTHONPATH=$PWD .venv/bin/python -P for_paper/mup_depths_table.py [--out-root OUT] [--csv FILE]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS = (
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
LOOPED = {'Inkling-2-Mini': (24, 6, 18, 3)}  # blocks, looped core, passes (stakes_score/loop.py)
TEXT = ('word_count', 'tfidf_word', 'tfidf_char', 'e5', 'e5_paper')
DEPTHS = ('0.3', '0.5', '0.7')
METRICS = ['auroc', 'tpr_1pct_fpr']
KEY = ['model', 'depth', 'probe', 'position', 'input', 'test_set']


def linear(out: Path) -> pd.DataFrame:
    """The mean and last-token probes of every capture; a table without a depth column is of depth 0.7."""
    frames = [
        pd.read_csv(path)
        for folder in ('mup_baseline', 'mup_baseline_llama', 'mup_baseline_depths')
        for path in sorted((out / folder).glob('*.csv'))
        if path.name != 'table.csv'
    ]
    table = pd.concat([f if 'depth' in f else f.assign(depth=0.7) for f in frames], ignore_index=True)
    return table[[*KEY, *METRICS]]


def pooling(out: Path) -> pd.DataFrame:
    """The token-pooling probes, averaged over seeds."""
    paths = sorted((out / 'token_probes').glob('*/results.csv')) + sorted(
        (out / 'token_probes').glob('*/depth_*/results.csv')
    )
    frames = [pd.read_csv(path) for path in paths]
    table = pd.concat([f if 'depth' in f else f.assign(depth=0.7) for f in frames], ignore_index=True)
    table = table.assign(position='every token')
    return table.groupby(KEY, sort=False, as_index=False)[METRICS].mean()


def stakes_probe(out: Path) -> pd.DataFrame:
    """Our stakes probe at the block of each depth, from the layer sweep."""
    from stakes_score import corpora, loop, sites

    rows = []
    for model in MODELS:
        sweep = pd.read_csv(out / 'sweeps' / f'{model}__layers.csv').set_index('layer')
        for depth in DEPTHS:
            if model in LOOPED:
                (application,), _ = loop.resolve(loop.Loop(*LOOPED[model]), depth)
                row = sweep.loc[f'a{application}']
            else:
                row = sweep.loc[f'L{sites.layer_index(depth, len(sweep))}']
            for name in corpora.EXTERNAL:
                rows.append(
                    dict(
                        model=model,
                        depth=float(depth),
                        probe='stakes_probe',
                        position='last',
                        input='raw_residual',
                        test_set=name,
                        **{metric: float(row[f'{name}_{metric}']) for metric in METRICS},
                    )
                )
    return pd.DataFrame(rows)


def text_only(out: Path) -> pd.DataFrame:
    """The text-only probes on the four test sets."""
    from stakes_score import corpora

    table = pd.read_csv(out / 'text_baselines' / 'metrics.csv').set_index('scorer')
    return pd.DataFrame(
        [
            dict(probe=probe, position='text', input='text', test_set=name)
            | {metric: float(table.loc[probe, f'{name}_{metric}']) for metric in METRICS}
            for probe in TEXT
            for name in corpora.EXTERNAL
        ]
    )


def build(out: Path) -> pd.DataFrame:
    table = pd.concat([stakes_probe(out), linear(out), pooling(out), text_only(out)], ignore_index=True)
    if table.duplicated(KEY).any() or table[METRICS].isna().any().any():
        raise ValueError('a row is repeated or has no value')
    return table[[*KEY, *METRICS]].sort_values(KEY, kind='stable', ignore_index=True)


def untrained(table: pd.DataFrame) -> list[tuple[str, str]]:
    """(model, depth) pairs without any probe of theirs."""
    theirs = table[(table['probe'] != 'stakes_probe') & table['model'].notna()]
    done = set(zip(theirs['model'], theirs['depth']))
    return [(model, depth) for model in MODELS for depth in DEPTHS if (model, float(depth)) not in done]


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--out-root', type=Path, default=ROOT / 'out', help='the results folder (default: out/)')
    parser.add_argument('--csv', type=Path, default=ROOT / 'for_paper' / 'mup_baseline_depths.csv', help='output file')
    args = parser.parse_args(argv)
    table = build(args.out_root)
    table.to_csv(args.csv, index=False, float_format='%.6f')
    print(f'{args.csv}: {len(table)} rows')
    for model, depth in untrained(table):
        print(f'not trained yet: {model} at depth {depth}')


if __name__ == '__main__':
    main()
