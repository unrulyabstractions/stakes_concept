"""Rows of the results table for the `linear` and `ordinal-bcpc` readouts, from the stored principal coordinates.

    python scripts/refit_readouts_from_pca.py --out-dir out/ablations/fold_refits

Both methods see the activations only through the weighted PCA, which reads no stakes label, so the coordinates
stored under out/paper_tables/**/pca/ give the rows that evaluate.py gives from the activations. Writes one row
per model and method to <out-dir>/rows.csv, and refuses to replace it. The paper's readout is refitted too,
so that its row can be compared with the stored one.

    python scripts/refit_readouts_from_pca.py --copies

then writes, beside each table that holds these readouts, a copy with their new rows and every other value as
stored (COPIES).
"""

import os

for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_name, '2')

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
METHODS = ('paper', 'linear', 'ordinal-bcpc')
EXTERNAL = ('models_under_pressure', 'mup_anthropic_hh', 'mup_aya_redteaming', 'mup_mental_health')
COPIES = {  # stored table: its copy with the new rows
    'for_paper/method_ablation.csv': 'for_paper/method_ablation_fold_refits.csv',
    'out/ablations/table.csv': 'out/ablations/table_fold_refits.csv',
    'out/curve_probes/table.csv': 'out/curve_probes/table_fold_refits.csv',
}


def stored(directory):
    """(training rows, Z, {corpus: (rows, Z)}) of a fit folder with pca/ and ordinal/ inside."""
    from stakes_score import corpora, fit

    table = pd.read_parquet(directory / 'pca' / 'training.parquet')
    axes = [c for c in table if c.startswith('PC_')]
    evaluation = {}
    for name in corpora.INFERENCE:
        rows = pd.read_parquet(directory / 'ordinal' / 'inference' / f'{name}.parquet')
        Z = pd.read_parquet(directory / 'pca' / 'inference' / f'{name}.parquet')[axes].to_numpy(np.float64)
        if len(rows) != len(Z):
            raise ValueError(f'{directory.name} {name}: {len(rows)} rows, {len(Z)} coordinates')
        evaluation[name] = rows, Z
    rows = table[fit.TRAINING_KEYS].copy()
    rows['template'] = rows['register'] + '--' + rows['template_id']
    return rows, table[axes].to_numpy(np.float64), evaluation


def rows_of(directory, config, wanted=METHODS):
    """The results-table metrics of every wanted method of one model."""
    from stakes_score.config import load_config
    from stakes_score.evaluation.corpora import score_corpora
    from stakes_score.fit import Projected
    from stakes_score.methods import METHODS as registry
    from stakes_score.methods import readouts
    from stakes_score.metrics import SCORE
    from stakes_score.results import metrics_row

    fit = load_config(config).fit
    rows, Z, evaluation = stored(directory)
    same = lambda fit, rows, X, *_, **__: Projected(  # noqa: E731 - Z already holds the principal coordinates
        np.zeros(X.shape[1]), np.eye(X.shape[1]), rows, X, readouts.register_weights(rows), None
    )
    sys.modules['stakes_score.methods.paper'].fit_pca = readouts.fit_pca = same
    out = []
    for method in wanted:
        start = time.perf_counter()
        scorer = registry[method](Z, rows, fit)
        results, errors = score_corpora({n: r.assign(**{SCORE: scorer(D)}) for n, (r, D) in evaluation.items()})
        if errors:
            raise RuntimeError(f'{directory.name} {method}: {errors}')
        out.append(
            dict(model=directory.name, method=method, lam=scorer.info['lam'], converged=scorer.info.get('converged'))
            | metrics_row(results)
        )
        print(f'{directory.name} {method}: {time.perf_counter() - start:.0f} s', flush=True)
    return out


def with_new_rows(table, new):
    """`table` (text cells) with the metrics of the refitted methods from `new`; the wide table has one column per
    model and metric, the long ones one row per model and method."""
    table = table.copy()
    metrics = [c for c in new if c not in ('model', 'method', 'lam', 'converged')]
    for _, row in new[new['method'] != 'paper'].iterrows():
        values = {c: row[c] for c in metrics}
        for end, name in (('auroc', 'ext_auroc'), ('tpr_1pct_fpr', 'ext_tpr')):
            values[name] = np.mean([row[f'{n}_{end}'] for n in EXTERNAL])
        at = table['method'] == row['method']
        if 'model' in table:
            at &= table['model'] == row['model']
        else:
            values = {f'{row["model"]}__{c}': v for c, v in values.items()}
        values = {c: v for c, v in values.items() if c in table}
        for column, value in values.items():
            table.loc[at, column] = repr(float(value))
    return table


def write_copies(new):
    for source, copy in COPIES.items():
        if (ROOT / copy).exists():
            raise FileExistsError(copy)
        table = pd.read_csv(ROOT / source, dtype=str, keep_default_na=False)
        with_new_rows(table, new).to_csv(ROOT / copy, index=False)
        print(copy)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--fits', type=Path, default=ROOT / 'out' / 'paper_tables', help='folder that holds the fits')
    parser.add_argument('--config', type=Path, default=ROOT / 'config.yaml')
    parser.add_argument('--model', action='append', default=[], help='model name (repeatable; default all)')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'out' / 'ablations' / 'fold_refits')
    parser.add_argument('--copies', action='store_true', help='write the copies of the stored tables from rows.csv')
    args = parser.parse_args(argv)
    path = args.out_dir / 'rows.csv'
    if args.copies:
        return write_copies(pd.read_csv(path))
    if path.exists():
        parser.error(f'{path} exists; choose another --out-dir')
    found = {}
    for file in sorted(args.fits.rglob('pca/training.parquet')):
        if not args.model or file.parents[1].name in args.model:
            found[file.parents[1].name] = file.parents[1]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [r for model in pool.map(rows_of, found.values(), [args.config] * len(found)) for r in model]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f'{len(rows)} rows of {len(found)} models: {path}')


if __name__ == '__main__':
    main()
