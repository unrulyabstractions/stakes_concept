"""The ablation grid: every registered method and every generalization runner on one
configuration's cached activations, each giving the results row of evaluate.py plus its own
numbers.

    python -m stakes_score.methods --model M [--only NAME ...] [--generator G --judge J ...]

A method (METHODS) is fitted on every training row and scored on every evaluation set; its row
is the row evaluate.py --method NAME writes, and is also written to the results table. A runner
(RUNNERS) refits the paper's method on each split of generalization.py; its metric columns are
the mean over splits of each split's results row on the evaluation sets.

Written under --output (default out/ablations):
    entries/<run id>.json   one entry: the run spec, kind (method or runner), fit_seconds,
                            evaluate_seconds, the results row's metric columns, then the entry's
                            own numbers:
                              method   info_*   what the fit chose (scorer.info)
                                       train_*  selectivity of its score on the training tasks
                              runner   held-out rho (heldout_*), held-out selectivity
                                       (heldout_partial_rho_stakes, ...), the splits and their
                                       test rho; nested also fixed_stages_*, the contrast that
                                       fits PCA and deflation once on every task
    table.csv               every entry, rebuilt from the entries
An entry whose file exists is skipped unless --force.
"""
import json
import time
import traceback
from dataclasses import replace

import numpy as np
import pandas as pd

from .. import results, runs
from ..corpora.training.task_set import load_tasks, task_set_dir
from ..evaluation.corpora import score_corpora
from ..metrics import SCORE, summary
from . import METHODS, confounds, generalization

RUNNERS = {
    'registers': lambda rows, table: generalization.register_splits(rows),
    'domains': lambda rows, table: generalization.domain_splits(
        rows, {task: meta['domain'] for task, meta in table.items()}),
    'nested': lambda rows, table: generalization.nested_splits(rows),
    **{f'curve-{round(100 * share)}': (lambda rows, table, share=share:
                                       generalization.curve_splits(rows, share))
       for share in generalization.CURVE_SHARES},
}
OUTPUT_DIR = runs.ROOT / 'out' / 'ablations'


def scored(scorer, evaluation):
    """(metrics, errors) of evaluation.corpora on every evaluation set scored by `scorer`."""
    frames = {name: rows.assign(**{SCORE: np.asarray(scorer(X), np.float64)})
              for name, (rows, X) in evaluation.items()}
    return score_corpora(frames)


def _prefixed(prefix, values):
    return {f'{prefix}{key}': value for key, value in values.items()}


def method_entry(spec, rows, X, evaluation, fit_config, task_table, results_dir):
    """Fit method spec.method on every training row; its results row (also written to
    results_dir) with its own numbers."""
    start = time.perf_counter()
    scorer = METHODS[spec.method](X, rows, fit_config)
    fit_seconds = time.perf_counter() - start
    metrics, errors = scored(scorer, evaluation)
    row = results.make_row(spec, metrics, errors, len(rows), rows['task'].nunique(),
                           {name: len(r) for name, (r, _) in evaluation.items()})
    results.write_row(results_dir, row)
    return dict(row, kind='method', fit_seconds=fit_seconds,
                evaluate_seconds=time.perf_counter() - start - fit_seconds,
                **_prefixed('info_', getattr(scorer, 'info', {})),
                **_prefixed('train_', confounds.selectivity(np.asarray(scorer(X)), rows,
                                                            task_table)))


def runner_entry(spec, rows, X, evaluation, fit_config, task_table):
    """Refit the paper's method on each split of runner spec.method; the mean of the splits'
    results rows with the held-out numbers."""
    start = time.perf_counter()
    splits = RUNNERS[spec.method](rows, task_table)
    score, records, scorers = generalization.held_out(METHODS['paper'], X, rows, fit_config,
                                                      splits)
    extra = dict(splits=len(splits),
                 split_test_rho=summary(r['test_rho'] for r in records),
                 **generalization.heldout_stats(score, rows),
                 **_prefixed('heldout_', confounds.selectivity(score, rows, task_table)))
    if spec.method == 'nested':
        fixed = generalization.fixed_stages(X, rows, fit_config)
        extra |= _prefixed('fixed_stages_', generalization.heldout_stats(fixed, rows))
    fit_seconds = time.perf_counter() - start
    fold_rows = [results.metrics_row(scored(scorer, evaluation)[0])
                 for scorer in scorers.values()]
    means = {}
    for column in fold_rows[0]:
        values = [r[column] for r in fold_rows if r[column] is not None]
        means[column] = float(np.mean(values)) if values else None
    spec_fields = {column: getattr(spec, column) for column in results.SPEC_COLUMNS
                   if column != 'id'}
    return dict(id=spec.id, **spec_fields, **means, kind='runner', fit_seconds=fit_seconds,
                evaluate_seconds=time.perf_counter() - start - fit_seconds, **extra)


def _json(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f'{type(value).__name__} is not JSON serializable')


def rebuild_table(output_dir):
    """table.csv of every entry under output_dir, sorted by id; returns it."""
    entries = [json.loads(p.read_text(encoding='utf-8'))
               for p in sorted((output_dir / 'entries').glob('*.json'))]
    table = pd.json_normalize(entries, sep='_')
    if len(table):
        first = [c for c in results.SPEC_COLUMNS + ['kind', 'fit_seconds', 'evaluate_seconds']
                 + results.METRIC_COLUMNS if c in table]
        table = table[first + [c for c in table.columns if c not in first]].sort_values('id')
    table.to_csv(output_dir / 'table.csv', index=False)
    return table


def run(base, names, fit_config, models_dir=runs.MODELS_DIR, results_dir=runs.RESULTS_DIR,
        output_dir=OUTPUT_DIR, force=False):
    """Run every method or runner in `names` on the configuration `base` (its method field is
    replaced by each name); return {name: outcome}."""
    unknown = sorted(set(names) - set(METHODS) - set(RUNNERS))
    if unknown:
        raise ValueError(f'Unknown names {unknown}; methods {sorted(METHODS)}, '
                         f'runners {sorted(RUNNERS)}')
    model_dir = models_dir / base.model
    rows, X = runs.training_data(base, model_dir)
    present = set(rows['task'])
    fit_config = replace(fit_config, ordinal_exclude_tasks=tuple(
        t for t in fit_config.ordinal_exclude_tasks if t in present))
    evaluation = runs.evaluation_data(base, model_dir)
    task_table = load_tasks(task_set_dir(base.generator) / 'tasks.csv')
    status = {}
    for name in names:
        spec = replace(base, method=name)
        path = output_dir / 'entries' / f'{spec.id}.json'
        if path.is_file() and not force:
            status[name] = 'skipped: entry exists'
            continue
        print(f'== {spec.id} ==', flush=True)
        try:
            if name in METHODS:
                entry = method_entry(spec, rows, X, evaluation, fit_config, task_table,
                                     results_dir)
            else:
                entry = runner_entry(spec, rows, X, evaluation, fit_config, task_table)
        except Exception as exc:
            traceback.print_exc()
            status[name] = f'failed: {type(exc).__name__}: {exc}'
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(entry, indent=1, default=_json) + '\n', encoding='utf-8')
        status[name] = (f'complete ({entry["fit_seconds"]:.1f}s fit, '
                        f'{entry["evaluate_seconds"]:.1f}s evaluate)')
        rebuild_table(output_dir)
    return status
