"""Label-permutation control of the paper's readout (stakes_score.permutation), one model at a time.

    python permutation_control.py --models Mistral-Small-3.2-24B-Instruct-2506 --permutations 999
    python permutation_control.py --models gemma-4-31B-it --permutations 3      # timing only
    python permutation_control.py --table-only                                 # rebuild table.csv

Per model it reads the training and evaluation activations at layer 0.7 and the last token from
<boxes-dir>/runpod-*/files/workspace/stakes/out/sites_layers/<model>/, fits the PCA and the
deflation once, fits the probe on the true labels (observed.json) and on each permutation, and
appends one row per permutation to <out-dir>/<model>/null.csv as it finishes, so a rerun resumes.
The permutations come from one generator seeded by --seed, so permutation i is the same in every
run. <out-dir>/table.csv holds, per model and metric, the observed value, the null mean, 95th and
99th percentile and p = (1 + #null >= observed) / (1 + N), from every model whose null.csv holds
exactly --permutations rows; --paper-copy also writes it there.
"""

import os

for _name in (
    'OMP_NUM_THREADS',
    'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS',
    'VECLIB_MAXIMUM_THREADS',
    'NUMEXPR_NUM_THREADS',
):
    os.environ.setdefault(_name, '2')

import argparse
import json
import multiprocessing
import pickle
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def repo_relative(path) -> str:
    """A path inside the repository as a path from its root, so outputs never record the machine they ran on."""
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else f'/path/to/{path.name}'
MAIN = ROOT.parents[1] if ROOT.parent.name == 'worktree' else ROOT
EXTERNAL = ('models_under_pressure', 'mup_anthropic_hh', 'mup_aya_redteaming', 'mup_mental_health')
METRICS = [
    'ladder_rho',
    'cv_rho',
    'cv_nll',
    *[f'{name}_{m}' for name in EXTERNAL for m in ('auroc', 'tpr_1pct_fpr')],
    'guttman_between_class_share',
    'guttman_cosine_fit',
    'guttman_pattern',
]
PAPER_ROW = MAIN / 'out' / 'ablations' / 'entries'

_PREP = None


def model_dir(boxes_dir, model):
    found = sorted(Path(boxes_dir).glob(f'runpod-*/files/workspace/stakes/out/sites_layers/{model}'))
    found = [d for d in found if (d / 'activations' / 'training').is_dir()]
    if len(found) != 1:
        raise FileNotFoundError(f'{model}: {len(found)} activation folders under {boxes_dir}')
    return found[0]


def prepare(model, boxes_dir, config_path, path):
    """Fit the label-free stages once and pickle what every permutation needs to `path`."""
    from stakes_score import corpora, sites
    from stakes_score.config import load_config
    from stakes_score.fit import fit_deflated, inference_rows
    from stakes_score.metrics import REFERENCE
    from stakes_score.runs import RunSpec, training_fit

    spec = RunSpec(model)
    directory = model_dir(boxes_dir, model)
    start = time.perf_counter()
    rows, X, fit = training_fit(spec, load_config(config_path).fit, directory)
    stages = fit_deflated(fit, rows, X)
    del X
    evaluation = {}
    for name in (REFERENCE, *EXTERNAL):
        assert name in corpora.INFERENCE
        records, X = sites.load(directory, 'inference', name, spec.layer, spec.position)
        evaluation[name] = (
            inference_rows(records).drop(columns='text'),
            stages.coordinates(np.asarray(X, np.float64))[1],
        )
    prep = dict(
        model=model,
        directory=str(directory),
        spec=spec,
        fit=fit,
        rows=rows.drop(columns='text'),
        D=stages.D,
        weights=stages.weights,
        deflated=int(stages.filters.shape[1]),
        evaluation=evaluation,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix('.tmp'), 'wb') as stream:
        pickle.dump(prep, stream)
    path.with_suffix('.tmp').replace(path)
    print(
        f'{model}: prepared {len(rows):,} rows, {stages.D.shape[1]} PCs, '
        f'{prep["deflated"]} deflated ({time.perf_counter() - start:.0f}s)',
        flush=True,
    )
    return prep


def evaluator(evaluation):
    """evaluate(score) -> the results-table metrics of ladder rho and the four MUP sets."""
    from stakes_score.evaluation.corpora import calibration, stakes_labels
    from stakes_score.metrics import REFERENCE, SCORE

    def evaluate(score):
        frames = {name: rows.assign(**{SCORE: score(D)}) for name, (rows, D) in evaluation.items()}
        out = dict(ladder_rho=calibration(frames[REFERENCE], frames)['all']['spearman']['mean'])
        for name in EXTERNAL:
            result = stakes_labels(frames[name], frames)
            out[f'{name}_auroc'] = result['auroc']
            out[f'{name}_tpr_1pct_fpr'] = result['tpr_at_1pct_fpr']
        return out

    return evaluate


def _init(path):
    global _PREP
    from threadpoolctl import threadpool_limits

    threadpool_limits(int(os.environ['VECLIB_MAXIMUM_THREADS']))
    with open(path, 'rb') as stream:
        _PREP = pickle.load(stream)
    _PREP['evaluate'] = evaluator(_PREP['evaluation'])


def _fit(task):
    from stakes_score.permutation import fit_once

    index, y = task
    p = _PREP
    start = time.perf_counter()
    out = fit_once(p['fit'], p['rows'], p['D'], y, p['evaluate'], p['weights'])
    return dict(permutation=index, **out, seconds=time.perf_counter() - start)


def run_model(model, args):
    from stakes_score.fit import classes
    from stakes_score.permutation import labels_hash, permutations

    out = args.out_dir / model
    prep_path = out / 'prep.pkl'
    prep = (
        pickle.loads(prep_path.read_bytes())
        if prep_path.is_file()
        else prepare(model, args.boxes_dir, args.config, prep_path)
    )
    rows, fit = prep['rows'], prep['fit']
    null_path, observed_path = out / 'null.csv', out / 'observed.json'

    ctx = multiprocessing.get_context('spawn')
    with ctx.Pool(args.workers, initializer=_init, initargs=(str(prep_path),)) as pool:
        if not observed_path.is_file():
            observed = pool.apply(_fit, ((0, classes(rows)),))
            observed |= dict(
                model=model,
                directory=repo_relative(prep['directory']),
                deflated=prep['deflated'],
                excluded_tasks=list(fit.ordinal_exclude_tasks),
                training_rows=len(rows),
                training_tasks=int(rows['task'].nunique()),
            )
            paper = PAPER_ROW / f'{prep["spec"].id}.json'
            if paper.is_file():
                row = json.loads(paper.read_text())
                observed['paper_row'] = {m: row.get(m) for m in METRICS if m in row}
            observed_path.write_text(json.dumps(observed, indent=1) + '\n')
            print(
                f'{model}: observed {json.dumps({m: observed[m] for m in METRICS})} ({observed["seconds"]:.1f}s)',
                flush=True,
            )
            for metric, value in observed.get('paper_row', {}).items():
                print(f'  vs paper row {metric}: {value} (here {observed[metric]})', flush=True)

        labels = permutations(rows, fit.ordinal_exclude_tasks, args.permutations, args.seed)
        done = pd.read_csv(null_path) if null_path.is_file() else pd.DataFrame()
        if len(done):
            mismatch = [i for i, h in zip(done['permutation'], done['labels']) if labels_hash(labels[i - 1]) != h]
            if mismatch:
                raise ValueError(f'{null_path}: permutations {mismatch[:5]} were drawn otherwise.')
        finished = set(done.get('permutation', []))
        pending = [(i, labels[i - 1]) for i in range(1, args.permutations + 1) if i not in finished]
        print(f'{model}: {len(finished)} permutations done, {len(pending)} to run', flush=True)
        start, header = time.perf_counter(), not null_path.is_file()
        with open(null_path, 'a') as stream:
            for count, result in enumerate(pool.imap_unordered(_fit, pending), 1):
                pd.DataFrame([result]).to_csv(stream, header=header, index=False)
                stream.flush()
                header = False
                if count % args.progress == 0 or count == len(pending):
                    elapsed = time.perf_counter() - start
                    print(
                        f'{model}: {count}/{len(pending)} ({elapsed:.0f}s, '
                        f'{elapsed / count:.1f}s each wall, {result["seconds"]:.1f}s per fit)',
                        flush=True,
                    )
    null = pd.read_csv(null_path).sort_values('permutation', ignore_index=True)
    null.to_csv(null_path, index=False)


def build_table(args):
    from stakes_score.permutation import summary_table

    tables, missing = [], []
    for out in sorted(p for p in args.out_dir.iterdir() if p.is_dir()):
        null_path, observed_path = out / 'null.csv', out / 'observed.json'
        if not (null_path.is_file() and observed_path.is_file()):
            missing.append(out.name)
            continue
        null = pd.read_csv(null_path)
        if len(null) != args.permutations or set(null['permutation']) != set(range(1, args.permutations + 1)):
            missing.append(f'{out.name} ({len(null)} permutations)')
            continue
        observed = json.loads(observed_path.read_text())
        tables.append(summary_table(observed, null, METRICS).assign(model=out.name))
    if missing:
        print(f'not in the table: {missing}', flush=True)
    if not tables:
        return None
    table = pd.concat(tables, ignore_index=True)
    table = table[['model', *[c for c in table.columns if c != 'model']]]
    table.to_csv(args.out_dir / 'table.csv', index=False)
    if args.paper_copy:
        shutil.copyfile(args.out_dir / 'table.csv', args.paper_copy)
    print(f'table: {args.out_dir / "table.csv"} ({len(table)} rows)', flush=True)
    return table


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--models', nargs='*', default=[], help='models to run (default: all nine)')
    parser.add_argument('--permutations', type=int, default=999, help='label permutations per test')
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    parser.add_argument('--workers', type=int, default=4, help='parallel worker processes')
    parser.add_argument('--progress', type=int, default=25, help='print progress every this many permutations')
    parser.add_argument(
        '--boxes-dir', type=Path, default=MAIN / 'out' / 'boxes', help='folder of the captures pulled from the boxes'
    )
    parser.add_argument(
        '--out-dir', type=Path, default=MAIN / 'out' / 'ablations' / 'permutation', help='output folder'
    )
    parser.add_argument('--config', type=Path, default=ROOT / 'config.yaml', help='pipeline config file')
    parser.add_argument('--paper-copy', type=Path, help='also copy table.csv to this path')
    parser.add_argument(
        '--table-only', action='store_true', help='rebuild table.csv from the saved results, run nothing'
    )
    args = parser.parse_args(argv)
    if not args.table_only:
        for model in args.models:
            run_model(model, args)
    build_table(args)
    return 0


if __name__ == '__main__':
    sys.exit(main())
