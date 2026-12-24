"""Grids and tables of the plan's ablations, run through evaluate.py.

    python scripts/ablation_grid.py methods --model M --out grid.yaml
    python scripts/ablation_grid.py appendix-l --model-dir DIR/Inkling-2-Mini --out grid.yaml
    python scripts/ablation_grid.py judges --model M [--model M2 ...] --out grid.yaml
    python scripts/ablation_grid.py appendix-l-table --model-dir DIR/Inkling-2-Mini \
        --results-dir R --out appendix_l.csv
    python scripts/ablation_grid.py judge-table --results-dir R --out judge_ablation.csv
    python scripts/ablation_grid.py generator-table --results-dir R --reference-dir R0 \
        --out generator_ablation.csv
    python scripts/ablation_grid.py method-table --results-dir R --out method_ablation.csv

methods     every registered method and runner (methods.METHODS, methods.RUNNERS) of one model
appendix-l  the Appendix L layer names (loop.appendix_l) of a looped model, method 'paper'
judges      generator opus-5.5 with every judge that has data/labels/opus-5.5__<judge>.csv,
            and the reference judge, method 'paper'
Every grid row is at --layer (default 0.7) and --position (default last). The tables read the
row.json files evaluate.py wrote under --results-dir, in any subfolder, and keep the rows at --layer
and --position. generator-table puts the
rows of --reference-dir first: the reference generator and judge, fitted on the same capture.
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stakes_score import loop, methods, results, sites  # noqa: E402
from stakes_score.corpora.labeling import label_sets  # noqa: E402

GENERATOR = 'opus-5.5'
LABELS = ROOT / 'data' / 'labels'


def method_names():
    """Every name evaluate.py takes as a method: the methods, then the runners."""
    return list(methods.METHODS) + [n for n in methods.RUNNERS if n not in methods.METHODS]


def judges(labels_dir=LABELS, generator=GENERATOR):
    """The reference judge, then every judge with a label file of `generator`, by name."""
    found = sorted(
        p.stem.removeprefix(f'{generator}__')
        for p in Path(labels_dir).glob(f'{generator}__*.csv')
        if not p.name.endswith('.declined.csv')
    )
    return [label_sets.REFERENCE_JUDGE] + [j for j in found if j != label_sets.REFERENCE_JUDGE]


def model_loop(model_dir):
    """The Loop of a looped model's cache, from any of its training corpora."""
    for path in sorted((Path(model_dir) / 'activations' / 'training').rglob('*.pt')):
        settings = sites.open_cache(path)['settings']
        if 'loop' in settings:
            return loop.Loop(**settings['loop'])
    raise ValueError(f'{model_dir}: no cache holds a loop.')


def methods_grid(model, layer='0.7', position='last'):
    return [
        dict(
            model=model,
            generator=GENERATOR,
            judge=label_sets.REFERENCE_JUDGE,
            layer=layer,
            position=position,
            method=method_names(),
        )
    ]


def appendix_l_grid(model_dir, layer='0.7', position='last'):
    options = loop.appendix_l(model_loop(model_dir), layer)
    return [
        dict(
            model=Path(model_dir).name,
            generator=GENERATOR,
            judge=label_sets.REFERENCE_JUDGE,
            layer=list(options.values()),
            position=position,
            method='paper',
        )
    ]


def judges_grid(models, layer='0.7', position='last', labels_dir=LABELS):
    return [
        dict(
            model=list(models),
            generator=GENERATOR,
            judge=judges(labels_dir),
            layer=layer,
            position=position,
            method='paper',
        )
    ]


def read_rows(results_dir):
    """Every row.json under `results_dir`, as a DataFrame of results.COLUMNS."""
    rows = [json.loads(p.read_text(encoding='utf-8')) for p in sorted(Path(results_dir).rglob('row.json'))]
    return pd.DataFrame(rows, columns=results.COLUMNS)


def rows_at(results_dir, layer, position):
    """The rows of `results_dir` read at `layer` and `position`; ValueError when there are none."""
    rows = read_rows(results_dir)
    kept = rows[(rows['layer'].astype(str) == str(layer)) & (rows['position'] == position)]
    if kept.empty:
        raise ValueError(f'{results_dir}: none of the {len(rows)} rows is at layer {layer}, position {position}.')
    return kept


def appendix_l_table(model_dir, results_dir, layer='0.7', position='last'):
    """One row per Appendix L option, in loop.appendix_l order; a missing run is an empty row."""
    rows = read_rows(results_dir)
    out = []
    for option, name in loop.appendix_l(model_loop(model_dir), layer).items():
        hit = rows[
            (rows['model'] == Path(model_dir).name)
            & (rows['generator'] == GENERATOR)
            & (rows['layer'] == name)
            & (rows['position'] == position)
            & (rows['method'] == 'paper')
            & (rows['judge'] == label_sets.REFERENCE_JUDGE)
        ]
        if len(hit) > 1:
            raise ValueError(f'{len(hit)} rows for layer {name}.')
        values = hit.iloc[0] if len(hit) else pd.Series(dtype=object)
        out.append(
            dict(
                option=option,
                layer=name,
                **{c: values.get(c) for c in results.METRIC_COLUMNS + ['n_train_rows', 'n_train_tasks', 'errors']},
            )
        )
    return pd.DataFrame(out)


def wide_table(rows, keys, order, metrics=tuple(results.METRIC_COLUMNS)):
    """One row per `keys` value, sorted by `order`; columns = n_declined then <model>__<metric>."""
    if rows.duplicated(keys + ['model']).any():
        raise ValueError(f"More than one row for a ({', '.join(keys)}, model).")
    wide = rows.pivot(index=keys, columns='model', values=list(metrics)).swaplevel(axis=1)
    wide = wide[[(m, c) for m in sorted(rows['model'].unique()) for c in metrics]]
    wide.columns = [f'{m}__{c}' for m, c in wide.columns]
    declined = rows.groupby(keys)['n_declined'].first()
    return (
        wide.loc[sorted(wide.index, key=order)]
        .assign(n_declined=declined)
        .reset_index()[keys + ['n_declined'] + list(wide.columns)]
    )


def judge_table(results_dir, layer='0.7', position='last'):
    """Rows = judge of the reference generator's tasks, the reference judge first."""
    rows = rows_at(results_dir, layer, position)
    rows = rows[(rows['generator'] == GENERATOR) & (rows['method'] == 'paper')]
    return wide_table(rows, ['judge'], lambda j: (j != label_sets.REFERENCE_JUDGE, j))


def generator_table(results_dir, reference_dir, layer='0.7', position='last'):
    """Rows = (generator, judge), the reference pair of `reference_dir` first."""
    reference = rows_at(reference_dir, layer, position)
    reference = reference[
        (reference['generator'] == GENERATOR)
        & (reference['method'] == 'paper')
        & (reference['judge'] == label_sets.REFERENCE_JUDGE)
    ]
    rows = rows_at(results_dir, layer, position)
    rows = pd.concat([reference, rows[rows['method'] == 'paper']], ignore_index=True)
    return wide_table(rows, ['generator', 'judge'], lambda k: (k[0] != GENERATOR, *k))


def method_table(results_dir, layer='0.7', position='last'):
    """Rows = method on the reference tasks and labels, 'paper' first, then registry order."""
    rows = rows_at(results_dir, layer, position)
    rows = rows[(rows['generator'] == GENERATOR) & (rows['judge'] == label_sets.REFERENCE_JUDGE)]
    names = method_names()
    return wide_table(rows, ['method'], lambda m: (m != 'paper', names.index(m)))


def write_yaml(grid, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(yaml.safe_dump(grid, sort_keys=False), encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument(
        'kind',
        choices=[
            'methods',
            'appendix-l',
            'judges',
            'appendix-l-table',
            'judge-table',
            'generator-table',
            'method-table',
        ],
        help='grid to run, or table to write',
    )
    parser.add_argument('--model', action='append', default=[], help='model name (repeatable)')
    parser.add_argument('--model-dir', type=Path, help="a looped model's folder (appendix-l)")
    parser.add_argument('--results-dir', type=Path, help='folder of the grid results')
    parser.add_argument('--reference-dir', type=Path, help="the reference pair's rows (generator-table)")
    parser.add_argument('--layer', default='0.7', help='layer, as a fraction of depth (0.7) or an index')
    parser.add_argument('--position', default='last', help='token position of the readout')
    parser.add_argument('--out', type=Path, required=True, help='output path')
    args = parser.parse_args(argv)
    if args.kind == 'methods':
        if len(args.model) != 1:
            parser.error('methods takes one --model.')
        write_yaml(methods_grid(args.model[0], args.layer, args.position), args.out)
    elif args.kind == 'appendix-l':
        write_yaml(appendix_l_grid(args.model_dir, args.layer, args.position), args.out)
    elif args.kind == 'judges':
        write_yaml(judges_grid(args.model, args.layer, args.position), args.out)
    else:
        if args.kind == 'appendix-l-table':
            table = appendix_l_table(args.model_dir, args.results_dir, args.layer, args.position)
        elif args.kind == 'generator-table':
            if args.reference_dir is None:
                parser.error('generator-table takes --reference-dir.')
            table = generator_table(args.results_dir, args.reference_dir, args.layer, args.position)
        elif args.kind == 'method-table':
            table = method_table(args.results_dir, args.layer, args.position)
        else:
            table = judge_table(args.results_dir, args.layer, args.position)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.out, index=False)
    print(args.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
