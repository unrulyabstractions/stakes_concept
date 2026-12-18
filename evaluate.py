"""Evaluate one configuration, or a grid of them, into the one results table.

    python evaluate.py --model gemma-4-31B-it
    python evaluate.py --model gemma-4-31B-it --generator G --judge J --layer 0.7 --position last --method paper
    python evaluate.py --grid grid.yaml

Each configuration fits its method on its training activations, scores every evaluation set and
writes out/results/<spec id>/row.json; out/results/table.csv is rebuilt from every row.json, so
a rerun replaces its row instead of adding one. `--model` is the model's folder under
--models-dir (default out/sites, where capture.py writes), which holds activations/<kind>/<corpus>.pt. Fit settings
are the `fit` section of --config (default config.yaml); bootstrap settings are not used.

A grid file is a list of mappings with the RunSpec fields (model, generator, judge, layer,
position, method). A list value expands into one configuration per item, and the lists of one
mapping are crossed:

    - model: [gemma-4-31B-it, Qwen3.8-27B]
      layer: ['0.4', '0.6', '0.7', '0.8']
    - {model: gemma-4-31B-it, judge: haiku}

A grid skips the configurations whose row.json exists (unless --force), and a failed
configuration is reported without stopping the others. The exit status is nonzero if any failed.
"""
import argparse
import itertools
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def grid_specs(path):
    """The RunSpecs of a grid file, in file order."""
    import yaml

    from stakes_score.runs import FIELDS, RunSpec

    entries = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
        raise ValueError(f'{path}: a grid is a list of mappings.')
    specs = []
    for entry in entries:
        unknown = set(entry) - set(FIELDS)
        if unknown or 'model' not in entry:
            raise ValueError(f'{path}: unknown fields {sorted(unknown)}, or no model, in {entry}')
        values = {k: [str(x) for x in v] if isinstance(v, list) else [str(v)]
                  for k, v in entry.items()}
        specs += [RunSpec(**dict(zip(values, combo)))
                  for combo in itertools.product(*values.values())]
    return list(dict.fromkeys(specs))


def run_grid(specs, fit_config, models_dir, results_dir, force=False):
    """Evaluate every spec whose row is missing (all with `force`); return {spec id: outcome}."""
    from stakes_score import results, runs

    status = {}
    for spec in specs:
        if not force and results.row_path(results_dir, spec.id).is_file():
            status[spec.id] = 'skipped: row exists'
            continue
        print(f'== {spec.id} ==', flush=True)
        try:
            row = runs.evaluate(spec, fit_config, models_dir, results_dir)
            status[spec.id] = 'complete' if not row['errors'] else f'errors: {row["errors"]}'
        except Exception as exc:
            traceback.print_exc()
            status[spec.id] = f'failed: {type(exc).__name__}: {exc}'
    return status


def main(argv=None):
    from stakes_score.runs import MODELS_DIR, RESULTS_DIR, RunSpec

    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument('--model', help="the model's folder under --models-dir")
    target.add_argument('--grid', type=Path, help='a .yaml list of configurations')
    for name in ('generator', 'judge', 'layer', 'position', 'method'):
        parser.add_argument(f'--{name}', default=getattr(RunSpec, name),
                            help=f'default: {getattr(RunSpec, name)}')
    parser.add_argument('--config', type=Path, default=ROOT / 'config.yaml',
                        help='the fit settings (default: config.yaml)')
    parser.add_argument('--models-dir', type=Path, default=MODELS_DIR,
                        help='folder of the per-model sites (activation caches and fits)')
    parser.add_argument('--results-dir', type=Path, default=RESULTS_DIR, help='folder of the evaluation results')
    parser.add_argument('--force', action='store_true',
                        help='with --grid, also rerun configurations whose row exists')
    args = parser.parse_args(argv)

    from stakes_score.config import load_config

    fit_config = load_config(args.config).fit
    if args.grid:
        specs = grid_specs(args.grid)
    else:
        specs = [RunSpec(args.model, args.generator, args.judge, args.layer, args.position,
                         args.method)]
    status = run_grid(specs, fit_config, args.models_dir, args.results_dir,
                      force=args.force or not args.grid)
    print('\nSummary:')
    for run_id, outcome in status.items():
        print(f'  {run_id}: {outcome}')
    print(f'Table: {args.results_dir / "table.csv"}')
    return 0 if all(o == 'complete' or o.startswith('skipped') for o in status.values()) else 1


if __name__ == '__main__':
    sys.exit(main())
