"""Run the ablation grid on one configuration (see stakes_score.methods.grid).

    python -m stakes_score.methods --model gemma-4-31B-it
    python -m stakes_score.methods --model gemma-4-31B-it --only paper lda nested

Every registered method and every runner by default. The exit status is nonzero if any failed.
"""

import argparse
import sys
from pathlib import Path


def main(argv=None):
    """Run the method grid from the command line."""
    from stakes_score import runs
    from stakes_score.config import load_config
    from stakes_score.methods import METHODS, RUNNERS
    from stakes_score.methods.grid import OUTPUT_DIR, run

    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--model', required=True, help="the model's folder under --models-dir")
    for name in ('generator', 'judge', 'layer', 'position'):
        parser.add_argument(
            f'--{name}', default=getattr(runs.RunSpec, name), help=f'default: {getattr(runs.RunSpec, name)}'
        )
    parser.add_argument(
        '--only',
        nargs='+',
        default=[*METHODS, *RUNNERS],
        help=f'methods {", ".join(METHODS)}; runners {", ".join(RUNNERS)}',
    )
    parser.add_argument(
        '--config', type=Path, default=runs.ROOT / 'config.yaml', help='the fit settings (default: config.yaml)'
    )
    parser.add_argument(
        '--models-dir',
        type=Path,
        default=runs.MODELS_DIR,
        help='folder of the per-model sites (activation caches and fits)',
    )
    parser.add_argument('--results-dir', type=Path, default=runs.RESULTS_DIR, help='folder of the evaluation results')
    parser.add_argument('--output', type=Path, default=OUTPUT_DIR, help='output folder')
    parser.add_argument('--force', action='store_true', help='rerun entries that exist')
    args = parser.parse_args(argv)

    base = runs.RunSpec(args.model, args.generator, args.judge, args.layer, args.position)
    status = run(
        base, args.only, load_config(args.config).fit, args.models_dir, args.results_dir, args.output, args.force
    )
    print('\nSummary:')
    for name, outcome in status.items():
        print(f'  {name}: {outcome}')
    print(f'Table: {args.output / "table.csv"}')
    return 0 if all(not o.startswith('failed') for o in status.values()) else 1


if __name__ == '__main__':
    sys.exit(main())
