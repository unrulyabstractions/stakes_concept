"""Run a sweep of one model, or draw the sweeps' figures.

    python -m stakes_score.sweeps layers --model gemma-4-31B-it      # every layer at 'last'
    python -m stakes_score.sweeps positions --model gemma-4-31B-it   # every position at 4 depths
    python -m stakes_score.sweeps figures                            # from out/sweeps/*.csv

Tables go to out/sweeps/<model>__<sweep>.csv, figures to out/sweeps/figures/: depth_lines.pdf
(every model's layers sweep) and <model>__positions.pdf (one per positions sweep).
"""
import argparse
import sys
from pathlib import Path


def draw(out_dir):
    """Write every figure of the sweep tables in `out_dir`; return the paths written."""
    import pandas as pd

    from ..figures.style import pdf
    from . import figures

    folder = out_dir / 'figures'
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    layers = {path.name.split('__')[0]: pd.read_csv(path, dtype={'layer': str})
              for path in sorted(out_dir.glob('*__layers.csv'))}
    if layers:
        written.append(folder / 'depth_lines.pdf')
        written[-1].write_bytes(pdf(figures.depth_lines(layers)))
    for path in sorted(out_dir.glob('*__positions.csv')):
        written.append(folder / f'{path.stem}.pdf')
        written[-1].write_bytes(pdf(figures.position_heatmap(pd.read_csv(path, dtype={'layer': str}))))
    return written


def main(argv=None):
    """Run one sweep, or draw its figures, from the command line."""
    from ..runs import MODELS_DIR, RESULTS_DIR
    from . import OUT_DIR, SWEEPS, run

    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('sweep', choices=[*SWEEPS, 'figures'], help='sweep to run, or figures to draw them all')
    parser.add_argument('--model', help="the model's folder under --models-dir")
    parser.add_argument('--models-dir', type=Path, default=MODELS_DIR,
                        help='folder of the per-model sites (activation caches and fits)')
    parser.add_argument('--results-dir', type=Path, default=RESULTS_DIR, help='folder of the evaluation results')
    parser.add_argument('--out-dir', type=Path, default=OUT_DIR, help='output folder')
    parser.add_argument('--config', type=Path, help='fit settings for evaluate.py')
    parser.add_argument('--force', action='store_true', help='rerun configurations with a row')
    args = parser.parse_args(argv)
    if args.sweep == 'figures':
        for path in draw(args.out_dir):
            print(f'Drew {path}')
        return 0
    if not args.model:
        parser.error('a sweep needs --model')
    _, complete = run(args.sweep, args.model, args.models_dir, args.results_dir, args.out_dir,
                      args.config, args.force)
    return 0 if complete else 1


if __name__ == '__main__':
    sys.exit(main())
