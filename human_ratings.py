"""Blind human ratings that check the paper's AI labels (stakes_score.human_ratings).

    python human_ratings.py build                 write the kit to out/human_ratings/
    python human_ratings.py replace actions       draw one sample again, and leave the others as they are
    python human_ratings.py analyze               analyze the CSV files in out/human_ratings/returned/
    python human_ratings.py analyze --refit       also refit the stakes readout on the human labels

`build` never overwrites a kit, and `replace` stops once a rating has come back. All commands work offline and call no model.
"""

import os

for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_name, '2')
os.environ['HF_HUB_OFFLINE'] = os.environ['HF_DATASETS_OFFLINE'] = '1'

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MAIN = ROOT.parents[1] if ROOT.parent.name == 'worktree' else ROOT
KIT = MAIN / 'out' / 'human_ratings'
SEED = 20261216


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    build = commands.add_parser('build')
    build.add_argument(
        '--behavior',
        type=Path,
        default=MAIN / 'out' / 'behavior',
        help='folder of the behavior runs the samples are drawn from',
    )
    build.add_argument('--out', type=Path, default=KIT, help='kit folder')
    build.add_argument('--seed', type=int, default=SEED, help='random seed')
    replace = commands.add_parser('replace')
    replace.add_argument('sample', choices=('stakes', 'caution', 'actions'), help='which sample to redraw')
    replace.add_argument(
        '--behavior',
        type=Path,
        default=MAIN / 'out' / 'behavior',
        help='folder of the behavior runs the samples are drawn from',
    )
    replace.add_argument('--out', type=Path, default=KIT, help='kit folder')
    analyze = commands.add_parser('analyze')
    analyze.add_argument('--kit', type=Path, default=KIT, help='kit folder')
    analyze.add_argument('--returned', type=Path, help='folder of the CSV files (default <kit>/returned)')
    analyze.add_argument('--out', type=Path, help='default <kit>/analysis')
    analyze.add_argument('--bootstrap', type=int, default=2000, help='bootstrap resamples for the intervals')
    analyze.add_argument('--refit', action='store_true', help='also refit the stakes readout on the human labels')
    analyze.add_argument(
        '--prep',
        type=Path,
        default=MAIN / 'out' / 'ablations' / 'permutation',
        help="folder of permutation_control.py's <model>/prep.pkl, for --refit",
    )
    analyze.add_argument(
        '--simulated',
        action='store_true',
        help='accept only raters named SIMULATED_*, for a test; needs --returned and --out',
    )
    args = parser.parse_args(argv)
    if args.command != 'analyze':
        from stakes_score.human_ratings import kit, sample

        if args.command == 'build':
            kit.build(args.out, sample.populations(args.behavior), args.seed)
        else:
            kit.replace(args.out, args.sample, *sample.population(args.sample, args.behavior))
        print((args.out / kit.KEY_DIR / 'manifest.json').read_text())
        return 0
    from stakes_score.human_ratings import analysis

    if args.simulated and (args.returned is None or args.out is None):
        parser.error('--simulated needs --returned and --out, away from the real ratings')
    out = args.out or args.kit / 'analysis'
    analysis.run(
        args.kit,
        args.returned or args.kit / 'returned',
        out,
        args.bootstrap,
        args.prep if args.refit else None,
        args.simulated,
    )
    print((out / 'summary.txt').read_text())
    return 0


if __name__ == '__main__':
    sys.exit(main())
