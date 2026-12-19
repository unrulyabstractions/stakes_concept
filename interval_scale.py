"""Is the stakes readout an interval scale of the logarithm of the stated amount?

    python interval_scale.py --models gemma-4-31B-it Qwen3.8-27B \\
                             --fits-dir FITS [FITS ...] --sites-dir SITES [SITES ...]

--fits-dir names folders of fitted models (<folder>/<model>/{pca,deflation,bcpc,ordinal,bootstrap}) and
--sites-dir folders of cached activations (<folder>/<model>/activations), both searched in order. The first
--sites-dir that holds a model's training activations must be the capture its fit was trained on; the run
recomputes the saved arc lengths from it and stops if they differ. Another corpus whose metadata states
family, kind and amount is added with --corpora, and 'a+b' analyses two corpora as one, e.g.
severity_doubling+severity_doubling_extra. A capture folder other than the fit's must hold severity_nonmonotonic
too: its positions are compared with the fit's capture (drift.csv) before the folder is used. Nothing is fitted or downloaded.
The tables and the figure go under --out-dir (stakes_score/interval_scale.py).
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main(argv=None):
    from stakes_score import interval_scale

    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--models', nargs='+', required=True, help='model names, as in configs/models.yaml')
    parser.add_argument(
        '--fits-dir',
        type=Path,
        nargs='+',
        required=True,
        help='folders of the fitted readouts, one per model or one for all',
    )
    parser.add_argument(
        '--sites-dir',
        type=Path,
        nargs='+',
        required=True,
        help='folders of the activation sites, one per model or one for all',
    )
    parser.add_argument(
        '--corpora', nargs='+', default=list(interval_scale.DEFAULT_CORPORA), help='evaluation corpora to use'
    )
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'out' / 'interval_scale', help='output folder')
    parser.add_argument('--resamples', type=int, default=1000, help='bootstrap resamples for the intervals')
    parser.add_argument('--simulations', type=int, default=300, help='simulated readouts per shape; 0: none')
    parser.add_argument('--workers', type=int, default=1, help='models analysed at once')
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    args = parser.parse_args(argv)
    interval_scale.run(
        args.models,
        args.sites_dir,
        args.fits_dir,
        args.out_dir,
        args.corpora,
        args.resamples,
        args.seed,
        args.simulations,
        args.workers,
    )
    return 0


if __name__ == '__main__':
    sys.exit(main())
