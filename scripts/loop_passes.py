"""Print a looped model's Appendix L layer names and how well its passes agree, from its caches.

    python scripts/loop_passes.py out/sites/Inkling-2-Mini
    python scripts/loop_passes.py out/sites/Inkling-2-Mini --depth 0.7 --position last \
        --corpora training/bare inference/severity_null

The agreement is the check that pooling a block by its mean over passes presumes: the mean cosine
between the block's captures on two passes, raw and with each pass centered over prompts.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stakes_score import loop, sites  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('model_dir', type=Path, help='a model folder written by capture.py')
    parser.add_argument('--depth', default='0.7', help='depth fraction of the pooled block')
    parser.add_argument('--position', default='last', help='token position name')
    parser.add_argument('--corpora', nargs='+', default=['training/bare'], help='caches to check, as <kind>/<corpus>')
    args = parser.parse_args(argv)

    for name in args.corpora:
        kind, corpus = name.rsplit('/', 1)
        path = args.model_dir / 'activations' / kind / f'{corpus}.pt'
        looped = loop.Loop(**sites.open_cache(path)['settings']['loop'])
        print(f'{name}: Appendix L sites at {args.depth}: {loop.appendix_l(looped, args.depth)}')
        applications, _ = loop.resolve(looped, f'{args.depth}-mean')
        X = np.stack(
            [sites.load(args.model_dir, kind, corpus, f'a{a}', args.position)[1] for a in applications], axis=1
        )
        for row in loop.pass_cosines(X):
            print(
                f"  passes {row['pass_a']}-{row['pass_b']}: cosine {row['cosine']:.3f}, "
                f"centered {row['centered_cosine']:.3f}"
            )


if __name__ == '__main__':
    main()
