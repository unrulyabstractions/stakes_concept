"""Procrustes geometry of the prefix-context study on the training prompts every bin holds.

geometry.csv (stakes_score/prefix_context_analysis.py) fits each bin's level centroids onto bin 0's with every prompt
of the bin, and the two longest bins hold half the templates. This script repeats the fit on the training prompts
(task and template) that every bin of the model holds, so each bin is compared on the same items. It adds a noise
floor: bin 0's centroids from every prompt fitted onto bin 0's centroids from the common prompts alone.

Centroids are the paper fit's BCPC1-6 coordinates, as in geometry.csv. Columns: rotation_deg (largest principal
angle), scale (the factor that maps the bin onto bin 0; above 1 means the bin's arch is smaller), translation (over
bin 0's RMS radius), residual (share of bin 0's centred sum of squares left), reflected.

Run:  .venv/bin/python scripts/prefix_context_common_geometry.py [--models ...]
Writes out/prefix_context/geometry_common_items.csv.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stakes_score import multi_turn_analysis, prefix_context as pc  # noqa: E402
from stakes_score import prefix_context_analysis as pca_  # noqa: E402

MODELS = (
    'Qwen3.8-27B',
    'Mistral-Small-3.2-24B-Instruct-2506',
    'gemma-4-31B-it',
    'Inkling-2-Mini',
    'Llama-3.3-70B-Instruct',
    'Muse-Glimmer-30B',
    'NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16',
    'Olmo-3.1-32B-Instruct',
    'Qwen4-35B-A3B',
)
FITS = [ROOT / 'out' / 'paper_tables' / d for d in ('core', 'anchor', '.', 'llama')]


def model_rows(model, root, fits_dirs):
    fit_dir = multi_turn_analysis.find(fits_dirs, model, 'ordinal', 'model.npz').parents[1]
    original = pca_.load_original(fit_dir)
    bins = [b for b in pc.BINS if (pc.cache_dir(root, b, model) / 'activations').is_dir()]
    training = {b: pca_.bin_training(root, b, model) for b in bins}
    common = set.intersection(*(set(training[b][0]['key']) for b in bins))

    def centroids(b, only_common):
        rows, X = training[b]
        keep = rows['key'].isin(common).to_numpy() if only_common else slice(None)
        rows, X = rows[keep].reset_index(drop=True), X[keep]
        return pca_.level_centroids(rows, original['bcpc'].scores(pca_.principal(X, original))), len(rows)

    out = []
    reference, n0 = centroids(0, True)
    for b in bins:
        c, n = centroids(b, True)
        out.append(dict(model=model, bin=b, items='common', n_training=n, **pca_.procrustes(reference, c)))
    c, n = centroids(0, False)
    out.append(dict(model=model, bin=0, items='all vs common (bin 0)', n_training=n, **pca_.procrustes(reference, c)))
    print(f'{model}: bins {bins}, {len(common)} common keys, {n0} common rows at bin 0', flush=True)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--models', nargs='+', default=list(MODELS))
    parser.add_argument('--root', type=Path, default=ROOT / 'out' / 'prefix_context')
    parser.add_argument('--fits-dir', type=Path, nargs='+', default=FITS)
    parser.add_argument('--out', type=Path, default=ROOT / 'out' / 'prefix_context' / 'geometry_common_items.csv')
    args = parser.parse_args(argv)
    rows = [r for m in args.models for r in model_rows(m, args.root, args.fits_dir)]
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f'wrote {args.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
