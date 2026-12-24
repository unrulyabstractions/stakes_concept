"""Level centroids and the paper probe at every cached site, for the representation-drift appendix.

For each of the nine models, at every block of the layer sweep (last token) and at every token
position of the position sweep (0.7 L), this fits the paper readout (PCA,
ordinal probe with the cross-validated lambda) on the nine training registers and stores:
  * the seven level centroids in residual-stream coordinates (register-weighted means),
  * the probe direction in residual-stream coordinates (readout_model weight).
Reads out/hf_stage/activations/sites_{layers,positions}/<slug>/ and out/sweeps/<slug>__*.csv.
Writes out/representation_drift/sites/<slug>__<kind>__<site>.npz (one file per site).

Run from anywhere: python for_paper/design/c_drift_compute.py [--workers 4]
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

ACTS = REPO / 'out' / 'hf_stage' / 'activations'
SWEEPS = REPO / 'out' / 'sweeps'
OUT = REPO / 'out' / 'representation_drift' / 'sites'

SLUGS = {
    'gemma-4-31B-it': 'Gemma',
    'Inkling-2-Mini': 'Inkling',
    'Llama-3.3-70B-Instruct': 'Llama',
    'Mistral-Small-3.2-24B-Instruct-2506': 'Mistral',
    'Muse-Glimmer-30B': 'Muse',
    'NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16': 'Nemotron',
    'Olmo-3.1-32B-Instruct': 'Olmo',
    'Qwen3.8-27B': 'Qwen3.8',
    'Qwen4-35B-A3B': 'Qwen4',
}
POSITION_LAYER = '0.7'


def sites_of(slug):
    """[(kind, layer name, position)] of every cached site, from the sweep tables."""
    layers = pd.read_csv(SWEEPS / f'{slug}__layers.csv')
    assert (layers['position'] == 'last').all()
    out = [('layers', str(l), 'last') for l in layers['layer']]
    pos = pd.read_csv(SWEEPS / f'{slug}__positions.csv', dtype={'layer': str})
    pos = pos[pos['layer'] == POSITION_LAYER]
    out += [('positions', POSITION_LAYER, p) for p in pos['position']]
    return out


def path_of(slug, kind, layer, position):
    return OUT / f'{slug}__{kind}__{layer}__{position}.npz'


def fit_site(slug, kind, layer, position):
    from stakes_score import corpora, fit as F, sites
    from stakes_score.config import load_config

    target = path_of(slug, kind, layer, position)
    if target.exists():
        return str(target), 'cached'
    cfg = load_config(REPO / 'config.yaml').fit
    src = ACTS / f'sites_{kind}' / slug
    records, xs = {}, []
    for register in corpora.TRAINING:
        recs, X = sites.load(src, 'training', register, layer, position)
        records[register] = recs
        xs.append(np.asarray(X, np.float64))
    rows = F.training_rows(records)
    X = np.concatenate(xs)
    del xs
    stages, _, fits, lam = F.fit_readout(cfg, rows, X)
    model = F.readout_model(stages, fits[lam])
    y = F.classes(rows) - 1
    w = stages.weights
    centroids = np.stack([(w[y == k, None] * X[y == k]).sum(0) / w[y == k].sum() for k in range(7)])
    counts = np.bincount(y, minlength=7)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix('.tmp.npz')
    np.savez(
        tmp,
        centroids=centroids.astype(np.float32),
        weight=model['weight'].astype(np.float64),
        lam=np.asarray(lam),
        counts=counts,
        n=np.asarray(len(rows)),
    )
    tmp.replace(target)
    return str(target), 'fitted'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--models', nargs='*', default=list(SLUGS))
    args = ap.parse_args()
    jobs = [(s, *site) for s in args.models for site in sites_of(s)]
    print(f'{len(jobs)} sites', flush=True)
    failed = 0
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(fit_site, *j): j for j in jobs}
        for k, fut in enumerate(as_completed(futures), 1):
            j = futures[fut]
            try:
                path, how = fut.result()
                print(f'[{k}/{len(jobs)}] {how} {Path(path).name}', flush=True)
            except Exception as exc:  # report, keep going, and exit 1 at the end
                failed += 1
                print(f'[{k}/{len(jobs)}] FAILED {j}: {exc!r}', flush=True)
    if failed:
        raise SystemExit(f'{failed} of {len(jobs)} sites failed')


if __name__ == '__main__':
    main()
