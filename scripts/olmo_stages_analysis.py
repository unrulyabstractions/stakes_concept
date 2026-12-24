"""Fit and evaluate every Olmo 3 32B checkpoint captured by the olmo_stages wave step.

    python scripts/olmo_stages_analysis.py --box ROOT [--box ROOT ...] --out out/olmo_stages [--workers 4]
    python scripts/olmo_stages_analysis.py --orders-only --out out/olmo_stages

Each ROOT is a captured box's sites_olmo_stages folder (<slug>/activations/...). Every checkpoint is
compared with the final Instruct model captured on its own box (REFERENCE). Per checkpoint it writes
<out>/summary/<box>__<slug>.json with:
  fit at (0.7, last)   fit.run_model into <out>/fits/<box>/<slug> (no bootstrap)
  rows                 runs.evaluate at every SITES site into <out>/results/<box>/ (ladder rho, external
                       AUROC and TPR at 1% FPR)
  bcpc                 diagnostics' order of the class centroids on BCPC1 and on the curve's arc length, and
                       whether catastrophic lies beyond very_low (the check fit.run_model enforces; relaxed
                       here so a checkpoint that fails it still gets its probe and its row)
  residual_share       guttman.redundancy (axes refitted per fold): the residuals' share of the gap
  cosine_to_reference  cosine of the raw-space probe weight with the reference probe's
  reference_probe      the reference probe's row, applied unchanged to this checkpoint's activations
  self_check           max |X @ weight + bias - eta| over the training rows (the weight is the readout)
"""

import argparse
import json
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

REFERENCE = 'Olmo-3.1-32B-Instruct'
FIT_SITE = ('0.7', 'last')
SITES = [('0.7', 'last'), ('0.7', 'end-3'), ('0.7', 'end-5'), ('0.7', 'end-8'), ('0.5', 'last'), ('0.85', 'last')]


def fit_config():
    from stakes_score.config import load_config
    from stakes_score.fitting import bcpc

    # An early checkpoint may not put catastrophic beyond very_low on the curve; keep its fit and report the order.
    bcpc.REQUIRE_ORDER = False

    return load_config(ROOT / 'config.yaml').without_bootstrap()


def fit_one(box_root, slug, fits_dir):
    """fit.run_model at FIT_SITE, unless its ordinal/model.npz exists."""
    from stakes_score import fit

    target = fits_dir / slug
    if not (target / 'ordinal' / 'model.npz').is_file():
        fit.run_model(fit_config().fit, target, box_root / slug, FIT_SITE[0])
    return target


def evaluate_one(box_root, slug, results_dir):
    from stakes_score import runs

    rows = {}
    for layer, position in SITES:
        spec = runs.RunSpec(model=slug, layer=layer, position=position)
        try:
            rows[f'{layer}/{position}'] = runs.evaluate(
                spec, fit_config().fit, models_dir=box_root, results_dir=results_dir
            )
        except Exception as exc:
            traceback.print_exc()
            rows[f'{layer}/{position}'] = dict(errors=f'{type(exc).__name__}: {exc}')
    return rows


def bcpc_orders(fit_dir):
    from stakes_score.evaluation.diagnostics import _order
    from stakes_score.fitting import bcpc

    with np.load(fit_dir / 'bcpc' / 'model.npz') as saved:
        model = bcpc.Bcpc.from_arrays(dict(saved))
    arc = model.arc_length(model.centroids)
    return dict(
        bcpc1=_order(model.centroids[:, 0]),
        arc_length=_order(arc),
        arc_length_centroids=[float(v) for v in arc],
        catastrophic_beyond_very_low=bool(arc[bcpc.HIGH] > arc[bcpc.LOW]),
    )


def residual_share(fit_dir, slug):
    from stakes_score.evaluation import guttman

    config = SimpleNamespace(fit=fit_config().fit, model_dir=lambda spec: fit_dir)
    spec = SimpleNamespace(slug=slug, label=slug)
    out = guttman.redundancy(guttman.load(config, [spec]), refit_axes=True)['models'][slug]
    return dict(
        residuals_share_of_gap=float(out['residuals_share_of_gap']),
        residuals_change=float(out['residuals_change']),
        uniform_gap=float(out['uniform_gap']),
        converged=bool(out['converged']),
    )


def probe(fit_dir):
    with np.load(fit_dir / 'ordinal' / 'model.npz') as saved:
        return {k: np.asarray(saved[k], np.float64) for k in ('weight', 'bias', 'scale_low', 'scale_high')}


def self_check(box_root, slug, fit_dir):
    """max |X @ weight + bias - eta| on the training rows: the saved weight is the fitted readout."""
    import pandas as pd

    from stakes_score import fit

    _, X, _ = fit.load_training(box_root / slug, FIT_SITE[0])
    p = probe(fit_dir)
    eta = pd.read_parquet(fit_dir / 'ordinal' / 'training.parquet')['eta'].to_numpy()
    return float(np.max(np.abs(X @ p['weight'] + float(p['bias']) - eta)))


def reference_row(box_root, slug, reference_fit):
    """The reference probe, unchanged, scored on this checkpoint at FIT_SITE."""
    from stakes_score import runs
    from stakes_score.methods.paper import Scorer, affine

    p = probe(reference_fit)
    scorer = Scorer(affine(p['weight'], float(p['bias'])), float(p['scale_low']), float(p['scale_high']))
    spec = runs.RunSpec(model=slug, layer=FIT_SITE[0], position=FIT_SITE[1], method='paper')
    rows, _ = runs.training_data(spec, box_root / slug)
    return runs.scored_row(spec, scorer, rows, box_root / slug)


def job(box_root, box, slug, out):
    box_root, out = Path(box_root), Path(out)
    summary_path = out / 'summary' / f'{box}__{slug}.json'
    summary = dict(box=box, slug=slug, root=str(box_root / slug))
    try:
        fits_dir = out / 'fits' / box
        fit_dir = fit_one(box_root, slug, fits_dir)
        summary['rows'] = evaluate_one(box_root, slug, out / 'results' / box)
        summary['bcpc'] = bcpc_orders(fit_dir)
        summary['residual_share'] = residual_share(fit_dir, slug)
        summary['self_check'] = self_check(box_root, slug, fit_dir)
        reference_fit = fit_one(box_root, REFERENCE, fits_dir)
        own, ref = probe(fit_dir)['weight'], probe(reference_fit)['weight']
        summary['cosine_to_reference'] = float(own @ ref / np.linalg.norm(own) / np.linalg.norm(ref))
        summary['reference_probe'] = reference_row(box_root, slug, reference_fit)
    except Exception as exc:
        traceback.print_exc()
        summary['error'] = f'{type(exc).__name__}: {exc}'
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=1, default=str))
    print(f'DONE {box} {slug}: {summary.get("error", "ok")}', flush=True)
    return summary_path


def failed(summary):
    """Whether the checkpoint or one of its sites has an error."""
    return 'error' in summary or any(row.get('errors') for row in summary['rows'].values())


def update_orders(out):
    """Recompute the bcpc block of every summary from its saved fit; the other blocks do not depend on the
    direction in which the arc length is read, and the activations are not needed."""
    for path in sorted((out / 'summary').glob('*.json')):
        summary = json.loads(path.read_text())
        orders = bcpc_orders(out / 'fits' / summary['box'] / summary['slug'])
        print(f'{path.name}: {"same" if orders == summary["bcpc"] else "updated"}', flush=True)
        path.write_text(json.dumps(summary | dict(bcpc=orders), indent=1, default=str))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--box', action='append', default=[], help="a box's sites_olmo_stages folder")
    parser.add_argument('--out', required=True, help='output folder')
    parser.add_argument('--workers', type=int, default=4, help='parallel worker processes')
    parser.add_argument('--only', nargs='*', help='only these slugs')
    parser.add_argument('--orders-only', action='store_true', help='only recompute the bcpc block from the saved fits')
    args = parser.parse_args(argv)
    if args.orders_only:
        update_orders(Path(args.out))
        return
    if not args.box:
        parser.error('--box is required')
    jobs = []
    for root in map(Path, args.box):
        box = next(p for p in root.parts if p.startswith(('vast-', 'runpod-')))
        if not (root / REFERENCE / 'activations' / 'model.json').is_file():
            raise SystemExit(f'{root}: no {REFERENCE} reference capture')
        # the reference first, alone: every other job reads its fit
        fit_one(root, REFERENCE, Path(args.out) / 'fits' / box)
        for slug in sorted(p.parent.parent.name for p in root.glob('*/activations/model.json')):
            if not args.only or slug in args.only:
                jobs.append((str(root), box, slug, args.out))
    bad = []
    with ProcessPoolExecutor(args.workers) as pool:
        for path in pool.map(job, *zip(*jobs)):
            print(path, flush=True)
            bad += [path] if failed(json.loads(path.read_text())) else []
    if bad:
        raise SystemExit(f'{len(bad)} of {len(jobs)} checkpoints have errors: {", ".join(p.name for p in bad)}')


if __name__ == '__main__':
    main()
