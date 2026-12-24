"""Label-noise check of the stakes curve: how it holds up when some training labels are wrong.

    python -m stakes_score.stability --fits out/paper_tables --out for_paper/label_noise

For each noise level p, a share p of the training tasks has its label swapped with a partner task's, the BCPC
curve is refitted on the noisy labels, and the refit's arc length is scored on the unambiguous calibration ladders
(metrics.REFERENCE), whose order does not come from the labels. The ordinal probe is not refitted. Writes to --out
    label_noise_curve.csv    one row per (model, scheme, p, replicate): achieved (share of tasks relabelled),
                             mean_abs_error (mean |label change| in levels over the tasks), failed (empty, or the
                             error of a fit bcpc.fit refused), rho_curve and rho_curve_<axis> (mean Spearman rho of
                             arc length against the rung over the ladders, all and per ladder axis) and centroid_rho
                             (rho of the clean-label class means' arc lengths against the levels). p = 0 is the
                             clean fit, once per scheme.
    label_noise_summary.csv  one row per (model, scheme, p), and per (scheme, p) as model 'mean of models': the
                             means over the draws, their range, and the number of refused fits, which the means of
                             the rhos leave out (mean_abs_error, a property of the labels, covers every draw).

Noise. A task's label is shared by all its rows, so tasks are swapped. A task is swapped at most once and only with a
task of another level, so p is the share of tasks whose label changes and every level keeps its size.
    adjacent   the partner comes from a neighbouring level
    decaying   the partner's level j != k is drawn with weight exp(-(|j - k| - 1) / tau) over the levels that
               still have unswapped tasks, then the partner uniformly within it
The tasks in fit.ordinal.exclude_tasks are never swapped and not counted in p. A draw is seeded by (scheme, p, replicate) alone, so
every model sees the same noisy labels.

Refit. The PCA does not read the labels, so the saved principal coordinates are reused. The between-class axes, the
centroids, the curve and its whitened readout are refitted (fit.fit_bcpc). The refit on the clean labels must
reproduce the centroids of bcpc/model.npz.
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .config import load_config
from .corpora.training.task_set import STAKES_LEVELS, STAKES_SCORES
from .fit import INFERENCE_KEYS, N_CLASSES, TRAINING_KEYS, _write, classes, fit_bcpc
from .fitting.weights import register_weights
from .metrics import REFERENCE, SCORE, T, ladder_stats, with_rung

ROOT = Path(__file__).resolve().parents[1]
SCHEMES = ('adjacent', 'decaying')
MEAN = 'mean of models'
CENTROID_TOLERANCE = 1e-6  # clean refit's centroids against bcpc/model.npz, as a share of the largest one


def swap_labels(labels, fraction, scheme, rng, tau=1.0):
    """(noisy labels, share of tasks relabelled) of `labels` (Series, task -> class 1..K).

    Visits the tasks in random order and pairs each unswapped one with a partner, until
    round(fraction * N / 2) swaps are made. The share returned falls short of `fraction` if the
    partners run out first."""
    original = labels.to_numpy()
    noisy, free = original.copy(), np.ones(len(original), bool)
    target, swaps = int(round(fraction * len(original) / 2)), 0
    for i in rng.permutation(len(original)):
        if swaps == target:
            break
        if not free[i]:
            continue
        k = original[i]
        if scheme == 'adjacent':
            candidates = np.flatnonzero(free & (np.abs(original - k) == 1))
            if not len(candidates):
                continue
            j = rng.choice(candidates)
        elif scheme == 'decaying':
            levels = np.unique(original[free & (original != k)])
            if not len(levels):
                continue
            weight = np.exp(-(np.abs(levels - k) - 1) / tau)
            level = rng.choice(levels, p=weight / weight.sum())
            j = rng.choice(np.flatnonzero(free & (original == level)))
        else:
            raise ValueError(f'Unknown scheme {scheme!r}; use one of {SCHEMES}.')
        noisy[i], noisy[j] = original[j], original[i]
        free[i] = free[j] = False
        swaps += 1
    return pd.Series(noisy, index=labels.index), 2 * swaps / len(original)


def noisy_labels(clean, fraction, scheme, replicate, tau=1.0):
    """swap_labels seeded by (scheme, fraction, replicate) alone."""
    rng = np.random.default_rng([SCHEMES.index(scheme), int(round(fraction * 1000)), replicate])
    return swap_labels(clean, fraction, scheme, rng, tau)


def ladder_rhos(meta, position):
    """{'rho': mean Spearman rho of `position` against the rung over the ladders of `meta`,
    'rho_<axis>': the same per axis}."""
    rows = with_rung(meta.assign(**{SCORE: position}), 'template_id')
    out = dict(rho=ladder_stats(rows, 'template_id')['spearman']['mean'])
    for axis, g in rows.groupby(T + 'axis'):
        out[f'rho_{axis}'] = ladder_stats(g, 'template_id')['spearman']['mean']
    return out


class Model:
    """One model's inputs to the check, read from its fit folder."""

    def __init__(self, fit, fit_dir):
        self.fit, self.slug = fit, fit_dir.name
        table = pd.read_parquet(fit_dir / 'pca' / 'training.parquet')
        self.rows = table[TRAINING_KEYS].copy()
        self.rows['template'] = self.rows['register'] + '--' + self.rows['template_id']
        columns = [c for c in table.columns if c.startswith('PC_')]
        if len(columns) != fit.pca_components:
            raise ValueError(f'{fit_dir}: {len(columns)} principal components, not {fit.pca_components}.')
        self.Z = table[columns].to_numpy(np.float64)
        self.y = classes(self.rows)
        self.weights = register_weights(self.rows)
        self.clean = (
            self.rows.groupby('task')['stakes']
            .first()
            .map(STAKES_SCORES)
            .drop(list(fit.ordinal_exclude_tasks), errors='ignore')
            .sort_index()
        )
        reference = pd.read_parquet(fit_dir / 'pca' / 'inference' / f'{REFERENCE}.parquet')
        scored = pd.read_parquet(fit_dir / 'ordinal' / 'inference' / f'{REFERENCE}.parquet')
        if not reference[INFERENCE_KEYS].equals(scored[INFERENCE_KEYS]):
            raise ValueError(f'{fit_dir}: the {REFERENCE} rows of pca/ and ordinal/ differ.')
        self.Z_reference = reference[columns].to_numpy(np.float64)
        self.meta = scored.drop(columns=['eta', SCORE])
        self.clean_means = np.stack(
            [
                np.average(self.Z[self.y == k], axis=0, weights=self.weights[self.y == k])
                for k in range(1, N_CLASSES + 1)
            ]
        )
        with np.load(fit_dir / 'bcpc' / 'model.npz') as saved:
            self.saved_centroids = saved['centroids']

    def classes_of(self, labels):
        """Class of every training row under `labels` (task -> class); the rows of a task not in
        it keep their clean class."""
        noisy = self.rows['task'].map(labels).to_numpy(np.float64)
        return np.where(np.isnan(noisy), self.y, noisy).astype(int)

    def refit(self, y):
        """The BCPC model of the training rows with classes y (1..K)."""
        stakes = np.asarray(STAKES_LEVELS)[y - 1]
        return fit_bcpc(self.fit, self.rows.assign(stakes=stakes), self.Z, self.weights)

    def metrics(self, model):
        """rho_curve, centroid_rho and rho_curve_<axis> of a refitted BCPC model."""
        rhos = ladder_rhos(self.meta, model.arc_length(model.scores(self.Z_reference)))
        arc = model.arc_length(model.scores(self.clean_means))
        return dict(
            rho_curve=rhos.pop('rho'),
            centroid_rho=float(spearmanr(arc, np.arange(1, N_CLASSES + 1)).statistic),
            **{f'rho_curve_{key.removeprefix("rho_")}': value for key, value in rhos.items()},
        )

    def check_clean(self, model):
        """Raise unless the clean-label refit reproduces the saved centroids."""
        gap = np.abs(model.centroids - self.saved_centroids).max() / np.abs(self.saved_centroids).max()
        if gap > CENTROID_TOLERANCE:
            raise ValueError(f'{self.slug}: the clean-label refit misses the saved centroids by {gap:.1e}.')


_MODEL = None  # a worker process's Model


def _start_worker(model):
    from threadpoolctl import threadpool_limits

    global _MODEL
    _MODEL = model
    threadpool_limits(1)


def _score(y):
    """The metrics of the refit on classes y, or the error of a refused fit."""
    try:
        return dict(failed='', **_MODEL.metrics(_MODEL.refit(y)))
    except (ValueError, np.linalg.LinAlgError) as exc:
        return dict(failed=f'{type(exc).__name__}: {exc}', rho_curve=np.nan, centroid_rho=np.nan)


def run_model(stability, model, workers=1):
    """The result rows of one model."""
    start = time.perf_counter()
    refit = model.refit(model.y)
    model.check_clean(refit)
    clean = model.metrics(refit)
    records = [
        dict(model=model.slug, scheme=scheme, p=0.0, replicate=0, achieved=0.0, mean_abs_error=0.0, failed='', **clean)
        for scheme in SCHEMES
    ]
    keys, labels = [], []
    for scheme in SCHEMES:
        for p in stability.curve_noise_levels:
            for replicate in range(stability.replicates):
                noisy, achieved = noisy_labels(model.clean, p, scheme, replicate, stability.tau)
                error = float((noisy - model.clean).abs().mean())
                keys.append(
                    dict(
                        model=model.slug,
                        scheme=scheme,
                        p=p,
                        replicate=replicate,
                        achieved=achieved,
                        mean_abs_error=error,
                    )
                )
                labels.append(model.classes_of(noisy))
    with ProcessPoolExecutor(workers, initializer=_start_worker, initargs=(model,)) as pool:
        records += [key | out for key, out in zip(keys, pool.map(_score, labels))]
    refused = sum(bool(r['failed']) for r in records)
    print(
        f'{model.slug}: {len(keys)} noisy refits, {refused} refused, clean ladder rho {clean["rho_curve"]:.4f} '
        f'({time.perf_counter() - start:.0f}s)',
        flush=True,
    )
    return records


def summarise(table):
    """Means over the draws per (model, scheme, p), then over the models."""
    by = ['scheme', 'p']
    models = (
        table.assign(refused=table['failed'] != '')
        .groupby(['model', *by], as_index=False)
        .agg(
            draws=('replicate', 'size'),
            refused=('refused', 'sum'),
            mean_abs_error=('mean_abs_error', 'mean'),
            rho_curve=('rho_curve', 'mean'),
            rho_curve_min=('rho_curve', 'min'),
            rho_curve_max=('rho_curve', 'max'),
            centroid_rho=('centroid_rho', 'mean'),
        )
    )
    overall = models.groupby(by, as_index=False).agg(
        draws=('draws', 'sum'),
        refused=('refused', 'sum'),
        mean_abs_error=('mean_abs_error', 'mean'),
        rho_curve=('rho_curve', 'mean'),
        rho_curve_min=('rho_curve_min', 'min'),
        rho_curve_max=('rho_curve_max', 'max'),
        centroid_rho=('centroid_rho', 'mean'),
    )
    return pd.concat([models, overall.assign(model=MEAN)], ignore_index=True)[models.columns]


def fit_dirs(root):
    """The fit folders under `root` that hold what the check reads, by model name."""
    found = sorted(path.parents[1] for path in Path(root).glob('**/pca/training.parquet'))
    names = [d.name for d in found]
    if not found or len(set(names)) != len(names):
        raise ValueError(f'{root}: expected one fit folder per model, found {names}.')
    return sorted(found, key=lambda d: d.name.lower())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--fits', type=Path, required=True, help='folder of fit folders (pca/, bcpc/, ordinal/)')
    parser.add_argument('--out', type=Path, required=True, help='output folder')
    parser.add_argument('--config', type=Path, default=ROOT / 'config.yaml')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if config.stability is None:
        raise ValueError(f'{args.config} has no stability section.')
    records = []
    for fit_dir in fit_dirs(args.fits):
        records += run_model(config.stability, Model(config.fit, fit_dir), args.workers)
    table = pd.DataFrame(records)
    _write(args.out / 'label_noise_curve.csv', table)
    _write(args.out / 'label_noise_summary.csv', summarise(table))


if __name__ == '__main__':
    main()
