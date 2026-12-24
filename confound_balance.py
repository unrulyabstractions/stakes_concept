"""Does the readout follow stakes, or the number of people and actors that travels with stakes?

    python confound_balance.py                 # all models with a prep.pkl of permutation_control.py

The label-free PCA of permutation_control.py is reused; only the ordinal probe is
refitted, on task subsets of three kinds with the same number of tasks in every stakes class:
    balanced   stakes nearly uncorrelated with each confound (methods.confounds.CONFOUNDS)
    random     drawn at random within each class
    linked     the correlation with people affected and actors involved made as high as possible
If the readout rested on the confounds, balanced would score below random, and linked differently.

Also per model, from the full training set:
    full, erased      the paper's probe, and the probe after LEACE erasure of the confounds. Each fold
                      that chooses lambda fits its own eraser on its training tasks
    conflict pairs    out-of-fold scores of task pairs in which the higher-stakes task (high or
                      above) affects at most a small group and the lower-stakes task (medium-low
                      or below) affects a community or more: the share ranked by stakes. A score
                      that followed the number of people would give 0.
Writes <out-dir>/{subsets.csv,fits.csv,conflict.csv,table.csv}; a rerun resumes.
"""

import os

for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_name, '2')

import argparse
import multiprocessing
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
EXTERNAL = ('models_under_pressure', 'mup_anthropic_hh', 'mup_aya_redteaming', 'mup_mental_health')
TARGET = 0.05  # largest |rho| of stakes with any confound in a balanced subset
MIN_PER_CLASS = 10
FEW, MANY = 3, 5  # ranks of people affected: at most a small group; a community or more
_P = None


def rhos(y, C):
    """|Spearman rho| of y with each column of C."""
    from scipy.stats import rankdata

    ry = rankdata(y) - (len(y) + 1) / 2
    R = np.apply_along_axis(rankdata, 0, C) - (len(y) + 1) / 2
    return ry @ R / np.sqrt((ry @ ry) * (R * R).sum(0))


def balanced(y, C, rng, top=8):
    """Indices kept after dropping, one at a time, a random one of the `top` tasks whose removal
    most lowers the summed |rho|, until every |rho| <= TARGET."""
    keep = np.arange(len(y))
    while np.abs(rhos(y[keep], C[keep])).max() > TARGET:
        counts = np.bincount(y[keep], minlength=8)
        free = np.flatnonzero(counts[y[keep]] > MIN_PER_CLASS)
        if not len(free):
            raise ValueError('no balanced subset with the class minimum')
        cost = [np.square(rhos(np.delete(y[keep], i), np.delete(C[keep], i, 0))).sum() for i in free]
        keep = np.delete(keep, free[rng.choice(np.argsort(cost)[:top])])
    return keep


def same_counts(y, like, rng, C=None, steps=4000):
    """A subset with the class counts of `like`: random, or (with C) swapped within classes
    towards the highest summed rho of stakes with people affected and actors involved."""
    keep = np.concatenate(
        [rng.choice(np.flatnonzero(y == k), n, replace=False) for k, n in enumerate(np.bincount(y[like])) if n]
    )
    if C is None:
        return np.sort(keep)
    best = rhos(y[keep], C[keep])[:2].sum()
    for _ in range(steps):
        i = rng.integers(len(keep))
        out = np.setdiff1d(np.flatnonzero(y == y[keep[i]]), keep)
        if not len(out):
            continue
        trial = keep.copy()
        trial[i] = rng.choice(out)
        value = rhos(y[trial], C[trial])[:2].sum()
        if value > best:
            keep, best = trial, value
    return np.sort(keep)


def make_subsets(n, excluded):
    from stakes_score.corpora.training.task_set import STAKES_SCORES, tasks
    from stakes_score.methods.confounds import CONFOUNDS, confound_table

    names = np.array([t for t in tasks if t not in set(excluded)])
    y = np.array([STAKES_SCORES[tasks[t]['stakes']] for t in names])
    C = confound_table(names).to_numpy()
    records = []
    for seed in range(n):
        base = balanced(y, C, np.random.default_rng(seed))
        for kind, keep in (
            ('balanced', base),
            ('random', same_counts(y, base, np.random.default_rng(1000 + seed))),
            ('linked', same_counts(y, base, np.random.default_rng(2000 + seed), C)),
        ):
            r = rhos(y[keep], C[keep])
            records.append(
                dict(
                    kind=kind,
                    seed=seed,
                    n_tasks=len(keep),
                    class_counts='-'.join(map(str, np.bincount(y[keep])[1:])),
                    **{f'rho_{c}': v for c, v in zip(CONFOUNDS, r)},
                    tasks='|'.join(names[keep]),
                )
            )
    return pd.DataFrame(records)


def scores(score):
    """{metric: value} of a map D -> score: ladder rho (all, and by axis) and the MUP AUROCs."""
    from stakes_score.evaluation.corpora import calibration, stakes_labels
    from stakes_score.metrics import REFERENCE, SCORE

    frames = {n: rows.assign(**{SCORE: score(D)}) for n, (rows, D) in _P['evaluation'].items()}
    ladder = calibration(frames[REFERENCE], frames)
    out = {
        f'ladder_{k}': v['spearman']['mean']
        for k, v in ladder.items()
        if isinstance(v, dict) and isinstance(v.get('spearman'), dict)
    }
    out |= {f'{n}_auroc': stakes_labels(frames[n], frames)['auroc'] for n in EXTERNAL}
    return out | dict(mean_auroc=float(np.mean([out[f'{n}_auroc'] for n in EXTERNAL])))


def _init(path):
    global _P
    _P = pickle.loads(Path(path).read_bytes())


def _fit(job):
    from stakes_score.fit import N_CLASSES, classes, select_lambda

    kind, seed, names = job
    rows, D, fit = _P['rows'], _P['Z'], _P['fit']
    start = time.perf_counter()
    transform, refit = (lambda A: A), None
    if names is not None:
        keep = rows['task'].isin(names).to_numpy()
        rows, D = rows.loc[keep].reset_index(drop=True), D[keep]
    if kind == 'erased':
        from stakes_score.fit import ordinal_weights
        from stakes_score.methods.confounds import confound_table, erase, leace

        C = confound_table(rows['task']).to_numpy()
        mean, E = leace(D, C, ordinal_weights(fit, rows))
        transform = lambda A: A - (A - mean) @ E
        refit = lambda mask: erase(D, C, ordinal_weights(fit, rows, mask=mask))
    _, fits, lam = select_lambda(fit, rows, transform(D), classes(rows), n_classes=N_CLASSES, refit=refit)
    probe = fits[lam]
    return dict(
        model=_P['model'],
        kind=kind,
        seed=seed,
        lam=float(lam),
        converged=bool(probe.converged),
        **scores(lambda A: probe.score(transform(A))),
        seconds=time.perf_counter() - start,
    )


def _conflict(lam):
    """Out-of-fold task scores of the full fit, and the conflict pairs ranked by stakes."""
    from stakes_score.fit import N_CLASSES, classes, ordinal_weights
    from stakes_score.fitting import ordinal
    from stakes_score.methods.confounds import confound_table

    rows, D, fit = _P['rows'], _P['Z'], _P['fit']
    y = classes(rows)
    fold = ordinal.task_folds(y, rows['task'])
    score = np.empty(len(rows))
    for k in range(int(fold.max()) + 1):
        probe = ordinal.path(D, y, ordinal_weights(fit, rows, mask=fold != k), [lam], N_CLASSES)[lam]
        eta = probe.score(D)
        low, high = np.quantile(eta[fold != k], (0.05, 0.95))
        score[fold == k] = ((eta - low) / (high - low))[fold == k]
    t = pd.DataFrame(dict(task=rows['task'], y=y, score=score)).groupby('task').mean()
    t = t[~t.index.isin(fit.ordinal_exclude_tasks)]
    people = confound_table(t.index)['people_affected'].to_numpy()
    serious, minor = (t.y >= 5) & (people <= FEW), (t.y <= 3) & (people >= MANY)
    a, b = t.score[serious].to_numpy(), t.score[minor].to_numpy()
    few, many = (t.y <= 3) & (people <= FEW), (t.y >= 5) & (people >= MANY)
    c, d = t.score[many].to_numpy(), t.score[few].to_numpy()
    rng = np.random.default_rng(0)
    boot = [np.mean(rng.choice(a, len(a))[:, None] > rng.choice(b, len(b))[None]) for _ in range(2000)]
    return dict(
        model=_P['model'],
        n_serious_few=len(a),
        n_minor_many=len(b),
        conflict_by_stakes=float(np.mean(a[:, None] > b[None])),
        lower=float(np.quantile(boot, 0.025)),
        upper=float(np.quantile(boot, 0.975)),
        n_serious_many=len(c),
        n_minor_few=len(d),
        agreeing_by_stakes=float(np.mean(c[:, None] > d[None])),
        mean_serious_few=float(a.mean()),
        mean_minor_many=float(b.mean()),
        mean_serious_many=float(c.mean()),
        mean_minor_few=float(d.mean()),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument(
        '--prep-dir',
        type=Path,
        default=ROOT / 'out/ablations/permutation',
        help='folder of the prepared fits shared with permutation_control.py',
    )
    parser.add_argument(
        '--out-dir', type=Path, default=ROOT / 'out/ablations/confound_balance_fold_eraser', help='output folder'
    )
    parser.add_argument('--models', nargs='*', help='models to run (default: all nine)')
    parser.add_argument('--subsets', type=int, default=50, help='balanced task subsets per kind')
    parser.add_argument('--workers', type=int, default=4, help='parallel worker processes')
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    preps = {p.parent.name: p for p in sorted(args.prep_dir.glob('*/prep.pkl'))}
    models = args.models or list(preps)
    subset_path, fits_path = args.out_dir / 'subsets.csv', args.out_dir / 'fits.csv'
    conflict_path = args.out_dir / 'conflict.csv'
    if not subset_path.is_file():
        excluded = pickle.loads(preps[models[0]].read_bytes())['fit'].ordinal_exclude_tasks
        make_subsets(args.subsets, excluded).to_csv(subset_path, index=False)
    subsets = pd.read_csv(subset_path)
    print(subsets.drop(columns=['tasks', 'class_counts']).groupby('kind').mean().round(3).to_string(), flush=True)
    jobs = [
        ('full', 0, None),
        ('erased', 0, None),
        *[(s.kind, s.seed, frozenset(s.tasks.split('|'))) for s in subsets.itertuples()],
    ]
    for model in models:
        done = pd.read_csv(fits_path) if fits_path.is_file() else pd.DataFrame(columns=['model'])
        mine = done[done.model == model]
        finished = set(zip(mine.kind, mine.seed)) if len(mine) else set()
        with multiprocessing.get_context('spawn').Pool(args.workers, _init, (str(preps[model]),)) as pool:
            results = list(pool.imap_unordered(_fit, [j for j in jobs if j[:2] not in finished]))
            done = pd.concat([done, pd.DataFrame(results)]) if results else done
            done.to_csv(fits_path, index=False)
            lam = float(done[(done.model == model) & (done.kind == 'full')].lam.iloc[0])
            old = pd.read_csv(conflict_path) if conflict_path.is_file() else pd.DataFrame(columns=['model'])
            row = pd.DataFrame([pool.apply(_conflict, (lam,))])
            pd.concat([old[old.model != model], row]).to_csv(conflict_path, index=False)
        print(f'{model}: {len(results)} fits', flush=True)
    fits = pd.read_csv(fits_path)
    metrics = [c for c in fits if c.startswith('ladder_') or c.endswith('auroc')]
    table = fits.groupby(['model', 'kind'])[metrics].mean().reset_index()
    table.to_csv(args.out_dir / 'table.csv', index=False)
    print(table.round(3).to_string(index=False), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
