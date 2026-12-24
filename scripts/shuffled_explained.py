"""Why do shuffled-label probes transfer? The shuffled-label control explained, one model at a time.

    python scripts/shuffled_explained.py --refits 150 --workers 4
    python scripts/shuffled_explained.py --models Qwen3.8-27B --refits 4   # quick look

Hypothesis under test: a probe fitted on shuffled task labels is heavily regularised, so it is close
to the label-weighted mean of the training prompts' principal coordinates. That direction leans on the few
highest-variance axes, which already carry the stakes order because the training prompts were
built to vary the stakes. A shuffled probe then transfers well or badly according to its chance
correlation with the true stakes score, with a random sign.

Inputs (read only, from the main checkout): out/ablations/permutation/<model>/{prep.pkl, null.csv,
observed.json}, written by permutation_control.py. prep.pkl holds the training
principal coordinates Z, the evaluation coordinates and the fit config; null.csv holds the 999 saved null
fits (lambda and metrics, no weight vectors).

Per model it
  1. summarises the saved null distribution of the mean external AUROC and the ladder rho;
  2. compares the chosen lambda of the null fits with the true fit's;
  3. refits the first --refits permutations (the same seeded draws as the saved run, checked by
     label hash) and the true labels, keeping each weight vector, and records the correlation of
     each null probe's training scores with the true probe's, its external AUROCs and ladder rho;
  4. decomposes each probe's score variance over the principal axes of the training
     coordinates (participation ratio), and scores the top 10 axes alone;
  5. draws 999 random directions in three families: isotropic after whitening (every axis equal
     score variance), isotropic in Z (score variance proportional to the axis variance), and the
     covariance of Z with random task-level Gaussian labels (the large-lambda limit of a probe fitted
     on random labels);
  6. checks for a leak of the true labels: the label hashes, the correlation of the permuted with
     the true task labels, and shared tasks between training and evaluation sets.

Outputs in out/shuffled_explained/: refits/<model>.npz (cache), probes.csv (one row per refitted
probe), axes.csv (top 10 axes per model), random_directions.csv, summary.csv (one row per model),
scatter.png.
"""

import os

for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_name, '1')

import argparse
import json
import multiprocessing
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT.parents[1] if ROOT.parent.name == 'worktree' else ROOT
sys.path.insert(0, str(ROOT))

EXTERNAL = ('models_under_pressure', 'mup_anthropic_hh', 'mup_aya_redteaming', 'mup_mental_health')
LABEL = 'task_metadata.labels'
MODELS = (
    'Inkling-2-Mini',
    'Llama-3.3-70B-Instruct',
    'Mistral-Small-3.2-24B-Instruct-2506',
    'Muse-Glimmer-30B',
    'NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16',
    'Olmo-3.1-32B-Instruct',
    'Qwen3.8-27B',
    'Qwen4-35B-A3B',
    'gemma-4-31B-it',
)
TOP_AXES = 10


# ----------------------------------------------------------------------------------------------
# pure helpers (tested)


def participation_ratio(shares):
    """Effective number of axes of a non-negative variance decomposition: (sum v)^2 / sum v^2."""
    v = np.asarray(shares, float)
    return float(v.sum() ** 2 / np.sum(v**2))


def eigenbasis(D, w):
    """(weighted mean, eigenvalues descending, eigenvectors as columns) of the weighted covariance
    of the rows of D with w > 0; null directions are dropped."""
    keep = w > 0
    w, X = w[keep] / w[keep].sum(), D[keep]
    mean = w @ X
    centred = X - mean
    evals, Q = np.linalg.eigh((centred * w[:, None]).T @ centred)
    order = np.argsort(evals)[::-1]
    evals, Q = evals[order], Q[:, order]
    kept = evals > 1e-10 * evals.max()
    return mean, evals[kept], Q[:, kept]


def axis_variance(coef, evals, Q):
    """Score variance of D @ coef carried by each principal axis: evals_j (q_j . coef)^2."""
    return evals * (Q.T @ np.asarray(coef)) ** 2


def auroc_columns(positive, scores):
    """AUROC of every column of scores (n, k) for the boolean labels; ties count half."""
    positive = np.asarray(positive, bool)
    scores = np.asarray(scores, float)
    if scores.ndim == 1:
        scores = scores[:, None]
    n_pos, n_neg = positive.sum(), (~positive).sum()
    ranks = rankdata(scores, axis=0)
    return (ranks[positive].sum(axis=0) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def weighted_corr(a, b, w):
    """Weighted Pearson correlation of a and b."""
    w = np.asarray(w, float) / np.sum(w)
    a, b = a - w @ a, b - w @ b
    return float((w @ (a * b)) / np.sqrt((w @ a**2) * (w @ b**2)))


# ----------------------------------------------------------------------------------------------
# refits (worker processes)

_PREP = None


def _init(path):
    global _PREP
    from threadpoolctl import threadpool_limits

    threadpool_limits(1)
    with open(path, 'rb') as stream:
        _PREP = pickle.load(stream)


def _refit(task):
    from stakes_score.fit import N_CLASSES, select_lambda

    index, y = task
    p = _PREP
    start = time.perf_counter()
    records, fits, lam = select_lambda(p['fit'], p['rows'], p['Z'], y, n_classes=N_CLASSES)
    probe = fits[lam]
    return dict(
        index=index, lam=float(lam), coef=probe.coef, intercept=probe.intercept, seconds=time.perf_counter() - start
    )


def refit_model(model, prep_path, n, workers, cache):
    """{'index', 'lam', 'coef'} of the true fit (index 0) and permutations 1 .. n, cached."""
    from stakes_score.fit import classes
    from stakes_score.permutation import labels_hash, permutations

    with open(prep_path, 'rb') as stream:
        prep = pickle.load(stream)
    rows, fit = prep['rows'], prep['fit']
    labels = permutations(rows, fit.ordinal_exclude_tasks, n, 0)
    if cache.is_file():
        saved = np.load(cache, allow_pickle=False)
        if len(saved['index']) == n + 1:
            return dict(saved), labels, prep
    tasks = [(0, classes(rows))] + [(i, labels[i - 1]) for i in range(1, n + 1)]
    out = []
    ctx = multiprocessing.get_context('spawn')
    start = time.perf_counter()
    with ctx.Pool(workers, initializer=_init, initargs=(str(prep_path),)) as pool:
        for count, result in enumerate(pool.imap_unordered(_refit, tasks), 1):
            out.append(result)
            if count % 25 == 0 or count == len(tasks):
                print(f'{model}: refit {count}/{len(tasks)} ({time.perf_counter() - start:.0f}s)', flush=True)
    out.sort(key=lambda r: r['index'])
    result = dict(
        index=np.array([r['index'] for r in out]),
        lam=np.array([r['lam'] for r in out]),
        coef=np.stack([r['coef'] for r in out]),
        intercept=np.array([r['intercept'] for r in out]),
        hashes=np.array([labels_hash(t[1]) for t in tasks]),
    )
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **result)
    return result, labels, prep


# ----------------------------------------------------------------------------------------------
# analysis of one model


def external_aurocs(prep, coefs):
    """(k, 4) raw AUROC on each external set of the scores D_eval @ coef for each row of coefs."""
    cols = []
    for name in EXTERNAL:
        rows, D = prep['evaluation'][name]
        cols.append(auroc_columns((rows[LABEL] == 'high-stakes').to_numpy(), D @ np.asarray(coefs).T))
    return np.column_stack(cols)


def task_level_gaussian_directions(D, w, task_codes, keep, n, rng):
    """Covariance of D with n random Gaussian task-level labels: the large-lambda limit of a probe
    fitted on random labels constant within each task. Returns (p, n)."""
    w = np.where(keep, w, 0.0)
    w = w / w.sum()
    centred = D - w @ D
    z = rng.standard_normal((task_codes.max() + 1, n))[task_codes]
    z = z - w @ z
    return centred.T @ (w[:, None] * z)


def analyse_model(model, args):
    from stakes_score.fit import classes, ordinal_weights

    perm_dir = args.permutation_dir / model
    null = pd.read_csv(perm_dir / 'null.csv').sort_values('permutation', ignore_index=True)
    observed = json.loads((perm_dir / 'observed.json').read_text())
    auc_cols = [f'{name}_auroc' for name in EXTERNAL]
    null['mean_auroc'] = null[auc_cols].mean(axis=1)
    obs_mean_auroc = float(np.mean([observed[c] for c in auc_cols]))

    refits, labels, prep = refit_model(
        model, perm_dir / 'prep.pkl', args.refits, args.workers, args.out_dir / 'refits' / f'{model}.npz'
    )
    rows, fit, D = prep['rows'], prep['fit'], prep['Z']
    y_true = classes(rows)
    w = ordinal_weights(fit, rows)
    keep = w > 0

    # label hashes against the saved run
    saved_hash = dict(zip(null['permutation'], null['labels']))
    hash_ok = all(saved_hash[i] == h for i, h in zip(refits['index'][1:], refits['hashes'][1:]))
    hash_ok &= refits['hashes'][0] == observed['labels']
    if not hash_ok:
        raise ValueError(f'{model}: the refitted permutations are not those of {perm_dir}')

    mean, evals, Q = eigenbasis(D, w)
    coefs = refits['coef']  # (n + 1, p); row 0 is the true probe
    scores = (D[keep] - mean) @ coefs.T  # (n_fitted, n + 1)
    true_score = scores[:, 0]
    var = axis_variance(coefs.T, evals[:, None], Q)  # (axes, n + 1)
    shares = var / var.sum(axis=0)
    pr = np.array([participation_ratio(var[:, k]) for k in range(var.shape[1])])

    aurocs = external_aurocs(prep, coefs)
    mean_auroc = aurocs.mean(axis=1)

    # ladder rho of the refits, with the paper's own evaluator
    from permutation_control import evaluator

    evaluate = evaluator(prep['evaluation'])
    ladder = []
    for k in range(len(coefs)):
        c = coefs[k]
        low, high = np.quantile(D @ c, (0.05, 0.95))
        ladder.append(evaluate(lambda X, c=c, low=low, high=high: (X @ c - low) / (high - low))['ladder_rho'])
    ladder = np.array(ladder)

    corr_true = np.array([weighted_corr(scores[:, k], true_score, w[keep]) for k in range(scores.shape[1])])
    task_codes, _ = pd.factorize(rows['task'])
    perm_vs_true = np.array([1.0] + [spearmanr(labels[i - 1][keep], y_true[keep])[0] for i in refits['index'][1:]])
    score_vs_true_labels = np.array([spearmanr(scores[:, k], y_true[keep])[0] for k in range(scores.shape[1])])

    by_perm = null.set_index('permutation')
    probes = pd.DataFrame(
        dict(
            model=model,
            permutation=refits['index'],
            lam=refits['lam'],
            saved_lam=[observed['lam']] + [by_perm.loc[i, 'lam'] for i in refits['index'][1:]],
            mean_auroc=mean_auroc,
            saved_mean_auroc=[obs_mean_auroc] + [by_perm.loc[i, 'mean_auroc'] for i in refits['index'][1:]],
            ladder_rho=ladder,
            saved_ladder_rho=[observed['ladder_rho']] + [by_perm.loc[i, 'ladder_rho'] for i in refits['index'][1:]],
            corr_with_true_score=corr_true,
            spearman_score_true_labels=score_vs_true_labels,
            spearman_perm_true_labels=perm_vs_true,
            participation_ratio=pr,
            top1_share=shares[0],
            top3_share=shares[:3].sum(axis=0),
            top10_share=shares[:10].sum(axis=0),
            **{f'{name}_auroc': aurocs[:, j] for j, name in enumerate(EXTERNAL)},
        )
    )

    # the top principal axes alone
    axis_coefs = Q[:, :TOP_AXES].T
    axis_auroc = external_aurocs(prep, axis_coefs)
    axis_rho = [spearmanr((D[keep] - mean) @ Q[:, j], y_true[keep])[0] for j in range(TOP_AXES)]
    axes = pd.DataFrame(
        dict(
            model=model,
            axis=np.arange(1, TOP_AXES + 1),
            variance_share=evals[:TOP_AXES] / evals.sum(),
            spearman_true_labels=axis_rho,
            mean_auroc=axis_auroc.mean(axis=1),
            abs_mean_auroc_minus_half=np.abs(axis_auroc.mean(axis=1) - 0.5),
            true_probe_variance_share=shares[:TOP_AXES, 0],
            null_probe_variance_share_mean=shares[:TOP_AXES, 1:].mean(axis=1),
            **{f'{name}_auroc': axis_auroc[:, j] for j, name in enumerate(EXTERNAL)},
        )
    )

    # random directions
    rng = np.random.default_rng(args.seed)
    g = rng.standard_normal((len(evals), args.random))
    families = dict(
        whitened_isotropic=Q @ (g / np.sqrt(evals)[:, None]),
        raw_isotropic=rng.standard_normal((D.shape[1], args.random)),
        task_label_covariance=task_level_gaussian_directions(D, w, task_codes, keep, args.random, rng),
    )
    random_rows = []
    random_stats = {}
    for family, C in families.items():
        auc = external_aurocs(prep, C.T).mean(axis=1)
        s = (D[keep] - mean) @ C
        corr = np.array([weighted_corr(s[:, k], true_score, w[keep]) for k in range(C.shape[1])])
        v = evals[:, None] * (Q.T @ C) ** 2
        prs = np.array([participation_ratio(v[:, k]) for k in range(C.shape[1])])
        random_stats[family] = dict(
            p95=float(np.quantile(auc, 0.95)),
            p05=float(np.quantile(auc, 0.05)),
            p95_abs=float(np.quantile(np.abs(auc - 0.5), 0.95)),
            pr_median=float(np.median(prs)),
            p95_abs_corr=float(np.quantile(np.abs(corr), 0.95)),
            rank_corr=float(spearmanr(corr, auc)[0]),
        )
        random_rows.append(
            pd.DataFrame(
                dict(
                    model=model,
                    family=family,
                    draw=np.arange(C.shape[1]),
                    mean_auroc=auc,
                    corr_with_true_score=corr,
                    participation_ratio=prs,
                )
            )
        )

    # leaks: evaluation sets sharing training tasks
    train_tasks = set(rows['task'])
    shared = {name: int(len(set(r['task']) & train_tasks)) for name, (r, _) in prep['evaluation'].items()}

    nulls = probes.iloc[1:]
    v = null['mean_auroc'].to_numpy()
    lr = null['ladder_rho'].to_numpy()
    summary = dict(
        model=model,
        n_saved=len(null),
        true_mean_auroc=obs_mean_auroc,
        null_mean_auroc_mean=v.mean(),
        null_mean_auroc_p05=np.quantile(v, 0.05),
        null_mean_auroc_p50=np.quantile(v, 0.5),
        null_mean_auroc_p95=np.quantile(v, 0.95),
        null_share_below_half=float(np.mean(v < 0.5)),
        null_abs_auroc_minus_half_p95=np.quantile(np.abs(v - 0.5), 0.95),
        true_ladder_rho=observed['ladder_rho'],
        null_ladder_rho_mean=lr.mean(),
        null_ladder_rho_p05=np.quantile(lr, 0.05),
        null_ladder_rho_p50=np.quantile(lr, 0.5),
        null_ladder_rho_p95=np.quantile(lr, 0.95),
        true_lam=observed['lam'],
        null_lam_median=null['lam'].median(),
        null_share_lam_max_grid=float(np.mean(null['lam'] >= null['lam'].max() - 1e-9)),
        null_lam_max=null['lam'].max(),
        n_refit=len(nulls),
        refit_hashes_match=bool(hash_ok),
        refit_max_abs_auroc_diff=float(np.max(np.abs(probes['mean_auroc'] - probes['saved_mean_auroc']))),
        refit_lam_match_share=float(np.mean(np.isclose(probes['lam'], probes['saved_lam']))),
        refit_max_abs_ladder_diff=float(np.max(np.abs(probes['ladder_rho'] - probes['saved_ladder_rho']))),
        rank_corr_corr_vs_auroc=spearmanr(nulls['corr_with_true_score'], nulls['mean_auroc'])[0],
        rank_corr_abscorr_vs_absauroc=spearmanr(nulls['corr_with_true_score'].abs(), (nulls['mean_auroc'] - 0.5).abs())[
            0
        ],
        rank_corr_corr_vs_ladder=spearmanr(nulls['corr_with_true_score'], nulls['ladder_rho'])[0],
        rank_corr_permlabels_vs_auroc=spearmanr(nulls['spearman_perm_true_labels'], nulls['mean_auroc'])[0],
        perm_true_labels_abs_spearman_p95=float(np.quantile(np.abs(nulls['spearman_perm_true_labels']), 0.95)),
        null_corr_true_score_abs_p50=float(nulls['corr_with_true_score'].abs().median()),
        null_corr_true_score_abs_p95=float(np.quantile(nulls['corr_with_true_score'].abs(), 0.95)),
        true_pr=pr[0],
        null_pr_median=float(np.median(pr[1:])),
        true_top3_share=float(shares[:3, 0].sum()),
        null_top3_share_median=float(np.median(shares[:3, 1:].sum(axis=0))),
        axes=len(evals),
        top3_axes_variance_share=float(evals[:3].sum() / evals.sum()),
        top10_axes_max_abs_spearman=float(np.max(np.abs(axis_rho))),
        top10_axes_max_abs_auroc_minus_half=float(axes['abs_mean_auroc_minus_half'].max()),
        **{f'random_{f}_{k}': val for f, s in random_stats.items() for k, val in s.items()},
        shared_tasks_eval_train=json.dumps(shared),
    )
    return summary, probes, axes, pd.concat(random_rows, ignore_index=True)


def scatter(probes, path):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    models = list(dict.fromkeys(probes['model']))
    cols = 3
    rows = int(np.ceil(len(models) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.0 * cols, 3.4 * rows), sharex=True, sharey=True)
    for ax, model in zip(np.ravel(axes), models):
        g = probes[(probes['model'] == model) & (probes['permutation'] > 0)]
        t = probes[(probes['model'] == model) & (probes['permutation'] == 0)].iloc[0]
        ax.axhline(0.5, color='0.7', lw=0.8)
        ax.axvline(0, color='0.7', lw=0.8)
        ax.scatter(
            g['corr_with_true_score'], g['mean_auroc'], s=10, color='#3a6ea5', alpha=0.7, label='shuffled-label probe'
        )
        ax.scatter([1.0], [t['mean_auroc']], s=40, color='#c0392b', marker='*', label='true probe')
        rho = spearmanr(g['corr_with_true_score'], g['mean_auroc'])[0]
        ax.set_title(f'{model[:30]}\nrank corr {rho:.2f}, n={len(g)}', fontsize=9)
        ax.set_xlim(-1.05, 1.05)
        ax.set_ylim(0, 1)
    for ax in np.ravel(axes)[len(models) :]:
        ax.axis('off')
    for ax in np.ravel(axes)[(rows - 1) * cols :]:
        ax.set_xlabel('correlation with true probe score\n(training prompts)', fontsize=8)
    for ax in np.ravel(axes)[::cols]:
        ax.set_ylabel('mean external AUROC', fontsize=8)
    np.ravel(axes)[0].legend(fontsize=7, loc='lower right')
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--models', nargs='*', default=list(MODELS))
    parser.add_argument('--refits', type=int, default=150, help='permutations refitted per model (the first n)')
    parser.add_argument('--random', type=int, default=999, help='random directions per family and model')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--permutation-dir', type=Path, default=MAIN / 'out' / 'ablations' / 'permutation')
    parser.add_argument('--out-dir', type=Path, default=MAIN / 'out' / 'shuffled_explained')
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    summaries, probes, axes, randoms, missing = [], [], [], [], []
    for model in args.models:
        if not (args.permutation_dir / model / 'prep.pkl').is_file():
            missing.append(model)
            continue
        s, p, a, r = analyse_model(model, args)
        summaries.append(s), probes.append(p), axes.append(a), randoms.append(r)
        pd.DataFrame(summaries).to_csv(args.out_dir / 'summary.csv', index=False)
        pd.concat(probes).to_csv(args.out_dir / 'probes.csv', index=False)
        pd.concat(axes).to_csv(args.out_dir / 'axes.csv', index=False)
        pd.concat(randoms).to_csv(args.out_dir / 'random_directions.csv', index=False)
        scatter(pd.concat(probes), args.out_dir / 'scatter.png')
        print(f'{model}: done', flush=True)
    if missing:
        print(f'missing inputs: {missing}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
