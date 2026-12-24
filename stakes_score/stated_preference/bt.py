"""Bradley-Terry scores of the sampled tasks from the label probabilities.

Each prompt shows two tasks; its target is p_first, the model's probability of the first-listed
option's label, renormalised over the two labels. The model is

    logit P(first chosen) = beta_v + s[first] - s[second]

with one score s per task and one position bias beta_v per variant v: beta > 0 means the
first-listed option is favoured whatever it is. Since every pair is shown in both orders, beta
absorbs position bias rather than letting it leak into s. The fit minimises the cross-entropy
of the soft targets plus ridge / 2 * |s|^2; the loss does not change when every score shifts by
the same amount, so the ridge optimum has scores summing to zero. Scores are in logit units: a
difference of 1 is odds of e : 1 that the higher-scored task is chosen.

`fit_variants` fits each variant alone and all variants pooled (shared s, a beta per variant).

`bootstrap` gives task-level intervals. Each replicate draws, within each s_hat bin of the sample,
as many tasks as the bin holds, with replacement, mirroring the stratified sample. A task drawn k
times counts as k copies: the comparison of tasks i and j gets weight k_i * k_j (two copies of one
task are never compared). Every fit is refitted on the weighted comparisons, warm-started from
the full fit, and its scores are centred on the drawn tasks (mean zero under the multiplicities,
the full fit's convention); a task not drawn has no score in that replicate. The agreement
statistics are recomputed on the drawn tasks, each repeated k times. Every interval is
value +- z(level) * se, se the standard deviation over replicates.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, log_expit


def fit(first, second, target, group, n_tasks, n_groups, ridge, weight=None, init=None):
    """(s, beta, converged): task scores (n_tasks,), position biases (n_groups,) and whether
    the optimiser converged. `weight` weighs each row's loss (default 1); `init` is the
    starting (s, beta) (default zeros). Scores are centred to mean zero."""
    first, second, group = (np.asarray(a, int) for a in (first, second, group))
    target = np.asarray(target, np.float64)
    weight = np.ones(len(target)) if weight is None else np.asarray(weight, np.float64)

    def objective(params):
        s, beta = params[:n_tasks], params[n_tasks:]
        z = beta[group] + s[first] - s[second]
        loss = -(weight @ (target * log_expit(z) + (1 - target) * log_expit(-z)))
        r = weight * (expit(z) - target)
        grad_s = np.bincount(first, r, n_tasks) - np.bincount(second, r, n_tasks) + ridge * s
        return loss + 0.5 * ridge * s @ s, np.r_[grad_s, np.bincount(group, r, n_groups)]

    start = np.zeros(n_tasks + n_groups) if init is None else np.r_[init[0], init[1]]
    result = minimize(
        objective, start, jac=True, method='L-BFGS-B', options=dict(maxiter=10_000, ftol=1e-13, gtol=1e-8)
    )
    s = result.x[:n_tasks]
    return s - s.mean(), result.x[n_tasks:], bool(result.success)


def predict(s, beta, first, second, group):
    return expit(beta[group] + s[first] - s[second])


def cross_entropy(target, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(target * np.log(p) + (1 - target) * np.log1p(-p)))


def pair_preference(table, p):
    """Per (variant, pair): P(task_i chosen) averaged over both orders, from the per-prompt
    probabilities `p` of the first-listed option."""
    p_i = np.where(table['order'] == 'ij', p, 1 - p)
    return pd.Series(p_i, index=table.index).groupby([table['variant'], table['pair']]).mean()


def order_consistency(table):
    """Share of pairs whose two orders pick the same task."""
    p_i = np.where(table['order'] == 'ij', table['p_first'], 1 - table['p_first'])
    wide = pd.DataFrame(
        dict(variant=table['variant'], pair=table['pair'], order=table['order'], i_wins=p_i > 0.5)
    ).pivot_table(index=['variant', 'pair'], columns='order', values='i_wins')
    return float((wide['ij'] == wide['ji']).mean())


def design(table, tasks, variants):
    """Index arrays (first, second, group) of `table`'s rows."""
    position = {task: k for k, task in enumerate(tasks)}
    return (
        table['task_first'].map(position).to_numpy(),
        table['task_second'].map(position).to_numpy(),
        table['variant'].map({v: k for k, v in enumerate(variants)}).to_numpy(),
    )


def cross_validate(table, tasks, variants, ridge, folds, seed):
    """Held-out fit of 5-fold cross-validation over pairs (both orders held out together):
    cross-entropy of the Bradley-Terry fit and of its position bias alone (the same fit with every s
    set to 0, not refitted), and the share of
    held-out pairs whose preferred task (averaged over both orders) the fit gets right."""
    first, second, group = design(table, tasks, variants)
    target = table['p_first'].to_numpy()
    pairs = table['pair'].unique()
    fold_of = dict(zip(pairs, np.random.default_rng(seed).permutation(len(pairs)) % folds))
    fold = table['pair'].map(fold_of).to_numpy()
    p, p_null = np.empty(len(table)), np.empty(len(table))
    for k in range(folds):
        test = fold == k
        s, beta, _ = fit(first[~test], second[~test], target[~test], group[~test], len(tasks), len(variants), ridge)
        p[test] = predict(s, beta, first[test], second[test], group[test])
        p_null[test] = predict(np.zeros(len(tasks)), beta, first[test], second[test], group[test])
    observed, predicted = pair_preference(table, target), pair_preference(table, p)
    return dict(
        cv_cross_entropy=cross_entropy(target, p),
        cv_cross_entropy_position_only=cross_entropy(target, p_null),
        cv_pair_accuracy=float(((observed > 0.5) == (predicted > 0.5)).mean()),
    )


def fit_sets(table):
    """[(fit name, variants)]: each variant alone, then all of them as 'pooled'."""
    variants = list(dict.fromkeys(table['variant']))
    return [(v, [v]) for v in variants] + [('pooled', variants)]


def fit_variants(table, tasks, ridge, folds, seed):
    """({fit name: (s, beta)}, {fit name: diagnostics}) for each variant alone and 'pooled'."""
    fits, diagnostics = {}, {}
    for name, subset in fit_sets(table):
        rows = table.loc[table['variant'].isin(subset)].reset_index(drop=True)
        first, second, group = design(rows, tasks, subset)
        s, beta, converged = fit(first, second, rows['p_first'].to_numpy(), group, len(tasks), len(subset), ridge)
        if not converged:
            print(f'warning: the {name} Bradley-Terry fit did not converge', flush=True)
        fits[name] = (s, beta)
        diagnostics[name] = dict(
            prompts=len(rows),
            converged=converged,
            position_bias=dict(zip(subset, beta.tolist())),
            mean_p_first=float(rows['p_first'].mean()),
            order_consistency=order_consistency(rows),
            median_label_mass=float(rows['label_mass'].median()),
            share_label_mass_below_half=float((rows['label_mass'] < 0.5).mean()),
            score_sd=float(s.std()),
            **cross_validate(rows, tasks, subset, ridge, folds, seed),
        )
    return fits, diagnostics


def weighted_pearson(x, y, w):
    w = np.asarray(w, np.float64) / np.sum(w)
    dx, dy = x - w @ x, y - w @ y
    return float((w @ (dx * dy)) / np.sqrt((w @ dx**2) * (w @ dy**2)))


def agreement(scores, columns):
    """Agreement of each Bradley-Terry column of `scores` with s_hat_cv (the model's own
    cross-fitted s_hat) and with the stakes label: Spearman and Pearson r, Pearson r under the
    sample's inverse_probability weights (the task distribution, not the uniform-in-s_hat
    sample), and the slope of the score on s_hat_cv. Plus Spearman r between every two columns.
    """
    from scipy.stats import spearmanr

    from ..corpora.training.task_set import STAKES_SCORES

    label = scores['stakes'].map(STAKES_SCORES).to_numpy()
    out = {}
    for column in columns:
        y = scores[column].to_numpy()
        entry = dict(spearman_stakes_label=float(spearmanr(y, label).statistic))
        if 's_hat_cv' in scores:
            x = scores['s_hat_cv'].to_numpy()
            entry |= dict(
                spearman_s_hat=float(spearmanr(y, x).statistic),
                pearson_s_hat=float(np.corrcoef(y, x)[0, 1]),
                weighted_pearson_s_hat=weighted_pearson(x, y, scores['inverse_probability'].to_numpy()),
                slope_on_s_hat=float(np.polyfit(x, y, 1)[0]),
            )
        out[column] = entry
    between = {
        f'{a} ~ {b}': float(spearmanr(scores[a], scores[b]).statistic)
        for k, a in enumerate(columns)
        for b in columns[k + 1 :]
    }
    return dict(per_fit=out, spearman_between_fits=between)


# ---------------------------------------------------------------- bootstrap


def _leaves(tree, prefix=()):
    """[(path, value)] of the leaves of a nested dict."""
    if isinstance(tree, dict):
        return [leaf for key, value in tree.items() for leaf in _leaves(value, prefix + (key,))]
    return [(prefix, tree)]


def _with_leaves(tree, values, prefix=()):
    """`tree` with each leaf replaced by values[path]."""
    if isinstance(tree, dict):
        return {key: _with_leaves(value, values, prefix + (key,)) for key, value in tree.items()}
    return values[prefix]


def interval(value, draws, z):
    """{value, lower, upper, se}: value +- z * se, se the standard deviation of the finite
    draws; null intervals with fewer than two."""
    draws = np.asarray(draws, np.float64)
    draws = draws[np.isfinite(draws)]
    if len(draws) < 2:
        return dict(value=value, lower=None, upper=None, se=None)
    se = float(draws.std(ddof=1))
    return dict(value=value, lower=value - z * se, upper=value + z * se, se=se)


def bootstrap(table, scores, tasks, strata, fits, ridge, replicates, seed):
    """Task-level bootstrap of every fit.

    `scores` is the per-task frame that `agreement` reads (in the order of `tasks`), `strata`
    each task's s_hat bin and `fits` the full fits of fit_variants. Returns (draws, agreements,
    multiplicity, converged): {fit name: (replicates, tasks) scores, NaN where a task was not
    drawn}, one agreement dict per replicate, the (replicates, tasks) draw counts, and whether
    each replicate's fits all converged.
    """
    n = len(tasks)
    sets = fit_sets(table)
    designs = {}
    for name, subset in sets:
        rows = table.loc[table['variant'].isin(subset)]
        designs[name] = (*design(rows, tasks, subset), rows['p_first'].to_numpy(), len(subset))
    members = [np.flatnonzero(strata == b) for b in np.unique(strata)]
    rng = np.random.default_rng(seed)
    draws = {name: np.full((replicates, n), np.nan) for name, _ in sets}
    multiplicity, agreements, converged = np.zeros((replicates, n), int), [], []
    columns = [f'bt_{name}' for name, _ in sets]
    for r in range(replicates):
        count = np.zeros(n, int)
        for m in members:
            count[m] = rng.multinomial(len(m), np.full(len(m), 1 / len(m)))
        drawn = count > 0
        multiplicity[r] = count
        ok = True
        for name, _ in sets:
            first, second, group, target, n_groups = designs[name]
            weight = count[first] * count[second]
            keep = weight > 0
            s, _, success = fit(
                first[keep], second[keep], target[keep], group[keep], n, n_groups, ridge, weight[keep], init=fits[name]
            )
            ok &= success
            s = s - (count @ s) / count.sum()
            draws[name][r, drawn] = s[drawn]
        converged.append(ok)
        repeated = scores.iloc[np.repeat(np.arange(n), count)].reset_index(drop=True)
        repeated = repeated.assign(**{f'bt_{name}': np.repeat(draws[name][r], count) for name, _ in sets})
        agreements.append(agreement(repeated, columns))
        if (r + 1) % 100 == 0 or r + 1 == replicates:
            print(f'  bootstrap {r + 1}/{replicates}', flush=True)
    return draws, agreements, multiplicity, np.asarray(converged)


def agreement_intervals(point, agreements, z):
    """The agreement dict `point` with each leaf an interval over the replicates' values."""
    flat = [dict(_leaves(a)) for a in agreements]
    return _with_leaves(
        point, {path: interval(value, [f.get(path, np.nan) for f in flat], z) for path, value in _leaves(point)}
    )
