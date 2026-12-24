"""Refit the paper's probe on the labels of each rubric variant, and the statistics that compare it with
the probe on the original labels.

A cell is one model and one label set: 'original' (the paper's Opus labels), '<rubric>' (the consensus
of every labeler and sample under that rubric, rubric_variants.consensus) or '<rubric>:<labeler>' (one
labeler's median over its samples). Each cell is the paper's readout at the paper's site (0.7, last):
the weighted PCA, which does not read the labels and so is fitted once per model,
then the ordinal probe at its cross-validated lambda on the cell's labels (methods.paper.select_probe).
A task without a label in the cell keeps its rows in the PCA, which reads no labels,
and weighs 0 in every stage that reads them: the ordinal fits, the held-out loss that picks lambda,
the BCPC curve and pair_rank_own. Its original label is never read. Levels that no task reaches are merged away: the labels are renumbered 1 .. K over the
levels present.

Per cell:
    ladder_rho, the four external AUROCs and their mean (ext_auroc)    results.make_row, as the paper
    pair_rank           held-out pair ranking: five task folds (fixed per model, stratified by the
                        original labels); the probe refitted at the cell's lambda without each fold
                        scores that fold's tasks (mean over a task's rows); the share of pairs of
                        tasks in the same fold with different original levels that the scores order
                        as the original levels do (ties 1/2). pair_rank_own uses the cell's labels.
    cosine              cosine of the probe's raw-activation weight with the original cell's
    curve_orders        BCPC curve fitted on the cell's labels: the class centroids' arc lengths
                        rise strictly from very_low to catastrophic (NaN if a level is empty)
    arch                the first three BCPC axes' centroid profiles change sign 1, 2, 3 times
    arch_fit            mean over axes 1-3 of |corr(profile_j, cos(j pi t))| (guttman.TEMPLATE)

Statistics (stats_*): the difference of a metric from the original cell, with a 95% percentile interval
over B = 2000 resamples of the units the metric is computed on, with both probes on the same resample
(ladders for ladder_rho; rows within each label of each external set for ext_auroc; held-out tasks within
each fold for pair_rank), and a paired permutation p (2000 permutations; per unit, the two probes'
within-set ranks are swapped with probability 1/2; for ladders, the per-ladder rho differences are sign
flipped). p values are Holm-corrected across models x metrics within each label set (cell). Label agreement with
the original labels (quadratic weighted kappa, Spearman) has a task-bootstrap 95% interval. The noise
floor is R0, our rubric relabeled: a difference that R0 shows too is labeler noise, not the rubric.
"""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import cohen_kappa_score

from . import runs
from .corpora.training.task_set import STAKES_LEVELS
from .evaluation.corpora import score_corpora
from .evaluation.guttman import TEMPLATE, sign_changes
from .evaluation.sections import EXTERNAL
from .fit import fit_bcpc, fit_pca, ordinal_weights, readout_model
from .fitting import ordinal
from .fitting.weights import register_weights
from .methods.paper import linear_scorer, select_probe
from .metrics import REFERENCE, SCORE, M, per_ladder, with_rung
from .results import make_row

B = 2000
SEED = 0
LEVEL_SCORES = np.arange(1, len(STAKES_LEVELS) + 1)


# ------------------------------------------------------------------------------------- the fits


class ModelFit:
    """The label-free stages of one model: training rows, PCA, evaluation data and
    the held-out folds. `fit_config` is the paper's (config.yaml fit), with its ordinal exclusions."""

    def __init__(self, model, model_dir, fit_config, original):
        self.spec = runs.RunSpec(model)
        self.model_dir = Path(model_dir) / model
        rows, X, self.fit = runs.training_fit(self.spec, fit_config, self.model_dir)
        self.rows = rows
        self.stages = fit_pca(self.fit, rows, X)
        if len(self.stages.rows) != len(rows):
            raise ValueError(f'{model}: the PCA stage dropped rows')
        self.evaluation = runs.evaluation_data(self.spec, self.model_dir)
        self.original = dict(original)
        y0 = rows['task'].map(self.original).to_numpy()
        self.fold = ordinal.task_folds(y0, rows['task'])
        del X

    @classmethod
    def from_projection(cls, fit_config, projected, original):
        """A model with only what `labels` and `geometry` read, from the rows and principal coordinates that
        fit.run_model saved (pca/training.parquet). The PCA reads no labels, so no activations are needed."""
        self = object.__new__(cls)
        self.fit, self.original = fit_config, dict(original)
        self.rows = projected.assign(template=projected['register'] + '--' + projected['template_id'])
        Z = projected[[c for c in projected.columns if c.startswith('PC_')]].to_numpy(np.float64)
        self.stages = SimpleNamespace(rows=self.rows, Z=Z, weights=register_weights(self.rows))
        return self

    def labels(self, scores):
        """(y 1 .. K per row, K, the tasks left out of the ordinal fit) of {task: score 1 .. 7}.

        The rows of an unlabeled task carry a placeholder, the cell's own median level, never the
        original label: they get weight 0 in every label-reading stage (cell), so the placeholder
        only places them in a cross-validation fold."""
        tasks = set(self.rows['task'])
        labeled = [int(s) for t, s in scores.items() if t in tasks]
        present = sorted(set(labeled))
        renumber = {s: k for k, s in enumerate(present, start=1)}
        unlabeled = tuple(sorted(tasks - set(scores)))
        fill = int(np.floor(np.median(labeled) + 0.5))
        raw = self.rows['task'].map(scores).fillna(fill).astype(int)
        y = raw.map(lambda s: renumber.get(s, renumber[min(present, key=lambda p: abs(p - s))]))
        return y.to_numpy(), len(present), unlabeled

    def cell(self, name, scores, reference_weight=None):
        """The metrics and resampling units of the probe fitted on {task: score}."""
        y, K, unlabeled = self.labels(scores)
        fit = replace(
            self.fit, ordinal_exclude_tasks=tuple(dict.fromkeys((*self.fit.ordinal_exclude_tasks, *unlabeled)))
        )
        # Unlabeled tasks weigh 0 in the held-out loss that picks lambda too, not only in the fits.
        weigh = labeled_weights(unlabeled)
        probe, info = select_probe(fit, self.rows, self.stages.Z, y, weigh)
        scorer = linear_scorer(self.stages, probe, info)
        weight = readout_model(self.stages, probe)['weight']
        frames = {n: r.assign(**{SCORE: np.asarray(scorer(X), np.float64)}) for n, (r, X) in self.evaluation.items()}
        scored, errors = score_corpora(frames)
        spec = replace(self.spec, judge=f'rubric-{name.replace(":", "-")}')
        row = make_row(
            spec, scored, errors, len(self.rows), self.rows['task'].nunique(), {n: len(f) for n, f in frames.items()}
        )
        units = dict(
            ladders=ladder_units(frames),
            external=external_units(frames),
            heldout=self.heldout(fit, y, info['lam'], set(unlabeled)),
        )
        out = dict(
            cell=name,
            model=self.spec.model,
            n_classes=K,
            n_unlabeled=len(unlabeled),
            lam=info['lam'],
            converged=info['converged'],
            errors=row['errors'],
            ladder_rho=row['ladder_rho'],
            **{f'{s}_auroc': row[f'{s}_auroc'] for s in EXTERNAL},
            ext_auroc=float(np.mean([row[f'{s}_auroc'] for s in EXTERNAL])),
            pair_rank=pair_rank(units['heldout'], 'original'),
            pair_rank_own=pair_rank(units['heldout'], 'own'),
            cosine=(
                np.nan
                if reference_weight is None
                else float(weight @ reference_weight / np.linalg.norm(weight) / np.linalg.norm(reference_weight))
            ),
            **self.geometry(y, K, weigh(self.rows, None)),
        )
        return out, units, weight

    def heldout(self, fit, y, lam, unlabeled=()):
        """{task: (fold, held-out mean score, original score, own label)}; an unlabeled task's own
        label is NaN, so pair_rank_own leaves it out."""
        out = {}
        tasks = self.rows['task'].to_numpy()
        for k in np.unique(self.fold):
            train = self.fold != k
            w = ordinal_weights(fit, self.rows, mask=train)
            present = np.unique(y[w > 0])  # a fold can miss a rare level: renumber over the rest
            yk = np.searchsorted(present, np.clip(y, present[0], present[-1])) + 1
            probe = ordinal.path(self.stages.Z, yk, w, [lam], len(present))[lam]
            test = ~train
            eta = pd.Series(probe.score(self.stages.Z[test])).groupby(tasks[test]).mean()
            own = pd.Series(y[test]).groupby(tasks[test]).first()
            for task, value in eta.items():
                out[task] = (
                    int(k),
                    float(value),
                    int(self.original[task]),
                    np.nan if task in unlabeled else int(own[task]),
                )
        return out

    def geometry(self, y, K, mask):
        """curve_orders, arch, arch_fit and the sign changes of the BCPC fitted on labels y; rows
        where `mask` is 0 (unlabeled tasks) are left out."""
        nan = dict(curve_orders=np.nan, arch=np.nan, arch_fit=np.nan, sign_changes='')
        if K != len(STAKES_LEVELS):
            return nan
        rows = self.rows.assign(stakes=pd.Series(y).map(dict(enumerate(STAKES_LEVELS, 1))).to_numpy())
        weights = self.stages.weights * (np.asarray(mask) > 0)
        try:
            model = fit_bcpc(self.fit, rows, self.stages.Z, weights)
            arc = model.arc_length(model.centroids)
            orders = bool(np.all(np.diff(arc) > 0))
        except ValueError:  # bcpc.REQUIRE_ORDER: catastrophic does not lie beyond very_low
            return nan | dict(curve_orders=False)
        profiles = model.centroids[:, :3]
        changes = tuple(sign_changes(profiles[:, j]) for j in range(3))
        fit_ = float(np.mean([abs(np.corrcoef(profiles[:, j], TEMPLATE[:, j])[0, 1]) for j in range(3)]))
        return dict(
            curve_orders=orders, arch=changes == (1, 2, 3), arch_fit=fit_, sign_changes='-'.join(map(str, changes))
        )


def labeled_weights(unlabeled):
    """register_weights over the rows of the labeled tasks, so that they balance the registers; 0 on the rows of
    the `unlabeled` tasks."""
    unlabeled = set(unlabeled)

    def weigh(rows, multiplicity=None):
        labeled = ~rows['task'].isin(unlabeled).to_numpy()
        if labeled.all():
            return register_weights(rows, multiplicity)
        return register_weights(rows, labeled * (1.0 if multiplicity is None else np.asarray(multiplicity, float)))

    return weigh


# ------------------------------------------------------------------------------- resampling units


def ladder_units(frames):
    """{ladder: rho} of the unambiguous calibration ladders (their mean is ladder_rho)."""
    ladders = with_rung(frames[REFERENCE], 'template_id')
    return {name: rho for name, (rho, _, _) in per_ladder(ladders, 'template_id').items()}


def external_units(frames):
    """{set: (high-stakes flags, scores)} of the four external sets."""
    return {
        name: ((frames[name][M + 'labels'] == 'high-stakes').to_numpy(), frames[name][SCORE].to_numpy())
        for name in EXTERNAL
        if name in frames
    }


def concordance(fold, score, truth):
    """Share of pairs in the same fold with different `truth` that `score` orders as `truth`
    does (ties in score count 1/2); NaN without such pairs."""
    good = total = 0.0
    for k in np.unique(fold):
        s, t = score[fold == k], truth[fold == k]
        ds, dt = np.sign(s[:, None] - s[None, :]), np.sign(t[:, None] - t[None, :])
        mask = dt > 0
        good += np.sum(ds[mask] > 0) + 0.5 * np.sum(ds[mask] == 0)
        total += mask.sum()
    return good / total if total else np.nan


def heldout_arrays(heldout, tasks=None):
    """Tasks, folds, scores, original labels and own labels of the held-out results."""
    tasks = sorted(heldout) if tasks is None else tasks
    a = np.array([heldout[t] for t in tasks], dtype=float)
    return tasks, a[:, 0].astype(int), a[:, 1], a[:, 2], a[:, 3]


def pair_rank(heldout, against):
    """Pairwise concordance of the held-out scores with the original or own labels."""
    _, fold, score, original, own = heldout_arrays(heldout)
    return float(concordance(fold, score, original if against == 'original' else own))


def auc(positive, scores):
    """Mann-Whitney AUROC (ties 1/2), as metrics.auroc."""
    positive = np.asarray(positive, bool)
    n1, n0 = positive.sum(), (~positive).sum()
    ranks = rankdata(scores)
    return (ranks[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def within_ranks(values, groups=None):
    """Percentile ranks of values (within each group), so two probes' scores are exchangeable."""
    values = np.asarray(values, float)
    if groups is None:
        return (rankdata(values) - 0.5) / len(values)
    out = np.empty(len(values))
    for g in np.unique(groups):
        m = groups == g
        out[m] = (rankdata(values[m]) - 0.5) / m.sum()
    return out


# ----------------------------------------------------------------------------- paired statistics


def paired_ladders(a, b, rng, n=B):
    """(difference of mean rho b - a, CI low, CI high, permutation p) over the shared ladders."""
    names = sorted(k for k in set(a) & set(b) if a[k] is not None and b[k] is not None)
    d = np.array([b[k] - a[k] for k in names], float)
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)])
    flips = np.array([(d * rng.choice([-1, 1], len(d))).mean() for _ in range(n)])
    return d.mean(), *np.percentile(boots, [2.5, 97.5]), permutation_p(d.mean(), flips)


def paired_external(a, b, rng, n=B):
    """The same for the mean AUROC over the external sets; rows resampled within each label."""
    sets = sorted(set(a) & set(b))
    observed = np.mean([auc(b[s][0], b[s][1]) - auc(a[s][0], a[s][1]) for s in sets])
    ranked = {s: (a[s][0], within_ranks(a[s][1]), within_ranks(b[s][1])) for s in sets}
    boots, perms = np.empty(n), np.empty(n)
    for i in range(n):
        diffs, pdiffs = [], []
        for s in sets:
            pos, ra, rb = ranked[s]
            idx = np.concatenate(
                [rng.choice(np.flatnonzero(pos), pos.sum()), rng.choice(np.flatnonzero(~pos), (~pos).sum())]
            )
            diffs.append(auc(pos[idx], rb[idx]) - auc(pos[idx], ra[idx]))
            swap = rng.random(len(pos)) < 0.5
            pdiffs.append(auc(pos, np.where(swap, ra, rb)) - auc(pos, np.where(swap, rb, ra)))
        boots[i], perms[i] = np.mean(diffs), np.mean(pdiffs)
    return observed, *np.percentile(boots, [2.5, 97.5]), permutation_p(observed, perms)


def paired_pairs(a, b, rng, n=B):
    """The same for pair_rank; held-out tasks resampled within each fold."""
    tasks = sorted(set(a) & set(b))
    _, fold, sa, truth, _ = heldout_arrays(a, tasks)
    _, fold_b, sb, _, _ = heldout_arrays(b, tasks)
    if not np.array_equal(fold, fold_b):
        raise ValueError('the two cells were held out on different folds')
    observed = concordance(fold, sb, truth) - concordance(fold, sa, truth)
    ra, rb = within_ranks(sa, fold), within_ranks(sb, fold)
    by_fold = [np.flatnonzero(fold == k) for k in np.unique(fold)]
    boots, perms = np.empty(n), np.empty(n)
    for i in range(n):
        idx = np.concatenate([rng.choice(f, len(f)) for f in by_fold])
        boots[i] = concordance(fold[idx], rb[idx], truth[idx]) - concordance(fold[idx], ra[idx], truth[idx])
        swap = rng.random(len(tasks)) < 0.5
        perms[i] = concordance(fold, np.where(swap, ra, rb), truth) - concordance(fold, np.where(swap, rb, ra), truth)
    return observed, *np.percentile(boots, [2.5, 97.5]), permutation_p(observed, perms)


def permutation_p(observed, null):
    """Two-sided permutation p: (1 + #{|null| >= |observed|}) / (1 + N)."""
    null = np.asarray(null)
    return (1 + np.sum(np.abs(null) >= abs(observed) - 1e-12)) / (1 + len(null))


def holm(p):
    """Holm step-down adjusted p values, in the input order."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.maximum.accumulate((m - np.arange(m)) * p[order])
    out = np.empty(m)
    out[order] = np.minimum(adjusted, 1.0)
    return out


PAIRED = {
    'ladder_rho': ('ladders', paired_ladders),
    'ext_auroc': ('external', paired_external),
    'pair_rank': ('heldout', paired_pairs),
}


def probe_differences(units, cells, reference='original', n=B, seed=SEED):
    """One row per (model, cell other than reference, metric): the paired difference from the
    reference cell of that model with its interval and permutation p, Holm-adjusted across
    models x metrics within each label set (cell). `rubric` is the cell's part before ':'."""
    rng = np.random.default_rng(seed)
    rows = []
    for (model, cell), u in sorted(units.items()):
        if cell == reference:
            continue
        base = units[(model, reference)]
        for metric, (unit, test) in PAIRED.items():
            d, lo, hi, p = test(base[unit], u[unit], rng, n)
            rows.append(
                dict(
                    model=model,
                    cell=cell,
                    rubric=cell.split(':')[0],
                    metric=metric,
                    difference=d,
                    ci_low=lo,
                    ci_high=hi,
                    p=p,
                )
            )
    table = pd.DataFrame(rows)
    table['p_holm'] = np.nan
    for _, idx in table.groupby('cell').groups.items():
        table.loc[idx, 'p_holm'] = holm(table.loc[idx, 'p'])
    return table


# ------------------------------------------------------------------------------- label agreement


def agreement(scores, original, n=B, seed=SEED):
    """{n, kappa, kappa_low, kappa_high, spearman, spearman_low, spearman_high, exact, within_one,
    bias} of {task: score} against {task: original score}, over the shared tasks, with task-
    bootstrap 95% intervals."""
    tasks = sorted(set(scores) & set(original))
    a = np.array([original[t] for t in tasks], int)
    b = np.array([scores[t] for t in tasks], int)
    rng = np.random.default_rng(seed)

    def stats(i):
        k = cohen_kappa_score(a[i], b[i], labels=LEVEL_SCORES, weights='quadratic')
        return k, spearmanr(a[i], b[i]).statistic

    kappa, rho = stats(np.arange(len(tasks)))
    boots = np.array([stats(rng.integers(0, len(tasks), len(tasks))) for _ in range(n)])
    (kl, rl), (kh, rh) = np.nanpercentile(boots, [2.5, 97.5], axis=0)
    return dict(
        n=len(tasks),
        kappa=kappa,
        kappa_low=kl,
        kappa_high=kh,
        spearman=rho,
        spearman_low=rl,
        spearman_high=rh,
        exact=float(np.mean(a == b)),
        within_one=float(np.mean(np.abs(a - b) <= 1)),
        bias=float(np.mean(b - a)),
    )


def write_json(path, value):
    """Write a value as JSON through a temporary file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))
    tmp.replace(path)
