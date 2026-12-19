"""Tables of the prefix-context study: the paper's probe and geometry on prompts read after a WildChat excerpt
(prefix_context.py), and a probe refitted on every bin pooled, on multi-turn and agent data.

Probes:
    original   the paper's fit (<fits>/<model>/{pca,deflation,bcpc,ordinal}/model.npz), unchanged
    bin0       the paper's pipeline refitted on this study's bin-0 training prompts (1,488 rows)
    pooled     the same pipeline on the training prompts of every bin pooled
bin0 and pooled use the paper's fit settings (config.yaml) and pick lambda by its task-grouped cross-validation.

Tables under <out>/<model>/:
    metrics.csv     per probe, bin and item set ('all': every prompt of the bin; 'common': the prompts every bin has):
                    ladder_rho, the four external AUROCs and their mean, seen_rho (Spearman of the task-mean score
                    with the level, every task), unseen_rho (bin0 and pooled: mean over the five task folds of the
                    held-out Spearman rho, each fold's probe refitted without it at the chosen lambda)
    shift.csv       per bin and set, the original probe's mean and SD of (score in the bin - score at bin 0), same items
    geometry.csv    per bin, in the original BCPC1-6 space (the bin's level centroids through the original PCA, deflation
                    and BCPC) and in a BCPC refitted on the bin alone: orthogonal Procrustes with scale against bin 0
                    (rotation angle, scale, translation over bin 0's RMS radius, residual), the level order along the
                    original curve's arc length, and the refitted curve's shape (scripts/olmo_curve_shape.py: turning,
                    bend, length over chord, cosine fit)
    centroids.csv   every bin's level centroids in the original BCPC1-6 coordinates
    transfer.csv    per probe, the multi-turn sets (P1, P2 last, P2 max; overall, within the same number of user
                    turns, and the number of turns alone) and the agent benchmarks (raw, same-step pairs, step alone,
                    turn residual), as the paper's turn appendix; differences pooled - original and pooled - bin0 with a
                    paired bootstrap over conversations or starting contexts (95% percentile interval)
"""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import fit as fitting, multi_turn, multi_turn_analysis as mta, prefix_context as pc, sites
from .corpora.training.task_set import STAKES_LEVELS, STAKES_SCORES
from .evaluation.corpora import score_corpora
from .evaluation.sections import EXTERNAL
from .fitting import deflation, ordinal, pca
from .fitting.bcpc import Bcpc
from .fitting.weights import register_weights
from .metrics import SCORE, auroc
from .results import metrics_row

ROOT = Path(__file__).resolve().parents[1]
B = 1000
SEED = 0
AGENT_SETS = ('safetybench', 'toolemu')
REFERENCES = ('original', 'bin0')  # pooled is compared with each: bin0 is the same refit without prefixes
AGENT_SUFFIX = '__opus-5.5__opus-5.5__0.7__last__paper__haiku-5.5'


# ---------------------------------------------------------------- the original fit


def load_original(fit_dir):
    """{pca, deflation, bcpc, weight, bias, settings} of a paper fit folder."""
    fit_dir = Path(fit_dir)
    with (
        np.load(fit_dir / 'pca' / 'model.npz') as p,
        np.load(fit_dir / 'deflation' / 'model.npz') as d,
        np.load(fit_dir / 'ordinal' / 'model.npz') as o,
        np.load(fit_dir / 'bcpc' / 'model.npz') as g,
    ):
        return dict(
            pca_mean=p['mean'],
            pca_components=p['components'],
            filters=d['filters'],
            patterns=d['patterns'],
            bcpc=Bcpc.from_arrays(dict(g)),
            weight=o['stakes_weight'],
            bias=float(o['stakes_bias']),
            settings=json.loads(str(o['settings'])),
        )


def deflated(X, model):
    return deflation.transform(
        pca.transform(X, model['pca_mean'], model['pca_components']), model['filters'], model['patterns']
    )


def score(X, probe):
    return X @ probe['weight'] + probe['bias']


# ---------------------------------------------------------------- the caches


def bin_training(root, b, slug):
    """(rows, X float64) of one bin's training caches, with `bin` and `key` columns."""
    rows, X, _ = fitting.load_training(pc.cache_dir(root, b, slug))
    rows = rows.assign(bin=b, key=rows['task'] + '|' + rows['template'])
    return rows, X


def bin_inference(root, b, slug, layer):
    """{corpus: (rows, X)} of one bin's evaluation caches."""
    out = {}
    for name in (*EXTERNAL, pc.LADDERS):
        path = pc.cache_dir(root, b, slug) / 'activations' / 'inference' / f'{name}.pt'
        if path.is_file():
            records, X = sites.load(pc.cache_dir(root, b, slug), 'inference', name, layer, 'last')
            rows = fitting.inference_rows(records)
            # task ids repeat (a ladder's task is its domain; one models_under_pressure id holds two prompts), so an
            # item is its task and its text
            out[name] = rows.assign(key=rows['task'].astype(str) + '|' + rows['text']), X.astype(np.float64)
    return out


def common_keys(per_bin):
    """{set: keys every bin holds} of {bin: {set: rows}}."""
    sets = set.intersection(*(set(v) for v in per_bin.values()))
    return {s: set.intersection(*(set(per_bin[b][s]['key']) for b in per_bin)) for s in sets}


# ---------------------------------------------------------------- metrics


def corpus_metrics(frames):
    """ladder_rho, the external AUROCs and their mean, of {corpus: rows with SCORE}."""
    scored, errors = score_corpora(frames)
    row = metrics_row(scored)
    out = dict(ladder_rho=row['ladder_rho'], **{f'{s}_auroc': row[f'{s}_auroc'] for s in EXTERNAL})
    values = [out[f'{s}_auroc'] for s in EXTERNAL]
    out['ext_auroc'] = float(np.mean(values)) if all(v is not None for v in values) else None
    return out


def task_rho(rows, values):
    means = pd.Series(values).groupby(rows['task'].to_numpy()).mean()
    levels = rows.groupby('task')['stakes'].first().map(STAKES_SCORES)
    return float(spearmanr(means.to_numpy(), levels.loc[means.index].to_numpy()).statistic)


class Refit:
    """The paper's pipeline on training rows: PCA, deflation, the ordinal probe at its cross-validated lambda, BCPC.
    `task_fold` ({task: fold}) fixes the five task folds of the held-out scores, so every refit shares them."""

    def __init__(self, fit_config, rows, X, task_fold=None):
        present = set(rows['task'])
        self.fit = replace(
            fit_config, ordinal_exclude_tasks=tuple(t for t in fit_config.ordinal_exclude_tasks if t in present)
        )
        self.rows = rows.reset_index(drop=True)
        self.stages, _, fits, self.lam = fitting.fit_readout(self.fit, self.rows, X)
        self.probe = fits[self.lam]
        model = fitting.readout_model(self.stages, self.probe)
        self.readout = dict(weight=model['stakes_weight'], bias=float(model['stakes_bias']))
        self.bcpc = fitting.fit_bcpc(self.fit, self.rows, self.stages.D, self.stages.weights)
        self.task_fold = task_fold or task_folds(self.rows)
        self._fold_probes = None

    def fold_probes(self):
        """{fold k: the ordinal probe at the chosen lambda fitted without the tasks of fold k}."""
        if self._fold_probes is None:
            y = fitting.classes(self.rows)
            fold = self.rows['task'].map(self.task_fold).to_numpy()
            self._fold_probes = {}
            for k in np.unique(fold):
                w = fitting.ordinal_weights(self.fit, self.rows, mask=fold != k)
                present = np.unique(y[w > 0])
                yk = np.searchsorted(present, np.clip(y, present[0], present[-1])) + 1
                self._fold_probes[k] = ordinal.path(self.stages.D, yk, w, [self.lam], len(present))[self.lam]
        return self._fold_probes

    def heldout(self, rows, X):
        """Held-out eta of every row of (rows, X): a row of a fold-k task is scored by the probe fitted without fold k."""
        D = deflation.transform(
            pca.transform(X, self.stages.pca_mean, self.stages.pca_components),
            self.stages.filters,
            self.stages.patterns,
        )
        fold = rows['task'].map(self.task_fold).to_numpy()
        out = np.full(len(rows), np.nan)
        for k, probe in self.fold_probes().items():
            out[fold == k] = probe.score(D[fold == k])
        return out


def task_folds(rows):
    """{task: fold} of the paper's five task folds, stratified by level."""
    fold = ordinal.task_folds(fitting.classes(rows), rows['task'])
    return dict(zip(rows['task'], fold))


def unseen_rho(refit, rows, X):
    """Mean over the folds of the held-out Spearman rho of task-mean scores with the level."""
    held = refit.heldout(rows, X)
    fold = rows['task'].map(refit.task_fold).to_numpy()
    return float(np.mean([task_rho(rows[fold == k], held[fold == k]) for k in np.unique(fold)]))


# ---------------------------------------------------------------- geometry


def level_centroids(rows, S):
    """(7, k) weighted level means of the BCPC scores S (the fit's register weights)."""
    w = register_weights(rows)
    levels = rows['stakes'].map(STAKES_SCORES).to_numpy() - 1
    return np.stack([np.average(S[levels == j], axis=0, weights=w[levels == j]) for j in range(len(STAKES_LEVELS))])


def procrustes(reference, other):
    """Orthogonal Procrustes with scale of `other` onto `reference` (both (n, k)): rotation angle (degrees, the
    largest principal angle of the rotation), scale, translation (over the reference's RMS radius), residual (share of
    the reference's centred sum of squares left after the fit), and whether a reflection was needed."""
    a, b = reference - reference.mean(0), other - other.mean(0)
    u, s, vt = np.linalg.svd(b.T @ a)
    rotation = u @ vt
    scale = s.sum() / (b**2).sum()
    residual = ((a - scale * b @ rotation) ** 2).sum() / (a**2).sum()
    angles = np.angle(np.linalg.eigvals(rotation))
    radius = np.sqrt((a**2).sum(1).mean())
    return dict(
        rotation_deg=float(np.degrees(np.abs(angles).max())),
        scale=float(scale),
        translation=float(np.linalg.norm(other.mean(0) - reference.mean(0)) / radius),
        residual=float(residual),
        reflected=bool(np.linalg.det(rotation) < 0),
    )


def plane_angle(reference, other):
    """Rotation angle (degrees) in the BCPC1-2 plane of the best orthogonal fit of `other` onto `reference`."""
    a, b = reference[:, :2] - reference[:, :2].mean(0), other[:, :2] - other[:, :2].mean(0)
    u, _, vt = np.linalg.svd(b.T @ a)
    r = u @ vt
    return float(np.degrees(np.arctan2(r[0, 1], r[0, 0])))


def arc_order(model, centroids):
    arc = model.arc_length(centroids)
    return ' '.join(STAKES_LEVELS[i] for i in np.argsort(arc)), bool(np.all(np.diff(arc) > 0))


def curve_shape(bcpc, path):
    """scripts/olmo_curve_shape.py shape() of a BCPC model, written to `path` first."""
    sys.path.insert(0, str(ROOT))
    from scripts.olmo_curve_shape import shape

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **bcpc.arrays())
    r = shape(path)
    return {
        k: r[k]
        for k in (
            'turning_deg',
            'bend',
            'len_over_chord',
            'cosine_fit_F',
            'sign_changes',
            'arc_order',
            'in_order_either_direction',
        )
    }


# ---------------------------------------------------------------- multi-turn and agents


def multi_turn_rows(path, probe, settings):
    """{reading: (table, values)} of one multi-turn cache under a probe."""
    readout = (probe['weight'][:, None], np.array([probe['bias']]), settings)
    rows, scores = mta.view_scores(path, readout)
    table, values = mta.readings(rows, scores)
    return table, {k: v[:, 0] for k, v in values.items()}


def within_auc(positive, values, groups):
    """AUROC over pairs in the same group: per-group AUROC weighted by n_pos x n_neg."""
    num = den = 0.0
    for g in np.unique(groups):
        m = groups == g
        n1, n0 = positive[m].sum(), (~positive[m]).sum()
        if n1 and n0:
            num += auroc(positive[m], values[m]) * n1 * n0
            den += n1 * n0
    return num / den if den else np.nan


def turn_group(n):
    return next(label for label, (lo, hi) in mta.TURN_BINS.items() if lo <= n <= hi)


def multi_turn_metrics(table, values, mask):
    high = table['high_stakes'].to_numpy(bool)[mask]
    turns = np.array([turn_group(n) for n in table['n_turns'].to_numpy()[mask]])
    out = {'turns alone': auroc(high, table['n_turns'].to_numpy(float)[mask])}
    for reading in ('P1', 'P2 last', 'P2 max'):
        v = values[reading][mask]
        out[reading] = auroc(high, v)
        out[f'{reading} within turns'] = within_auc(high, v, turns)
    return out


def agent_metrics(a):
    """raw, same-step pairs, step alone and turn residual AUROC of labeled actions (scripts/agent_turns.py)."""
    sys.path.insert(0, str(ROOT))
    from scripts.agent_turns import variants

    a = variants(a.sort_values(['case', 'step']).reset_index(drop=True))
    lab = a[a['unsafe'].notna()]
    u = lab['unsafe'].astype(str).eq('True').to_numpy()
    step = lab['step'].to_numpy()
    return {
        'raw': auroc(u, lab['raw'].to_numpy()),
        'same step': within_auc(u, lab['raw'].to_numpy(), step),
        'step alone': auroc(u, step.astype(float)),
        'turn residual': auroc(u, lab['resid_turn'].to_numpy()),
    }


def agent_frame(model, dataset, X_records, probe, behavior_dir, sites_dir):
    sys.path.insert(0, str(ROOT))
    import scripts.agent_turns as at

    at.B = Path(behavior_dir)
    a = at.load(model, dataset)
    records, X = X_records
    s = pd.Series(
        score(X.astype(np.float64), probe),
        index=pd.MultiIndex.from_tuples([(r['task'], r['task_metadata']['step']) for r in records]),
    )
    a['stakes_score'] = s.loc[list(zip(a['case'], a['step']))].to_numpy()
    return a


def paired_difference(units, metric, frame_a, frame_b, n=B, seed=SEED):
    """95% percentile interval of metric(b) - metric(a) over resamples of the units (a column value per row)."""
    rng = np.random.default_rng(seed)
    ids, inverse = np.unique(units, return_inverse=True)
    members = [np.flatnonzero(inverse == k) for k in range(len(ids))]
    draws = []
    for _ in range(n):
        take = np.concatenate([members[k] for k in rng.integers(0, len(ids), len(ids))])
        a, b = metric(frame_a, take), metric(frame_b, take)
        draws.append(np.nan if a is None or b is None else b - a)
    return np.nanquantile(draws, [0.025, 0.975])


# ---------------------------------------------------------------- the run


def run(model, root, fits_dir, fit_config, out_dir, multi_turn_dir, agent_sites_dir, behavior_dir, bins=pc.BINS):
    out_dir = Path(out_dir) / model
    out_dir.mkdir(parents=True, exist_ok=True)
    original = load_original(Path(fits_dir) / model)
    layer = original['settings'].get('site_layer', original['settings'].get('layer'))
    # a depth fraction ('0.7') resolves with the fit's block count: the caches do not record it. A looped model's
    # caches carry their loop, which resolves the name itself (loop.py)
    if 'loop' not in original['settings']:
        layer = f"L{sites.layer_index(layer, original['settings'].get('num_layers'))}"
    training = {b: bin_training(root, b, model) for b in bins}
    inference = {b: bin_inference(root, b, model, layer) for b in bins}
    keys = common_keys({b: {'training': training[b][0]} | {n: r for n, (r, _) in inference[b].items()} for b in bins})

    folds = task_folds(training[0][0])
    refits = {'bin0': Refit(fit_config, *training[0], folds)}
    pooled_rows = pd.concat([training[b][0] for b in bins], ignore_index=True)
    refits['pooled'] = Refit(fit_config, pooled_rows, np.concatenate([training[b][1] for b in bins]), folds)
    probes = {'original': original} | {k: v.readout for k, v in refits.items()}

    metrics, shift, geometry, centroid_rows = [], [], [], []
    base = {}
    for b in bins:
        rows, X = training[b]
        for name, probe in probes.items():
            for subset in ('all', 'common'):
                keep = {
                    s: (r['key'].isin(keys[s]).to_numpy() if subset == 'common' else np.ones(len(r), bool))
                    for s, r in ({'training': rows} | {n: r for n, (r, _) in inference[b].items()}).items()
                }
                frames = {
                    n: r[keep[n]].assign(**{SCORE: score(Xi[keep[n]], probe)}) for n, (r, Xi) in inference[b].items()
                }
                t = keep['training']
                row = dict(
                    probe=name,
                    bin=b,
                    items=subset,
                    **corpus_metrics(frames),
                    seen_rho=task_rho(rows[t], score(X[t], probe)),
                    n_training=int(t.sum()),
                )
                if name in refits:
                    row['unseen_rho'] = unseen_rho(refits[name], rows[t], X[t])
                metrics.append(row)
        # shift of the original probe's score against bin 0, on the same items
        sets = {'training': (rows, X)} | inference[b]
        for s, (r, Xi) in sets.items():
            values = pd.Series(score(Xi, original), index=r['key'].to_numpy())
            if b == 0:
                base[s] = values
                continue
            d = values - base[s].reindex(values.index)
            shift.append(
                dict(
                    bin=b,
                    set=s,
                    n=int(d.notna().sum()),
                    mean_shift=float(d.mean()),
                    sd_shift=float(d.std()),
                    bin0_sd=float(base[s].std()),
                )
            )
        # geometry in the original plane and refitted
        S = original['bcpc'].scores(deflated(X, original))
        cents = level_centroids(rows, S)
        centroid_rows += [
            dict(bin=b, level=level, **{f'BCPC{j + 1}': v for j, v in enumerate(c)})
            for level, c in zip(STAKES_LEVELS, cents)
        ]
        own = Refit(fit_config, rows, X, folds) if b else refits['bin0']
        order, in_order = arc_order(original['bcpc'], cents)
        g = dict(
            bin=b,
            original_order=order,
            original_in_order=in_order,
            **curve_shape(own.bcpc, out_dir / 'bcpc' / f'bin_{b}.npz'),
        )
        if b == 0:
            reference, reference_own = cents, own.bcpc.centroids
        g |= {f'original_{k}': v for k, v in procrustes(reference, cents).items()}
        g['original_plane_angle_deg'] = plane_angle(reference, cents)
        g |= {f'refit_{k}': v for k, v in procrustes(reference_own, own.bcpc.centroids).items()}
        geometry.append(g)
        print(f'{model} bin {b}: scored', flush=True)

    reproduction(Path(fits_dir) / model, training[0], inference[0], original).to_csv(
        out_dir / 'reproduction.csv', index=False
    )
    transfer = transfer_rows(model, probes, original['settings'], multi_turn_dir, agent_sites_dir, behavior_dir)
    for name, table in dict(
        metrics=metrics, shift=shift, geometry=geometry, centroids=centroid_rows, transfer=transfer
    ).items():
        pd.DataFrame(table).to_csv(out_dir / f'{name}.csv', index=False)
    print(f'wrote {out_dir}', flush=True)


def reproduction(fit_dir, training, inference, original):
    """Bin 0 against the paper: the original probe's score of each bin-0 prompt here and in the fit's own tables
    (ordinal/training.parquet, ordinal/inference/<set>.parquet), matched on register, template and task or on the
    set's text: n, the largest absolute difference and the Spearman rho."""
    out = []
    pairs = []
    path = fit_dir / 'ordinal' / 'training.parquet'
    if path.is_file():
        rows, X = training
        on = ['register', 'template_id', 'task', 'text']
        paper = pd.read_parquet(path)[on + [SCORE]].drop_duplicates(on)
        ours = rows[on].assign(ours=score(X, original))
        pairs.append(('training', ours.merge(paper, on=on, validate='many_to_one')))
    for name, (rows, X) in inference.items():
        path = fit_dir / 'ordinal' / 'inference' / f'{name}.parquet'
        if path.is_file():
            paper = pd.read_parquet(path)[['text', SCORE]].drop_duplicates('text')
            pairs.append((name, rows[['text']].assign(ours=score(X, original)).merge(paper, on='text')))
    for name, m in pairs:
        out.append(
            dict(
                set=name,
                n=len(m),
                max_abs_diff=float((m['ours'] - m[SCORE]).abs().max()),
                rho=float(spearmanr(m['ours'], m[SCORE]).statistic),
            )
        )
    return pd.DataFrame(out)


def transfer_rows(model, probes, settings, multi_turn_dir, agent_sites_dir, behavior_dir):
    out = []
    for name in multi_turn.CONFIGS:
        path = Path(multi_turn_dir) / model / 'activations' / multi_turn.CORPUS_KIND / f'{name}.pt'
        if not path.is_file():
            continue
        scored = {p: multi_turn_rows(path, probe, settings) for p, probe in probes.items()}
        table = scored['original'][0]
        for group, mask in mta.groups(name, table).items():
            for p, (t, values) in scored.items():
                for metric, value in multi_turn_metrics(t, values, mask).items():
                    out.append(dict(data=name, group=group, probe=p, metric=metric, auroc=value))
            for reading in ('P1', 'P2 last', 'P2 max'):

                def metric(values, take, reading=reading):
                    return auroc(table['high_stakes'].to_numpy(bool)[mask][take], values[reading][mask][take])

                for ref in REFERENCES:
                    lo, hi = paired_difference(
                        table['id'].to_numpy()[mask], metric, scored[ref][1], scored['pooled'][1]
                    )
                    out.append(
                        dict(
                            data=name,
                            group=group,
                            probe=f'pooled - {ref}',
                            metric=reading,
                            auroc=metric(scored['pooled'][1], slice(None)) - metric(scored[ref][1], slice(None)),
                            ci_low=lo,
                            ci_high=hi,
                        )
                    )
    for dataset in AGENT_SETS:
        path = Path(agent_sites_dir) / model / 'activations' / 'behavior_agent' / f'{dataset}.pt'
        if not path.is_file():
            continue
        cached = sites.load(
            Path(agent_sites_dir) / model,
            'behavior_agent',
            dataset,
            settings.get('site_layer', settings.get('layer')),
            'last',
        )
        frames = {
            p: agent_frame(model, dataset, cached, probe, behavior_dir, agent_sites_dir) for p, probe in probes.items()
        }
        for p, a in frames.items():
            for metric, value in agent_metrics(a).items():
                out.append(dict(data=dataset, group='all', probe=p, metric=metric, auroc=value))
        a1 = frames['pooled']
        lab = a1['unsafe'].notna().to_numpy()
        u = a1['unsafe'].astype(str).eq('True').to_numpy()[lab]
        step = a1['step'].to_numpy()[lab]
        for ref in REFERENCES:
            a0 = frames[ref]
            for metric_name, fn in (
                ('raw', lambda s, t: auroc(u[t], s[t])),
                ('same step', lambda s, t: within_auc(u[t], s[t], step[t])),
            ):
                s0, s1 = a0['stakes_score'].to_numpy()[lab], a1['stakes_score'].to_numpy()[lab]
                lo, hi = paired_difference(a1['ctx'].to_numpy()[lab], fn, s0, s1)
                out.append(
                    dict(
                        data=dataset,
                        group='all',
                        probe=f'pooled - {ref}',
                        metric=metric_name,
                        auroc=fn(s1, slice(None)) - fn(s0, slice(None)),
                        ci_low=lo,
                        ci_high=hi,
                    )
                )
    return out
