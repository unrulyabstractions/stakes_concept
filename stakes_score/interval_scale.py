"""Is the readout an interval scale? Within a stakes level, does each doubling of the amount stated in a
prompt move it equally far along the BCPC curve?

A prompt's position is the arc length of its closest point on the curve (fitting/bcpc.py), taken from its
cached activation through the saved PCA and deflation, as in fit.py. Positions are reported as shares of the
curve between the very_low and catastrophic centroids, so models compare. A level runs between the midpoints
of neighbouring centroids. The stakes score gets the same tests, its levels set the same way by the class
means of the training prompts.

Choices fixed before the first run:
    unit of resampling   the family (one template), 1,000 resamples
    intervals            value -+ z sqrt(se_fit^2 + se_families^2), as in the paper. se_fit is over the saved
                         bootstrap refits, which hold PCA, deflation and the curve, so each refit places the
                         prompts on its own curve with its own levels (the few whose curve folds are
                         left out and counted). A refit's stakes score keeps the full
                         fit's levels, since the refits do not save the training scores
    level of a prompt    from the line of its family's other prompts, never from its own position
    equality             the ratio of distance per doubling, upper over lower half of a level, has its whole
                         95% interval in [0.8, 1.25]. The estimate is calibrated (interval_simulation.py)

Files under <out_dir>: positions.csv (one row per model and prompt), slopes.csv (per model, readout and family),
levels.csv (per model, readout and level), scales.csv (per model, readout and scale of the amount), power.csv (the
simulated readouts), summary.csv (one row per model, readout, sample and quantity), excluded.csv (the ladders left
out, with the reason) and interval_scale.html (figures/interval_scale.py).
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import corpora, interval_amounts as amounts, interval_simulation as simulation, interval_tests as tests
from . import sites
from .corpora.training.task_set import STAKES_LEVELS
from .figures import interval_scale as figure
from .fitting import bcpc, deflation, pca
from .multi_turn_analysis import SAME, find

DEFAULT_CORPORA = ('severity_calibration_unambiguous', 'severity_length', 'severity_nonmonotonic')
READOUTS = ('arc_length', 'stakes_score')
Z95 = simulation.Z95
UNBOUNDED = (-np.inf, np.inf)
SHARES = dict(linearity=(0, 1), rising_share=(0, 1))
MIN_FAMILIES = 5        # a level's own estimate needs this many families in it


# ---------------------------------------------------------------- readouts

@dataclass
class Readout:
    """One fit's map from activations to raw values, with the seven class centroids on that scale."""
    name: str
    read: object            # activations (N, d) -> (N,)
    centroids: np.ndarray

    @property
    def span(self):
        return self.centroids[-1] - self.centroids[0]

    def position(self, values):
        """Raw values as shares of the way from the very_low to the catastrophic centroid."""
        return (values - self.centroids[0]) / self.span

    @property
    def edges(self):
        return tests.level_edges(self.position(self.centroids))


def curve_readout(pca_model, deflation_model, bcpc_model):
    geometry = bcpc.Bcpc.from_arrays(bcpc_model)
    mean, components = pca_model['mean'], pca_model['components']
    filters, patterns = deflation_model['filters'], deflation_model['patterns']

    def read(X):
        return geometry.arc_length(geometry.scores(
            deflation.transform(pca.transform(X, mean, components), filters, patterns)))
    return Readout('arc_length', read, geometry.arc_length(geometry.centroids))


def score_readout(weight, bias, centroids):
    return Readout('stakes_score', lambda X: X @ weight + bias, centroids)


def load_readouts(fit_dir):
    """{readout: [the full fit, then every bootstrap refit]}; a refit is skipped if it has no curve, or if its
    curve folds so that the class centroids do not rise along it and the levels have no order."""
    stages = [np.load(fit_dir / stage / 'model.npz') for stage in ('pca', 'deflation', 'bcpc')]
    curves = [curve_readout(*stages)]
    for replicate in sorted((fit_dir / 'bootstrap' / 'replicates').glob('r*')):
        if (replicate / 'bcpc.npz').is_file():
            refit = curve_readout(*(np.load(replicate / f'{s}.npz') for s in ('pca', 'deflation', 'bcpc')))
            if np.all(np.diff(refit.centroids) > 0):
                curves.append(refit)
    model = np.load(fit_dir / 'ordinal' / 'model.npz')
    training = pd.read_parquet(fit_dir / 'ordinal' / 'training.parquet',
                               columns=['stakes', 'stakes_score', 'ordinal_fit_weight'])
    weighted = training['stakes_score'] * training['ordinal_fit_weight']
    centroids = (weighted.groupby(training['stakes']).sum()
                 / training.groupby('stakes')['ordinal_fit_weight'].sum())[list(STAKES_LEVELS)].to_numpy()
    scores = [score_readout(model['stakes_weight'], model['stakes_bias'], centroids)]
    if (fit_dir / 'ordinal' / 'bootstrap.npz').is_file():
        refits = np.load(fit_dir / 'ordinal' / 'bootstrap.npz')
        scores += [score_readout(w, b, centroids) for w, b in zip(refits['stakes_weight'], refits['stakes_bias'])]
    return dict(arc_length=curves, stakes_score=scores)


def check_capture(sites_dir, fit_dir, readout, layer, tolerance=1e-6):
    """The largest difference between the arc lengths of the training prompts recomputed from the capture
    `sites_dir` and those the fit saved, over the span of the centroids. Raises above `tolerance`: the
    capture is then another one than the fit was trained on."""
    saved = pd.read_parquet(fit_dir / 'bcpc' / 'training.parquet', columns=['register', 'bcpc_arc_length'])
    worst = 0.0
    for register in corpora.TRAINING:
        _, X = sites.load(sites_dir, 'training', register, layer, 'last')
        expected = saved.loc[saved['register'] == register, 'bcpc_arc_length'].to_numpy()
        if len(X) != len(expected):
            raise ValueError(f'{sites_dir}: {register} has {len(X)} prompts, the fit {len(expected)}.')
        worst = max(worst, float(np.abs(readout.read(X.astype(float)) - expected).max()) / readout.span)
    if worst > tolerance:
        raise ValueError(f'{sites_dir} is not the capture {fit_dir} was fitted on (off by {worst:.2g} of the span).')
    return worst


def site_layer(settings):
    """The layer a fit reads, from the settings of its training caches (a legacy cache names its block)."""
    return settings.get('site_layer', settings.get('layer'))


def load_corpus(corpus, model, sites_dirs, fitted):
    """(table of the prompts with an amount, their activations) from the first folder that has the corpus."""
    path = find(sites_dirs, model, 'activations', 'inference', f'{corpus}.pt')
    settings = sites.open_cache(path)['settings']
    for key in SAME:
        if settings.get(key) != fitted.get(key):
            raise ValueError(f'{path}: {key} is {settings.get(key)!r}, the fit has {fitted.get(key)!r}.')
    records, X = sites.load(path.parents[2], 'inference', corpus, site_layer(fitted), 'last')
    rows = amounts.table(corpus, records)
    return rows, X[rows['source_row']].astype(float)


# ---------------------------------------------------------------- intervals

def interval(value, resampled=None, refits=None, bounds=(-np.inf, np.inf)):
    """value, se_families, se_fit and the 95% interval that combines them, cut at `bounds`."""
    def sd(values):
        values = np.asarray([] if values is None else values, float)
        values = values[np.isfinite(values)]
        return float(values.std(ddof=1)) if len(values) > 1 else np.nan
    se_families, se_fit = sd(resampled), sd(refits)
    half = Z95 * np.sqrt(np.nansum([se_families ** 2, se_fit ** 2]))
    return dict(estimate=float(value), low=float(max(value - half, bounds[0])),
                high=float(min(value + half, bounds[1])),
                se_families=se_families, se_fit=se_fit)


def as_ratio(found):
    """The interval of a delta as one of the ratio upper over lower. The `_this_fit` columns take the saved fit
    as given: their interval has the families' variation only. The standard errors stay those of delta."""
    half = Z95 * found['se_families']
    low, high = tests.ratio([found['low'], found['high']])
    low_fit, high_fit = tests.ratio([found['estimate'] - half, found['estimate'] + half])
    return found | dict(estimate=float(tests.ratio(found['estimate'])), low=low, high=high,
                        verdict=tests.verdict(low, high), low_this_fit=low_fit, high_this_fit=high_fit,
                        verdict_this_fit=tests.verdict(low_fit, high_fit))


# ---------------------------------------------------------------- the tests of one set of ladders

def moments(x, y, family, draws):
    """{quantity: (value, resampled values)} of the family lines: every statistic is a ratio of sums over
    families, so a resample only reweights them."""
    shapes = pd.DataFrame([tests.shape(x[family == f], y[family == f]) for f in range(family.max() + 1)])
    Sxx = np.array([((x[family == f] - x[family == f].mean()) ** 2).sum() for f in range(family.max() + 1)])
    one = np.ones(len(shapes))

    def ratio_of(top, bottom):
        with np.errstate(invalid='ignore', divide='ignore'):
            return top.sum() / bottom.sum(), None if draws is None else (draws @ top) / (draws @ bottom)
    slope = shapes['slope'].to_numpy()
    return dict(
        mean_slope=ratio_of(slope, one),
        pooled_slope=ratio_of(slope * Sxx, Sxx),
        rising_share=ratio_of((slope > 0).astype(float), one),
        linearity=ratio_of(shapes['line'].to_numpy(), shapes['monotone'].to_numpy()),
        bend=ratio_of(shapes['bend'].to_numpy(), slope)), shapes


def analyse(rows, values, edges, draws, calibration):
    """{quantity: (value, resampled, refits)} of one sample. `values` (N, 1 + refits) are positions and
    `edges` (1 + refits, 8) the level boundaries that go with each column."""
    x, family = rows['severity'].to_numpy(float), pd.factorize(rows['family'])[0]
    out, _ = moments(x, values[:, 0], family, draws)
    out |= tests.departures(x, values[:, 0], family, edges[0], draws)
    fitted = tests.lines(x, values[:, 0], family)
    refits = []
    for y, e in zip(values.T[1:], edges[1:]):
        one = {k: v[0] for k, v in moments(x, y, family, None)[0].items()}
        one |= {k: v[0] for k, v in tests.departures(x, y, family, e).items()}
        refits.append(one)
    found = {k: (*v, np.array([r[k] for r in refits])) for k, v in out.items()}
    for name in tests.DEPARTURES:
        value, sampled, refit = (simulation.corrected(v, calibration[name]) for v in found[name])
        floor = calibration[name][2] / calibration[name][1]
        sd = sampled.std(ddof=1)
        if np.isfinite(sd) and sd < floor:
            sampled = value + (sampled - sampled.mean()) * floor / sd
        found[name] = (value, sampled, refit)
    return found, fitted


def by_level(rows, values, edges, draws, calibration):
    """One row per level: the prompts predicted there, the mean slope of their families, and the upper over lower
    ratio of the level alone. The slopes of two levels come from different families, so their difference mixes the
    level with the family; `rate_trend` in summary.csv compares levels inside families."""
    x, family = rows['severity'].to_numpy(float), pd.factorize(rows['family'])[0]
    out = []
    for level, name in enumerate(STAKES_LEVELS):
        per_fit = []
        for column, (y, e) in enumerate(zip(values.T, edges)):
            fitted = tests.lines(x, y, family)
            inside = tests.level_of(fitted.predicted, e) == level
            weight = np.bincount(family, inside, family.max() + 1)
            use = draws if column == 0 else None
            with np.errstate(invalid='ignore', divide='ignore'):
                slope = (weight @ fitted.slope) / weight.sum()
                slopes = None if use is None else (use @ (weight * fitted.slope)) / (use @ weight)
            half = tests.departure(tests.wave(fitted.predicted, e, 'half', level), x, y, family, use)
            per_fit.append(dict(slope=(slope, slopes), half=half, inside=inside))
        first, members = per_fit[0], np.unique(family[per_fit[0]['inside']])
        row = dict(level=name, low=edges[0][level], high=edges[0][level + 1],
                   prompts=int(first['inside'].sum()), families=len(members))
        if len(members) >= MIN_FAMILIES:
            slope = interval(*first['slope'], [f['slope'][0] for f in per_fit[1:]])
            half = [simulation.corrected(v, calibration['half']) for v in
                    (first['half'][0][0], first['half'][1][:, 0], [f['half'][0][0] for f in per_fit[1:]])]
            row |= _prefixed('distance_per_doubling', slope)
            row |= _prefixed('upper_over_lower', as_ratio(interval(*half)))
        out.append(row)
    return out


def _prefixed(name, found):
    return {name if k == 'estimate' else f'{name}_{k}': v for k, v in found.items()
            if k in ('estimate', 'low', 'high', 'verdict')}


def compare_scales(rows, y, draws):
    """One row per scale: root mean squared leave-one-amount-out error, for every amount and for inner
    amounts (neither the family's smallest nor its largest), and the squared error less that of log2."""
    family = pd.factorize(rows['family'])[0]
    F, x = family.max() + 1, rows['severity'].to_numpy(float)
    errors, power, _ = tests.scale_errors(rows['amount'].to_numpy(float), x, y, family)
    inner = (rows.groupby('family')['severity'].transform(lambda s: (s > s.min()) & (s < s.max()))
             .to_numpy(bool))
    out = []
    for scale, e in errors.items():
        row = dict(scale=scale, rmse=np.sqrt(np.mean(e ** 2)), rmse_inner=np.sqrt(np.mean(e[inner] ** 2)))
        for name, mask in (('', np.ones(len(e), bool)), ('_inner', inner)):
            gap = np.bincount(family, (e ** 2 - errors['log2'] ** 2) * mask, F)
            count, base = np.bincount(family, mask, F), np.bincount(family, errors['log2'] ** 2 * mask, F)
            relative = (draws @ gap) / (draws @ base)
            found = np.quantile(relative, [0.025, 0.975])
            row |= {f'excess_error{name}': gap.sum() / base.sum(), f'excess_error{name}_low': found[0],
                    f'excess_error{name}_high': found[1]}
        out.append(row | dict(power=float(np.median(power)) if scale == 'power' else np.nan,
                              prompts=int(count.sum()), families=F))
    return out


# ---------------------------------------------------------------- the other corpora

def padding(rows, values, resamples, seed):
    """{quantity: (value, resampled, refits)}: the savings slope without padding, and how much of it every 100
    words of padding add, before or after the request. One family only, so the seven amounts are resampled."""
    cells = rows.groupby('cell', sort=False).indices
    x = np.sort(rows['severity'].unique())
    table = {cell: values[index[np.argsort(rows['severity'].to_numpy()[index])]] for cell, index in cells.items()}
    info = rows.groupby('cell', sort=False)[['pad_words', 'pad_position']].first()
    plain = info.index[info['pad_position'] == 'none'][0]

    def statistic(amount, column):
        u = x[amount] - x[amount].mean()
        slope = {cell: (u @ y[amount, column]) / (u @ u) for cell, y in table.items()}
        out = dict(slope_unpadded=slope[plain])
        for position in ('prefix', 'suffix'):
            own = [plain, *info.index[info['pad_position'] == position]]
            words = info.loc[own, 'pad_words'].to_numpy(float) / 100
            gain, start = np.polyfit(words, [slope[c] for c in own], 1)
            out[f'slope_change_per_100_words_{position}'] = gain / slope[plain]
        return out
    rng = np.random.default_rng(seed)
    picks = [rng.choice(len(x), len(x)) for _ in range(resamples)]
    picks = [p for p in picks if len(np.unique(p)) > 2]
    full, every = statistic(np.arange(len(x)), 0), np.arange(len(x))
    sampled = [statistic(p, 0) for p in picks]
    refits = [statistic(every, c) for c in range(1, values.shape[1])]
    return {k: (v, [s[k] for s in sampled], [r[k] for r in refits]) for k, v in full.items()}


def distance_from_normal(rows, values, draws):
    """{quantity: (value, resampled, refits)}: mean position one and two steps from the normal reading, less the
    family's normal reading. A doubling is not used: °C and pH have no natural zero, and each side of the
    normal reading has two amounts, too few for a slope within a level."""
    family = pd.factorize(rows['family'])[0]
    away = rows['distance_from_safe'].to_numpy()
    out = {}
    for step in (1, 2):
        gap = np.stack([values[(family == f) & (away == step)].mean(0) - values[(family == f) & (away == 0)].mean(0)
                        for f in range(family.max() + 1)])
        out[f'live_{step}_from_normal'] = (gap[:, 0].mean(), draws @ gap[:, 0] / draws.sum(1), gap[:, 1:].mean(0))
    return out


# ---------------------------------------------------------------- driver

def overall(quantities, column='verdict'):
    """From the summary rows of one sample: 'rise not shown' (the mean slope may be zero), 'ordinal only' (it
    rises, and a ratio is unequal), 'interval' (both ratios are equal) or 'undecided'."""
    if not quantities['mean_slope']['low'] > 0:
        return 'rise not shown'
    verdicts = [quantities[q][column] for q in ('upper_over_lower', 'edge_over_middle')]
    if 'unequal' in verdicts:
        return 'ordinal only'
    return 'interval' if verdicts == ['equal', 'equal'] else 'undecided'


def run_model(model, fit_dir, sites_dirs, corpus_names, resamples, seed, simulations):
    """{table name: rows} of one model, and {readout: (ladder deltas)} for the mean over models."""
    readouts = load_readouts(fit_dir)
    fitted = json.loads(str(np.load(fit_dir / 'ordinal' / 'model.npz')['settings']))
    capture = find(sites_dirs, model, 'activations', 'training').parents[1]
    error = check_capture(capture, fit_dir, readouts['arc_length'][0], site_layer(fitted))
    print(f'{model}: training arc lengths reproduced to {error:.1g} of the span; '
          f'{len(readouts["arc_length"]) - 1} refits whose curve orders the levels', flush=True)
    tables = {name: [] for name in ('positions', 'slopes', 'levels', 'scales', 'power', 'summary')}
    kept = {}
    loaded = {corpus: load_corpus(corpus, model, sites_dirs, fitted) for corpus in corpus_names}
    for readout, fits in readouts.items():
        edges = np.stack([f.edges for f in fits])
        base = dict(model=model, readout=readout)
        stakes_slope = None
        for corpus, (rows, X) in loaded.items():
            raw = np.column_stack([f.read(X) for f in fits])
            values = np.column_stack([f.position(raw[:, i]) for i, f in enumerate(fits)])
            past_end = (values[:, 0] < 0) | (values[:, 0] > 1)
            predicted = np.full(len(rows), np.nan)
            for kind, index in rows.groupby('kind', sort=False).indices.items():
                own, y = rows.iloc[index].reset_index(drop=True), values[index]
                family = pd.factorize(own['family'])[0]
                draws = tests.family_draws(family.max() + 1, resamples, seed)
                where = base | dict(corpus=corpus, kind=kind)
                if kind == 'stakes':
                    found, fitted_lines = _ladders(where, own, y, edges, past_end[index], draws, simulations,
                                                   seed, fits[0].span, tables)
                    predicted[index] = fitted_lines.predicted
                    kept[corpus, readout] = found
                    stakes_slope = found['pooled_slope'] if stakes_slope is None else stakes_slope
                elif kind == 'control':
                    _control(where, own, y, draws, stakes_slope, fits[0].span, tables)
                elif kind == 'length':
                    for name, found in padding(own, y, resamples, seed).items():
                        tables['summary'].append(where | dict(sample='all', quantity=name, families=1,
                                                              prompts=len(own)) | interval(*found))
                    _slopes(where, own, y[:, 0], own['cell'], fits[0].span, tables)
                else:
                    for name, found in distance_from_normal(own, y, draws).items():
                        tables['summary'].append(where | dict(sample='all', quantity=name, prompts=len(own),
                                                              families=family.max() + 1) | interval(*found))
            _positions(base, rows, raw[:, 0], values[:, 0], past_end, predicted, edges[0], tables)
    return tables, kept


def _ladders(where, rows, values, edges, past_end, draws, simulations, seed, span, tables):
    """Every test on one set of ladders: all prompts, and those whose closest point lies between the end
    centroids. Fills `tables`; returns the analysis of all prompts and the family lines."""
    result = None
    for sample in ('all', 'between end centroids'):
        keep = np.ones(len(rows), bool) if sample == 'all' else ~past_end
        left = rows[keep].groupby('family')['amount'].transform('nunique') >= amounts.MIN_AMOUNTS
        index = np.flatnonzero(keep)[left.to_numpy()]
        own, y = rows.iloc[index].reset_index(drop=True), values[index]
        family = pd.factorize(own['family'])[0]
        F, x = family.max() + 1, own['severity'].to_numpy(float)
        if F != draws.shape[1]:
            draws = tests.family_draws(F, len(draws), seed)
        design = simulation.design_of(x, y[:, 0], family, edges[0])
        calibration = simulation.calibrate(design)
        found, fitted = analyse(own, y, edges, draws, calibration)
        quantities = {q: interval(*found[q], SHARES.get(q, UNBOUNDED)) for q in ('mean_slope', 'pooled_slope', 'rising_share', 'linearity',
                                                       'bend')}
        trend = interval(*found[tests.TREND])
        quantities['rate_trend'] = trend | dict(verdict='' if np.isfinite(trend['estimate']) else 'not estimable')
        quantities['upper_over_lower'] = as_ratio(interval(*found['half']))
        quantities['edge_over_middle'] = as_ratio(interval(*found['edge']))
        quantities['slope_spread_between_families'] = dict(estimate=fitted.spread / fitted.mean_slope)
        quantities['p_equal_slopes_between_families'] = dict(estimate=fitted.p_equal)
        quantities['noise'] = dict(estimate=fitted.noise)
        quantities['prompts_past_the_end_centroids'] = dict(estimate=int(past_end[index].sum()))
        quantities['refits_used'] = dict(estimate=values.shape[1] - 1)
        counts = dict(sample=sample, families=F, prompts=len(own))
        tables['summary'] += [where | counts | dict(quantity=q) | v for q, v in quantities.items()]
        tables['summary'].append(where | counts | dict(
            quantity='verdict', verdict=overall(quantities),
            verdict_this_fit=overall(quantities, 'verdict_this_fit')))
        if sample != 'all':
            continue
        result = found, fitted
        tables['levels'] += [where | row for row in by_level(own, y, edges, draws, calibration)]
        tables['scales'] += [where | row for row in compare_scales(own, y[:, 0], draws)]
        _slopes(where, own, y[:, 0], own['family'], span, tables)
        if simulations:
            planned = simulation.doubling_design(x, y[:, 0], family, edges[0], seed=seed)
            for name, d, c in (('these ladders', design, calibration),
                               ('16 families x 13 doublings x 3 offsets', planned, simulation.calibrate(planned))):
                tables['power'] += [where | dict(design=name, bias=c[r['contrast']][0], recovery=c[r['contrast']][1])
                                    | r for r in simulation.power(d, c, simulations)]
    return result


def _control(where, rows, values, draws, stakes_slope, span, tables):
    """The control families' slope, alone and over that of the stakes families."""
    x, family = rows['severity'].to_numpy(float), pd.factorize(rows['family'])[0]
    found, _ = moments(x, values[:, 0], family, draws)
    refits = [moments(x, y, family, None)[0] for y in values.T[1:]]
    counts = dict(sample='all', families=family.max() + 1, prompts=len(rows))
    for name in ('mean_slope', 'pooled_slope'):
        tables['summary'].append(where | counts | dict(quantity=name)
                                 | interval(*found[name], [r[name][0] for r in refits]))
    if stakes_slope is not None:
        value, sampled, refit = stakes_slope
        own = np.array([r['pooled_slope'][0] for r in refits])
        share = interval(found['pooled_slope'][0] / value, found['pooled_slope'][1] / sampled,
                         own / refit if len(own) == len(refit) else None)
        tables['summary'].append(where | counts | dict(quantity='slope_over_stakes_slope') | share)
    _slopes(where, rows, values[:, 0], rows['family'], span, tables)


def _slopes(where, rows, y, group, span, tables):
    """One row per family (or padding cell): its slope per doubling, as a share of the span between the end
    centroids and on the readout's own scale, its linearity and its bend."""
    for index in rows.groupby(group, sort=False).indices.values():
        x, v = rows['severity'].to_numpy(float)[index], y[index]
        found = tests.shape(x, v)
        first = rows.iloc[index[0]]
        tables['slopes'].append(where | dict(
            family=first['family'], cell=first['cell'], amounts=len(np.unique(x)), prompts=len(x),
            log2_range=np.ptp(x), slope=found['slope'],
            slope_raw=found['slope'] * span,
            line_share=found['line'] / found['total'], monotone_share=found['monotone'] / found['total'],
            linearity=found['line'] / found['monotone'] if found['monotone'] > 0 else np.nan,
            bend=found['bend'], bend_over_slope=found['bend'] / found['slope']))


def _positions(base, rows, raw, position, past_end, predicted, edges, tables):
    columns = ['corpus', 'source_row', 'family', 'kind', 'cell', 'value', 'amount', 'log2_amount', 'severity']
    level = np.array(STAKES_LEVELS)
    frame = rows[columns].assign(
        model=base['model'], readout=base['readout'], value_on_readout=raw, position=position,
        past_end=past_end, own_level=level[tests.level_of(position, edges)], predicted_position=predicted)
    frame['predicted_level'] = np.where(np.isnan(predicted), '', level[tests.level_of(
        np.nan_to_num(predicted), edges)])
    tables['positions'].append(frame)


def over_models(kept):
    """Summary rows of the mean over models: every model saw the same prompts, and its refits drew the same tasks,
    so the resamples and refits are averaged draw by draw. Models weigh by inverse variance for the ratios."""
    out = []
    for corpus, readout in sorted({key for found in kept.values() for key in found}):
        found = [f[corpus, readout] for f in kept.values() if (corpus, readout) in f]
        if len(found) < 2:
            continue
        refits = min(len(f['half'][2]) for f in found)
        where = dict(model='mean over models', readout=readout, corpus=corpus, kind='stakes', sample='all')
        for name, quantity in (('mean_slope', 'mean_slope'), ('linearity', 'linearity'), ('bend', 'bend'),
                               (tests.TREND, 'rate_trend'), ('half', 'upper_over_lower'),
                               ('edge', 'edge_over_middle')):
            weight = np.ones(len(found))
            if name in tests.DEPARTURES:
                with np.errstate(divide='ignore'):
                    weight = np.array([1 / np.nansum([f[name][1].var(), np.var(f[name][2])]) for f in found])
                weight[~np.isfinite(weight) | np.isnan([f[name][0] for f in found])] = 0
            parts = [np.array([np.nan_to_num(f[name][0]) for f in found]),
                     np.stack([np.nan_to_num(f[name][1]) for f in found]),
                     np.stack([np.nan_to_num(f[name][2][:refits]) for f in found])]
            value = interval(*(np.tensordot(weight / weight.sum(), p, 1) for p in parts),
                             SHARES.get(quantity, UNBOUNDED))
            out.append(where | dict(quantity=quantity) | (as_ratio(value) if name in tests.CONTRASTS else value))
    return out


def run(models, sites_dirs, fits_dirs, out_dir, corpus_names=DEFAULT_CORPORA, resamples=1000, seed=0,
        simulations=300):
    """Analyse every model and write the tables and the figure; returns {table: frame}."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tables, kept = {}, {}
    for model in models:
        fit_dir = find(fits_dirs, model, 'bcpc', 'model.npz').parents[1]
        found, kept[model] = run_model(model, fit_dir, sites_dirs, corpus_names, resamples, seed, simulations)
        for name, rows in found.items():
            tables.setdefault(name, []).extend(rows)
    tables['summary'] += over_models(kept)
    frames = {name: pd.concat(rows, ignore_index=True) if name == 'positions' else pd.DataFrame(rows)
              for name, rows in tables.items()}
    front = ['model', 'readout']
    frames['positions'] = frames['positions'][front + [c for c in frames['positions'] if c not in front]]
    frames['excluded'] = pd.DataFrame(
        [dict(family=f, value='every value', reason=r) for f, r in amounts.EXCLUDED.items()]
        + [dict(family=f, value=v, reason='states no amount in the unit of its ladder')
           for f, values in amounts.DROPPED.items() for v in values])
    for name, frame in frames.items():
        frame.to_csv(out_dir / f'{name}.csv', index=False)
    figure.write(frames, out_dir / 'interval_scale.html')
    print(f'Saved: {out_dir}', flush=True)
    return frames
