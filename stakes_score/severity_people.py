"""Does the readout follow how severe a harm is, or how many people it reaches? The analysis of the corpus
severity_people, fixed before any model was captured on it.

A scenario gives a 3 x 3 table of scores, rows by severity (trivial, serious, grave) and columns by people
(one, tens, many). Codes are -1, 0, 1 on both axes, so a step is one level. Each quantity is the mean over
scenarios, unless it says otherwise:
    severity_effect     least-squares slope of the score per severity step
    people_effect       the same per people step
    people_effect_trivial, _serious, _grave    the people slope in one row
    people_over_severity   people_effect / severity_effect, a ratio of the two means. A step of severity and a
                        step of people have no common unit, so it compares these levels only. It says nothing
                        when the interval of severity_effect holds 0
    interaction         coefficient of the product of the two codes
    conflict_by_severity   share of conflicting pairs ranked by severity. A pair holds a more severe prompt with
                        fewer people and a less severe one with more people, 9 pairs per scenario, ties 1/2.
                        Severity alone gives 1, people alone 0
    conflict_corner     the same for the one extreme pair per scenario: grave for one, trivial for many
    agreeing_by_severity   the same for the 9 pairs whose more severe prompt also has more people
    incidental_effect   people slope where the people phrase is beside the point, in a prompt with stakes
    phrase_effect       people slope where the people phrase is only text
    people_net          people_effect - incidental_effect
    rubric_people_effect   people slope of the rubric's own levels, scaled to this readout by the severity slope:
                        the people effect that a readout faithful to the rubric would have

Intervals are 95% percentile intervals over 2,000 resamples of whole scenarios within each cell of order and
notation. `se_fit` is the standard deviation over the bootstrap refits of the probe. `low_total` and
`high_total` use both sources, estimate -+ z sqrt(se_fit^2 + se_scenarios^2), as in the paper.

Verdict, from conflict_by_severity and its total interval: 'severity' if it lies above 1/2, 'people' if below,
else 'undecided'. The same quantities for word, character and token counts show what length alone would give.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import corpora
from .corpora.inference.severity_people_prompts import PEOPLE, SEVERITIES
from .corpora.training.task_set import STAKES_SCORES

CORPUS = 'severity_people'
DRIFT_CORPUS = 'severity_nonmonotonic'
CODE = np.array([-1.0, 0.0, 1.0])
RESAMPLES = 2000
SHARES = ('conflict_by_severity', 'conflict_corner', 'agreeing_by_severity')


def table(records):
    """One row per record: text, scenario and the task metadata."""
    return pd.DataFrame([dict(text=r['text'], scenario=r['template_id'], **r['task_metadata']) for r in records])


def cubes(rows, score):
    """({kind: scores}, stratum of each scenario): the grid is (scenarios, 3 severities, 3 people) and each
    control (scenarios, 3 people). ValueError if a cell is missing or repeated."""
    rows = rows.assign(score=np.asarray(score, float))
    scenarios = list(dict.fromkeys(rows['scenario']))
    out = {}
    for kind, own in rows.groupby('kind', sort=False):
        axes = ['scenario', 'severity', 'people'] if kind == 'grid' else ['scenario', 'people']
        levels = [scenarios, SEVERITIES, PEOPLE] if kind == 'grid' else [scenarios, PEOPLE]
        cell = own.set_index(axes)['score']
        full = pd.MultiIndex.from_product(levels)
        if not cell.index.is_unique or len(cell) != len(full) or not full.isin(cell.index).all():
            raise ValueError(f'{kind}: some scenario does not have exactly one prompt per cell.')
        out[kind] = cell.loc[full].to_numpy().reshape([len(level) for level in levels])
    firsts = rows.drop_duplicates('scenario')
    return out, pd.factorize(firsts['order'] + '/' + firsts['notation'])[0]


def _share(grid, pairs):
    """Per scenario, the share of (more severe cell, less severe cell) pairs with the higher score first."""
    return np.mean([(np.sign(grid[:, i, j] - grid[:, k, l]) + 1) / 2 for (i, j), (k, l) in pairs], axis=0)


CONFLICTING = [((i, j), (k, l)) for i in range(3) for k in range(i) for l in range(3) for j in range(l)]
AGREEING = [((i, j), (k, l)) for i in range(3) for k in range(i) for j in range(3) for l in range(j)]


def per_scenario(cube):
    """{quantity: one value per scenario}; every one is averaged over scenarios later."""
    grid = cube['grid']
    people = np.einsum('sij,j->si', grid, CODE) / 2
    out = dict(severity_effect=np.einsum('sij,i->sj', grid, CODE).mean(1) / 2, people_effect=people.mean(1),
               **{f'people_effect_{name}': people[:, i] for i, name in enumerate(SEVERITIES)},
               interaction=np.einsum('sij,i,j->s', grid, CODE, CODE) / 4,
               conflict_by_severity=_share(grid, CONFLICTING), conflict_corner=_share(grid, [((2, 0), (0, 2))]),
               agreeing_by_severity=_share(grid, AGREEING))
    for kind in ('incidental', 'phrase'):
        out[f'{kind}_effect'] = cube[kind] @ CODE / 2
    return out | dict(people_net=out['people_effect'] - out['incidental_effect'])


def _ratio(top, bottom):
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(np.abs(bottom) > 1e-12, top / bottom, np.nan)


def _means(values, rubric, index):
    """{quantity: mean over the scenarios `index` (draws, scenarios)}, with the two ratios of means."""
    out = {name: own[index].mean(-1) for name, own in values.items()}
    out['people_over_severity'] = _ratio(out['people_effect'], out['severity_effect'])
    scale = _ratio(out['severity_effect'], rubric['severity_effect'][index].mean(-1))
    return out | dict(rubric_people_effect=scale * rubric['people_effect'][index].mean(-1))


def draws(strata, resamples=RESAMPLES, seed=0):
    """(resamples, scenarios) indices, drawn with replacement inside each stratum."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    return np.concatenate([rng.choice(g, (resamples, len(g))) for g in groups], axis=1)


def analyse(rows, scores, resamples=RESAMPLES, seed=0):
    """One row per quantity. `scores` is (prompts,) or (prompts, 1 + refits) with the full fit first."""
    scores = np.asarray(scores, float).reshape(len(rows), -1)
    grid = rows['kind'].eq('grid').to_numpy()
    expected, _ = cubes(rows[grid], rows.loc[grid, 'expected_stakes'].map(STAKES_SCORES))
    expected |= {kind: np.zeros((len(expected['grid']), 3)) for kind in ('incidental', 'phrase')}
    rubric = per_scenario(expected)
    values, everyone = [], None
    for column in scores.T:
        cube, strata = cubes(rows, column)
        everyone = np.arange(len(strata))[None]
        values.append(per_scenario(cube))
    found = [{k: float(v[0]) for k, v in _means(own, rubric, everyone).items()} for own in values]
    resampled = _means(values[0], rubric, draws(strata, resamples, seed))
    out = []
    for name, estimate in found[0].items():
        own = resampled[name][np.isfinite(resampled[name])]
        low, high = np.quantile(own, (0.025, 0.975)) if len(own) else (np.nan, np.nan)
        se = own.std(ddof=1) if len(own) > 1 else np.nan
        refits = np.array([f[name] for f in found[1:]])
        se_fit = float(np.nanstd(refits, ddof=1)) if len(refits) > 1 else np.nan
        half = 1.959964 * np.sqrt(np.nansum([se ** 2, se_fit ** 2])) if np.isfinite(se) else np.nan
        bounds = (0, 1) if name in SHARES else (-np.inf, np.inf)
        out.append(dict(quantity=name, estimate=estimate, low=low, high=high, se_scenarios=se, se_fit=se_fit,
                        low_total=max(estimate - half, bounds[0]), high_total=min(estimate + half, bounds[1]),
                        scenarios=len(strata)))
    return pd.DataFrame(out)


def verdict(found):
    share = found.set_index('quantity').loc['conflict_by_severity']
    return 'severity' if share.low_total > 0.5 else 'people' if share.high_total < 0.5 else 'undecided'


# ---------------------------------------------------------------- length

def length_baselines(rows):
    """The same quantities for the number of words and of characters."""
    counts = dict(words=rows['text'].str.split().str.len(), characters=rows['text'].str.len())
    return pd.concat([analyse(rows, n).assign(model='any', readout=name) for name, n in counts.items()])


def token_lengths(rows, names, hf_cache_dir=None):
    """{model slug: tokens of every formatted prompt}. Reads tokenizers and configs only."""
    from . import models
    out = {}
    for spec in models.select(names):
        tokenizer = models.load_tokenizer(spec, models.load_config(spec, hf_cache_dir), hf_cache_dir)
        out[spec.slug] = np.array(tokenizer.lengths(list(rows['text'])))
    return out


def length_spread(rows, lengths):
    """{kind: the largest difference in length inside a scenario}."""
    groups = pd.Series(lengths).groupby([rows['kind'].to_numpy(), rows['scenario'].to_numpy()])
    return (groups.max() - groups.min()).groupby(level=0).max().to_dict()


# ---------------------------------------------------------------- overlap

def _grams(text, n):
    words = ''.join(c if c.isalnum() else ' ' for c in text.lower()).split()
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


STOP = frozenset('a an and are as at be by could for from help i in is it me my of on or our that the their they this '
                 'to us we will with was were has have what which who how do does'.split())


def content_words(text):
    """The words of `text` that carry its topic, with a plural or past ending cut."""
    words = ''.join(c if c.isalnum() else ' ' for c in text.lower()).split()
    return {w[:-1] if w.endswith('s') and len(w) > 3 else w for w in words if w not in STOP}


def overlap(texts, others, n=5):
    """Per text, its nearest of `others`: the largest Jaccard index of content words, that text, and whether
    any n words in a row are shared with any of them."""
    others = list(dict.fromkeys(others))
    words = [content_words(o) for o in others]
    grams = set().union(*(_grams(o, n) for o in others))
    out = []
    for text in texts:
        own = content_words(text)
        scores = [len(own & w) / max(len(own | w), 1) for w in words]
        best = int(np.argmax(scores))
        out.append(dict(text=text, nearest=others[best], jaccard=scores[best],
                        shared=sorted(' '.join(g) for g in _grams(text, n) & grams)))
    return pd.DataFrame(out)


# ---------------------------------------------------------------- one model

def run_model(model, fits_dirs, sites_dirs, resamples=RESAMPLES, seed=0):
    """The analysis table of one captured model, and its prompts with both readouts' positions."""
    from . import interval_scale, sites
    from .multi_turn_analysis import SAME, find

    fit_dir = find(fits_dirs, model)
    readouts = interval_scale.load_readouts(fit_dir)
    fitted = json.loads(str(np.load(fit_dir / 'ordinal' / 'model.npz')['settings']))
    layer = interval_scale.site_layer(fitted)
    folder = find(sites_dirs, model, 'activations', 'inference', f'{CORPUS}.pt').parents[2]
    settings = sites.open_cache(folder / 'activations' / 'inference' / f'{CORPUS}.pt')['settings']
    for key in SAME:
        if settings.get(key) != fitted.get(key):
            raise ValueError(f'{folder}: {key} is {settings.get(key)!r}, the fit has {fitted.get(key)!r}.')
    passes = sorted(folder.glob('batch_seed_*')) or [folder]
    loaded = [sites.load(path, 'inference', CORPUS, layer, 'last') for path in passes]
    records = corpora.build(CORPUS)
    if any([r['text'] for r in own] != [r['text'] for r in records] for own, _ in loaded):
        raise ValueError(f'{folder}: the captured prompts are not those of this checkout.')
    rows, tables = table(records), []
    for readout, fits in readouts.items():
        position = np.column_stack([fit.position(np.mean([fit.read(X.astype(float)) for _, X in loaded], axis=0))
                                    for fit in fits])
        rows[readout] = position[:, 0]
        found = analyse(rows, position, resamples, seed)
        tables.append(found.assign(model=model, readout=readout, verdict=verdict(found),
                                   **_drift(fits[0], folder, sites_dirs, model, layer)))
    return pd.concat(tables), rows.drop(columns='author').assign(model=model)


def _drift(fit, folder, sites_dirs, model, layer):
    """Mean and SD of the change in position of the DRIFT_CORPUS prompts from the fit's capture to this one."""
    from . import sites
    from .multi_turn_analysis import find
    fits_capture = find(sites_dirs, model, 'activations', 'training').parents[1]
    (a, A), (b, B) = (sites.load(path, 'inference', DRIFT_CORPUS, layer, 'last') for path in (fits_capture, folder))
    if [r['text'] for r in a] != [r['text'] for r in b]:
        raise ValueError(f'{DRIFT_CORPUS}: the two captures hold different prompts.')
    moved = fit.position(fit.read(B.astype(float))) - fit.position(fit.read(A.astype(float)))
    return dict(drift_mean=float(moved.mean()), drift_sd=float(moved.std()))


def run(models, fits_dirs, sites_dirs, out_dir, resamples=RESAMPLES, seed=0):
    """Writes effects.csv (one row per model, readout and quantity) and scores.csv (one row per prompt)."""
    results = [run_model(model, fits_dirs, sites_dirs, resamples, seed) for model in models]
    effects = pd.concat([t for t, _ in results] + [length_baselines(table(corpora.build(CORPUS)))])
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    effects.to_csv(out_dir / 'effects.csv', index=False)
    pd.concat([rows for _, rows in results]).to_csv(out_dir / 'scores.csv', index=False)
    return effects
