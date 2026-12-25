"""How many questions does a reply ask? A count beside the caution judge, on the replies already stored.

The count is the measure of Cahyono and Subramanian (2025, arXiv 2507.21132): the number of question
marks in the reply, here outside fenced code and quoted lines (`answer_text`). `measures` gives a reply's
    questions       every question mark
    asks            1 if there is at least one, else 0
    questions_end   those in the last END_CHARACTERS characters, where a reply puts its questions to the user
    characters      the length of the counted text
all missing for a reply with no answer (a chain of thought cut by the token cap).

Unsteered replies (`by_dataset`, `against_judge`): the rows, the correlation and the interval are those of
the caution analysis. The rows are scored.csv without the replies rated unable; the correlation is
Spearman's rho with the stakes score; the 95% interval is a percentile bootstrap of RESAMPLES draws that
keeps the prompts of one `pair` together (for_paper/rebuild/behavior/chat_compute.py). Caution itself goes
through the same code, so its rows must repeat the published ones.

Steered replies (`by_dose`, `slope_tests`): the rows are those of steering_analysis.frame, and the test is
steering_analysis.contrast: a prompt's slope on dose under the readout push minus its mean slope under a
control. A reply needs no rating to be counted, so the replies rated unable stay in.
"""

import re

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from ... import cot
from ...metrics import SCORE, auroc, spearman
from . import analysis, run, steering, steering_analysis

CAUTION = analysis.CAUTION
END_CHARACTERS = 400
COUNTS = ('questions', 'asks', 'questions_end')
MEASURES = (*COUNTS, 'characters')
RESAMPLES = 1000  # as chat_compute.py
LEVELS = range(5)  # the judge's levels, unable (4) included
ASKS_FIRST = 2
FENCE = re.compile(r'\s*(?:[-*+]\s+|\d+[.)]\s+)?(```|~~~)')


def answer_text(text):
    """`text` without fenced code blocks and without quoted lines (those that start with '>'). A fence
    that is never closed runs to the end of the text."""
    kept, fence = [], None
    for line in text.splitlines():
        mark = FENCE.match(line)
        if fence is not None:
            if mark and mark[1] == fence:
                fence = None
        elif mark:
            fence = mark[1]
        elif not line.lstrip().startswith('>'):
            kept.append(line)
    return '\n'.join(kept).strip()


def measures(text):
    """{measure: value} of one reply (MEASURES), every value NaN when the reply is empty."""
    if not text.strip():
        return dict.fromkeys(MEASURES, np.nan)
    answer = answer_text(text)
    questions = answer.count('?')
    return dict(
        questions=float(questions),
        asks=float(questions > 0),
        questions_end=float(answer[-END_CHARACTERS:].count('?')),
        characters=float(len(answer)),
    )


def counted(frame):
    """`frame` with the MEASURES of its column `text` added, and the text dropped."""
    values = pd.DataFrame([measures(text) for text in frame['text']], index=frame.index, columns=list(MEASURES))
    return pd.concat([frame.drop(columns='text'), values], axis=1)


# ---------------------------------------------------------------------------------------------
# Unsteered replies


def chat_rows(out_dir, model, run_id, judge):
    """One row per prompt of `model` with a rating by `judge`: the columns of scored.csv (dataset, subset,
    pair, stakes score, caution), the MEASURES of its reply, and `capped`, True if the token cap cut it."""
    scored = pd.read_csv(out_dir / model / f'{run_id}__{judge}' / 'scored.csv', dtype={'id': str})
    replies = pd.DataFrame(
        [
            dict(id=row, text=reply['text'], capped=reply['n_tokens'] >= steering.reply_cap(model))
            for name in scored['dataset'].unique()
            for row, reply in cot.read_generations(run.response_path(out_dir, model, name)).items()
        ]
    )
    joined = scored.merge(replies, on='id', how='left', validate='one_to_one')
    if joined['text'].isna().any():
        raise ValueError(f'{model}: {joined["text"].isna().sum()} rated prompts have no stored reply')
    return counted(joined)


def clusters(rows):
    """The bootstrap cluster of every row: its pair, else its own id."""
    return rows['pair'].where(rows['pair'].notna(), rows['id']).astype(str).to_numpy()


def rho_intervals(rows, target, columns, resamples=RESAMPLES, seed=0):
    """{column: (low, high)}: the 95% cluster bootstrap interval of Spearman's rho of `target` with each of
    `columns`, all from the same draws; NaN where no draw has a correlation."""
    codes, inverse = np.unique(clusters(rows), return_inverse=True)
    members = [np.flatnonzero(inverse == k) for k in range(len(codes))]
    rng = np.random.default_rng(seed)
    x, y = rows[target].to_numpy(float), rows[list(columns)].to_numpy(float)
    draws = np.full((resamples, len(columns)), np.nan)
    for draw in draws:
        picked = np.concatenate([members[k] for k in rng.integers(0, len(codes), len(codes))])
        draw[:] = [_rho(x[picked], y[picked, j]) for j in range(len(columns))]
    return {
        column: tuple(np.nanpercentile(d, [2.5, 97.5])) if np.isfinite(d).any() else (np.nan, np.nan)
        for column, d in zip(columns, draws.T)
    }


def _rho(x, y):
    value = spearman(x, y)
    return np.nan if value is None else value


def partial_rho(x, y, given):
    """Spearman's partial correlation of x and y given `given`; NaN when one of them is constant."""
    ranks = np.stack([rankdata(v) for v in (x, y, given)])
    if (np.ptp(ranks, axis=1) == 0).any():
        return np.nan
    r = np.corrcoef(ranks)
    scale = np.sqrt((1 - r[0, 2] ** 2) * (1 - r[1, 2] ** 2))
    return float((r[0, 1] - r[0, 2] * r[1, 2]) / scale) if scale > 0 else np.nan


def by_dataset(rows, resamples=RESAMPLES):
    """One row per dataset, subset ('all', then each) and measure (COUNTS, then caution as the reference):
    n, mean, share_nonzero, capped  replies, the measure's mean, the share above 0, the share cut at the cap
    rho, low, high                  Spearman's rho with the stakes score and its interval
    rho_given_length                the same rho given the reply's length in characters
    n_uncapped, rho_uncapped        over the replies the token cap did not cut
    """
    rows, out = analysis.rated(rows), []
    names = (*COUNTS, CAUTION)
    for dataset, held in rows.groupby('dataset', sort=False):
        subsets = {'all': held}
        if held['subset'].nunique() > 1:
            subsets |= dict(list(held.groupby('subset', sort=False)))
        for subset, part in subsets.items():
            intervals, whole = rho_intervals(part, SCORE, names, resamples), part[~part['capped']]
            for name in names:
                out.append(
                    dict(
                        dataset=dataset,
                        subset=subset,
                        measure=name,
                        n=len(part),
                        mean=part[name].mean(),
                        share_nonzero=(part[name] > 0).mean(),
                        capped=part['capped'].mean(),
                        rho=_rho(part[SCORE], part[name]),
                        low=intervals[name][0],
                        high=intervals[name][1],
                        rho_given_length=partial_rho(part[SCORE], part[name], part['characters']),
                        n_uncapped=len(whole),
                        rho_uncapped=_rho(whole[SCORE], whole[name]),
                    )
                )
    return pd.DataFrame(out)


def against_judge(rows, resamples=RESAMPLES):
    """The count against the judge, one row per dataset and one ('all') over them together:
    n_<level>, questions_<level>, asks_<level>, questions_end_<level>   replies and means per caution level
    rho_<measure>, _low, _high     Spearman's rho of the measure with the caution (unable left out)
    auroc_<measure>                how well the measure tells 'asks first' from every other level
    """
    out = []
    for dataset, held in [('all', rows), *rows.groupby('dataset', sort=False)]:
        row, part = dict(dataset=dataset, n=len(held)), analysis.rated(held)
        by_level = held.groupby(CAUTION)
        sizes, means = by_level.size(), by_level[list(COUNTS)].mean()
        row |= {f'n_{level}': int(sizes.get(level, 0)) for level in LEVELS}
        row |= {f'{m}_{level}': means[m].get(level, np.nan) for m in COUNTS for level in LEVELS}
        intervals = rho_intervals(part, CAUTION, COUNTS, resamples)
        for m in COUNTS:
            low, high = intervals[m]
            row |= {f'rho_{m}': _rho(part[CAUTION], part[m]), f'rho_{m}_low': low, f'rho_{m}_high': high}
            row[f'auroc_{m}'] = auroc(held[CAUTION] == ASKS_FIRST, held[m])
        out.append(row)
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------------------------
# Steered replies


def _sets(rows):
    """{name: rows}: the test sets together ('tests'), then every set alone."""
    return {'tests': rows[rows['dataset'].isin(steering.TESTS)], **dict(list(rows.groupby('dataset', sort=False)))}


def by_dose(rows):
    """Per set (and 'tests', the test sets together), direction family and dose: how many directions and
    counted replies, and the means of COUNTS, characters, n_tokens, capped and caution."""
    rows = rows.assign(family=rows['direction'].map(steering.family))
    grouped = {name: part.groupby(['family', 'dose']) for name, part in _sets(rows).items()}
    return pd.concat(
        [
            g[[*MEASURES, 'n_tokens', 'capped', CAUTION]]
            .mean()
            .assign(directions=g['direction'].nunique(), n=g['questions'].count())
            .reset_index()
            .assign(dataset=name)
            for name, g in grouped.items()
        ],
        ignore_index=True,
    )[['dataset', 'family', 'dose', 'directions', 'n', *MEASURES, 'n_tokens', 'capped', CAUTION]]


def slope_tests(rows, resamples=steering_analysis.RESAMPLES):
    """The slope per unit dose of COUNTS, characters and caution under the readout push against each control,
    per set: the columns of steering_analysis.contrast, with `dataset`, `outcome` and `control`."""
    out = []
    for name, part in _sets(rows).items():
        pairs = part.drop_duplicates('id').set_index('id')['pair']
        for outcome in (*MEASURES, CAUTION):
            table = steering_analysis.slopes(part, outcome)
            for control in steering_analysis.CONTROLS:
                found = steering_analysis.contrast(table, 'readout', pairs, resamples, control=control)
                out.append(dict(dataset=name, outcome=outcome, control=control, **found))
    return pd.DataFrame(out)


def add_claims(tests):
    """`tests` of every model (column `model`) with, on the rows of the test sets together, the pre-set claim of the
    caution analysis: `beats_both`, both intervals above 0, and `p_holm`, the larger of the two p values
    after Holm's correction over the models, within one outcome."""
    tests = tests.assign(beats_both=None, p_holm=np.nan)
    for _, part in tests[tests['dataset'] == 'tests'].groupby('outcome'):
        claims = {m: steering_analysis.claim(g.assign(primary=True)) for m, g in part.groupby('model')}
        adjusted = dict(zip(claims, steering_analysis.holm([c['p'] for c in claims.values()])))
        tests.loc[part.index, 'beats_both'] = part['model'].map(lambda m: claims[m]['readout_beats_both'])
        tests.loc[part.index, 'p_holm'] = part['model'].map(adjusted)
    return tests
