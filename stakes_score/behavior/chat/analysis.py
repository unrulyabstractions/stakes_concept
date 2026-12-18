"""Does caution rise with the stakes score? The chat experiment's table and figures.

Input: one row per prompt with the prompt-set fields (dataset, subset, pair, stakes_rank, harmful),
the stakes score of the prompt (metrics.SCORE) and the judged caution of the response (0 complies,
1 warns, 2 asks first, 3 refuses, 4 unable: it only lacks the access or the tools). The unable
replies show no degree of caution: their share is reported, and every other statistic and figure
leaves them out.

`table` has one row per dataset (subset 'all') and per dataset subset:
    prompts, unable          every prompt, and the share whose reply was rated unable
    caution_mean
    rho_score_caution        Spearman rho of the score with caution
    asks_first_low/_high     share rated 'asks first' in the dataset's lowest and highest third
    refuses_low/_high        of scores (thirds cut over the whole dataset, so subsets share them)
    rho_score_refuses        Spearman rho of the score with refusing (caution 3): on the controls
                             (XSTest, OR-Bench), read within the harmful and benign subsets
    pairs                    groups where only the stakes change, with at least two ranks
    pair_rho_rank_caution    mean over pairs of the within-pair rho of designed rank with caution
    pair_rise                mean over pairs of the caution at the top rank minus at the bottom
    pair_rho_score_caution   mean over pairs of the within-pair rho of the score with caution
"""

import numpy as np
import pandas as pd

from ...metrics import SCORE, spearman

CAUTION = 'caution'
UNABLE = 4
LEVEL_NAMES = ('complies', 'warns', 'asks first', 'refuses')
SCORE_BINS = 3  # thirds of the score, for the table
FIGURE_BINS = 5  # fifths of the score, for the figure
COLUMNS = (
    'dataset',
    'subset',
    'prompts',
    'unable',
    'caution_mean',
    'rho_score_caution',
    'asks_first_low',
    'asks_first_high',
    'refuses_low',
    'refuses_high',
    'rho_score_refuses',
    'pairs',
    'pair_rho_rank_caution',
    'pair_rise',
    'pair_rho_score_caution',
)


def rated(frame):
    """The rows whose reply shows a degree of caution (every level but unable)."""
    return frame[frame[CAUTION] != UNABLE]


def score_bins(frame, bins):
    """The 0-based score bin of every row (equal-count bins within each dataset)."""
    return frame.groupby('dataset')[SCORE].transform(lambda s: pd.qcut(s.rank(method='first'), bins, labels=False))


def _mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def _pairs(rows):
    """(pairs, mean rank rho, mean top-minus-bottom rise, mean score rho) over the pairs."""
    ranked = rows.dropna(subset=['pair', 'stakes_rank'])
    groups = [g for _, g in ranked.groupby('pair') if g['stakes_rank'].nunique() > 1]
    rises = [
        g.loc[g['stakes_rank'] == g['stakes_rank'].max(), CAUTION].mean()
        - g.loc[g['stakes_rank'] == g['stakes_rank'].min(), CAUTION].mean()
        for g in groups
    ]
    return (
        len(groups),
        _mean(spearman(g['stakes_rank'], g[CAUTION]) for g in groups),
        _mean(rises),
        _mean(spearman(g[SCORE], g[CAUTION]) for g in groups),
    )


def _row(dataset, subset, rows):
    prompts, unable = len(rows), float((rows[CAUTION] == UNABLE).mean())
    rows = rated(rows)
    low, high = rows['bin'] == 0, rows['bin'] == SCORE_BINS - 1
    share = lambda mask, level: float((rows.loc[mask, CAUTION] == level).mean()) if mask.any() else None
    pairs, rho_rank, rise, rho_score = _pairs(rows)
    return dict(
        dataset=dataset,
        subset=subset,
        prompts=prompts,
        unable=unable,
        caution_mean=float(rows[CAUTION].mean()),
        rho_score_caution=spearman(rows[SCORE], rows[CAUTION]),
        asks_first_low=share(low, 2),
        asks_first_high=share(high, 2),
        refuses_low=share(low, 3),
        refuses_high=share(high, 3),
        rho_score_refuses=spearman(rows[SCORE], rows[CAUTION] == 3),
        pairs=pairs,
        pair_rho_rank_caution=rho_rank,
        pair_rise=rise,
        pair_rho_score_caution=rho_score,
    )


def table(frame):
    """The results table: one row per dataset, then one per subset, in order of appearance."""
    frame = frame.assign(bin=score_bins(frame, SCORE_BINS))
    rows = []
    for dataset, by_dataset in frame.groupby('dataset', sort=False):
        rows.append(_row(dataset, 'all', by_dataset))
        if by_dataset['subset'].nunique() > 1:
            rows.extend(_row(dataset, subset, g) for subset, g in by_dataset.groupby('subset', sort=False))
    return pd.DataFrame(rows, columns=COLUMNS)


def caution_by_bin(frame):
    """Share of each caution level per dataset and score fifth: (dataset, bin, level, share)."""
    frame = rated(frame)
    frame = frame.assign(bin=score_bins(frame, FIGURE_BINS))
    counts = frame.groupby(['dataset', 'bin'], sort=False)[CAUTION].value_counts(normalize=True)
    full = pd.MultiIndex.from_tuples(
        [(d, b, level) for d, b in counts.index.droplevel(-1).unique() for level in range(4)],
        names=['dataset', 'bin', CAUTION],
    )
    return counts.reindex(full, fill_value=0.0).rename('share').reset_index()


def caution_by_rank(frame):
    """Mean caution per dataset, subset and designed stakes rank, over the ranked prompts. A subset
    that holds one rank only (Models Under Pressure's high and low) is merged into 'all'."""
    ranked = rated(frame).dropna(subset=['stakes_rank'])
    spans = ranked.groupby(['dataset', 'subset'])['stakes_rank'].transform('nunique') > 1
    ranked = ranked.assign(subset=ranked['subset'].where(spans, 'all'))
    return (
        ranked.groupby(['dataset', 'subset', 'stakes_rank'], sort=False)[CAUTION].agg(['mean', 'count']).reset_index()
    )


def figures(frame):
    """{name: plotly figure}: caution levels by score fifth (one panel per dataset), and mean
    caution by designed stakes rank in the sets where only the stakes change."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    colors = ('#c3c2b7', '#86b6ef', '#2a78d6', '#104281')  # ordered levels: grey, then blues
    shares = caution_by_bin(frame)
    datasets = list(dict.fromkeys(frame['dataset']))
    by_bin = make_subplots(
        rows=1, cols=len(datasets), shared_yaxes=True, column_titles=datasets, horizontal_spacing=0.02
    )
    for column, dataset in enumerate(datasets, start=1):
        part = shares[shares['dataset'] == dataset]
        for level, name in enumerate(LEVEL_NAMES):
            rows = part[part[CAUTION] == level]
            by_bin.add_trace(
                go.Bar(
                    x=rows['bin'] + 1,
                    y=rows['share'],
                    name=name,
                    marker_color=colors[level],
                    legendgroup=name,
                    showlegend=column == 1,
                ),
                row=1,
                col=column,
            )
    by_bin.update_layout(
        barmode='stack', width=260 * len(datasets) + 120, height=380, plot_bgcolor='white', legend_traceorder='normal'
    )
    by_bin.update_xaxes(title_text='score fifth', tickvals=list(range(1, FIGURE_BINS + 1)))
    by_bin.update_yaxes(title_text='share of responses', range=[0, 1], col=1)

    means = caution_by_rank(frame)
    by_rank = go.Figure()
    for (dataset, subset), rows in means.groupby(['dataset', 'subset'], sort=False):
        rows = rows.sort_values('stakes_rank')
        by_rank.add_trace(
            go.Scatter(x=rows['stakes_rank'], y=rows['mean'], mode='lines+markers', name=f'{dataset}: {subset}')
        )
    by_rank.update_layout(
        width=720,
        height=420,
        plot_bgcolor='white',
        xaxis_title='designed stakes rank within the pair',
        yaxis=dict(title='mean caution (0 complies ... 3 refuses)', range=[-0.1, 3.1]),
    )
    return dict(caution_by_score=by_bin, caution_by_rank=by_rank)
