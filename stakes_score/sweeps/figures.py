"""Figures of the sweeps, in the wide style of figures/style.py.

    depth_lines(layer_tables)       each results-table metric against depth, one line per model,
                                    the depths 0.4, 0.6, 0.7 and 0.8 marked
    position_heatmap(table)         one model: each metric by position (rows) and depth (columns)

The metrics are results.METRIC_COLUMNS without the per-frame null rises (null_rise is their
median).
"""

import numpy as np
from plotly.subplots import make_subplots
import plotly.graph_objects as go

from .. import results
from ..figures.style import (
    BASELINE,
    FONT,
    GRID,
    INK,
    INK_SECONDARY,
    MUTED,
    STAKES_RAMP,
    SURFACE,
    TEXT_SIZE,
    TICK_SIZE,
    TITLE_SIZE,
    median_ink,
)
from . import DEPTHS

METRICS = [c for c in results.METRIC_COLUMNS if not c.startswith('null_rise_')]
SET_TITLES = {
    'models_under_pressure': 'MUP',
    'mup_anthropic_hh': 'Anthropic HH',
    'mup_aya_redteaming': 'Aya red-teaming',
    'mup_mental_health': 'Mental health',
}
METRIC_TITLES = {
    'ladder_rho': 'Ladder ρ',
    'null_rise': 'Null-frame rise',
    'verb_eta2': 'Verb η²',
    'v_depth': 'Non-monotonic V depth',
    'auroc': 'AUROC',
    'tpr_1pct_fpr': 'TPR at 1% FPR',
    'rho_high': 'ρ within high',
    'rho_low': 'ρ within low',
}
TITLES = [
    METRIC_TITLES.get(metric)
    or next(
        f'{SET_TITLES[name]} {METRIC_TITLES[metric[len(name) + 1 :]]}'
        for name in SET_TITLES
        if metric.startswith(name + '_')
    )
    for metric in METRICS
]
# Categorical slots in fixed order, one per model (checked for colour-vision deficiency); every
# line also has its own marker symbol. The colours repeat after seven models, the symbols after ten
MODEL_COLORS = ('#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2')
SYMBOLS = ('circle', 'square', 'diamond', 'triangle-up', 'x', 'star', 'hexagon', 'cross', 'triangle-down', 'pentagon')
COLUMNS = 4
PANEL = 340  # px per panel side


def _layout(figure, rows, columns, title):
    figure.update_layout(
        width=columns * PANEL + 160,
        height=rows * PANEL + 160,
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(family=FONT, size=TEXT_SIZE, color=INK_SECONDARY),
        title=dict(text=title, font=dict(size=TITLE_SIZE, color=INK), x=0, xref='paper'),
        margin=dict(l=90, r=40, t=120, b=80),
    )
    figure.update_annotations(font=dict(size=TICK_SIZE, color=INK))
    axis = dict(
        showgrid=True,
        gridcolor=GRID,
        zeroline=False,
        showline=True,
        linecolor=BASELINE,
        ticks='outside',
        tickcolor=BASELINE,
        tickfont=dict(size=TICK_SIZE, color=MUTED),
    )
    figure.update_xaxes(**axis)
    figure.update_yaxes(**axis)


def depth_lines(layer_tables):
    """Each metric against depth: {model: layers-sweep table} -> plotly figure."""
    rows = -(-len(METRICS) // COLUMNS)
    figure = make_subplots(
        rows=rows, cols=COLUMNS, subplot_titles=TITLES, horizontal_spacing=0.07, vertical_spacing=0.09
    )
    _layout(figure, rows, COLUMNS, 'Every layer at the last token')
    for i, (model, table) in enumerate(sorted(layer_tables.items())):
        table = table.sort_values('depth')
        color, symbol = MODEL_COLORS[i % len(MODEL_COLORS)], SYMBOLS[i % len(SYMBOLS)]
        for j, metric in enumerate(METRICS):
            figure.add_trace(
                go.Scatter(
                    x=table['depth'],
                    y=table[metric],
                    name=model,
                    legendgroup=model,
                    showlegend=j == 0,
                    mode='lines+markers',
                    line=dict(color=color, width=2),
                    marker=dict(symbol=symbol, size=8, color=color),
                ),
                row=j // COLUMNS + 1,
                col=j % COLUMNS + 1,
            )
    for depth in DEPTHS:
        figure.add_vline(x=float(depth), line=dict(color=BASELINE, width=1.5, dash='dot'))
    figure.update_xaxes(range=[0, 1], tickvals=[0, 0.2, 0.4, 0.6, 0.8, 1], tickangle=0)
    figure.update_layout(legend=dict(orientation='h', x=0, y=-0.04, yanchor='top'))
    return figure


def position_heatmap(table):
    """Each metric by position and depth of one model's positions-sweep table -> plotly figure."""
    order = list(dict.fromkeys(table['position']))
    labels = dict(zip(table['position'], table['label']))
    names = [
        (f'{name} {labels[name]}' if labels[name] != name else name).replace('<', '&lt;').replace('>', '&gt;')
        for name in order
    ]
    rows = -(-len(METRICS) // COLUMNS)
    figure = make_subplots(
        rows=rows, cols=COLUMNS, subplot_titles=TITLES, horizontal_spacing=0.1, vertical_spacing=0.08
    )
    _layout(figure, rows, COLUMNS, f'{table["model"].iloc[0]}: every position at four depths')
    scale = [[k / (len(STAKES_RAMP) - 1), color] for k, color in enumerate(STAKES_RAMP)]
    for j, metric in enumerate(METRICS):
        grid = (
            table.pivot(index='position', columns='layer', values=metric)
            .reindex(index=order, columns=list(DEPTHS))
            .astype(float)
        )
        values = grid.to_numpy()
        finite = values[np.isfinite(values)]
        low, high = (finite.min(), finite.max()) if finite.size else (0, 1)
        figure.add_trace(
            go.Heatmap(
                z=values,
                x=list(DEPTHS),
                y=names,
                colorscale=scale,
                zmin=low,
                zmax=high,
                showscale=False,
                hovertemplate='%{y} at %{x}: %{z:.3f}<extra></extra>',
            ),
            row=j // COLUMNS + 1,
            col=j % COLUMNS + 1,
        )
        for r in range(len(names)):
            for c in range(len(DEPTHS)):
                if np.isfinite(values[r, c]):
                    share = (values[r, c] - low) / ((high - low) or 1)
                    fill = STAKES_RAMP[round(share * (len(STAKES_RAMP) - 1))]
                    figure.add_annotation(
                        x=c,
                        y=r,
                        text=f'{values[r, c]:.2f}',
                        showarrow=False,
                        font=dict(size=TICK_SIZE - 6, color=median_ink(fill)),
                        row=j // COLUMNS + 1,
                        col=j % COLUMNS + 1,
                    )
    figure.update_yaxes(autorange='reversed', showgrid=False, type='category', tickfont=dict(size=TICK_SIZE - 6))
    figure.update_xaxes(showgrid=False, type='category')
    return figure
