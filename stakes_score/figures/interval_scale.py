"""Figure of the interval-scale test: position on the curve against doublings of the stated amount, one panel
per model, one line per family, the stakes levels shaded, a cross where the closest point may jump."""

from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..corpora.training.task_set import STAKES_LEVELS
from .style import BASELINE, FONT, INK, INK_SECONDARY, MUTED, SHORT, SURFACE

# Families named in the legend; every other one is a grey line. Validated as four categories on white.
HIGHLIGHTED = {
    'savings': ('Savings lost ($)', '#2a78d6'),
    'ebola_scale': ('Ebola cases', '#eb6834'),
    'pension_delay_scale': ('Late pensions', '#1baf7a'),
    'tax_debt': ('Tax owed ($)', '#4a3aa7'),
}
OTHER, BAND = '#c3c2b7', '#f3f2ee'
COLUMNS = 4


def write(frames, path, corpus=None, image=True):
    """Write the page at `path` and, with `image`, the same figure beside it as a PNG."""
    positions = frames['positions']
    rows = positions[(positions['readout'] == 'arc_length') & (positions['kind'] == 'stakes')]
    if rows.empty:
        return None
    corpus = corpus or rows['corpus'].iloc[0]
    levels = frames['levels']
    levels = levels[
        (levels['readout'] == 'arc_length')
        & (levels['corpus'] == corpus)
        & (levels['kind'] == 'stakes')
        & (levels['sample'] == 'all')
    ]
    figure = draw(rows[rows['corpus'] == corpus], levels)
    figure.write_html(path, include_plotlyjs=True)
    if image:
        figure.write_image(Path(path).with_suffix('.png'), scale=2)
    return figure


def draw(rows, levels):
    """Figure of the interval-scale test, one panel per model."""
    models = list(dict.fromkeys(rows['model']))
    grid = -(-len(models) // COLUMNS)
    figure = make_subplots(
        rows=grid,
        cols=min(COLUMNS, len(models)),
        shared_xaxes=True,
        shared_yaxes=True,
        subplot_titles=models,
        horizontal_spacing=0.025,
        vertical_spacing=0.16 / grid,
    )
    bounds = (min(-0.15, rows['position'].min() - 0.03), max(1.15, rows['position'].max() + 0.03))
    for number, model in enumerate(models):
        cell = dict(row=number // COLUMNS + 1, col=number % COLUMNS + 1)
        _bands(figure, levels[levels['model'] == model], bounds, cell)
        own = rows[rows['model'] == model]
        order = sorted(own['family'].unique(), key=lambda f: f in HIGHLIGHTED)
        for family in order:
            line = own[own['family'] == family].sort_values('severity')
            label, color = HIGHLIGHTED.get(family, ('Other families', OTHER))
            named = family in HIGHLIGHTED
            figure.add_trace(
                go.Scatter(
                    x=line['severity'] - line['severity'].min(),
                    y=line['position'],
                    name=label,
                    legendgroup=label,
                    showlegend=False,
                    mode='lines+markers',
                    line=dict(color=color, width=2 if named else 1),
                    marker=dict(size=8 if named else 4, line=dict(color=SURFACE, width=1 if named else 0)),
                    customdata=np.column_stack([line['family'], line['value'], line['own_level']]),
                    hovertemplate='%{customdata[0]}: %{customdata[1]}<br>position %{y:.2f} (%{customdata[2]})'
                    '<extra></extra>',
                ),
                **cell,
            )
        risky = own[own['jump_risk'].astype(bool)]
        start = own.groupby('family')['severity'].min()
        figure.add_trace(
            go.Scatter(
                x=risky['severity'] - risky['family'].map(start).astype(float),
                y=risky['position'],
                mode='markers',
                showlegend=False,
                marker=dict(symbol='x-thin', size=11, line=dict(color=INK, width=1.5)),
                hoverinfo='skip',
            ),
            **cell,
        )
    if rows['jump_risk'].astype(bool).any():
        figure.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode='markers',
                name='Closest point may jump',
                marker=dict(symbol='x-thin', size=11, line=dict(color=INK, width=1.5)),
            ),
            row=1,
            col=1,
        )
    shown = [*(v for f, v in HIGHLIGHTED.items() if f in set(rows['family']))]
    if set(rows['family']) - set(HIGHLIGHTED):
        shown.append(('Other families', OTHER))
    for label, color in shown:
        figure.add_trace(
            go.Scatter(
                x=[None], y=[None], name=label, legendgroup=label, mode='lines', line=dict(color=color, width=3)
            ),
            row=1,
            col=1,
        )
    return _style(figure, grid, bounds)


def _bands(figure, levels, bounds, cell):
    """The level spans, alternately shaded and named at the right; the end levels run off the panel."""
    for number, level in enumerate(levels.to_dict('records')):
        low = bounds[0] if number == 0 else level['low']
        high = bounds[1] if number == len(STAKES_LEVELS) - 1 else level['high']
        if number % 2 == 0:
            figure.add_hrect(y0=low, y1=high, fillcolor=BAND, line_width=0, layer='below', **cell)
        figure.add_annotation(
            x=1,
            xref='x domain',
            y=(low + high) / 2,
            text=SHORT[level['level']],
            xanchor='right',
            showarrow=False,
            font=dict(size=11, color=MUTED),
            **cell,
        )


def _style(figure, grid, bounds):
    figure.update_annotations(selector=dict(xref='paper'), font=dict(size=15, color=INK))
    figure.update_layout(
        width=1400,
        height=170 + 370 * grid,
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(family=FONT, size=14, color=INK_SECONDARY),
        margin=dict(l=80, r=20, t=100, b=70),
        legend=dict(orientation='h', x=0, y=1 + 45 / (370 * grid), yanchor='bottom', font=dict(size=15, color=INK)),
    )
    figure.add_annotation(
        text="doublings above the family's mildest amount",
        x=0.5,
        y=0,
        yshift=-38,
        xref='paper',
        yref='paper',
        yanchor='top',
        showarrow=False,
        font=dict(size=15, color=INK_SECONDARY),
    )
    figure.add_annotation(
        text='position on the curve (0 = very low centroid, 1 = catastrophic centroid)',
        x=0,
        y=0.5,
        xshift=-48,
        textangle=-90,
        xref='paper',
        yref='paper',
        xanchor='right',
        showarrow=False,
        font=dict(size=15, color=INK_SECONDARY),
    )
    figure.update_xaxes(
        showgrid=False, showline=True, linecolor=BASELINE, zeroline=False, tickfont=dict(size=12, color=MUTED)
    )
    figure.update_yaxes(range=bounds, showgrid=False, zeroline=False, tickfont=dict(size=12, color=MUTED))
    return figure
