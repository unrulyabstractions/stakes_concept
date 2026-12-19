"""Figure of the CoT analysis: the mean stakes score along the CoT by stakes level, aligned at
the CoT's start, at its close and on its normalised position, and how well the score orders the
levels along it (cot.aligned, cot.signal_by_fraction)."""

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .style import BASELINE, FONT, GRID, INK_SECONDARY, MUTED, STAKES_COLORS, SURFACE, TEXT_SIZE, TICK_SIZE

LABEL_COLORS = {'low-stakes': STAKES_COLORS['very_low'], 'high-stakes': STAKES_COLORS['catastrophic']}
PANELS = (
    ('start', 'tokens after the CoT opens'),
    ('end', 'tokens before the CoT closes'),
    ('fraction', 'position in the CoT'),
)


def trajectory(aligned, signal, title=''):
    """Three panels of the mean score by level (aligned: {'start' | 'end' | 'fraction': frame}),
    then the Spearman rho of score against level along the CoT (signal)."""
    figure = make_subplots(
        rows=1, cols=4, horizontal_spacing=0.06, subplot_titles=[label for _, label in PANELS] + ['rho with level']
    )
    colors = STAKES_COLORS | LABEL_COLORS
    levels = [level for level in colors if any(level in set(f['level']) for f in aligned.values())]
    for column, (align, _) in enumerate(PANELS, start=1):
        frame = aligned[align]
        for level in levels:
            g = frame[frame['level'] == level].sort_values('x')
            figure.add_trace(
                go.Scatter(
                    x=g['x'],
                    y=g['mean'],
                    mode='lines',
                    name=level,
                    legendgroup=level,
                    showlegend=column == 1,
                    line=dict(color=colors[level], width=2),
                    error_y=dict(array=g['se'], visible=align == 'fraction', thickness=1),
                ),
                row=1,
                col=column,
            )
    s = signal.sort_values('x')
    figure.add_trace(
        go.Scatter(
            x=s['x'], y=s['rho'], mode='lines+markers', showlegend=False, line=dict(color=INK_SECONDARY, width=2)
        ),
        row=1,
        col=4,
    )
    figure.update_layout(
        title=title,
        width=1400,
        height=420,
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(family=FONT, size=TEXT_SIZE * 0.7, color=INK_SECONDARY),
        margin=dict(l=70, r=15, t=80, b=60),
    )
    figure.update_xaxes(
        showgrid=False, showline=True, linecolor=BASELINE, tickfont=dict(size=TICK_SIZE * 0.7, color=MUTED)
    )
    figure.update_xaxes(tickvals=[-1, 0, 0.5, 1], ticktext=['last', '0', '0.5', 'close'], row=1, col=4)
    figure.update_yaxes(
        showgrid=True,
        gridcolor=GRID,
        zeroline=False,
        showline=True,
        linecolor=BASELINE,
        tickfont=dict(size=TICK_SIZE * 0.7, color=MUTED),
    )
    return figure
