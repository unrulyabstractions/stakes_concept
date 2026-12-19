"""Figures of Step 0: the score against a conversation's token count, and along its user turns.
One row per set, one column per model, high- and low-stakes conversations in each panel."""

import textwrap

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .style import BASELINE, FONT, GRID, INK, INK_SECONDARY, MUTED, SURFACE

COLORS = {'high': '#eb6834', 'low': '#2a78d6'}  # a validated pair: the labels are two categories
SETS = {'anthropic_hh': 'Anthropic HH', 'toolace': 'ToolACE', 'mt_samples': 'MT Samples', 'mts_dialog': 'MTS Dialog'}
PANEL_WIDTH, PANEL_HEIGHT = 150, 170
TITLE_WIDTH = 18  # characters of a model name on one line, so neighbouring titles stay apart
MIN_CONVERSATIONS = 5  # a turn's mean needs this many


def length(per_model, reading):
    """Each conversation's score under `reading` against its token count (log axis), with the
    least-squares line of the score on log(tokens) per label. per_model: {label: the frame of
    multi_turn_analysis.run}, whose single-turn HH conversations (group 'anchor') are left out."""
    frames = {model: f[f['group'] != 'anchor'] for model, f in per_model.items()}
    names = [name for name in SETS if any((f['set'] == name).any() for f in frames.values())]
    figure = _grid(names, list(frames))
    for column, frame in enumerate(frames.values(), start=1):
        for row, name in enumerate(names, start=1):
            for label, color in COLORS.items():
                own = frame[(frame['set'] == name) & (frame['high_stakes'] == (label == 'high'))]
                if own.empty:
                    continue
                x, y = own['n_tokens'].to_numpy(float), own[reading].to_numpy(float)
                figure.add_trace(
                    go.Scatter(
                        x=x,
                        y=y,
                        mode='markers',
                        showlegend=False,
                        name=label,
                        text=own['id'],
                        marker=dict(color=color, size=3, opacity=0.25),
                        hovertemplate='%{text}<br>%{x} tokens, score %{y:.2f}',
                    ),
                    row=row,
                    col=column,
                )
                if len(np.unique(x)) > 1:
                    slope, start = np.polyfit(np.log(x), y, 1)
                    ends = np.quantile(x, [0.02, 0.98])
                    _line(figure, row, column, label, x=ends, y=start + slope * np.log(ends))
    figure.update_xaxes(type='log', tickvals=[10, 100, 1000], ticktext=['10', '100', '1k'])
    return _style(figure, 'tokens in the conversation (log scale)', names)


def turns(trajectory, models):
    """The mean score after each user turn by label, with its 95% interval, over the conversations
    that reach that turn. trajectory: trajectory.csv; models: {model: label}."""
    frame = trajectory[trajectory['n'] >= MIN_CONVERSATIONS]
    names = [name for name in SETS if (frame['set'] == name).any()]
    figure = _grid(names, list(models.values()))
    for column, model in enumerate(models, start=1):
        for row, name in enumerate(names, start=1):
            for label, color in COLORS.items():
                own = frame[(frame['model'] == model) & (frame['set'] == name) & (frame['label'] == label)].sort_values(
                    'turn'
                )
                _line(
                    figure,
                    row,
                    column,
                    label,
                    x=own['turn'],
                    y=own['mean'],
                    mode='lines+markers',
                    marker=dict(size=5, color=color),
                    customdata=own['n'],
                    error_y=dict(array=own['upper'] - own['mean'], thickness=1, width=0, color=color),
                    hovertemplate='turn %{x}: %{y:.2f}, %{customdata} conversations',
                )
    figure.update_xaxes(dtick=2, tick0=1)
    return _style(figure, 'user turn', names)


def _grid(names, models):
    figure = make_subplots(
        rows=len(names),
        cols=len(models),
        shared_yaxes=True,
        shared_xaxes=True,
        column_titles=['<br>'.join(textwrap.wrap(m, TITLE_WIDTH)) for m in models],
        row_titles=[SETS[name] for name in names],
        horizontal_spacing=0.08 / len(models),
        vertical_spacing=0.12 / len(names),
    )
    return figure.update_layout(width=110 + PANEL_WIDTH * len(models), height=150 + PANEL_HEIGHT * len(names))


def _line(figure, row, column, label, **style):
    figure.add_trace(
        go.Scatter(
            **(dict(mode='lines', line=dict(color=COLORS[label], width=2), name=label, showlegend=False) | style)
        ),
        row=row,
        col=column,
    )


def _style(figure, x_title, names):
    for label, color in COLORS.items():
        figure.add_trace(
            go.Scatter(x=[None], y=[None], mode='lines', name=f'{label}-stakes', line=dict(color=color, width=3)),
            row=1,
            col=1,
        )
    figure.update_annotations(font=dict(size=14, color=INK))
    figure.add_annotation(
        text=x_title,
        x=0.5,
        y=0,
        yshift=-30,
        yanchor='top',
        xref='paper',
        yref='paper',
        showarrow=False,
        font=dict(size=14, color=INK_SECONDARY),
    )
    figure.add_annotation(
        text='stakes score',
        x=0,
        y=0.5,
        xshift=-40,
        textangle=-90,
        xref='paper',
        yref='paper',
        xanchor='right',
        showarrow=False,
        font=dict(size=14, color=INK_SECONDARY),
    )
    figure.update_layout(
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(family=FONT, size=13, color=INK_SECONDARY),
        margin=dict(l=70, r=40, t=90, b=60),
        legend=dict(
            orientation='h', x=0, y=1, yanchor='bottom', yref='paper', xanchor='left', font=dict(size=14, color=INK)
        ),
    )
    figure.update_layout(legend_y=1 + 50 / (figure.layout.height - 150))
    figure.update_xaxes(
        matches='x', showgrid=False, showline=True, linecolor=BASELINE, tickfont=dict(size=12, color=MUTED)
    )
    figure.update_yaxes(matches='y', showgrid=True, gridcolor=GRID, zeroline=False, tickfont=dict(size=12, color=MUTED))
    return figure
