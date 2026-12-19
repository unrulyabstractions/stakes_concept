"""Lay out one panel (or one column of panels) per model in rows of `nc` models, sized in pixels."""

from __future__ import annotations
import math
from plotly.subplots import make_subplots
from .style import FONT_SANS, INK, W_FULL, apply_plotly_theme


class Grid:
    """row_h: heights of the panels stacked for one model; gaps: gaps between them (len(row_h)-1);
    block_gap: gap between two rows of models; hgap: gap between columns; margin: l, r, t, b; width: canvas
    width (W_FULL for a page-wide figure, W_COL for a column figure). All in px."""

    def __init__(self, n, nc, row_h, gaps=(), block_gap=60, hgap=22, margin=None, theme=None, width=W_FULL):
        self.n, self.nc, self.nr = n, nc, len(row_h)
        self.nb = math.ceil(n / nc)
        self.m = margin
        self.pw = width - margin['l'] - margin['r']
        block = sum(row_h) + sum(gaps)
        self.ph = self.nb * block + (self.nb - 1) * block_gap
        self.h = self.ph + margin['t'] + margin['b']
        specs = [[{} if (b * nc + c) < n else None for c in range(nc)] for b in range(self.nb) for _ in range(self.nr)]
        self.fig = make_subplots(rows=self.nb * self.nr, cols=nc, specs=specs)
        apply_plotly_theme(self.fig, width=width, height=self.h, margin=margin, **(theme or {}))
        cw = (self.pw - (nc - 1) * hgap) / nc
        self.cw = cw
        for i in range(n):
            b, c = divmod(i, nc)
            top = b * (block + block_gap)
            for r in range(self.nr):
                y1 = top + sum(row_h[:r]) + sum(gaps[:r])
                sp = self.fig.get_subplot(b * self.nr + r + 1, c + 1)
                sp.yaxis.domain = [1 - (y1 + row_h[r]) / self.ph, 1 - y1 / self.ph]
                sp.xaxis.domain = [c * (cw + hgap) / self.pw, (c * (cw + hgap) + cw) / self.pw]
        self.block, self.block_gap, self.hgap = block, block_gap, hgap

    def at(self, i, r=0):
        """Subplot of model i, panel r."""
        b, c = divmod(i, self.nc)
        return dict(row=b * self.nr + r + 1, col=c + 1)

    def left(self, i):
        return i % self.nc == 0

    def ax(self, i, r=0):
        p = self.at(i, r)
        sp = self.fig.get_subplot(p['row'], p['col'])
        return sp.yaxis.anchor, sp.xaxis.anchor  # names of this panel's x and y axes

    def titles(self, labels, size=12.2, shift=6):
        for i, lbl in enumerate(labels):
            x, y = self.ax(i)
            self.fig.add_annotation(
                xref=f'{x} domain',
                yref=f'{y} domain',
                x=0.5,
                y=1,
                yshift=shift,
                xanchor='center',
                yanchor='bottom',
                text=lbl if lbl.startswith('<b>') else f'<b>{lbl}</b>',
                showarrow=False,
                font=dict(family=FONT_SANS, size=size, color=INK),
            )

    def below(self, text, px, **font):
        """Centered line of text whose middle is `px` below the last row of panels."""
        self.fig.add_annotation(
            xref='paper',
            yref='paper',
            x=0.5,
            y=0,
            yshift=-px,
            yanchor='middle',
            text=text,
            showarrow=False,
            font=dict(family=FONT_SANS, **font),
        )

    def legend(self, px, **kw):
        """Legend whose bottom is `px` above the first row of panels."""
        font = dict(family=FONT_SANS, **kw.pop('font'))
        self.fig.update_layout(
            legend=dict(orientation='h', x=0.5, xanchor='center', y=1 + px / self.ph, yanchor='bottom', font=font, **kw)
        )

    def slot(self, i):
        """Paper-coordinate box (x0, x1, y0, y1) of grid slot i, whether or not a model fills it."""
        b, c = divmod(i, self.nc)
        top = b * (self.block + self.block_gap)
        x0 = c * (self.cw + self.hgap) / self.pw
        return x0, x0 + self.cw / self.pw, 1 - (top + self.block) / self.ph, 1 - top / self.ph

    def legend_in_slot(self, i, dx=8, **kw):
        """Vertical legend in the empty grid slot i, `dx` px in from its left edge, centred vertically."""
        x0, _, y0, y1 = self.slot(i)
        font = dict(family=FONT_SANS, **kw.pop('font'))
        self.fig.update_layout(
            legend=dict(
                orientation='v',
                x=x0 + dx / self.pw,
                xanchor='left',
                y=0.5 * (y0 + y1),
                yanchor='middle',
                font=font,
                **kw,
            )
        )
