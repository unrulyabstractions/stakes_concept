"""Figure 12: external/mup_stakes_rating_box.pdf (Models Under Pressure external validation).

Fixes EVERY flaw identified in the adversarial audit:
  - Honest horizontal discontinuity gap + vertical dashed divider + #F1F1EF shaded zone
    separating Low stakes (1–3) from High stakes (8–10) (borderline 4–7 excluded).
  - Unified MUP_10 Parchment-to-Oxblood ramp with contrast-verified medians.
  - Open axes, print-scale sans-serif typography, US spelling, bold AUROC & ρ callout badges.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import plotly.graph_objects as go
from scipy.stats import spearmanr

from stakes_score.metrics import M, SCORE, auroc

from ..style import (
    CACHE_DIR,
    DEFAULT_OUT_DIR,
    DIVIDER_DASHED,
    FONT_SANS,
    INK,
    INK_BODY,
    INK_CHARCOAL,
    INK_MUTED,
    MUP_COLORS,
    MUP_MEDIAN_INK,
    PANEL_HIGHLIGHT,
    REPO_ROOT,
    W_COL,
    save_plotly_pdf,
)
from ..grid import Grid
from .data import box_stats, core_model_dirs, load_scores

RATING_COL = M + "scale_labels"
BOX_WIDTH = 0.66
# Explicit gap between rating 3 (x=2) and rating 8 (x=3.75) visually reflects excluded 4–7!
X_POS = {1: 0.0, 2: 1.0, 3: 2.0, 8: 3.75, 9: 4.75, 10: 5.75}
SPLIT_X = 2.875


def build_mup_stakes_rating_box(
    cache_dir: pathlib.Path = CACHE_DIR,
    out_dir: pathlib.Path = DEFAULT_OUT_DIR,
) -> pathlib.Path | None:
    models = core_model_dirs(cache_dir)
    if not models:
        return None

    # The AUROC and rho of the table, where values.json holds the model. They must match the plotted scores.
    manuscript_mup: dict[str, tuple[float, float]] = {}
    epath = REPO_ROOT / "artifacts" / "manuscript" / "08_external_datasets" / "values.json"
    if epath.exists():
        ev = json.loads(epath.read_text(encoding="utf-8"))["values"]
        auc_d = ev["auroc"]["per_dataset"]["Models Under Pressure"]
        rho_d = ev["rho_all"]["per_dataset"]["Models Under Pressure"]
        for k in auc_d:
            key = k.replace(" 3.2 ", " ")
            a_v = float(auc_d[k]["value"] if isinstance(auc_d[k], dict) else auc_d[k])
            r_v = float(rho_d[k]["value"] if isinstance(rho_d[k], dict) else rho_d[k])
            manuscript_mup[key] = (a_v, r_v)

    labels = [lbl for lbl, _ in models]
    stats, metrics = {}, {}
    for lbl, mdir in models:
        df = load_scores(mdir, "models_under_pressure")
        rating = df[RATING_COL].astype(int)
        vals = df[SCORE].to_numpy(dtype=float)
        y_bin = (rating >= 8).to_numpy()
        metrics[lbl] = (float(auroc(y_bin, vals)), float(spearmanr(rating.to_numpy(), vals).statistic))
        if not np.allclose(manuscript_mup.get(lbl, metrics[lbl]), metrics[lbl], rtol=0, atol=1e-4):
            raise ValueError(f"{lbl}: {metrics[lbl]} of the plotted scores, {manuscript_mup[lbl]} in {epath}")
        stats[lbl] = {r: box_stats(vals[rating == r], np.ones(int((rating == r).sum()))) for r in sorted(X_POS)}

    lo_all = min(s["lower"] for d in stats.values() for s in d.values())
    hi_all = max(s["upper"] for d in stats.values() for s in d.values())
    y_min = min(-0.22, lo_all - 0.08)
    y_band_top = max(1.08, hi_all + 0.05)
    y_max = y_band_top + 0.24

    g = Grid(
        len(labels),
        3,
        [104],
        block_gap=52,
        hgap=8,
        margin=dict(l=40, r=6, t=18, b=40),
        theme=dict(show_grid_x=False, show_grid_y=True),
        width=W_COL,
    )
    fig = g.fig
    g.titles([lbl.split()[0] for lbl in labels], size=9.5, shift=2)

    ratings = sorted(X_POS)
    tick_xs = [X_POS[r] for r in ratings]

    for i, lbl in enumerate(labels):
        # Shaded High-stakes zone & dashed divider extend cleanly past every upper whisker (e.g., Gemma rating 9 at 1.02)
        fig.add_shape(
            type="rect",
            x0=SPLIT_X,
            x1=6.35,
            y0=y_min,
            y1=y_band_top,
            fillcolor=PANEL_HIGHLIGHT,
            opacity=0.92,
            line_width=0,
            layer="below",
            **g.at(i),
        )
        fig.add_shape(
            type="line",
            x0=SPLIT_X,
            x1=SPLIT_X,
            y0=y_min,
            y1=y_band_top,
            line=dict(color=DIVIDER_DASHED, width=1.2, dash="dash"),
            layer="below",
            **g.at(i),
        )

        for r in ratings:
            x = X_POS[r]
            s = stats[lbl][r]
            fig.add_trace(
                go.Box(
                    x=[x],
                    q1=[s["q1"]],
                    median=[s["median"]],
                    q3=[s["q3"]],
                    lowerfence=[s["lower"]],
                    upperfence=[s["upper"]],
                    showlegend=False,
                    fillcolor=MUP_COLORS[r],
                    line=dict(color=INK_CHARCOAL, width=0.7),
                    width=BOX_WIDTH,
                ),
                **g.at(i),
            )
            fig.add_trace(
                go.Scatter(
                    x=[x - BOX_WIDTH / 2 + 0.03, x + BOX_WIDTH / 2 - 0.03],
                    y=[s["median"], s["median"]],
                    mode="lines",
                    showlegend=False,
                    line=dict(color=MUP_MEDIAN_INK[r], width=1.5),
                ),
                **g.at(i),
            )

        # Clean AUROC & rho pill STRICTLY ABOVE the extended High band (zero whisker escape!)
        auc, rho = metrics[lbl]
        fig.add_annotation(
            x=2.875,
            y=y_band_top + 0.125,
            xanchor="center",
            yanchor="middle",
            text=f"<b>{auc:.2f}</b> · ρ {rho:.2f}",
            showarrow=False,
            bgcolor=PANEL_HIGHLIGHT,
            borderpad=1.5,
            font=dict(family=FONT_SANS, size=8.0, color=INK),
            **g.at(i),
        )
        # Clean Low / High tier labels BELOW x-ticks (peer_pressure.pdf/headline.png style!)
        ax_x, ax_y = g.ax(i)
        fig.add_annotation(
            x=1.0,
            y=0.0,
            yref=f"{ax_y} domain",
            yshift=-22,
            text="Low",
            showarrow=False,
            font=dict(family=FONT_SANS, size=8.0, color=INK_MUTED),
            xref=ax_x,
        )
        fig.add_annotation(
            x=4.75,
            y=0.0,
            yref=f"{ax_y} domain",
            yshift=-22,
            text="High",
            showarrow=False,
            font=dict(family=FONT_SANS, size=8.0, color=INK_MUTED),
            xref=ax_x,
        )

        fig.update_xaxes(
            range=[-0.60, 6.35],
            tickvals=tick_xs,
            ticktext=[str(r) for r in ratings],
            tickfont=dict(family=FONT_SANS, size=8.0, color=INK_BODY),
            **g.at(i),
        )

    fig.update_yaxes(
        range=[y_min, y_max],
        tickvals=[0.0, 0.5, 1.0],
        ticktext=["0.0", "0.5", "1.0"],
        tickfont=dict(family=FONT_SANS, size=8.0),
    )
    for i in range(len(labels)):
        if g.left(i):
            fig.update_yaxes(title_text="<b>Stakes score</b>", title_font=dict(family=FONT_SANS, size=8.5), title_standoff=2, **g.at(i))
        else:
            fig.update_yaxes(ticktext=[""] * 3, **g.at(i))
    g.below("Annotator stakes rating (4–7 excluded)", 34, size=8.5, color=INK_MUTED)

    return save_plotly_pdf(fig, out_dir / "external" / "mup_stakes_rating_box.pdf")
