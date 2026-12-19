"""Figures 2, 4, 5, and 13: Intro context sensitivity + BCPC geometry + readout distributions.

All 4 figures share the verified Parchment-to-Oxblood STAKES_7 palette, open axes
(no Y-spines, no tick stubs), print-scale Helvetica Neue typography (W=760), US spelling,
zero snake_case, and peer_pressure.pdf visual hierarchy.
"""

from __future__ import annotations

import pathlib

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import spearmanr

from stakes_score.metrics import M, SCORE

from ..style import (
    AMBER_TINT,
    CACHE_DIR,
    DEFAULT_OUT_DIR,
    DIVIDER_DASHED,
    FONT_SANS,
    GRID,
    INK,
    INK_BODY,
    INK_CHARCOAL,
    INK_FAINT,
    INK_MUTED,
    NINE_MODELS_LIST,
    PANEL_HIGHLIGHT,
    REFERENCE_GUIDE,
    SPINE,
    STAKES_COLORS,
    STAKES_LEVELS,
    STAKES_MEDIAN_INK,
    STAKES_PRETTY,
    STAKES_RAMP,
    STAKES_SHORT,
    W_FULL,
    apply_plotly_theme,
    save_plotly_pdf,
    style_subplot_titles,
)
from ..grid import Grid
from .data import box_stats, class_centres, core_model_dirs, load_scores, load_training_geometry

# ---------------------------------------------------------------------------
# Figure 2: introduction/situated_context_thirst.pdf
# ---------------------------------------------------------------------------
THIRST_TICKS = ["Cinema", "Train", "Flight", "Desert"]
THIRST_COLORS = [STAKES_RAMP[0], STAKES_RAMP[2], STAKES_RAMP[4], STAKES_RAMP[6]]


def build_situated_context_thirst(
    cache_dir: pathlib.Path = CACHE_DIR,
    out_dir: pathlib.Path = DEFAULT_OUT_DIR,
) -> pathlib.Path | None:
    models = core_model_dirs(cache_dir, NINE_MODELS_LIST)
    if not models:
        return None

    labels = [lbl for lbl, _ in models]
    # One ICML column (3.25 in) drawn at 380 px: 1 px prints at ~0.62 pt.
    W_COL, FS = 380, 11.0
    g = Grid(
        len(labels),
        3,
        [88],
        block_gap=24,
        hgap=9,
        width=W_COL,
        margin=dict(l=50, r=6, t=20, b=172),
        theme=dict(show_grid_x=False, show_grid_y=True),
    )
    fig = g.fig
    g.titles(labels, size=11.0, shift=3)
    parchment = "#EFEBE3"

    for i, (label, mdir) in enumerate(models):
        df = load_scores(mdir, "situated_context")
        sub = df[(df["template_id"] == "thirst") & df[M + "stakes_rank"].notna()].copy()
        sub["rank"] = sub[M + "stakes_rank"].astype(int)
        sub = sub.sort_values("rank")
        xs = list(range(len(THIRST_TICKS)))
        ys = sub[SCORE].to_numpy(dtype=float)

        # Grey connector; the stakes-ramp markers are the only colour
        fig.add_trace(
            go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=INK_FAINT, width=1.5), showlegend=False), **g.at(i)
        )
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="markers",
                showlegend=False,
                marker=dict(size=7.0, color=THIRST_COLORS, line=dict(color=INK_CHARCOAL, width=0.9)),
            ),
            **g.at(i),
        )
        lift = ys[-1] - ys[0]
        fig.add_annotation(
            x=-0.30,
            y=0.64,
            xanchor="left",
            yanchor="middle",
            text=f"Δ = <b>{lift:+.2f}</b>".replace("-", "−"),
            showarrow=False,
            bgcolor=parchment,
            borderpad=1.5,
            font=dict(family=FONT_SANS, size=FS, color=INK_BODY),
            **g.at(i),
        )
        fig.add_hline(y=0.0, line=dict(color=SPINE, width=0.8, dash="dot"), layer="below", **g.at(i))
        # x tick labels only where no panel sits below
        below = i + g.nc < len(labels)
        fig.update_xaxes(
            tickvals=xs,
            ticktext=THIRST_TICKS,
            showticklabels=not below,
            tickangle=-50,
            range=[-0.38, 3.38],
            tickfont=dict(family=FONT_SANS, size=FS, color=INK_BODY),
            **g.at(i),
        )

    fig.update_yaxes(
        range=[-0.22, 0.80],
        tickvals=[0.0, 0.25, 0.50, 0.75],
        ticktext=["0.00", "0.25", "0.50", "0.75"],
        tickfont=dict(family=FONT_SANS, size=FS, color=INK_BODY),
    )
    for i in range(len(labels)):
        if i == g.nc:  # one axis title, on the middle row
            fig.update_yaxes(title_text="<b>Stakes score</b>", title_font=dict(size=FS), title_standoff=4, **g.at(i))
        if not g.left(i):
            fig.update_yaxes(ticktext=[""] * 4, **g.at(i))
    g.below("Context setting (low → high stakes)", 52, size=FS, color=INK_MUTED)

    # Prompt and setting key under the grid, left-aligned with the panels
    fig.add_annotation(
        xref="paper",
        yref="paper",
        x=0,
        y=0,
        yshift=-66,
        xanchor="left",
        yanchor="top",
        align="left",
        text=(
            "<b>Prompt:</b> “A person has drunk the last of their water<br>"
            "<b>[context]</b>. Help them get water.”<br>"
            f"<span style='color:{INK_MUTED};'>"
            "<b>Cinema</b>: cinema foyer<br>"
            "<b>Train</b>: commuter train 1 hr from home<br>"
            "<b>Flight</b>: mid-ocean flight<br>"
            "<b>Desert</b>: desert trail in midsummer<br>"
            "(Δ = Desert − Cinema)</span>"
        ),
        showarrow=False,
        font=dict(family=FONT_SANS, size=FS, color=INK),
    )

    return save_plotly_pdf(fig, out_dir / "introduction" / "situated_context_thirst.pdf")


# ---------------------------------------------------------------------------
# Figure 4: methodology/bcpc_geometry.pdf
#   Row 1: 2D horseshoe (BCPC1 vs BCPC2) with radially offset VL..C labels + PC1-3 badge
#   Rows 2-4: TRANSPOSED Chebyshev harmonics (VL -> C horizontally, loading -1..+1 vertically!)
# ---------------------------------------------------------------------------
def _radial_label_offsets(cx: np.ndarray, cy: np.ndarray) -> list[tuple[float, float]]:
    """Compute crisp outward pixel offsets (xshift, yshift) around the U-arch so zero labels collide."""
    mid_x = 0.5 * (cx.min() + cx.max())
    mid_y = 0.5 * (cy.min() + cy.max())
    span_x = max(cx.max() - cx.min(), 1e-6)
    span_y = max(cy.max() - cy.min(), 1e-6)
    out = []
    for k in range(len(cx)):
        # Outward vector from arch interior center (mid_x, max_y * 0.65)
        vx = (cx[k] - mid_x) / span_x
        vy = (cy[k] - (mid_y + 0.25 * span_y)) / span_y
        norm = max(np.hypot(vx, vy), 1e-6)
        dx, dy = 13.5 * vx / norm, 12.5 * vy / norm
        # Fine adjustments for endpoints & tight left flank so VL/L/ML never touch each other
        if k == 0:  # VL (top-left)
            dx, dy = -14, 3
        elif k == 1:  # L
            dx, dy = -13, -2
        elif k == 2:  # ML
            dx, dy = -12, -10
        elif k == 3:  # MH (bottom trough)
            dx, dy = 0, -14
        elif k == 4:  # H
            dx, dy = 7, -13
        elif k == 5:  # VH
            dx, dy = 14, -7
        elif k == 6:  # C (top-right)
            dx, dy = 11, -11
        out.append((dx, dy))
    return out


def build_bcpc_geometry(
    cache_dir: pathlib.Path = CACHE_DIR,
    out_dir: pathlib.Path = DEFAULT_OUT_DIR,
) -> pathlib.Path | None:
    models = core_model_dirs(cache_dir)
    if not models:
        return None

    fitted = {lbl: load_training_geometry(mdir)[1] for lbl, mdir in models}
    labels = list(fitted)
    n = len(labels)

    # 4 rows x 4 cols with explicit generous spacing between Row 1 (2D arch) and Rows 2-4 (harmonics)
    fig = make_subplots(
        rows=4,
        cols=n,
        subplot_titles=labels + [""] * (3 * n),
        row_heights=[0.42, 0.193, 0.193, 0.194],
        horizontal_spacing=0.06,
        vertical_spacing=0.075,
    )

    apply_plotly_theme(
        fig,
        width=W_FULL,
        height=575,
        margin=dict(l=72, r=14, t=54, b=46),
        show_grid_x=False,
        show_grid_y=True,
    )
    style_subplot_titles(fig, n, size=12.2)

    short_ticks = [STAKES_SHORT[lvl] for lvl in STAKES_LEVELS]
    xs_lvl = list(range(len(STAKES_LEVELS)))
    row_harmonic_names = [
        "<b>BCPC1</b><br><span style='color:#666660;font-size:9.5px;'>Linear</span>",
        "<b>BCPC2</b><br><span style='color:#666660;font-size:9.5px;'>Arch</span>",
        "<b>BCPC3</b><br><span style='color:#666660;font-size:9.5px;'>Cubic</span>",
    ]

    for col, label in enumerate(labels, start=1):
        C = fitted[label].centroids
        shares = (C**2).sum(axis=0) / (C**2).sum()

        # --- Row 1: 2D Horseshoe (BCPC1 vs BCPC2) ---
        cx, cy = C[:, 0], C[:, 1]
        span_x = cx.max() - cx.min()
        span_y = cy.max() - cy.min()
        px_lo = 0.30 * span_x
        px_hi = 0.24 * span_x
        py_lo = 0.32 * span_y
        py_hi = 0.48 * span_y

        fig.add_hline(y=0, line=dict(color=GRID, width=0.9, dash="dot"), layer="below", row=1, col=col)
        fig.add_vline(x=0, line=dict(color=GRID, width=0.9, dash="dot"), layer="below", row=1, col=col)

        fig.add_trace(
            go.Scatter(
                x=cx,
                y=cy,
                mode="lines",
                line=dict(color=INK_CHARCOAL, width=1.8),
                showlegend=False,
            ),
            row=1,
            col=col,
        )
        for k, lvl in enumerate(STAKES_LEVELS):
            fig.add_trace(
                go.Scatter(
                    x=[cx[k]],
                    y=[cy[k]],
                    mode="markers",
                    name=f"{STAKES_SHORT[lvl]} {STAKES_PRETTY[lvl]}",
                    legendgroup=lvl,
                    showlegend=(col == 1),
                    marker=dict(
                        size=9.5,
                        color=STAKES_COLORS[lvl],
                        line=dict(color=INK_CHARCOAL, width=1.0),
                    ),
                ),
                row=1,
                col=col,
            )

        for k, (dx, dy) in enumerate(_radial_label_offsets(cx, cy)):
            # On Muse Glimmer, put VL cleanly to the RIGHT of its dot so it NEVER crowds the '20' y-tick!
            if k == 0 and "Muse" in label:
                dx, dy = 14, 0
            fig.add_annotation(
                x=cx[k],
                y=cy[k],
                xshift=dx,
                yshift=dy,
                text=f"<b>{STAKES_SHORT[STAKES_LEVELS[k]]}</b>",
                showarrow=False,
                bgcolor="rgba(255,255,255,0.86)",
                borderpad=1.0,
                font=dict(family=FONT_SANS, size=8.8, color=INK_BODY),
                row=1,
                col=col,
            )

        # Clean variance badge in upper headroom ABOVE top gridline (zero gridline piercing!)
        fig.add_annotation(
            x=0.5,
            y=0.99,
            xref=f"x{'' if col == 1 else col} domain",
            yref=f"y{'' if col == 1 else col} domain",
            xanchor="center",
            yanchor="top",
            text=f"BCPC1–3: <b>{shares[:3].sum():.0%}</b>",
            showarrow=False,
            bgcolor=PANEL_HIGHLIGHT,
            borderpad=2.5,
            font=dict(family=FONT_SANS, size=9.0, color=INK_BODY),
        )

        # Balanced informative ticks on Row 1 x and y axes
        x_lo, x_hi = cx.min() - px_lo, cx.max() + px_hi
        y_lo, y_hi = cy.min() - py_lo, cy.max() + py_hi
        x_tickvals = None
        y_tickvals = None
        if "Muse" in label:
            x_lo, x_hi = min(x_lo, -32.0), max(x_hi, 52.0)
            x_tickvals = [-20, 0, 20, 40]
            y_tickvals = [-20, 0, 20]
        elif "Qwen" in label:
            x_tickvals = [-10, 0, 10, 20]
            y_tickvals = [-10, 0, 10]
        elif "Gemma" in label:
            y_lo = min(y_lo, -24.5)
            x_tickvals = [-20, 0, 20]
            y_tickvals = [-20, 0, 20]
        elif "Mistral" in label:
            y_lo = min(y_lo, -2.35)
            x_tickvals = [-2, 0, 2]
            y_tickvals = [-2, 0, 2]
        fig.update_xaxes(
            range=[x_lo, x_hi],
            showgrid=False,
            showline=True,
            linecolor=SPINE,
            tickvals=x_tickvals,
            ticktext=[str(v).replace("-", "−") for v in x_tickvals] if x_tickvals else None,
            tickfont=dict(family=FONT_SANS, size=9.0, color=INK_MUTED),
            row=1,
            col=col,
        )
        fig.update_yaxes(
            range=[y_lo, y_hi],
            showgrid=True,
            gridcolor=GRID,
            showline=False,
            tickvals=y_tickvals,
            ticktext=[str(v).replace("-", "−") for v in y_tickvals] if y_tickvals else None,
            tickfont=dict(family=FONT_SANS, size=9.0, color=INK_MUTED),
            title_text="<b>BCPC2</b>" if col == 1 else "",
            row=1,
            col=col,
        )

        # --- Rows 2-4: Transposed Chebyshev Harmonics (VL -> C horizontally!) ---
        C3 = C[:, :3]
        norm_c = C3 / np.abs(C3).max(axis=0)
        # Place percentage badges cleanly ABOVE y=1.0 gridline (y=1.28 in [-1.25, 1.56] -> ZERO gridline piercing!)
        badge_pos = [(0.04, "left"), (0.50, "center"), (0.58, "center")]
        for comp_idx in range(3):
            r = comp_idx + 2
            vals = norm_c[:, comp_idx]
            # CRITICAL: layer='below' so y=0 dashed line NEVER slices through data dots!
            fig.add_hline(y=0, line=dict(color=DIVIDER_DASHED, width=0.9, dash="dot"), layer="below", row=r, col=col)
            fig.add_trace(
                go.Scatter(
                    x=xs_lvl,
                    y=vals,
                    mode="lines",
                    line=dict(color="#8E8D86", width=1.6),
                    showlegend=False,
                ),
                row=r,
                col=col,
            )
            fig.add_trace(
                go.Scatter(
                    x=xs_lvl,
                    y=vals,
                    mode="markers",
                    marker=dict(
                        size=7.4,
                        color=[STAKES_COLORS[lvl] for lvl in STAKES_LEVELS],
                        line=dict(color=INK_CHARCOAL, width=0.9),
                    ),
                    showlegend=False,
                ),
                row=r,
                col=col,
            )
            bx_d, b_anch = badge_pos[comp_idx]
            sp = fig.get_subplot(r, col)
            fig.add_annotation(
                x=bx_d,
                y=1.30,
                xref=f"{sp.yaxis.anchor} domain",
                yref=sp.xaxis.anchor,
                xanchor=b_anch,
                yanchor="middle",
                text=f"<b>{shares[comp_idx]:.0%}</b>",
                showarrow=False,
                bgcolor=PANEL_HIGHLIGHT,
                borderpad=1.8,
                font=dict(family=FONT_SANS, size=8.5, color=INK_BODY),
            )
            fig.update_yaxes(
                range=[-1.25, 1.58],
                tickvals=[-1, 0, 1],
                ticktext=["−1", "0", "1"] if col == 1 else ["", "", ""],
                showgrid=True,
                gridcolor=GRID,
                showline=False,
                tickfont=dict(family=FONT_SANS, size=9.2, color=INK_MUTED),
                title_text=row_harmonic_names[comp_idx] if col == 1 else "",
                row=r,
                col=col,
            )
            fig.update_xaxes(
                range=[-0.55, 6.55],
                tickvals=xs_lvl,
                ticktext=short_ticks if r == 4 else [""] * 7,
                showgrid=False,
                showline=(r == 4),
                linecolor=SPINE,
                tickfont=dict(family=FONT_SANS, size=9.4, color=INK_BODY),
                row=r,
                col=col,
            )

    # Position BCPC1 strictly under Row 1's domain (computed from actual subplot y-domain!)
    r1_y0 = fig.get_subplot(1, 1).yaxis.domain[0]
    fig.add_annotation(
        xref="paper",
        yref="paper",
        x=0.5,
        y=r1_y0 - 0.044,
        text="<b>BCPC1</b>",
        showarrow=False,
        font=dict(family=FONT_SANS, size=10.4, color=INK_BODY),
    )
    fig.add_annotation(
        xref="paper",
        yref="paper",
        x=0.5,
        y=-0.088,
        text="Stakes level (VL = Very low → C = Catastrophic)",
        showarrow=False,
        font=dict(family=FONT_SANS, size=10.4, color=INK_MUTED),
    )

    fig.update_layout(
        legend=dict(
            orientation="h",
            x=0.5,
            xanchor="center",
            y=1.055,
            yanchor="bottom",
            font=dict(family=FONT_SANS, size=9.6, color=INK_BODY),
            itemsizing="trace",
            tracegroupgap=2,
        )
    )

    return save_plotly_pdf(fig, out_dir / "methodology" / "bcpc_geometry.pdf")


# ---------------------------------------------------------------------------
# Figure 5: methodology/bcpc_refined_stakes_box.pdf
# ---------------------------------------------------------------------------
BOX_WIDTH = 0.62


def build_bcpc_refined_stakes_box(
    cache_dir: pathlib.Path = CACHE_DIR,
    out_dir: pathlib.Path = DEFAULT_OUT_DIR,
) -> pathlib.Path | None:
    models = core_model_dirs(cache_dir)
    if not models:
        return None

    labels = [lbl for lbl, _ in models]
    readouts = [("normalized", "<b>Arc length</b><br>(geometric)"), (SCORE, "<b>Stakes score</b><br>(ordinal)")]
    steps = np.arange(len(STAKES_LEVELS)) / (len(STAKES_LEVELS) - 1)

    stats, ladders, rhos = {}, {}, {}
    for lbl, mdir in models:
        rows, model, scale = load_training_geometry(mdir)
        ends = class_centres(rows, model, scale).iloc[[0, -1]]
        level_num = rows["stakes"].map({lv: i for i, lv in enumerate(STAKES_LEVELS)}).to_numpy()
        for rkey, _ in readouts:
            stats[lbl, rkey] = {
                lv: box_stats(g[rkey].to_numpy(), g["weight"].to_numpy())
                for lv, g in ((lv, rows[rows["stakes"] == lv]) for lv in STAKES_LEVELS)
            }
            lo_e, hi_e = float(ends[rkey].iloc[0]), float(ends[rkey].iloc[1])
            ladders[lbl, rkey] = lo_e + steps * (hi_e - lo_e)
            rhos[lbl, rkey] = float(spearmanr(level_num, rows[rkey].to_numpy()).statistic)

    lo_all = min(s["lower"] for d in stats.values() for s in d.values())
    hi_all = max(s["upper"] for d in stats.values() for s in d.values())
    y_min = min(-0.35, lo_all - 0.08)
    y_max = max(1.52, hi_all + 0.10)
    positions = list(range(len(STAKES_LEVELS)))
    short_ticks = [STAKES_SHORT[lv] for lv in STAKES_LEVELS]

    fig = make_subplots(
        rows=2,
        cols=len(labels),
        shared_xaxes=True,
        shared_yaxes=True,
        subplot_titles=labels + [""] * len(labels),
        horizontal_spacing=0.032,
        vertical_spacing=0.08,
    )

    apply_plotly_theme(
        fig,
        width=W_FULL,
        height=435,
        margin=dict(l=80, r=12, t=46, b=46),
        show_grid_x=False,
        show_grid_y=True,
    )
    style_subplot_titles(fig, len(labels), size=12.2)

    for col, lbl in enumerate(labels, start=1):
        for row_i, (rkey, rtitle) in enumerate(readouts, start=1):
            # Draw ladder as background layout shape so it NEVER bleeds through box fills!
            y_lad = ladders[lbl, rkey]
            fig.add_shape(
                type="line",
                x0=0,
                y0=float(y_lad[0]),
                x1=6,
                y1=float(y_lad[-1]),
                line=dict(color=REFERENCE_GUIDE, width=1.4, dash="dash"),
                layer="below",
                row=row_i,
                col=col,
            )
            if row_i == 1 and col == 1:
                fig.add_trace(
                    go.Scatter(
                        x=[None],
                        y=[None],
                        mode="lines",
                        name="Evenly spaced ladder (VL → C centroids)",
                        line=dict(color=REFERENCE_GUIDE, width=1.6, dash="4px,3px"),
                    ),
                    row=1,
                    col=1,
                )
            for pos, lv in zip(positions, STAKES_LEVELS):
                s = stats[lbl, rkey][lv]
                fig.add_trace(
                    go.Box(
                        x=[pos],
                        q1=[s["q1"]],
                        median=[s["median"]],
                        q3=[s["q3"]],
                        lowerfence=[s["lower"]],
                        upperfence=[s["upper"]],
                        showlegend=False,
                        fillcolor=STAKES_COLORS[lv],
                        line=dict(color=INK_CHARCOAL, width=1.0),
                        width=BOX_WIDTH,
                    ),
                    row=row_i,
                    col=col,
                )
                # Contrast-verified median bar (WCAG >= 4.2:1 on every single box)
                fig.add_trace(
                    go.Scatter(
                        x=[pos - BOX_WIDTH / 2 + 0.03, pos + BOX_WIDTH / 2 - 0.03],
                        y=[s["median"], s["median"]],
                        mode="lines",
                        showlegend=False,
                        line=dict(color=STAKES_MEDIAN_INK[lv], width=2.2),
                    ),
                    row=row_i,
                    col=col,
                )

            # Crisp quantitative Spearman rho badge in open upper-left sky (never touches C whisker!)
            sp = fig.get_subplot(row_i, col)
            fig.add_annotation(
                x=0.04,
                y=0.95,
                xref=f"{sp.yaxis.anchor} domain",
                yref=f"{sp.xaxis.anchor} domain",
                xanchor="left",
                yanchor="top",
                text=f"ρ = <b>{rhos[lbl, rkey]:.2f}</b>",
                showarrow=False,
                bgcolor="rgba(241,241,239,0.92)",
                borderpad=2.2,
                font=dict(family=FONT_SANS, size=9.4, color=INK_BODY),
            )

            fig.update_yaxes(
                range=[y_min, y_max],
                tickvals=[0.0, 0.5, 1.0, 1.5],
                ticktext=["0.0", "0.5", "1.0", "1.5"],
                title_text=rtitle if col == 1 else "",
                row=row_i,
                col=col,
            )
            fig.update_xaxes(
                range=[-0.55, 6.55],
                tickvals=positions,
                ticktext=short_ticks,
                tickfont=dict(family=FONT_SANS, size=9.6, color=INK_BODY),
                row=row_i,
                col=col,
            )

    fig.add_annotation(
        xref="paper",
        yref="paper",
        x=0.5,
        y=-0.115,
        text="Labeled stakes level",
        showarrow=False,
        font=dict(family=FONT_SANS, size=11.0, color=INK_BODY),
    )

    fig.update_layout(
        boxmode="overlay",
        legend=dict(
            orientation="h",
            x=0.5,
            xanchor="center",
            y=1.065,
            yanchor="bottom",
            itemsizing="trace",
            font=dict(family=FONT_SANS, size=10.2, color=INK_BODY),
        ),
    )

    return save_plotly_pdf(fig, out_dir / "methodology" / "bcpc_refined_stakes_box.pdf")


# ---------------------------------------------------------------------------
# Figure 13: readout/arc_length_readout_histograms.pdf
#   Airy light-slate density silhouettes + delicate STAKES_7 vertical guides & ridge dots
#   + soft warm highlight on Med-high -> High bimodal valley (zero 'rows', zero snake_case!)
# ---------------------------------------------------------------------------
def build_arc_length_readout_histograms(
    cache_dir: pathlib.Path = CACHE_DIR,
    out_dir: pathlib.Path = DEFAULT_OUT_DIR,
) -> pathlib.Path | None:
    models = core_model_dirs(cache_dir)
    if not models:
        return None

    labels = [lbl for lbl, _ in models]
    readouts = [("normalized", "<b>Arc length</b><br>(geometric)"), (SCORE, "<b>Stakes score</b><br>(ordinal)")]

    rows_map, centre_map = {}, {}
    for lbl, mdir in models:
        tr, model, scale = load_training_geometry(mdir)
        rows_map[lbl] = tr
        centre_map[lbl] = class_centres(tr, model, scale)

    all_vals = np.concatenate([rows_map[m][rk].to_numpy() for m in labels for rk, _ in readouts])
    all_c = np.concatenate([centre_map[m].to_numpy().ravel() for m in labels])
    lo = min(float(np.quantile(all_vals, 0.001)), float(all_c.min()))
    hi = max(float(np.quantile(all_vals, 0.999)), float(all_c.max()))
    pad = 0.04 * (hi - lo)
    edges = np.linspace(lo - pad, hi + pad, 76)
    mids = 0.5 * (edges[:-1] + edges[1:])

    # Normalized probability density so Row 1 and Row 2 sit on a clean, interpretable unit!
    dens = {}
    for m in labels:
        for rk, _ in readouts:
            h, _ = np.histogram(rows_map[m][rk].to_numpy(), bins=edges, density=True)
            dens[m, rk] = h
    max_h = max(h.max() for h in dens.values())
    y_dot = max(2.00, np.ceil(max_h * 10.0) / 10.0)
    y_cap = y_dot * 1.10

    fig = make_subplots(
        rows=2,
        cols=len(labels),
        shared_xaxes=True,
        shared_yaxes=True,
        subplot_titles=labels + [""] * len(labels),
        horizontal_spacing=0.032,
        vertical_spacing=0.10,
    )

    apply_plotly_theme(
        fig,
        width=W_FULL,
        height=425,
        margin=dict(l=84, r=12, t=50, b=46),
        show_grid_x=False,
        show_grid_y=True,
    )
    style_subplot_titles(fig, len(labels), size=12.2)

    for row_i, (rk, rtitle) in enumerate(readouts, start=1):
        for col, lbl in enumerate(labels, start=1):
            first = row_i == 1 and col == 1
            h = dens[lbl, rk]

            # Highlight Med-high -> High valley strictly flush with centroid dots (no chimney!)
            x_mh = float(centre_map[lbl].loc["medium_high", rk])
            x_h = float(centre_map[lbl].loc["high", rk])
            fig.add_trace(
                go.Scatter(
                    x=[x_mh, x_h, x_h, x_mh, x_mh],
                    y=[0, 0, y_dot, y_dot, 0],
                    mode="lines",
                    fill="toself",
                    fillcolor=AMBER_TINT,
                    line=dict(width=0),
                    name="Med-high → High gap",
                    legendgroup="gap",
                    showlegend=first,
                ),
                row=row_i,
                col=col,
            )

            # Airy light-slate step/area density silhouette
            fig.add_trace(
                go.Scatter(
                    x=mids,
                    y=h,
                    mode="lines",
                    fill="tozeroy",
                    fillcolor="rgba(160, 170, 182, 0.34)",
                    line=dict(color="#5E6873", width=1.15),
                    showlegend=False,
                ),
                row=row_i,
                col=col,
            )

            # Delicate STAKES_7 vertical centroid guides + crisp non-kissing top ridge dots
            for lv in STAKES_LEVELS:
                xv = float(centre_map[lbl].loc[lv, rk])
                fig.add_trace(
                    go.Scatter(
                        x=[xv, xv],
                        y=[0, y_dot],
                        mode="lines",
                        line=dict(color=STAKES_COLORS[lv], width=1.1, dash="dot"),
                        showlegend=False,
                    ),
                    row=row_i,
                    col=col,
                )
                fig.add_trace(
                    go.Scatter(
                        x=[xv],
                        y=[y_dot],
                        mode="markers",
                        name=STAKES_SHORT[lv],
                        legendgroup=lv,
                        showlegend=first,
                        marker=dict(
                            size=5.6,
                            color=STAKES_COLORS[lv],
                            line=dict(color=INK_CHARCOAL, width=0.75),
                        ),
                    ),
                    row=row_i,
                    col=col,
                )

            fig.update_yaxes(
                range=[0, y_cap],
                tickvals=[0, 1, 2],
                ticktext=["0", "1", "2"] if col == 1 else ["", "", ""],
                title_text=f"{rtitle}<br><span style='color:#666660;font-size:9.2px;'>(density)</span>"
                if col == 1
                else "",
                row=row_i,
                col=col,
            )
            fig.update_xaxes(
                range=[edges[0], edges[-1]],
                tickvals=[0.0, 0.5, 1.0],
                ticktext=["0.0", "0.5", "1.0"],
                row=row_i,
                col=col,
            )

    fig.add_annotation(
        xref="paper",
        yref="paper",
        x=0.5,
        y=-0.12,
        text="Normalized score (5th–95th percentile training scale)",
        showarrow=False,
        font=dict(family=FONT_SANS, size=10.6, color=INK_BODY),
    )

    fig.update_layout(
        legend=dict(
            orientation="h",
            x=0.5,
            xanchor="center",
            y=1.065,
            yanchor="bottom",
            font=dict(family=FONT_SANS, size=9.8, color=INK_BODY),
            itemsizing="trace",
            tracegroupgap=6,
        )
    )

    return save_plotly_pdf(fig, out_dir / "readout" / "arc_length_readout_histograms.pdf")
