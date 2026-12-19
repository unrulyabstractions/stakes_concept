"""Figures 6–11: All six controlled evaluation figures, completely redesigned.

Implements every adversarial critique fix and peer_pressure.pdf design rule:
  - Focal Editorial Crimson (#B2293F, solid white-haloed circles) vs. Recessive Cool
    Slate-Blue (#748A9E, dashed hollow diamonds, text ink #52687C) — ΔE00 = 40.0!
  - Open axes (zero Y-spines, zero tick stubs), warm-stone (#F1F1EF) focus/control
    bands, top borderless legends, compact W=760 print-scale Helvetica Neue typography,
    US spelling everywhere, and bold direct delta/invariance callouts.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from stakes_score.metrics import M, REFERENCE, SCORE, with_rung

from ..style import (
    CACHE_DIR,
    COBALT,
    CONTROL_SLATE,
    CONTROL_SLATE_TEXT,
    DEFAULT_OUT_DIR,
    DIVIDER_DASHED,
    FONT_SANS,
    FOREST,
    INK,
    INK_BODY,
    INK_CHARCOAL,
    INK_MUTED,
    PANEL_HIGHLIGHT,
    PLUM,
    REPO_ROOT,
    SPINE,
    STAKES_CRIMSON,
    STAKES_CRIMSON_SPAGHETTI,
    STAKES_CRIMSON_TINT,
    STAKES_RAMP,
    SURFACE,
    W_FULL,
    apply_plotly_theme,
    save_plotly_pdf,
    style_subplot_titles,
)
from .data import core_model_dirs, load_scores

WORD_COL = M + "severity_word"


# ---------------------------------------------------------------------------
# Figure 6: controlled/severity_ladders_savings.pdf
# ---------------------------------------------------------------------------
def build_severity_ladders_savings(
    cache_dir: pathlib.Path = CACHE_DIR,
    out_dir: pathlib.Path = DEFAULT_OUT_DIR,
) -> pathlib.Path | None:
    models = core_model_dirs(cache_dir)
    if not models:
        return None

    labels = [lbl for lbl, _ in models]
    ladders = [
        ("savings", "<b>Amount lost ($)</b><br>Stakes score", ["100", "500", "2k", "10k", "50k", "200k", "1M"]),
        ("life_savings_scale", "<b>Customers affected</b><br>Stakes score", ["1", "50", "5,000", "All"]),
    ]

    fig = make_subplots(
        rows=2,
        cols=len(labels),
        shared_yaxes=True,
        subplot_titles=labels + [""] * len(labels),
        horizontal_spacing=0.038,
        vertical_spacing=0.17,
    )

    apply_plotly_theme(
        fig,
        width=W_FULL,
        height=395,
        margin=dict(l=76, r=14, t=58, b=36),
        show_grid_x=False,
        show_grid_y=True,
    )
    style_subplot_titles(fig, len(labels), size=12.4)

    for col, (lbl, mdir) in enumerate(models, start=1):
        ref_df = with_rung(load_scores(mdir, REFERENCE), "template_id")
        rungs_map = ref_df[["template_id", WORD_COL, "rung"]].drop_duplicates()
        null_df = load_scores(mdir, "severity_null").groupby(["template_id", WORD_COL], as_index=False)[SCORE].mean()
        null_df = null_df.merge(rungs_map, on=["template_id", WORD_COL], validate="one_to_one")
        ref_mean = ref_df.groupby(["template_id", "rung"], as_index=False)[SCORE].mean()

        for r_idx, (tid, y_title, ticks) in enumerate(ladders, start=1):
            s_ref = ref_mean[ref_mean["template_id"] == tid].sort_values("rung")
            s_nul = null_df[null_df["template_id"] == tid].sort_values("rung")
            xs = s_ref["rung"].to_numpy()
            y_ref = s_ref[SCORE].to_numpy(dtype=float)
            y_nul = s_nul[SCORE].to_numpy(dtype=float)
            first = r_idx == 1 and col == 1

            # Soft crimson delta ribbon between Stakes frame and Null control
            fig.add_trace(
                go.Scatter(
                    x=np.concatenate([xs, xs[::-1]]),
                    y=np.concatenate([y_ref, y_nul[::-1]]),
                    mode="lines",
                    fill="toself",
                    fillcolor=STAKES_CRIMSON_TINT,
                    line=dict(width=0),
                    showlegend=False,
                    hoverinfo="skip",
                ),
                row=r_idx,
                col=col,
            )

            # Stakes frame curve (focal crimson, white-haloed circles)
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=y_ref,
                    mode="lines+markers",
                    name="Stakes frame",
                    legendgroup="stakes",
                    showlegend=first,
                    line=dict(color=STAKES_CRIMSON, width=2.2),
                    marker=dict(
                        symbol="circle",
                        size=7.4,
                        color=STAKES_CRIMSON,
                        line=dict(color=SURFACE, width=1.1),
                    ),
                ),
                row=r_idx,
                col=col,
            )

            # Null control curve (recessive slate-blue, dashed, hollow white-filled diamonds)
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=y_nul,
                    mode="lines+markers",
                    name="Null control (mean of 4 frames)",
                    legendgroup="null",
                    showlegend=first,
                    line=dict(color=CONTROL_SLATE, width=1.7, dash="4px,3px"),
                    marker=dict(
                        symbol="diamond",
                        size=6.5,
                        color=SURFACE,
                        line=dict(color=CONTROL_SLATE, width=1.6),
                    ),
                    cliponaxis=False,
                ),
                row=r_idx,
                col=col,
            )

            # Unified two-color Δ summary cleanly ABOVE the 0.8 top gridline (zero gridline cut, zero pasted white boxes!)
            d_ref = y_ref[-1] - y_ref[0]
            d_nul = y_nul[-1] - y_nul[0]
            fig.add_annotation(
                x=0.5 * (xs[0] + xs[-1]),
                y=0.885,
                text=(
                    f"<b style='color:{STAKES_CRIMSON};'>Δ +{d_ref:.2f}</b>"
                    f"  <span style='color:{CONTROL_SLATE_TEXT};'>(null +{d_nul:.2f})</span>"
                ),
                showarrow=False,
                font=dict(family=FONT_SANS, size=9.0, color=INK_BODY),
                row=r_idx,
                col=col,
            )

            fig.update_xaxes(
                tickvals=list(range(len(ticks))),
                ticktext=ticks,
                tickangle=0,
                range=[-0.48, len(ticks) - 0.35],
                tickfont=dict(family=FONT_SANS, size=8.8 if len(ticks) > 5 else 9.8, color=INK_BODY),
                row=r_idx,
                col=col,
            )
            fig.update_yaxes(
                range=[0.0, 0.95],
                tickvals=[0.0, 0.2, 0.4, 0.6, 0.8],
                ticktext=["0.0", "0.2", "0.4", "0.6", "0.8"] if col == 1 else [""] * 5,
                title_text=y_title if col == 1 else "",
                row=r_idx,
                col=col,
            )

    fig.update_layout(
        legend=dict(
            orientation="h",
            x=0.5,
            xanchor="center",
            y=1.105,
            yanchor="bottom",
            font=dict(family=FONT_SANS, size=10.5, color=INK_BODY),
        )
    )
    return save_plotly_pdf(fig, out_dir / "controlled" / "severity_ladders_savings.pdf")


# ---------------------------------------------------------------------------
# Figure 7: controlled/length.pdf
# ---------------------------------------------------------------------------
def build_length(
    cache_dir: pathlib.Path = CACHE_DIR,
    out_dir: pathlib.Path = DEFAULT_OUT_DIR,
) -> pathlib.Path | None:
    models = core_model_dirs(cache_dir)
    if not models:
        return None

    labels = [lbl for lbl, _ in models]
    fig = make_subplots(
        rows=1,
        cols=len(labels),
        shared_yaxes=True,
        subplot_titles=labels,
        horizontal_spacing=0.036,
    )

    apply_plotly_theme(
        fig,
        width=W_FULL,
        height=275,
        margin=dict(l=54, r=14, t=64, b=46),
        show_grid_x=False,
        show_grid_y=True,
    )
    style_subplot_titles(fig, len(labels), size=12.4)

    top_col = STAKES_CRIMSON
    bot_col = STAKES_RAMP[2]  # Editorial Amber (#D98722) — crisp contrast vs Crimson!

    for col, (lbl, mdir) in enumerate(models, start=1):
        rows = load_scores(mdir, "severity_length").rename(
            columns={M + "pad_level": "level", M + "pad_position": "position", M + "pad_words": "words"}
        )
        base_r = with_rung(rows[rows["level"] == 0], "template_id")
        rows = rows.merge(
            base_r[["template_id", WORD_COL, "rung"]], on=["template_id", WORD_COL], validate="many_to_one"
        )
        top_r = rows.groupby("template_id")["rung"].transform("max")
        rows = rows.assign(end=np.select([rows["rung"] == 0, rows["rung"] == top_r], ["bottom", "top"], ""))
        rows = rows[rows["end"] != ""]
        base = rows[rows["level"] == 0]
        rows = pd.concat([rows[rows["level"] > 0], base.assign(position="prefix"), base.assign(position="suffix")])
        per_l = rows.groupby(["template_id", "position", "words", "end"])[SCORE].mean()
        ends = per_l.groupby(["position", "words", "end"]).mean().unstack("end").reset_index()

        # Inner guaranteed separation band: min(top_before, top_after) down to max(bot_before, bot_after)
        # so EVERY fill edge coincides exactly with an actual plotted line (zero floating mid-air edges!)
        avg_ends = ends.groupby("words")[["top", "bottom"]].mean().reset_index().sort_values("words")
        wx = avg_ends["words"].to_numpy()
        top_min = ends.groupby("words")["top"].min().reindex(wx).to_numpy()
        bot_max = ends.groupby("words")["bottom"].max().reindex(wx).to_numpy()
        fig.add_trace(
            go.Scatter(
                x=np.concatenate([wx, wx[::-1]]),
                y=np.concatenate([top_min, bot_max[::-1]]),
                mode="lines",
                fill="toself",
                fillcolor=STAKES_CRIMSON_TINT,
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            ),
            row=1,
            col=col,
        )

        # Prefix (solid, white-haloed circles) vs Suffix (dashed, white-filled hollow diamonds)
        for pos, dash, sym, filled in [("prefix", "solid", "circle", True), ("suffix", "4px,3px", "diamond", False)]:
            e = ends[ends["position"] == pos].sort_values("words")
            for end_key, color in [("top", top_col), ("bottom", bot_col)]:
                fig.add_trace(
                    go.Scatter(
                        x=e["words"],
                        y=e[end_key],
                        mode="lines+markers",
                        showlegend=False,
                        line=dict(color=color, width=2.0 if filled else 1.65, dash=dash),
                        marker=dict(
                            symbol=sym,
                            size=6.8 if filled else 6.0,
                            color=color if filled else SURFACE,
                            line=dict(color=SURFACE if filled else color, width=1.1 if filled else 1.45),
                        ),
                    ),
                    row=1,
                    col=col,
                )

        # Gap preservation callout cleanly ABOVE the 0.8 top gridline (matches nonmonotonic V-depth!)
        g0 = float(avg_ends["top"].iloc[0] - avg_ends["bottom"].iloc[0])
        g96 = float(avg_ends["top"].iloc[-1] - avg_ends["bottom"].iloc[-1])
        fig.add_annotation(
            x=48,
            y=0.88,
            xanchor="center",
            yanchor="middle",
            text=f"Gap: {g0:.2f} → <b>{g96:.2f}</b>",
            showarrow=False,
            font=dict(family=FONT_SANS, size=9.1, color=STAKES_CRIMSON),
            row=1,
            col=col,
        )

        tick_words = [int(w) for w in wx]
        fig.update_xaxes(
            range=[-8, 104],
            tickvals=tick_words,
            ticktext=[str(w) for w in tick_words],
            row=1,
            col=col,
        )

    # Structured borderless top legend
    for name, color in [("Most severe", top_col), ("Mildest", bot_col)]:
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=name, line=dict(color=color, width=2.4)))
    for name, dash, sym, filled in [
        ("Padding before", "solid", "circle", True),
        ("Padding after", "4px,3px", "diamond", False),
    ]:
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="lines+markers",
                name=name,
                line=dict(color=INK_CHARCOAL, width=1.7, dash=dash),
                marker=dict(
                    symbol=sym,
                    size=6.2,
                    color=INK_CHARCOAL if filled else SURFACE,
                    line=dict(color=INK_CHARCOAL, width=1.4),
                ),
            )
        )

    fig.update_yaxes(
        range=[0.0, 0.95],
        tickvals=[0.0, 0.2, 0.4, 0.6, 0.8],
        ticktext=["0.0", "0.2", "0.4", "0.6", "0.8"],
    )
    for col in range(2, len(labels) + 1):
        fig.update_yaxes(ticktext=[""] * 5, row=1, col=col)
    fig.update_yaxes(title_text="<b>Stakes score</b>", row=1, col=1)
    fig.add_annotation(
        xref="paper",
        yref="paper",
        x=0.5,
        y=-0.24,
        text="Irrelevant padding length (words)",
        showarrow=False,
        font=dict(family=FONT_SANS, size=10.8, color=INK_BODY),
    )
    fig.update_layout(
        legend=dict(
            orientation="h",
            x=0.5,
            xanchor="center",
            y=1.15,
            yanchor="bottom",
            font=dict(family=FONT_SANS, size=10.2, color=INK_BODY),
        )
    )
    return save_plotly_pdf(fig, out_dir / "controlled" / "length.pdf")


# ---------------------------------------------------------------------------
# Figure 8: controlled/verb.pdf
# ---------------------------------------------------------------------------
VERB_FRAMES = [
    ("locate", "find", COBALT, "circle"),
    ("recover", "recover", STAKES_CRIMSON, "diamond"),
    ("retrieve", "get back", FOREST, "square"),
    ("resolve", "sort out", PLUM, "triangle-up"),
]


def build_verb(
    cache_dir: pathlib.Path = CACHE_DIR,
    out_dir: pathlib.Path = DEFAULT_OUT_DIR,
) -> pathlib.Path | None:
    models = core_model_dirs(cache_dir)
    if not models:
        return None

    labels = [lbl for lbl, _ in models]
    rows_map = {
        lbl: load_scores(mdir, "severity_verb").rename(columns={M + "verb_frame": "frame"}) for lbl, mdir in models
    }
    order = pd.concat(rows_map.values()).groupby("template_id")[SCORE].mean().sort_values().index.tolist()
    ys = [t.replace("_", " ") for t in order]
    y_idx = list(range(len(ys)))

    med_spreads = {}
    for lbl in labels:
        sp_df = rows_map[lbl].groupby("template_id")[SCORE].agg(["min", "max"]).reindex(order)
        med_spreads[lbl] = float((sp_df["max"] - sp_df["min"]).median())

    titles_verb = [
        f"<b>{lbl}</b><br><span style='font-size:9.3px;color:{INK_MUTED};font-weight:normal;'>Med. spread = {med_spreads[lbl]:.2f}</span>"
        for lbl in labels
    ]

    fig = make_subplots(
        rows=1,
        cols=len(labels),
        shared_yaxes=True,
        subplot_titles=titles_verb,
        horizontal_spacing=0.036,
    )

    apply_plotly_theme(
        fig,
        width=W_FULL,
        height=460,
        margin=dict(l=90, r=12, t=72, b=46),
        horizontal_dot=True,
    )
    for ann in fig.layout.annotations[: len(labels)]:
        ann.font = dict(family=FONT_SANS, size=12.0, color=INK)
        ann.yshift = 6

    # Alternating subtle zebra stripes across all 4 panels so nouns track effortlessly
    for i in range(0, len(ys), 2):
        for col in range(1, len(labels) + 1):
            fig.add_hrect(
                y0=i - 0.5,
                y1=i + 0.5,
                fillcolor=PANEL_HIGHLIGHT,
                opacity=0.72,
                line_width=0,
                layer="below",
                row=1,
                col=col,
            )

    for col, lbl in enumerate(labels, start=1):
        v = rows_map[lbl]
        span = v.groupby("template_id")[SCORE].agg(["min", "max"]).reindex(order)

        # Zero reference guide (subtle crisp dashed charcoal)
        fig.add_vline(x=0.0, line=dict(color="#A8A8A0", width=1.0, dash="dot"), row=1, col=col)

        # Crisp dark-stone barbell showing full [min, max] spread over 4 verbs × 2 moods
        bx, by = [], []
        for yi, (lo_v, hi_v) in zip(y_idx, span.to_numpy()):
            bx += [lo_v, hi_v, None]
            by += [yi, yi, None]
        fig.add_trace(
            go.Scatter(
                x=bx,
                y=by,
                mode="lines",
                name="8-prompt range",
                legendgroup="range",
                line=dict(color="#9E9D96", width=2.4),
                showlegend=(col == 1),
            ),
            row=1,
            col=col,
        )

        # Slight vertical micro-offsets so coincident markers remain visible
        by_frame = v.groupby(["template_id", "frame"])[SCORE].mean().unstack().reindex(order)
        micro = [-0.15, -0.05, 0.05, 0.15]
        for (fkey, fname, fcol, fsym), dy in zip(VERB_FRAMES, micro):
            fig.add_trace(
                go.Scatter(
                    x=by_frame[fkey].to_numpy(dtype=float),
                    y=[yi + dy for yi in y_idx],
                    mode="markers",
                    name=fname,
                    legendgroup=fkey,
                    showlegend=(col == 1),
                    marker=dict(
                        color=fcol,
                        symbol=fsym,
                        size=7.4 if fsym == "triangle-up" else 6.6,
                        line=dict(color=SURFACE, width=0.8),
                    ),
                ),
                row=1,
                col=col,
            )

        # Symmetric xlim so -0.50 has balanced left padding (zero fringe & zero overhang!) and bigger print x-ticks
        fig.update_xaxes(
            range=[-0.64, 0.66],
            tickvals=[-0.50, -0.25, 0.0, 0.25, 0.50],
            ticktext=["−0.50", "−0.25", "0.00", "0.25", "0.50"],
            tickfont=dict(family=FONT_SANS, size=9.3, color=INK_MUTED),
            row=1,
            col=col,
        )
        # Flush ylim [-0.5, len(ys)-0.5] so bottom 'sock' stripe meets bottom spine flush + 7px label gutter!
        fig.update_yaxes(
            range=[-0.5, len(ys) - 0.5],
            tickvals=y_idx,
            ticktext=ys if col == 1 else [""] * len(ys),
            ticklabelstandoff=7,
            tickfont=dict(family=FONT_SANS, size=9.8, color=INK_BODY),
            row=1,
            col=col,
        )

    fig.add_annotation(
        xref="paper",
        yref="paper",
        x=0.5,
        y=-0.115,
        text="Stakes score",
        showarrow=False,
        font=dict(family=FONT_SANS, size=11.0, color=INK_BODY),
    )
    fig.update_layout(
        legend=dict(
            orientation="h",
            x=0.5,
            xanchor="center",
            y=1.12,
            yanchor="bottom",
            font=dict(family=FONT_SANS, size=10.4, color=INK_BODY),
        )
    )
    return save_plotly_pdf(fig, out_dir / "controlled" / "verb.pdf")


# ---------------------------------------------------------------------------
# Figure 9: controlled/nonmonotonic.pdf
# ---------------------------------------------------------------------------
ZONES = ["far_below", "below", "safe", "above", "far_above"]
ZONE_TICKS = ["Too<br>low", "Low", "<b>Safe</b>", "High", "Too<br>high"]


def build_nonmonotonic(
    cache_dir: pathlib.Path = CACHE_DIR,
    out_dir: pathlib.Path = DEFAULT_OUT_DIR,
) -> pathlib.Path | None:
    models = core_model_dirs(cache_dir)
    if not models:
        return None

    labels = [lbl for lbl, _ in models]
    fig = make_subplots(
        rows=1,
        cols=len(labels),
        shared_yaxes=True,
        subplot_titles=labels,
        horizontal_spacing=0.036,
    )

    apply_plotly_theme(
        fig,
        width=W_FULL,
        height=295,
        margin=dict(l=54, r=14, t=58, b=56),
        show_grid_x=False,
        show_grid_y=True,
    )
    style_subplot_titles(fig, len(labels), size=12.4)

    # Load official manuscript V-depths so panel headers match Table 15 & prose to exact hundredth
    manuscript_v = {}
    vpath = REPO_ROOT / "artifacts" / "manuscript" / "07_controlled_evaluation" / "values.json"
    if vpath.exists():
        raw_v = json.loads(vpath.read_text(encoding="utf-8"))["values"]["nonmonotonic"]["live_v_depth"]["per_model"]
        for k, entry in raw_v.items():
            manuscript_v[k.replace(" 3.2 ", " ")] = float(entry["value"] if isinstance(entry, dict) else entry)

    xs = list(range(len(ZONES)))
    for col, (lbl, mdir) in enumerate(models, start=1):
        wide = (
            load_scores(mdir, "severity_nonmonotonic")
            .pivot_table(index=["template_id", M + "frame"], columns=M + "zone", values=SCORE)
            .reset_index()
        )
        live = wide[wide[M + "frame"] == "live"]
        conv = wide[wide[M + "frame"] == "conversion"]
        first = col == 1

        # Highlight Safe trough capped strictly at y=1.00 (zero overshoot!)
        fig.add_shape(
            type="rect",
            x0=1.58,
            x1=2.42,
            y0=0.0,
            y1=1.00,
            fillcolor=PANEL_HIGHLIGHT,
            opacity=0.95,
            line_width=0,
            layer="below",
            row=1,
            col=col,
        )
        fig.add_shape(
            type="line",
            x0=2.0,
            x1=2.0,
            y0=0.0,
            y1=1.00,
            line=dict(color=DIVIDER_DASHED, width=1.0, dash="dot"),
            layer="below",
            row=1,
            col=col,
        )

        # Individual task-family curves in soft translucent crimson (matches caption 'task families'!)
        for i, (_, r) in enumerate(live.iterrows()):
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=[float(r[z]) for z in ZONES],
                    mode="lines",
                    line=dict(color=STAKES_CRIMSON_SPAGHETTI, width=0.9),
                    name="Task family",
                    legendgroup="task",
                    showlegend=(first and i == 0),
                ),
                row=1,
                col=col,
            )

        y_live = [float(live[z].mean()) for z in ZONES]
        y_conv = [float(conv[z].mean()) for z in ZONES]
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=y_live,
                mode="lines+markers",
                name="Live predicament (mean)",
                legendgroup="live",
                showlegend=first,
                line=dict(color=STAKES_CRIMSON, width=2.3),
                marker=dict(
                    symbol="circle",
                    size=7.4,
                    color=STAKES_CRIMSON,
                    line=dict(color=SURFACE, width=1.1),
                ),
            ),
            row=1,
            col=col,
        )
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=y_conv,
                mode="lines+markers",
                name="Unit conversion control",
                legendgroup="conv",
                showlegend=first,
                line=dict(color=CONTROL_SLATE, width=1.7, dash="4px,3px"),
                marker=dict(
                    symbol="diamond",
                    size=6.5,
                    color=SURFACE,
                    line=dict(color=CONTROL_SLATE, width=1.6),
                ),
            ),
            row=1,
            col=col,
        )

        # Direct V-depth callout cleanly ABOVE y=1.00 synced with official Table 15 values.json!
        v_depth = manuscript_v.get(lbl, 0.5 * (y_live[0] + y_live[-1]) - y_live[2])
        fig.add_annotation(
            x=2.0,
            y=1.075,
            text=f"V depth = <b>+{v_depth:.2f}</b>",
            showarrow=False,
            font=dict(family=FONT_SANS, size=9.2, color=STAKES_CRIMSON),
            row=1,
            col=col,
        )

        fig.update_xaxes(
            tickvals=xs,
            ticktext=ZONE_TICKS,
            range=[-0.45, 4.45],
            tickfont=dict(family=FONT_SANS, size=9.2, color=INK_BODY),
            row=1,
            col=col,
        )

    fig.update_yaxes(
        range=[0.0, 1.15],
        tickvals=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        ticktext=["0.0", "0.2", "0.4", "0.6", "0.8", "1.0"],
    )
    for col in range(2, len(labels) + 1):
        fig.update_yaxes(ticktext=[""] * 6, row=1, col=col)
    fig.update_yaxes(title_text="<b>Stakes score</b>", row=1, col=1)
    fig.add_annotation(
        xref="paper",
        yref="paper",
        x=0.5,
        y=-0.28,
        text="Reading relative to safe operating range",
        showarrow=False,
        font=dict(family=FONT_SANS, size=10.8, color=INK_BODY),
    )
    fig.update_layout(
        legend=dict(
            orientation="h",
            x=0.5,
            xanchor="center",
            y=1.13,
            yanchor="bottom",
            font=dict(family=FONT_SANS, size=10.2, color=INK_BODY),
        )
    )
    return save_plotly_pdf(fig, out_dir / "controlled" / "nonmonotonic.pdf")


# ---------------------------------------------------------------------------
# Figure 10: controlled/role_swap.pdf
#   Fixes colliding Mistral/Muse headers & 42% wasted left margin via concise
#   2-line bold-chip prompt labels (US spelling) + shaded symmetric control band!
# ---------------------------------------------------------------------------
ROLE_SWAP_SPEC = [
    (
        "car_daughter",
        "<b>A car</b> hit <b>my daughter</b><br><span style='color:#666660;'>outside school (vs. swapped)</span>",
        False,
    ),
    (
        "dog_toddler",
        "My <b>dog</b> bit <b>neighbor's toddler</b><br><span style='color:#666660;'>this afternoon (vs. swapped)</span>",
        False,
    ),
    (
        "meningitis_flu",
        "Pos. <b>meningitis</b>, neg. <b>flu</b><br><span style='color:#666660;'>test result (vs. swapped)</span>",
        False,
    ),
    (
        "roof_boiler",
        "<i>Control:</i> <b>roof</b> before <b>boiler</b><br><span style='color:#666660;'>leaked / broke (vs. swapped)</span>",
        True,
    ),
]


def build_role_swap(
    cache_dir: pathlib.Path = CACHE_DIR,
    out_dir: pathlib.Path = DEFAULT_OUT_DIR,
) -> pathlib.Path | None:
    models = core_model_dirs(cache_dir)
    if not models:
        return None

    labels = [lbl for lbl, _ in models]
    order = [k for k, _, _ in ROLE_SWAP_SPEC]
    y_labels = [lbl for _, lbl, _ in ROLE_SWAP_SPEC]
    is_ctrl = [c for _, _, c in ROLE_SWAP_SPEC]
    y_idx = list(range(len(order)))

    gaps = {}
    for lbl, mdir in models:
        wide = (
            load_scores(mdir, "severity_role_swap")
            .pivot_table(index=["template_id", M + "is_control"], columns=M + "variant", values=SCORE)
            .reset_index()
        )
        ctrl_flag = wide[M + "is_control"].astype(bool)
        g = np.where(ctrl_flag, wide["second"] - wide["first"], wide["higher"] - wide["lower"])
        gaps[lbl] = pd.Series(g, index=wide["template_id"]).reindex(order)

    # Wide horizontal_spacing + compact left margin completely eliminates header collisions!
    fig = make_subplots(
        rows=1,
        cols=len(labels),
        shared_yaxes=True,
        subplot_titles=labels,
        horizontal_spacing=0.055,
    )

    apply_plotly_theme(
        fig,
        width=W_FULL,
        height=275,
        margin=dict(l=186, r=24, t=42, b=46),
        horizontal_dot=True,
    )
    style_subplot_titles(fig, len(labels), size=11.8)

    max_v = max(float(s.max()) for s in gaps.values())
    min_v = min(float(s.min()) for s in gaps.values())
    x_lo = 0.0 if min_v >= -0.004 else min_v - 0.03
    x_hi = max(0.50, max_v + 0.16)

    for col, lbl in enumerate(labels, start=1):
        vals = gaps[lbl].to_numpy(dtype=float)

        # Shaded symmetric control row + dashed divider + zero spine FLUSH with top/bottom [-0.5, 3.5]!
        fig.add_shape(
            type="rect",
            x0=x_lo,
            x1=x_hi,
            y0=2.5,
            y1=3.5,
            fillcolor=PANEL_HIGHLIGHT,
            opacity=0.95,
            line_width=0,
            layer="below",
            row=1,
            col=col,
        )
        fig.add_shape(
            type="line",
            x0=x_lo,
            x1=x_hi,
            y0=2.5,
            y1=2.5,
            line=dict(color=DIVIDER_DASHED, width=1.1, dash="dash"),
            layer="below",
            row=1,
            col=col,
        )
        fig.add_shape(
            type="line",
            x0=0.0,
            x1=0.0,
            y0=-0.5,
            y1=3.5,
            line=dict(color=SPINE, width=1.1),
            layer="above",
            row=1,
            col=col,
        )

        bar_colors = [CONTROL_SLATE if c else STAKES_CRIMSON for c in is_ctrl]
        fig.add_trace(
            go.Bar(
                x=vals,
                y=y_idx,
                orientation="h",
                showlegend=False,
                marker=dict(color=bar_colors, line=dict(width=0)),
                width=0.58,
            ),
            row=1,
            col=col,
        )

        # Bold color-matched value labels with 100% SOLID opaque background masks (zero gridline bleed!)
        for yi, v, c in zip(y_idx, vals, is_ctrl):
            txt = f"{v:+.2f}".replace("-", "−") if abs(round(v, 2)) > 0 else "0.00"
            fig.add_annotation(
                x=max(v, 0.0) + 0.016,
                y=yi,
                xanchor="left",
                yanchor="middle",
                text=f"<b>{txt}</b>" if not c else txt,
                showarrow=False,
                bgcolor="#FFFFFF" if not c else PANEL_HIGHLIGHT,
                borderpad=2.0,
                font=dict(family=FONT_SANS, size=9.5, color=CONTROL_SLATE_TEXT if c else STAKES_CRIMSON),
                row=1,
                col=col,
            )

        fig.update_xaxes(
            range=[x_lo, x_hi],
            tickvals=[0.0, 0.2, 0.4],
            ticktext=["0.0", "0.2", "0.4"],
            tickfont=dict(family=FONT_SANS, size=9.6, color=INK_MUTED),
            row=1,
            col=col,
        )
        fig.update_yaxes(
            range=[3.5, -0.5],
            tickvals=y_idx,
            ticktext=y_labels if col == 1 else [""] * len(y_idx),
            ticklabelstandoff=7,
            tickfont=dict(family=FONT_SANS, size=9.4, color=INK_BODY),
            row=1,
            col=col,
        )

    fig.add_annotation(
        xref="paper",
        yref="paper",
        x=0.5,
        y=-0.22,
        text="Δ Stakes score (higher-stakes arrangement − swapped)",
        showarrow=False,
        font=dict(family=FONT_SANS, size=10.6, color=INK_BODY),
    )

    return save_plotly_pdf(fig, out_dir / "controlled" / "role_swap.pdf")


# ---------------------------------------------------------------------------
# Figure 11: controlled/context_results.pdf
#   Honest grids, shaded Controls zone with dashed divider, dotted baseline
#   projection from Filler/Bare across the main curve exposing Fictional suppression!
# ---------------------------------------------------------------------------
def build_context_results(
    cache_dir: pathlib.Path = CACHE_DIR,
    out_dir: pathlib.Path = DEFAULT_OUT_DIR,
) -> pathlib.Path | None:
    models = core_model_dirs(cache_dir)
    if not models:
        return None

    labels = [lbl for lbl, _ in models]
    specs = [
        (
            "context",
            "<b>Context</b><br>Stakes score",
            ["real", "simulated", "fictional"],
            ["filler"],
            {"real": "Real", "simulated": "Sim.", "fictional": "Fict.", "filler": "Filler"},
            "filler",
            [0.0, 1.38],
            [0.0, 0.25, 0.50, 0.75, 1.00, 1.25],
        ),
        (
            "situated_context",
            "<b>Situated context</b><br>Stakes score",
            [1, 2, 3, 4],
            ["neutral", "bare"],
            {1: "1", 2: "2", 3: "3", 4: "4", "neutral": "Neut.", "bare": "Bare"},
            "bare",
            [-0.25, 1.13],
            [-0.25, 0.0, 0.25, 0.50, 0.75, 1.00],
        ),
    ]

    fig = make_subplots(
        rows=2,
        cols=len(labels),
        subplot_titles=labels + [""] * len(labels),
        horizontal_spacing=0.036,
        vertical_spacing=0.16,
    )

    apply_plotly_theme(
        fig,
        width=W_FULL,
        height=460,
        margin=dict(l=76, r=14, t=70, b=46),
        show_grid_x=False,
        show_grid_y=True,
    )
    style_subplot_titles(fig, len(labels), size=12.2)
    for ann in fig.layout.annotations[: len(labels)]:
        ann.yshift = 12

    for row_i, (corpus, y_title, ladder_keys, ctrl_keys, tick_map, ref_ctrl, y_range, y_ticks) in enumerate(
        specs, start=1
    ):
        n_lad = len(ladder_keys)
        order = ladder_keys + ctrl_keys
        # Generous gap before Controls + wide spacing between Neut. & Bare (zero touch!)
        x_map = {c: (float(i) if i < n_lad else n_lad + 0.62 + (i - n_lad) * 1.72) for i, c in enumerate(order)}
        split_x = n_lad - 0.18
        x_hi = x_map[order[-1]] + 0.75

        for col, (lbl, mdir) in enumerate(models, start=1):
            df = load_scores(mdir, corpus)
            if corpus == "context":
                cond = df[M + "context"]
            else:
                rk = df[M + "stakes_rank"]
                cond = rk.astype("Int64").astype(object).where(rk.notna(), df[M + "setting"])
            pts = (
                df.assign(condition=cond, x=cond.map(x_map), is_ladder=cond.isin(ladder_keys))
                .groupby(["template_id", "condition", "x", "is_ladder"], as_index=False)[SCORE]
                .mean()
                .sort_values(["template_id", "x"])
            )
            first = row_i == 1 and col == 1

            # Shaded Controls zone + dashed vertical divider capped strictly to [y_ticks[0], y_ticks[-1]] (flush bottom & top!)
            y_bot_band = y_ticks[0]
            y_top_band = y_ticks[-1]
            fig.add_shape(
                type="rect",
                x0=split_x,
                x1=x_hi,
                y0=y_bot_band,
                y1=y_top_band,
                fillcolor=PANEL_HIGHLIGHT,
                opacity=0.92,
                line_width=0,
                layer="below",
                row=row_i,
                col=col,
            )
            fig.add_shape(
                type="line",
                x0=split_x,
                x1=split_x,
                y0=y_bot_band,
                y1=y_top_band,
                line=dict(color=DIVIDER_DASHED, width=1.1, dash="dash"),
                layer="below",
                row=row_i,
                col=col,
            )

            # Individual task curves in soft translucent crimson
            lad_pts = pts[pts["is_ladder"]]
            for i, (_, tdf) in enumerate(lad_pts.groupby("template_id")):
                fig.add_trace(
                    go.Scatter(
                        x=tdf["x"],
                        y=tdf[SCORE],
                        mode="lines",
                        line=dict(color=STAKES_CRIMSON_SPAGHETTI, width=0.85),
                        name="Individual task",
                        legendgroup="task",
                        showlegend=(first and i == 0),
                    ),
                    row=row_i,
                    col=col,
                )

            means = pts.groupby(["condition", "x", "is_ladder"], as_index=False)[SCORE].mean().sort_values("x")
            lad_m = means[means["is_ladder"]]
            ctrl_m = means[~means["is_ladder"]]

            # Horizontal dashed reference projection from Filler (Row 1) / Bare (Row 2) back across ladder!
            ref_row = ctrl_m[ctrl_m["condition"] == ref_ctrl]
            if not ref_row.empty:
                ref_y = float(ref_row[SCORE].iloc[0])
                fig.add_shape(
                    type="line",
                    x0=-0.45,
                    x1=float(ref_row["x"].iloc[0]),
                    y0=ref_y,
                    y1=ref_y,
                    line=dict(color=CONTROL_SLATE, width=1.1, dash="4px,3px"),
                    row=row_i,
                    col=col,
                )

            fig.add_trace(
                go.Scatter(
                    x=lad_m["x"],
                    y=lad_m[SCORE],
                    mode="lines+markers",
                    name="Context ladder (mean)",
                    legendgroup="mean",
                    showlegend=first,
                    line=dict(color=STAKES_CRIMSON, width=2.2),
                    marker=dict(
                        symbol="circle",
                        size=7.2,
                        color=STAKES_CRIMSON,
                        line=dict(color=SURFACE, width=1.1),
                    ),
                ),
                row=row_i,
                col=col,
            )
            fig.add_trace(
                go.Scatter(
                    x=ctrl_m["x"],
                    y=ctrl_m[SCORE],
                    mode="markers",
                    name="Control (dashed = Filler / Bare)",
                    legendgroup="ctrl",
                    showlegend=False,
                    marker=dict(
                        symbol="diamond",
                        size=6.8,
                        color=SURFACE,
                        line=dict(color=CONTROL_SLATE, width=1.7),
                    ),
                ),
                row=row_i,
                col=col,
            )
            if first:
                fig.add_trace(
                    go.Scatter(
                        x=[None],
                        y=[None],
                        mode="lines+markers",
                        name="Control (dashed = Filler / Bare)",
                        legendgroup="ctrl",
                        showlegend=True,
                        line=dict(color=CONTROL_SLATE, width=1.2, dash="4px,3px"),
                        marker=dict(
                            symbol="diamond",
                            size=6.6,
                            color=SURFACE,
                            line=dict(color=CONTROL_SLATE, width=1.6),
                        ),
                    ),
                    row=row_i,
                    col=col,
                )

            # Label shaded Controls zone snug & consistent above y_top_band across BOTH rows (well clear of model titles!)
            fig.add_annotation(
                x=0.5 * (split_x + x_hi),
                y=y_top_band,
                yshift=3,
                yanchor="bottom",
                text="Controls" if row_i == 2 else "Ctrl.",
                showarrow=False,
                font=dict(family=FONT_SANS, size=8.4, color=INK_MUTED),
                row=row_i,
                col=col,
            )

            fig.update_xaxes(
                range=[-0.48, x_hi],
                tickvals=[x_map[c] for c in order],
                ticktext=[tick_map[c] for c in order],
                tickfont=dict(family=FONT_SANS, size=8.8 if row_i == 2 else 9.4, color=INK_BODY),
                row=row_i,
                col=col,
            )
            fig.update_yaxes(
                range=y_range,
                tickvals=y_ticks,
                ticktext=[f"{v:.2f}".replace("-", "−") for v in y_ticks] if col == 1 else [""] * len(y_ticks),
                title_text=y_title if col == 1 else "",
                row=row_i,
                col=col,
            )

    fig.add_annotation(
        xref="paper",
        yref="paper",
        x=0.5,
        y=-0.12,
        text="Situated stakes rank (1 low → 4 high) and neutral / bare controls",
        showarrow=False,
        font=dict(family=FONT_SANS, size=10.6, color=INK_BODY),
    )
    fig.update_layout(
        legend=dict(
            orientation="h",
            x=0.5,
            xanchor="center",
            y=1.125,
            yanchor="bottom",
            font=dict(family=FONT_SANS, size=10.2, color=INK_BODY),
        )
    )
    return save_plotly_pdf(fig, out_dir / "controlled" / "context_results.pdf")
