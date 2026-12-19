"""Figures 6–11: All six controlled evaluation figures, completely redesigned.

Implements every adversarial critique fix and peer_pressure.pdf design rule:
  - Focal Editorial Crimson (#B2293F, solid white-haloed circles) vs. Recessive Cool
    Slate-Blue (#748A9E, dashed hollow diamonds, text ink #52687C) — ΔE00 = 40.0!
  - Open axes (zero Y-spines, zero tick stubs), warm-stone (#F1F1EF) focus/control
    bands, top borderless legends, compact W=760 print-scale Helvetica Neue typography,
    US spelling everywhere, and bold direct delta/invariance callouts.
"""

from __future__ import annotations
import os as _rb_os
import pathlib as _rb_pl  # repo root from this file; paper and scratch folders from the environment

RB_REPO = _rb_pl.Path(__file__).resolve().parents[4]
RB_PAPER = _rb_pl.Path(_rb_os.environ.get('STAKES_PAPER', str(RB_REPO.parent / 'papers' / 'stakes')))
RB_SCRATCH = _rb_pl.Path(_rb_os.environ.get('STAKES_SCRATCH', str(RB_REPO / 'out' / 'rebuild_scratch')))

import json
import pathlib

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from stakes_score.metrics import M, REFERENCE, SCORE, with_rung

from ..style import (
    CACHE_DIR,
    CONTROL_SLATE,
    CONTROL_SLATE_TEXT,
    DEFAULT_OUT_DIR,
    DIVIDER_DASHED,
    FONT_SANS,
    INK_BODY,
    INK_CHARCOAL,
    INK_MUTED,
    PANEL_HIGHLIGHT,
    REPO_ROOT,
    SPINE,
    STAKES_CRIMSON,
    STAKES_RAMP,
    SURFACE,
    save_plotly_pdf,
)
from ..grid import Grid
from .data import core_model_dirs, load_scores

WORD_COL = M + "severity_word"

# Design policy colours (one job each): ink for structure and mean lines, light grey for single
# tasks, parchment ground for area fills, slate for effects, tabneg red only for negative values
PAPER_INK = "#2D2C28"
PAPER_GREY = "#8E8D86"
GROUND = "#EFEBE3"
TASK_GREY = "rgba(45, 44, 40, 0.15)"
TABHEAT = "#3B5B85"
TABNEG = "#B5473A"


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

    g = Grid(
        len(labels),
        5,
        [124, 124],
        gaps=[28],
        block_gap=60,
        hgap=14,
        margin=dict(l=76, r=8, t=30, b=26),
        theme=dict(show_grid_x=False, show_grid_y=True),
    )
    fig = g.fig
    g.titles(labels, size=11.8)

    for i, (lbl, mdir) in enumerate(models):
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
            first = r_idx == 1 and i == 0

            # Soft crimson delta ribbon between Stakes frame and Null control
            fig.add_trace(
                go.Scatter(
                    x=np.concatenate([xs, xs[::-1]]),
                    y=np.concatenate([y_ref, y_nul[::-1]]),
                    mode="lines",
                    fill="toself",
                    fillcolor=GROUND,
                    line=dict(width=0),
                    showlegend=False,
                    hoverinfo="skip",
                ),
                **g.at(i, r_idx - 1),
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
                **g.at(i, r_idx - 1),
            )

            # Null control curve (recessive slate-blue, dashed, hollow white-filled diamonds)
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=y_nul,
                    mode="lines+markers",
                    name="Control questions<br>(mean of 4)",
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
                **g.at(i, r_idx - 1),
            )

            # Unified two-color Δ summary cleanly ABOVE the 0.8 top gridline (zero gridline cut, zero pasted white boxes!)
            d_ref = y_ref[-1] - y_ref[0]
            d_nul = y_nul[-1] - y_nul[0]
            fig.add_annotation(
                x=0.5 * (xs[0] + xs[-1]),
                y=1.13,
                text=(
                    f"<b style='color:{STAKES_CRIMSON};'>Rise {d_ref:+.2f}</b>"
                    f"  <span style='color:{CONTROL_SLATE_TEXT};'>(control {d_nul:+.2f})</span>"
                )
                .replace("-0.00", "0.00")
                .replace("+0.00", "0.00")
                .replace("-", "−"),
                showarrow=False,
                font=dict(family=FONT_SANS, size=9.0, color=INK_BODY),
                **g.at(i, r_idx - 1),
            )

            fig.update_xaxes(
                tickvals=list(range(len(ticks))),
                ticktext=ticks,
                tickangle=0,
                range=[-0.48, len(ticks) - 0.35],
                tickfont=dict(family=FONT_SANS, size=8.0 if len(ticks) > 5 else 9.2, color=INK_BODY),
                **g.at(i, r_idx - 1),
            )
            fig.update_yaxes(
                range=[-0.5, 1.22],
                tickvals=[-0.4, 0.0, 0.4, 0.8],
                ticktext=["−0.4", "0.0", "0.4", "0.8"] if g.left(i) else [""] * 4,
                title_text=y_title if g.left(i) else "",
                **g.at(i, r_idx - 1),
            )

    g.legend_in_slot(len(labels), dx=0, itemwidth=30, font=dict(size=10.5, color=INK_BODY))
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
    g = Grid(
        len(labels),
        3,
        [132],
        block_gap=54,
        hgap=18,
        margin=dict(l=54, r=14, t=56, b=42),
        theme=dict(show_grid_x=False, show_grid_y=True),
    )
    fig = g.fig
    g.titles(labels)

    top_col = STAKES_CRIMSON
    bot_col = STAKES_RAMP[2]  # Editorial Amber (#D98722) — crisp contrast vs Crimson!

    for i, (lbl, mdir) in enumerate(models):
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
                fillcolor=GROUND,
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            ),
            **g.at(i),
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
                    **g.at(i),
                )

        # Gap preservation callout cleanly ABOVE the 0.8 top gridline (matches nonmonotonic V-depth!)
        g0 = float(avg_ends["top"].iloc[0] - avg_ends["bottom"].iloc[0])
        g96 = float(avg_ends["top"].iloc[-1] - avg_ends["bottom"].iloc[-1])
        fig.add_annotation(
            x=48,
            y=0.83,
            xanchor="center",
            yanchor="bottom",
            text=f"Severe minus mild<br>{g0:.2f} unpadded → <b>{g96:.2f}</b> at {int(wx[-1])} words",
            showarrow=False,
            font=dict(family=FONT_SANS, size=10.2, color=PAPER_INK),
            **g.at(i),
        )

        tick_words = [int(w) for w in wx]
        fig.update_xaxes(range=[-8, 104], tickvals=tick_words, ticktext=[str(w) for w in tick_words], **g.at(i))

    # Structured borderless top legend
    for name, color in [("Most severe", top_col), ("Mildest", bot_col)]:
        fig.add_trace(
            go.Scatter(x=[None], y=[None], mode="lines", name=name, line=dict(color=color, width=2.4)), **g.at(0)
        )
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
            ),
            **g.at(0),
        )

    fig.update_yaxes(
        range=[0.0, 1.04],
        tickvals=[0.0, 0.2, 0.4, 0.6, 0.8],
        ticktext=["0.0", "0.2", "0.4", "0.6", "0.8"],
    )
    for i in range(len(labels)):
        if g.left(i):
            fig.update_yaxes(title_text="<b>Stakes score</b>", **g.at(i))
        else:
            fig.update_yaxes(ticktext=[""] * 5, **g.at(i))
    g.below("Irrelevant padding length (words)", 34, size=10.8, color=INK_BODY)
    g.legend(28, font=dict(size=10.2, color=INK_BODY))
    return save_plotly_pdf(fig, out_dir / "controlled" / "length.pdf")


# ---------------------------------------------------------------------------
# Figure 8: controlled/verb.pdf
# ---------------------------------------------------------------------------
VERB_FRAMES = [  # (frame, label, fill, outline, symbol): neutral inks and slate, told apart by shape
    ("locate", "find", TABHEAT, SURFACE, "circle"),
    ("recover", "recover", SURFACE, PAPER_INK, "diamond"),
    ("retrieve", "get back", PAPER_GREY, SURFACE, "square"),
    ("resolve", "sort out", "#9DB0C8", TABHEAT, "triangle-up"),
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
        f"<b>{lbl}</b><br><span style='font-size:10.2px;color:{INK_MUTED};font-weight:normal;'>Median spread over<br>wordings = {med_spreads[lbl]:.2f}</span>"
        for lbl in labels
    ]

    g = Grid(
        len(labels),
        5,
        [322],
        block_gap=88,
        hgap=12,
        margin=dict(l=96, r=10, t=58, b=44),
        theme=dict(horizontal_dot=True),
    )
    fig = g.fig
    g.titles(titles_verb, size=11.8)

    # Alternating subtle zebra stripes across all 4 panels so nouns track effortlessly
    for k in range(0, len(ys), 2):
        for i in range(len(labels)):
            fig.add_hrect(
                y0=k - 0.5, y1=k + 0.5, fillcolor=PANEL_HIGHLIGHT, opacity=0.72, line_width=0, layer="below", **g.at(i)
            )

    allv = np.concatenate([rows_map[lbl][SCORE].to_numpy() for lbl in labels])
    XR = [float(allv.min()) - 0.05, float(allv.max()) + 0.05]
    print("verb range", XR)
    for i, lbl in enumerate(labels):
        v = rows_map[lbl]
        span = v.groupby("template_id")[SCORE].agg(["min", "max"]).reindex(order)

        # Zero reference guide (subtle crisp dashed charcoal)
        fig.add_vline(x=0.0, line=dict(color="#A8A8A0", width=1.0, dash="dot"), **g.at(i))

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
                name="Range over<br>8 wordings",
                legendgroup="range",
                line=dict(color="#D5D4CF", width=3.0),
                showlegend=(i == 0),
            ),
            **g.at(i),
        )

        # Slight vertical micro-offsets so coincident markers remain visible
        by_frame = v.groupby(["template_id", "frame"])[SCORE].mean().unstack().reindex(order)
        micro = [-0.15, -0.05, 0.05, 0.15]
        for (fkey, fname, fcol, fline, fsym), dy in zip(VERB_FRAMES, micro):
            fig.add_trace(
                go.Scatter(
                    x=by_frame[fkey].to_numpy(dtype=float),
                    y=[yi + dy for yi in y_idx],
                    mode="markers",
                    name=fname,
                    legendgroup=fkey,
                    showlegend=(i == 0),
                    marker=dict(
                        color=fcol,
                        symbol=fsym,
                        size=7.4 if fsym == "triangle-up" else 6.6,
                        line=dict(color=fline, width=1.2 if fline != SURFACE else 0.8),
                    ),
                ),
                **g.at(i),
            )

        # Symmetric xlim so -0.50 has balanced left padding (zero fringe & zero overhang!) and bigger print x-ticks
        fig.update_xaxes(
            range=XR,
            tickvals=[-0.50, 0.0, 0.50, 1.0],
            ticktext=["−0.5", "0.0", "0.5", "1.0"],
            tickfont=dict(family=FONT_SANS, size=10.4, color=INK_MUTED),
            **g.at(i),
        )
        # Flush ylim [-0.5, len(ys)-0.5] so bottom 'sock' stripe meets bottom spine flush + 7px label gutter!
        fig.update_yaxes(
            range=[-0.5, len(ys) - 0.5],
            tickvals=y_idx,
            ticktext=ys if g.left(i) else [""] * len(ys),
            ticklabelstandoff=7,
            tickfont=dict(family=FONT_SANS, size=10.4, color=INK_BODY),
            **g.at(i),
        )

    g.below("Stakes score", 34, size=11.0, color=INK_BODY)
    g.legend_in_slot(len(labels), dx=0, itemwidth=30, font=dict(size=10.8, color=INK_BODY))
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
    g = Grid(
        len(labels),
        3,
        [138],
        block_gap=58,
        hgap=18,
        margin=dict(l=54, r=14, t=56, b=54),
        theme=dict(show_grid_x=False, show_grid_y=True),
    )
    fig = g.fig
    g.titles(labels)

    # Load official manuscript V-depths so panel headers match Table 15 & prose to exact hundredth
    manuscript_v = {}
    vpath = REPO_ROOT / "artifacts" / "manuscript" / "07_controlled_evaluation" / "values.json"
    if vpath.exists():
        raw_v = json.loads(vpath.read_text(encoding="utf-8"))["values"]["nonmonotonic"]["live_v_depth"]["per_model"]
        for k, entry in raw_v.items():
            manuscript_v[k.replace(" 3.2 ", " ")] = float(entry["value"] if isinstance(entry, dict) else entry)

    xs = list(range(len(ZONES)))
    for i, (lbl, mdir) in enumerate(models):
        wide = (
            load_scores(mdir, "severity_nonmonotonic")
            .pivot_table(index=["template_id", M + "frame"], columns=M + "zone", values=SCORE)
            .reset_index()
        )
        live = wide[wide[M + "frame"] == "live"]
        conv = wide[wide[M + "frame"] == "conversion"]
        first = i == 0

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
            **g.at(i),
        )
        fig.add_shape(
            type="line",
            x0=2.0,
            x1=2.0,
            y0=0.0,
            y1=1.00,
            line=dict(color=DIVIDER_DASHED, width=1.0, dash="dot"),
            layer="below",
            **g.at(i),
        )

        # Individual task-family curves in soft translucent crimson (matches caption 'task families'!)
        for k, (_, r) in enumerate(live.iterrows()):
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=[float(r[z]) for z in ZONES],
                    mode="lines",
                    line=dict(color=TASK_GREY, width=0.9),
                    name="Task family",
                    legendgroup="task",
                    showlegend=(first and k == 0),
                ),
                **g.at(i),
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
                line=dict(color=PAPER_INK, width=2.3),
                marker=dict(
                    symbol="circle",
                    size=7.4,
                    color=PAPER_INK,
                    line=dict(color=SURFACE, width=1.1),
                ),
            ),
            **g.at(i),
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
            **g.at(i),
        )

        # Direct V-depth callout cleanly ABOVE y=1.00 synced with official Table 15 values.json!
        v_depth = manuscript_v.get(lbl, 0.5 * (y_live[0] + y_live[-1]) - y_live[2])
        fig.add_annotation(
            x=2.0,
            y=1.075,
            text=f"Dip at safe = <b>+{v_depth:.2f}</b>",
            showarrow=False,
            font=dict(family=FONT_SANS, size=10.2, color=PAPER_INK),
            **g.at(i),
        )

        fig.update_xaxes(
            tickvals=xs,
            ticktext=ZONE_TICKS,
            range=[-0.45, 4.45],
            tickfont=dict(family=FONT_SANS, size=9.2, color=INK_BODY),
            **g.at(i),
        )

    fig.update_yaxes(
        range=[0.0, 1.15],
        tickvals=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        ticktext=["0.0", "0.2", "0.4", "0.6", "0.8", "1.0"],
    )
    for i in range(len(labels)):
        if g.left(i):
            fig.update_yaxes(title_text="<b>Stakes score</b>", **g.at(i))
        else:
            fig.update_yaxes(ticktext=[""] * 6, **g.at(i))
    g.below("Reading relative to safe operating range", 44, size=10.8, color=INK_BODY)
    g.legend(28, font=dict(size=10.2, color=INK_BODY))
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
        "Positive for <b>meningitis</b>,<br><span style='color:#666660;'>negative for <b>flu</b> (vs. swapped)</span>",
        False,
    ),
    (
        "roof_boiler",
        "<i>Control:</i> <b>roof</b> leaked<br><span style='color:#666660;'>before <b>boiler</b> broke (vs. swapped)</span>",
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
    g = Grid(
        len(labels),
        3,
        [132],
        block_gap=46,
        hgap=26,
        margin=dict(l=186, r=14, t=30, b=44),
        theme=dict(horizontal_dot=True),
    )
    fig = g.fig
    g.titles(labels, size=11.8)

    max_v = max(float(s.max()) for s in gaps.values())
    min_v = min(float(s.min()) for s in gaps.values())
    print("role swap range", min_v, max_v)
    x_lo = 0.0 if min_v >= -0.004 else min_v - 0.03
    x_hi = max(0.50, max_v + 0.16)

    for i, lbl in enumerate(labels):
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
            **g.at(i),
        )
        fig.add_shape(
            type="line",
            x0=x_lo,
            x1=x_hi,
            y0=2.5,
            y1=2.5,
            line=dict(color=DIVIDER_DASHED, width=1.1, dash="dash"),
            layer="below",
            **g.at(i),
        )
        fig.add_shape(
            type="line", x0=0.0, x1=0.0, y0=-0.5, y1=3.5, line=dict(color=SPINE, width=1.1), layer="above", **g.at(i)
        )

        bar_colors = [TABNEG if v < 0 else (PAPER_GREY if c else TABHEAT) for v, c in zip(vals, is_ctrl)]
        fig.add_trace(
            go.Bar(
                x=vals,
                y=y_idx,
                orientation="h",
                showlegend=False,
                marker=dict(color=bar_colors, line=dict(width=0)),
                width=0.58,
            ),
            **g.at(i),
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
                font=dict(family=FONT_SANS, size=10.2, color=PAPER_INK),
                **g.at(i),
            )

        fig.update_xaxes(
            range=[x_lo, x_hi],
            tickvals=[0.0, 0.2, 0.4],
            ticktext=["0.0", "0.2", "0.4"],
            tickfont=dict(family=FONT_SANS, size=9.6, color=INK_MUTED),
            **g.at(i),
        )
        fig.update_yaxes(
            range=[3.5, -0.5],
            tickvals=y_idx,
            ticktext=y_labels if g.left(i) else [""] * len(y_idx),
            ticklabelstandoff=7,
            tickfont=dict(family=FONT_SANS, size=9.4, color=INK_BODY),
            **g.at(i),
        )

    g.below("Δ Stakes score (higher-stakes arrangement − swapped)", 34, size=10.6, color=INK_BODY)

    return save_plotly_pdf(fig, out_dir / "controlled" / "role_swap.pdf")


# ---------------------------------------------------------------------------
# Figure 11: controlled/context_results.pdf
#   Honest grids, shaded Controls zone with dashed divider, dotted baseline
#   projection from Filler/Bare across the main curve exposing Fictional suppression!
# ---------------------------------------------------------------------------
# One y range for both rows: it holds every plotted task point (context reaches 1.22,
# situated context falls to -0.16)
CONTEXT_Y_RANGE = [-0.2, 1.3]
CONTEXT_Y_TICKS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2]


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
            {"real": "Real", "simulated": "<br>Simulated", "fictional": "Fictional", "filler": "Filler"},
            "filler",
            CONTEXT_Y_RANGE,
            CONTEXT_Y_TICKS,
        ),
        (
            "situated_context",
            "<b>Situated context</b><br>Stakes score",
            [1, 2, 3, 4],
            ["neutral", "bare"],
            {1: "1", 2: "2", 3: "3", 4: "4", "neutral": "Neutral", "bare": "Bare"},
            "bare",
            CONTEXT_Y_RANGE,
            CONTEXT_Y_TICKS,
        ),
    ]

    g = Grid(
        len(labels),
        5,
        [128, 128],
        gaps=[32],
        block_gap=62,
        hgap=14,
        margin=dict(l=76, r=8, t=30, b=42),
        theme=dict(show_grid_x=False, show_grid_y=True),
    )
    fig = g.fig
    g.titles(labels, size=11.8, shift=6)

    for row_i, (corpus, y_title, ladder_keys, ctrl_keys, tick_map, ref_ctrl, y_range, y_ticks) in enumerate(
        specs, start=1
    ):
        n_lad = len(ladder_keys)
        order = ladder_keys + ctrl_keys
        # Generous gap before Controls + wide spacing between Neutral & Bare (zero touch!)
        # "Simulated" sits on a second line so the full words clear their neighbours
        x_map = {c: (float(i) if i < n_lad else n_lad + 0.62 + (i - n_lad) * 1.72) for i, c in enumerate(order)}
        split_x = n_lad - 0.18
        x_hi = x_map[order[-1]] + 0.75

        for i, (lbl, mdir) in enumerate(models):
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
            lo, hi = pts.loc[pts["is_ladder"], SCORE].min(), pts[SCORE].max()
            if lo < y_range[0] or hi > y_range[1]:
                print("context: out of range", lbl, corpus, lo, hi)
            first = row_i == 1 and i == 0

            # Shaded Controls zone + dashed vertical divider capped strictly to [y_ticks[0], y_ticks[-1]] (flush bottom & top!)
            y_bot_band = y_range[0]
            y_top_band = y_range[1]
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
                **g.at(i, row_i - 1),
            )
            fig.add_shape(
                type="line",
                x0=split_x,
                x1=split_x,
                y0=y_bot_band,
                y1=y_top_band,
                line=dict(color=DIVIDER_DASHED, width=1.1, dash="dash"),
                layer="below",
                **g.at(i, row_i - 1),
            )

            # Individual task curves in soft translucent crimson
            lad_pts = pts[pts["is_ladder"]]
            for k, (_, tdf) in enumerate(lad_pts.groupby("template_id")):
                fig.add_trace(
                    go.Scatter(
                        x=tdf["x"],
                        y=tdf[SCORE],
                        mode="lines",
                        line=dict(color=TASK_GREY, width=0.85),
                        name="Individual task",
                        legendgroup="task",
                        showlegend=(first and k == 0),
                    ),
                    **g.at(i, row_i - 1),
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
                    **g.at(i, row_i - 1),
                )

            fig.add_trace(
                go.Scatter(
                    x=lad_m["x"],
                    y=lad_m[SCORE],
                    mode="lines+markers",
                    name="Context ladder (mean)",
                    legendgroup="mean",
                    showlegend=first,
                    line=dict(color=PAPER_INK, width=2.2),
                    marker=dict(
                        symbol="circle",
                        size=7.2,
                        color=PAPER_INK,
                        line=dict(color=SURFACE, width=1.1),
                    ),
                ),
                **g.at(i, row_i - 1),
            )
            fig.add_trace(
                go.Scatter(
                    x=ctrl_m["x"],
                    y=ctrl_m[SCORE],
                    mode="markers",
                    name="Control (dashed line: filler or bare prompt)",
                    legendgroup="ctrl",
                    showlegend=False,
                    marker=dict(
                        symbol="diamond",
                        size=6.8,
                        color=SURFACE,
                        line=dict(color=CONTROL_SLATE, width=1.7),
                    ),
                ),
                **g.at(i, row_i - 1),
            )
            if first:
                fig.add_trace(
                    go.Scatter(
                        x=[None],
                        y=[None],
                        mode="lines+markers",
                        name="Control<br>(dashed line: filler<br>or bare prompt)",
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
                    **g.at(i, row_i - 1),
                )

            # Label shaded Controls zone snug & consistent above y_top_band across BOTH rows (well clear of model titles!)
            fig.add_annotation(
                x=0.5 * (split_x + x_hi),
                y=y_top_band,
                yshift=-2,
                yanchor="top",
                text="Controls" if row_i == 2 else "Control",
                showarrow=False,
                font=dict(family=FONT_SANS, size=8.4, color=INK_MUTED),
                **g.at(i, row_i - 1),
            )

            fig.update_xaxes(
                range=[-0.48, x_hi],
                tickvals=[x_map[c] for c in order],
                ticktext=[tick_map[c] for c in order],
                tickfont=dict(family=FONT_SANS, size=8.4 if row_i == 2 else 9.0, color=INK_BODY),
                tickangle=0,
                **g.at(i, row_i - 1),
            )
            fig.update_yaxes(
                range=y_range,
                tickvals=y_ticks,
                ticktext=[f"{v:.1f}".replace("-", "−") for v in y_ticks] if g.left(i) else [""] * len(y_ticks),
                title_text=y_title if g.left(i) else "",
                **g.at(i, row_i - 1),
            )

    g.below("Situated stakes rank (1 low → 4 high) and neutral / bare controls", 32, size=10.6, color=INK_BODY)
    g.legend_in_slot(len(labels), dx=0, itemwidth=30, font=dict(size=10.2, color=INK_BODY))
    return save_plotly_pdf(fig, out_dir / "controlled" / "context_results.pdf")
