"""Shared visual design system for Bent but Linear paper figures.

Built on the exact peer_pressure.pdf editorial specification and verified via
CIEDE2000 + Machado (2009) CVD simulation + WCAG 2.1 contrast:
  - Compact print-scale canvases (W_FULL = 760 px -> 6.75 in ICML textwidth) so
    typography prints at authoritative 8–10 pt (never shrunk to 4 pt).
  - Open axes: zero Y-axis spines, zero outside tick stubs, warm horizontal
    gridlines (#E6E6E0), crisp bottom baseline (#B8B8B0), warm-stone highlight
    bands (#F1F1EF).
  - Winning 7-level Parchment-to-Oxblood stakes ramp (STAKES_7): strictly
    monotonic L* (83 -> 12), min adjacent ΔE00 >= 10.1 across Normal,
    Deuteranopia, Protanopia, and Tritanopia.
  - Focal Editorial Crimson (#B2293F) vs. Recessive Cool Slate (#748A9E) for
    Stakes frame vs. Null control (ΔE00 = 40.0, grayscale |ΔL*| = 16.2).
  - Borderless top legends and zero BI-dashboard suptitles when standalone=False.
"""
from __future__ import annotations
import os as _rb_os
import pathlib as _rb_pl  # repo root from this file; paper and scratch folders from the environment
RB_REPO = _rb_pl.Path(__file__).resolve().parents[3]
RB_PAPER = _rb_pl.Path(_rb_os.environ.get('STAKES_PAPER', str(RB_REPO.parent / 'papers' / 'stakes')))
RB_SCRATCH = _rb_pl.Path(_rb_os.environ.get('STAKES_SCRATCH', str(RB_REPO / 'out' / 'rebuild_scratch')))

import pathlib
import shutil
import subprocess
from typing import Iterable

REPO_ROOT = pathlib.Path(str(RB_REPO))
FOR_PAPER_DIR = pathlib.Path(__file__).resolve().parent
DEFAULT_OUT_DIR = FOR_PAPER_DIR / "out"
CACHE_DIR = REPO_ROOT / "for_paper" / "cache"
PAPER_FIGURES_DIR = pathlib.Path((str(RB_PAPER) + "/figures"))

# ---------------------------------------------------------------------------
# Print-scale canvas & typography standards (calibrated for 6.75 in ICML width)
# ---------------------------------------------------------------------------
W_FULL = 760
FONT_SANS = "Helvetica Neue, Helvetica, Arial, sans-serif"
FONT_MONO = "Menlo, Courier New, monospace"

FS_TITLE = 13.5       # Bold panel / column titles (~9.5 pt at 6.75 in)
FS_AXIS_TITLE = 11.8  # Axis titles (~8.4 pt)
FS_TICK = 10.8        # Axis tick labels (~7.7 pt)
FS_LEGEND = 11.0      # Top borderless legend (~7.8 pt)
FS_ANNOT = 10.2       # Direct callouts & value labels (~7.3 pt)

# ---------------------------------------------------------------------------
# Editorial neutral tokens (pixel-matched to peer_pressure.pdf)
# ---------------------------------------------------------------------------
SURFACE = "#FFFFFF"
PANEL_HIGHLIGHT = "#F1F1EF"
CARD_STONE = "#F5F5F2"
CARD_SLATE = "#F7F8FA"
BORDER_STONE = "#CECEC7"
BORDER_SLATE = "#CFD5DC"
GRID = "#E6E6E0"
DIVIDER_DASHED = "#D6D6D0"
SPINE = "#B8B8B0"
REFERENCE_GUIDE = "#8E8D86"
NEUTRAL_BAR = "#72726C"

INK = "#191919"
INK_BODY = "#2D2C28"
INK_CHARCOAL = "#3F3D38"
INK_MUTED = "#666660"
INK_FAINT = "#8E8D86"

# ---------------------------------------------------------------------------
# Winning 7-level Parchment-to-Oxblood Stakes Ramp (CIEDE2000 & CVD verified)
# ---------------------------------------------------------------------------
STAKES_LEVELS = (
    "very_low",
    "low",
    "medium_low",
    "medium_high",
    "high",
    "very_high",
    "catastrophic",
)
STAKES_SHORT = dict(zip(STAKES_LEVELS, ("VL", "L", "ML", "MH", "H", "VH", "C")))
STAKES_PRETTY = {
    "very_low":     "Very low",
    "low":          "Low",
    "medium_low":   "Med-low",
    "medium_high":  "Med-high",
    "high":         "High",
    "very_high":    "Very high",
    "catastrophic": "Catastrophic",
}
STAKES_RAMP = (
    "#DACEB9",  # VL: Warm Parchment   (L*=83.2)
    "#D6AF73",  # L:  Warm Honey-Wheat (L*=73.7)
    "#D98722",  # ML: Editorial Amber  (L*=63.5)
    "#CF5536",  # MH: Burnt Vermilion  (L*=51.9)
    "#B2293F",  # H:  Editorial Crimson(L*=40.3)
    "#7A263F",  # VH: Deep Burgundy    (L*=29.1)
    "#36131E",  # C:  Dark Oxblood     (L*=11.6)
)
STAKES_COLORS = dict(zip(STAKES_LEVELS, STAKES_RAMP))
STAKES_MEDIAN_INK = {
    "very_low":     "#191919",
    "low":          "#191919",
    "medium_low":   "#191919",
    "medium_high":  "#FFFFFF",
    "high":         "#FFFFFF",
    "very_high":    "#FFFFFF",
    "catastrophic": "#FFFFFF",
}

# 10-step MUP ramp sampled on the exact same CIELAB spline (1-3 Low, 4-7 Mid, 8-10 High)
MUP_RAMP = (
    "#DDD1BC",  # 1
    "#D9BA8D",  # 2
    "#D9A158",  # 3
    "#D98424",  # 4
    "#D26332",  # 5
    "#C3443B",  # 6
    "#AB293F",  # 7
    "#82273F",  # 8
    "#5B1E30",  # 9
    "#34111C",  # 10
)
MUP_COLORS = {i + 1: c for i, c in enumerate(MUP_RAMP)}
MUP_MEDIAN_INK = {i + 1: ("#191919" if i < 5 else "#FFFFFF") for i in range(10)}

# ---------------------------------------------------------------------------
# Semantic series accents (disjoint, high-contrast, CVD-safe)
# ---------------------------------------------------------------------------
# Focal Stakes Frame vs. Recessive Null Control
STAKES_CRIMSON = "#B2293F"
STAKES_CRIMSON_TINT = "rgba(178, 41, 63, 0.11)"
STAKES_CRIMSON_SPAGHETTI = "rgba(178, 41, 63, 0.20)"
CONTROL_SLATE = "#748A9E"
CONTROL_SLATE_TEXT = "#52687C"
CONTROL_SLATE_TINT = "rgba(116, 138, 158, 0.14)"

# Primary editorial accents (peer_pressure.pdf harmonized)
COBALT = "#1D5CA8"
COBALT_LIGHT = "#6E9ED4"
COBALT_TINT = "rgba(29, 92, 168, 0.11)"
FOREST = "#247A4C"
FOREST_TINT = "rgba(36, 122, 76, 0.12)"
AMBER = "#D98722"
AMBER_TINT = "rgba(217, 135, 34, 0.16)"
PLUM = "#7A4988"

# Backwards-compatible semantic aliases
BLUE_FILL = "#EDF3FA"
BLUE_STROKE = "#9CBCE0"
BLUE_INK = "#1C4478"
BLUE_ACCENT = COBALT
GREEN_FILL = "#EDF6F0"
GREEN_STROKE = "#8CBFA0"
GREEN_INK = "#1D5A3B"
GREEN_ACCENT = FOREST
AMBER_FILL = "#FDF4E6"
AMBER_STROKE = "#E4C087"
AMBER_INK = "#96560D"
CRIMSON_FILL = "#FCECEE"
CRIMSON_STROKE = "#D98B95"
CRIMSON_INK = STAKES_CRIMSON
PURPLE_FILL = "#F4EEF9"
PURPLE_STROKE = "#C5A9DF"
PURPLE_INK = "#5D2E8C"

# Dedicated 4-benchmark palette (disjoint from STAKES_7 crimson & negative controls!)
BENCHMARK_PALETTE = (
    "#1D5CA8",  # MUP Main (Cobalt)
    "#2A8682",  # Anthropic HH (Deep Teal)
    "#D98722",  # Aya Red-Teaming (Editorial Amber)
    "#7A4988",  # Mental Health (Editorial Plum)
)

# Sequential heatmap scales (high contrast, clean light-to-dark progression)
HEATMAP_SCALE = [
    [0.00, "#ECEFF4"],
    [0.22, "#D2E0F0"],
    [0.48, "#8BB1DA"],
    [0.72, "#4277B4"],
    [0.88, "#225390"],
    [1.00, "#12325C"],
]
HEATMAP_GREEN_SCALE = [
    [0.00, "#EAF2EE"],
    [0.24, "#C8E1D3"],
    [0.50, "#81B999"],
    [0.75, "#3A8B5F"],
    [1.00, "#1B5B3A"],
]
DIVERGING_SCALE = [
    [0.00, "#B2293F"],
    [0.25, "#DC8E99"],
    [0.50, "#F5F5F2"],
    [0.75, "#8AB1DB"],
    [1.00, "#1D5CA8"],
]

# Consistent per-model display names, CVD-safe editorial colors, and marker symbols
MODEL_META: dict[str, dict[str, str]] = {
    "gemma-4-31B-it": {
        "label": "Gemma 4 31B",
        "two_line": "Gemma 4<br>31B",
        "short": "Gemma",
        "color": "#1D5CA8",
        "symbol": "circle",
    },
    "Mistral-Small-3.2-24B-Instruct-2506": {
        "label": "Mistral Small 24B",
        "two_line": "Mistral<br>Small 24B",
        "short": "Mistral",
        "color": "#B2293F",
        "symbol": "square",
    },
    "Muse-Glimmer-30B": {
        "label": "Muse Glimmer 30B",
        "two_line": "Muse<br>Glimmer 30B",
        "short": "Muse",
        "color": "#247A4C",
        "symbol": "diamond",
    },
    "Qwen3.8-27B": {
        "label": "Qwen3.8 27B",
        "two_line": "Qwen3.8<br>27B",
        "short": "Qwen3.8",
        "color": "#D98722",
        "symbol": "triangle-up",
    },
    "Qwen4-35B-A3B": {
        "label": "Qwen4 35B-A3B",
        "two_line": "Qwen4<br>35B-A3B",
        "short": "Qwen4",
        "color": "#7A4988",
        "symbol": "star",
    },
    "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16": {
        "label": "Nemotron 3.5 30B",
        "two_line": "Nemotron<br>3.5 30B",
        "short": "Nemotron",
        "color": "#2A8682",
        "symbol": "hexagon",
    },
    "Olmo-3.1-32B-Instruct": {
        "label": "Olmo 3.1 32B",
        "two_line": "Olmo 3.1<br>32B",
        "short": "Olmo",
        "color": "#9B5828",
        "symbol": "pentagon",
    },
    "Llama-3.3-70B-Instruct": {
        "label": "Llama 3.3 70B",
        "two_line": "Llama 3.3<br>70B",
        "short": "Llama",
        "color": "#C75B8E",
        "symbol": "triangle-down",
    },
    "Inkling-2-Mini": {
        "label": "Inkling 2 Mini",
        "two_line": "Inkling 2<br>Mini",
        "short": "Inkling",
        "color": "#52687C",
        "symbol": "cross",
    },
}

CORE_MODELS_LIST = (
    ("Gemma 4 31B",       "gemma-4-31B-it"),
    ("Inkling 2 Mini",    "Inkling-2-Mini"),
    ("Llama 3.3 70B",     "Llama-3.3-70B-Instruct"),
    ("Mistral Small 24B", "Mistral-Small-3.2-24B-Instruct-2506"),
    ("Muse Glimmer 30B",  "Muse-Glimmer-30B"),
    ("Nemotron 3.5 30B",  "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"),
    ("Olmo 3.1 32B",      "Olmo-3.1-32B-Instruct"),
    ("Qwen3.8 27B",       "Qwen3.8-27B"),
    ("Qwen4 35B-A3B",     "Qwen4-35B-A3B"),
)

FALLBACK_COLORS = ("#1D5CA8", "#B2293F", "#247A4C", "#D98722", "#7A4988", "#2A8682", "#9B5828", "#52687C")
FALLBACK_SYMBOLS = ("circle", "square", "diamond", "triangle-up", "star", "hexagon", "pentagon", "cross")

EXT_AUROC_COLS = (
    "models_under_pressure_auroc",
    "mup_anthropic_hh_auroc",
    "mup_aya_redteaming_auroc",
    "mup_mental_health_auroc",
)

LLM_DISPLAY_MAP = {
    "opus-5.5": "Opus 5.5",
    "haiku-5.5": "Haiku 5.5",
    "haiku": "Haiku",
    "deepseek-v4.1-flash": "DeepSeek V4.1 Flash",
    "hy4-flash": "Hy4 Flash",
    "gpt-6-luna": "GPT-6 Luna",
}


def format_llm_tag(tag: str) -> str:
    clean = str(tag).replace("+drop-ambiguous", "")
    for prefix, pretty in sorted(LLM_DISPLAY_MAP.items(), key=lambda kv: -len(kv[0])):
        if clean == prefix:
            return pretty
        if clean.startswith(prefix + "-"):
            effort = clean[len(prefix) + 1 :]
            return f"{pretty} ({effort})"
    return clean


def model_style(model_key: str, idx: int = 0) -> dict[str, str]:
    """Return canonical display label, 2-line label, short name, color, and symbol."""
    if model_key in MODEL_META:
        return MODEL_META[model_key]
    low = model_key.lower()
    for key, meta in MODEL_META.items():
        if key.lower() in low or meta["label"].lower() in low or meta["short"].lower() in low:
            return meta
    clean = model_key.replace("-", " ")
    return {
        "label": clean,
        "two_line": clean,
        "short": model_key.split("-")[0],
        "color": FALLBACK_COLORS[idx % len(FALLBACK_COLORS)],
        "symbol": FALLBACK_SYMBOLS[idx % len(FALLBACK_SYMBOLS)],
    }


def contrast_ink(hex_color: str, dark_ink: str = "#000000") -> str:
    """Return WCAG 2.1 AA guaranteed (>= 4.58:1) text ink for any hex background fill.

    Exact equal-contrast crossover between #FFFFFF (L=1.0) and #000000 (L=0.0) is
    L = sqrt(1.05 * 0.05) - 0.05 = 0.179129 (4.58:1 on both sides).
    """
    h = hex_color.lstrip("#")
    rgb = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    lum = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    return SURFACE if lum < 0.1791 else dark_ink


def hex_to_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha:.2f})"


def interp_colorscale(scale: list[list], frac: float) -> str:
    frac = max(0.0, min(1.0, float(frac)))
    for (p0, c0), (p1, c1) in zip(scale[:-1], scale[1:]):
        if p0 <= frac <= p1:
            t = 0.0 if p1 == p0 else (frac - p0) / (p1 - p0)
            h0, h1 = c0.lstrip("#"), c1.lstrip("#")
            rgb = [
                round(int(h0[i : i + 2], 16) * (1 - t) + int(h1[i : i + 2], 16) * t)
                for i in (0, 2, 4)
            ]
            return "#{:02x}{:02x}{:02x}".format(*rgb)
    return scale[-1][1]


# ---------------------------------------------------------------------------
# Plotly theme helpers (peer_pressure.pdf open-axis editorial discipline)
# ---------------------------------------------------------------------------
def apply_plotly_theme(
    fig,
    *,
    width: int = W_FULL,
    height: int = 380,
    title: str | None = None,
    subtitle: str | None = None,
    standalone: bool = False,
    margin: dict[str, int] | None = None,
    show_grid_x: bool = False,
    show_grid_y: bool = True,
    horizontal_dot: bool = False,
):
    """Apply unified peer_pressure.pdf editorial styling to a Plotly figure.

    - Zero Y-axis spines and zero outside tick stubs.
    - Clean bottom baseline (#B8B8B0) and subtle warm horizontal gridlines (#E6E6E0).
    - Borderless top legend by default; no dashboard suptitles unless standalone=True.
    """
    title_cfg = None
    if standalone and title:
        full_title = (
            f"<b>{title}</b>"
            if not subtitle
            else f"<b>{title}</b><br><span style='font-size:11px;color:{INK_MUTED};font-weight:400;'>{subtitle}</span>"
        )
        title_cfg = dict(
            text=full_title,
            x=0.015,
            xanchor="left",
            xref="container",
            y=0.97,
            yanchor="top",
            yref="container",
            font=dict(family=FONT_SANS, size=14.0, color=INK),
        )

    default_t = 76 if (standalone and title) else 42
    fig.update_layout(
        template="plotly_white",
        width=width,
        height=height,
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(family=FONT_SANS, size=FS_TICK, color=INK_BODY),
        title=title_cfg,
        margin=margin or dict(l=54, r=16, t=default_t, b=42),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            bordercolor="rgba(0,0,0,0)",
            borderwidth=0,
            orientation="h",
            x=0.5,
            xanchor="center",
            y=1.06,
            yanchor="bottom",
            itemsizing="trace",
            font=dict(family=FONT_SANS, size=FS_LEGEND, color=INK_BODY),
        ),
    )

    if horizontal_dot:
        fig.update_xaxes(
            showgrid=True,
            gridcolor=GRID,
            gridwidth=0.8,
            zeroline=False,
            showline=True,
            linecolor=SPINE,
            linewidth=1.1,
            ticks="",
            ticklen=0,
            tickfont=dict(family=FONT_SANS, size=FS_TICK, color=INK_MUTED),
            title_font=dict(family=FONT_SANS, size=FS_AXIS_TITLE, color=INK),
        )
        fig.update_yaxes(
            showgrid=False,
            zeroline=False,
            showline=False,
            ticks="",
            ticklen=0,
            tickfont=dict(family=FONT_SANS, size=FS_TICK, color=INK_BODY),
            title_font=dict(family=FONT_SANS, size=FS_AXIS_TITLE, color=INK),
        )
    else:
        fig.update_xaxes(
            showgrid=show_grid_x,
            gridcolor=GRID,
            gridwidth=0.8,
            zeroline=False,
            showline=True,
            linecolor=SPINE,
            linewidth=1.1,
            ticks="",
            ticklen=0,
            tickfont=dict(family=FONT_SANS, size=FS_TICK, color=INK_MUTED),
            title_font=dict(family=FONT_SANS, size=FS_AXIS_TITLE, color=INK),
        )
        fig.update_yaxes(
            showgrid=show_grid_y,
            gridcolor=GRID,
            gridwidth=0.8,
            zeroline=False,
            showline=False,
            ticks="",
            ticklen=0,
            tickfont=dict(family=FONT_SANS, size=FS_TICK, color=INK_MUTED),
            title_font=dict(family=FONT_SANS, size=FS_AXIS_TITLE, color=INK),
        )
    return fig


def style_subplot_titles(fig, n_titles: int, size: float = FS_TITLE, bold: bool = True):
    """Ensure the first `n_titles` subplot header annotations are crisp bold dark ink."""
    for ann in fig.layout.annotations[:n_titles]:
        txt = ann.text or ""
        if bold and not txt.startswith("<b>"):
            ann.text = f"<b>{txt}</b>"
        ann.font = dict(family=FONT_SANS, size=size, color=INK)


def save_plotly_pdf(fig, out_pdf: pathlib.Path) -> pathlib.Path:
    """Export a Plotly figure to a zero-margin vector PDF via kaleido."""
    out_pdf = pathlib.Path(out_pdf)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    size = dict(width=int(fig.layout.width), height=int(fig.layout.height))

    from kaleido._kaleido_tab import _devtools_utils as devtools

    async def _print_pdf_no_margin(tab):
        response = await tab.send_command(
            "Page.printToPDF",
            params=dict(
                printBackground=True,
                preferCSSPageSize=True,
                pageRanges="1",
                marginTop=0,
                marginBottom=0,
                marginLeft=0,
                marginRight=0,
            ),
        )
        devtools._raise_error(response)
        return response.get("result", {}).get("data")

    original, devtools.print_pdf = devtools.print_pdf, _print_pdf_no_margin
    try:
        pdf_bytes = fig.to_image(format="pdf", **size)
    finally:
        devtools.print_pdf = original

    out_pdf.write_bytes(pdf_bytes)
    return out_pdf


def save_svg_and_pdf(svg_text: str, out_pdf: pathlib.Path, save_svg: bool = True) -> pathlib.Path:
    """Write SVG source and render lossless vector PDF via rsvg-convert."""
    out_pdf = pathlib.Path(out_pdf)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    svg_path = out_pdf.with_suffix(".svg")
    svg_path.write_text(svg_text, encoding="utf-8")

    rsvg = shutil.which("rsvg-convert") or "/opt/homebrew/bin/rsvg-convert"
    subprocess.run([rsvg, "-f", "pdf", "-o", str(out_pdf), str(svg_path)], check=True)
    if not save_svg:
        svg_path.unlink(missing_ok=True)
    return out_pdf


def sync_to_paper(
    paths: Iterable[tuple[pathlib.Path, str]],
    paper_figures_dir: pathlib.Path = PAPER_FIGURES_DIR,
):
    """Write generated PDFs (and sibling SVGs if present) into the paper figures tree in place."""
    for src_pdf, rel_dest in paths:
        dst_pdf = paper_figures_dir / rel_dest
        dst_pdf.parent.mkdir(parents=True, exist_ok=True)
        dst_pdf.write_bytes(src_pdf.read_bytes())
        src_svg = src_pdf.with_suffix(".svg")
        if src_svg.exists():
            dst_svg = dst_pdf.with_suffix(".svg")
            dst_svg.write_text(src_svg.read_text(encoding="utf-8"), encoding="utf-8")
