"""One visual language for every figure in the stakes paper.

Import and call ``use()`` before building a figure. Sizes are in points at print
size: build every figure at its printed width (``COL`` = 3.25 in or ``FULL`` =
6.75 in) and include it in LaTeX at ``\\linewidth`` with no scaling.

Colour does one job each:
  * stakes level  -> ``LEVELS`` ramp, sand to oxblood (ordinal, 7 steps)
  * models        -> quiet neutral ``CONTEXT``; one model or method in ``ACCENT``
  * extra series  -> ``SERIES`` (accent, teal, ochre), at most three, never with the ramp
  * gain / loss   -> ``GAIN`` (accent) / ``LOSS`` (oxblood), grey midpoint
Text always wears ink tokens, never a data colour. The rules live in DESIGN.md.
"""

from __future__ import annotations

import os
import shutil
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# ---------------------------------------------------------------- page geometry
COL = 3.25  # one ICML column, inches
FULL = 6.75  # two columns, inches

# ---------------------------------------------------------------- type scale (pt, at print size)
FS_LETTER = 8.5  # panel letter, bold
FS_TITLE = 7.5  # panel title (a takeaway sentence), bold
FS_LABEL = 7.0  # axis titles, direct labels
FS_TICK = 6.5  # tick labels
FS_NOTE = 6.5  # annotations, values on marks, footnotes in the plot
FS_MIN = 6.5  # nothing smaller, ever

# ---------------------------------------------------------------- neutrals (warm greys)
SURFACE = "#FFFFFF"
INK = "#1E1D1A"  # titles, direct labels
INK_2 = "#4A4842"  # axis titles, annotations
INK_3 = "#76736B"  # tick labels, reference-line names
CONTEXT = "#B9B6AD"  # every model or comparator that is not the focus
CONTEXT_DARK = "#8F8C83"  # a comparator that must stay visible (median, range ends)
BAND = "#DEDBD3"  # range bars and uncertainty bands (must read at print)
BAND_LIGHT = "#F2F1EC"  # highlight rows, stage shading behind data
GRID = "#E6E4DE"  # hairline grid
BASELINE = "#A9A69D"  # the one axis line kept

# ---------------------------------------------------------------- stakes ramp: sand -> oxblood
# OKLCH L 0.775 -> 0.29 in equal steps, hue 58 -> 19 deg (spread 39 deg), validated
# with the dataviz validator in --ordinal mode: monotone, every adjacent dL >= 0.06,
# light end 2.06:1 on white, one hue. Adjacent steps are close for colour-blind
# readers, so a level is never named by colour alone (position or label too).
LEVEL_KEYS = ("very_low", "low", "medium_low", "medium_high", "high", "very_high", "catastrophic")
LEVEL_NAMES = ("Very low", "Low", "Medium-low", "Medium-high", "High", "Very high", "Catastrophic")
LEVEL_SHORT = ("VL", "L", "ML", "MH", "H", "VH", "C")
LEVELS = ("#D4AD90", "#CA8D68", "#C16940", "#B3431B", "#9D1E07", "#790D13", "#520D16")

# ---------------------------------------------------------------- accent and series
ACCENT = "#2357A8"  # the one thing the figure is about: our probe, the focal model
SERIES = ("#2357A8", "#1F9A8E", "#B5731A")  # accent, teal, ochre; validated all-pairs
GAIN, LOSS = ACCENT, LEVELS[4]  # diverging poles; midpoint is INK_3 grey

# ---------------------------------------------------------------- models
MODELS = ("Gemma", "Inkling", "Llama", "Mistral", "Muse", "Nemotron", "Olmo", "Qwen3.8", "Qwen4")
MODEL_FULL = {
    "Gemma": "Gemma 4 31B",
    "Inkling": "Inkling 2 Mini",
    "Llama": "Llama 3.3 70B",
    "Mistral": "Mistral Small 24B",
    "Muse": "Muse Glimmer 30B",
    "Nemotron": "Nemotron 3.5 30B",
    "Olmo": "Olmo 3.1 32B",
    "Qwen3.8": "Qwen3.8 27B",
    "Qwen4": "Qwen4 35B-A3B",
}

# ---------------------------------------------------------------- marks (pt)
LW_DATA = 1.2  # a focal line
LW_CONTEXT = 0.6  # a context line (one of many models)
LW_REF = 0.7  # reference line (chance, baseline), dashed
LW_GRID = 0.4
LW_AXIS = 0.6
MS = 4.0  # marker diameter for a focal point
MS_SMALL = 2.8  # marker diameter for context points
RING = 0.6  # white ring around every marker
DASH_REF = (0, (3, 2))


def _register_fonts() -> None:
    for p in ("/System/Library/Fonts/HelveticaNeue.ttc",):
        if os.path.exists(p):
            fm.fontManager.addfont(p)


def use() -> None:
    """Apply the rcParams. Call once per script, before creating figures."""
    _register_fonts()
    plt.rcParams.update(
        {
            # fonts: one family; math in the same family so rho and R^2 never fall back to DejaVu
            "font.family": "Helvetica Neue",
            "font.size": FS_LABEL,
            "mathtext.fontset": "custom",
            "mathtext.rm": "Helvetica Neue",
            "mathtext.it": "Helvetica Neue:italic",
            "mathtext.bf": "Helvetica Neue:bold",
            "mathtext.sf": "Helvetica Neue",
            "mathtext.cal": "Helvetica Neue",
            "mathtext.default": "regular",
            "axes.unicode_minus": True,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            # text colours and sizes
            "text.color": INK,
            "axes.titlesize": FS_TITLE,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 4,
            "axes.titlecolor": INK,
            "axes.labelsize": FS_LABEL,
            "axes.labelcolor": INK_2,
            "axes.labelpad": 2.5,
            "xtick.labelsize": FS_TICK,
            "ytick.labelsize": FS_TICK,
            "xtick.color": INK_3,
            "ytick.color": INK_3,
            "xtick.labelcolor": INK_3,
            "ytick.labelcolor": INK_3,
            "legend.fontsize": FS_NOTE,
            "legend.frameon": False,
            "legend.handlelength": 1.2,
            "legend.borderaxespad": 0.2,
            # axes: one baseline, no box, hairline grid below the data
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": BASELINE,
            "axes.linewidth": LW_AXIS,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": LW_GRID,
            "grid.linestyle": "-",
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.major.pad": 2.5,
            "ytick.major.pad": 2.5,
            "axes.prop_cycle": matplotlib.cycler(color=[ACCENT, CONTEXT_DARK, CONTEXT]),
            # marks
            "lines.linewidth": LW_DATA,
            "lines.markersize": MS,
            "lines.markeredgewidth": RING,
            "lines.markeredgecolor": SURFACE,
            "lines.solid_capstyle": "round",
            "lines.solid_joinstyle": "round",
            "scatter.edgecolors": SURFACE,
            "patch.linewidth": 0,
            # figure
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "figure.dpi": 200,
            "figure.constrained_layout.use": True,
            "figure.constrained_layout.h_pad": 0.02,
            "figure.constrained_layout.w_pad": 0.02,
            "figure.constrained_layout.hspace": 0.04,
            "figure.constrained_layout.wspace": 0.04,
        }
    )


# ---------------------------------------------------------------- colour helpers
def level_color(level) -> str:
    """Ramp colour for a level given as index 0..6, key ('high') or name ('High')."""
    if isinstance(level, int):
        return LEVELS[level]
    s = str(level)
    for seq in (LEVEL_KEYS, LEVEL_NAMES, LEVEL_SHORT):
        if s in seq:
            return LEVELS[seq.index(s)]
    raise KeyError(level)


def _lum(hex_color: str) -> float:
    h = hex_color.lstrip("#")
    c = [int(h[i : i + 2], 16) / 255 for i in (0, 2, 4)]
    c = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in c]
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def ink_on(fill: str) -> str:
    """INK or white, whichever has the higher WCAG contrast on the fill."""
    y = _lum(fill)
    return INK if (y + 0.05) / (_lum(INK) + 0.05) >= 1.05 / (y + 0.05) else SURFACE


def tint(hex_color: str, amount: float) -> str:
    """Mix a colour with white (amount 0 = white, 1 = the colour). Opaque, so print-safe."""
    h = hex_color.lstrip("#")
    c = [int(h[i : i + 2], 16) for i in (0, 2, 4)]
    return "#%02X%02X%02X" % tuple(round(255 + (v - 255) * amount) for v in c)


def model_style(name: str, focus: str | None = None) -> dict:
    """Line style for one model among many: the focus wears ACCENT, the rest CONTEXT."""
    if name == focus:
        return dict(color=ACCENT, lw=LW_DATA, zorder=4)
    return dict(color=CONTEXT, lw=LW_CONTEXT, zorder=2)


# ---------------------------------------------------------------- figure helpers
def figure(width: str | float = "col", height: float = 2.0, **kw):
    """A figure at its printed size. width: 'col', 'full', or inches."""
    w = {"col": COL, "full": FULL}.get(width, width)
    return plt.figure(figsize=(w, height), **kw)


def axes_style(ax, grid: str = "y") -> None:
    """Per-axes version of the rcParams: one baseline, hairline grid on `grid` ('x', 'y', 'none')."""
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
    ax.spines["bottom"].set_linewidth(LW_AXIS)
    ax.grid(False)
    if grid in ("x", "y", "both"):
        ax.grid(axis=grid, color=GRID, lw=LW_GRID)
    ax.tick_params(length=0, pad=2.5, labelsize=FS_TICK, colors=INK_3)


def panel_title(ax, letter: str | None, text: str, pad_pt: float = 5.0) -> None:
    """Bold lower-case panel letter, then the takeaway, left-aligned over the axes area.

    The title is one line that states the finding ("Every model peaks at High"),
    not the variable names.
    """
    import matplotlib.transforms as mtrans
    from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea

    parts = []
    if letter:
        parts.append(TextArea(letter, textprops=dict(size=FS_LETTER, weight="bold", color=INK)))
    parts.append(TextArea(text, textprops=dict(size=FS_TITLE, weight="bold", color=INK)))
    box = HPacker(children=parts, align="baseline", pad=0, sep=4)
    anchor = mtrans.offset_copy(ax.transAxes, fig=ax.figure, y=pad_pt, units="points")
    anchored = AnchoredOffsetbox(
        loc="lower left", child=box, pad=0, borderpad=0, frameon=False, bbox_to_anchor=(0, 1), bbox_transform=anchor
    )
    anchored.set_clip_on(False)
    ax.add_artist(anchored)  # constrained layout reserves room for it


def level_axis(ax, positions=range(7), short: bool = True, height_pt: float = 2.5) -> None:
    """Make the x axis a stakes-level axis: tick names plus a thin ramp strip on the baseline.

    The strip ties every level axis in the paper to the same ramp, so the reader learns
    the colours once. Names stay as text, so no level is identified by colour alone.
    """
    import matplotlib.transforms as mtrans

    pos = list(positions)
    ax.set_xticks(pos, LEVEL_SHORT if short else LEVEL_NAMES)
    ax.spines["bottom"].set_visible(False)
    tr = mtrans.blended_transform_factory(ax.transData, ax.transAxes)
    step = (pos[1] - pos[0]) if len(pos) > 1 else 1
    for p, c in zip(pos, LEVELS):
        # a line's width is in points, so the strip keeps its height at any figure size
        ax.plot(
            [p - 0.47 * step, p + 0.47 * step],
            [0, 0],
            transform=tr,
            color=c,
            lw=height_pt,
            solid_capstyle="butt",
            clip_on=False,
            zorder=1,
        )
    ax.tick_params(axis="x", pad=2.5 + height_pt)


def ref_line(ax, value: float, label: str | None = None, axis: str = "x", where: str = "end") -> None:
    """Dashed grey reference (chance, baseline) with its name in INK_3 at the end."""
    if axis == "x":
        ax.axvline(value, color=INK_3, lw=LW_REF, ls=DASH_REF, zorder=1)
        if label:
            ax.annotate(
                label,
                (value, 1),
                xycoords=("data", "axes fraction"),
                xytext=(2, -1),
                textcoords="offset points",
                ha="left",
                va="top",
                size=FS_NOTE,
                color=INK_3,
            )
    else:
        ax.axhline(value, color=INK_3, lw=LW_REF, ls=DASH_REF, zorder=1)
        if label:
            x = 1 if where == "end" else 0
            ax.annotate(
                label,
                (x, value),
                xycoords=("axes fraction", "data"),
                xytext=(0, 2),
                textcoords="offset points",
                ha="right" if x else "left",
                va="bottom",
                size=FS_NOTE,
                color=INK_3,
            )


def spread(values, min_gap):
    """Return positions as close to `values` as possible with at least `min_gap` between them."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    pos = [values[i] for i in order]
    for _ in range(200):
        moved = False
        for k in range(1, len(pos)):
            d = pos[k] - pos[k - 1]
            if d < min_gap - 1e-12:
                shift = (min_gap - d) / 2
                pos[k - 1] -= shift
                pos[k] += shift
                moved = True
        if not moved:
            break
    out = [0.0] * len(values)
    for k, i in enumerate(order):
        out[i] = pos[k]
    return out


def direct_labels(
    ax,
    x: float,
    ys: dict,
    colors: dict | None = None,
    dx_pt: float = 4,
    min_gap_pt: float = 8.0,
    weight: dict | None = None,
    key: bool = True,
) -> None:
    """Name lines at their right end. Text is INK; a short key stroke in the line colour sits
    before it. Labels that would collide are spread apart and tied back with a thin leader."""
    fig = ax.figure
    fig.canvas.draw_idle()
    to_disp = ax.transData.transform
    names = list(ys)
    disp_y = [to_disp((x, ys[n]))[1] for n in names]
    pt = fig.dpi / 72.0
    new_y = spread(disp_y, min_gap_pt * pt)
    inv = ax.transData.inverted()
    for n, y0, y1 in zip(names, disp_y, new_y):
        ty = inv.transform((to_disp((x, 0))[0], y1))[1]
        c = (colors or {}).get(n, INK_2)
        w = (weight or {}).get(n, "normal")
        moved = abs(y1 - y0) > 0.5 * pt
        if moved:
            ax.annotate(
                "",
                xy=(x, ys[n]),
                xytext=(x, ty),
                textcoords="data",
                arrowprops=dict(
                    arrowstyle="-", lw=0.4, color=CONTEXT_DARK, shrinkA=0, shrinkB=1, connectionstyle="arc3"
                ),
                annotation_clip=False,
            )
        label = n
        if key:
            import matplotlib.transforms as mtrans

            shift = mtrans.ScaledTranslation((dx_pt + 2.5) / 72, 0, fig.dpi_scale_trans)
            ax.add_line(
                Line2D(
                    [x],
                    [ty],
                    transform=ax.transData + shift,
                    marker="_",
                    ms=5,
                    mew=1.6,
                    color=c,
                    mec=c,
                    clip_on=False,
                    zorder=5,
                )
            )
        ax.annotate(
            label,
            (x, ty),
            xytext=(dx_pt + (7 if key else 0), 0),
            textcoords="offset points",
            ha="left",
            va="center",
            size=FS_LABEL,
            color=INK,
            weight=w,
            annotation_clip=False,
        )


def value_label(ax, x, y, text, dx=0, dy=4, ha="center", va="bottom", bold=False):
    """A number on a mark, in INK, never in the mark colour."""
    ax.annotate(
        text,
        (x, y),
        xytext=(dx, dy),
        textcoords="offset points",
        ha=ha,
        va=va,
        size=FS_NOTE,
        color=INK,
        weight="bold" if bold else "normal",
        annotation_clip=False,
    )


# ---------------------------------------------------------------- saving
def save(
    fig, stem: str, png_dir: str | None = None, expect_width: float | None = None, tol: float = 0.08
) -> tuple[str, str]:
    """Write stem.pdf (TrueType/Type-42 fonts, vector) and a 200 dpi PNG.

    expect_width: COL or FULL. The tight width must match it, or text would be rescaled
    in LaTeX. Returns (pdf_path, png_path). Fails if the PDF embeds a font other than
    Helvetica Neue (a DejaVu fallback means a glyph is missing).
    """
    os.makedirs(os.path.dirname(stem) or ".", exist_ok=True)
    pdf = stem + ".pdf"
    png_stem = os.path.join(png_dir, os.path.basename(stem)) if png_dir else stem
    if png_dir:
        os.makedirs(png_dir, exist_ok=True)
    png = png_stem + ".png"
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    w = bb.width + 0.04
    if expect_width is not None:
        assert abs(w - expect_width) <= tol, f"{stem}: prints {w:.2f} in wide, expected {expect_width} in"
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(png, dpi=200, bbox_inches="tight", pad_inches=0.02)
    if shutil.which("pdffonts"):
        out = subprocess.run(["pdffonts", pdf], capture_output=True, text=True).stdout
        fonts = [ln.split()[0] for ln in out.splitlines()[2:] if ln.strip()]
        bad = [f for f in fonts if "HelveticaNeue" not in f]
        assert not bad, f"{pdf}: fonts outside Helvetica Neue: {bad}"
    return pdf, png
