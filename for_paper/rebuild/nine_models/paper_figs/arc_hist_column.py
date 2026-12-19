"""One-column version of readout/arc_length_readout_histograms.pdf (the two-column appendix layout).

Same data and bins as ``build_arc_length_readout_histograms``: the training prompts' density along the
normalized arc length and along the stakes score, one row per model, the class centroids as dotted
level-coloured guides, and the medium-high to high gap shaded. Drawn in matplotlib at 3.25 in wide.

Usage: python -m for_paper.rebuild.nine_models.paper_figs.arc_hist_column <out_dir>
Writes <out_dir>/readout/arc_length_readout_histograms.pdf.
"""

from __future__ import annotations

import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from stakes_score.metrics import SCORE  # noqa: E402

from ..style import CACHE_DIR, STAKES_COLORS, STAKES_LEVELS, STAKES_SHORT  # noqa: E402
from .data import class_centres, core_model_dirs, load_training_geometry  # noqa: E402

INK, MUTED, GRID = "#2D2C28", "#8E8D86", "#E6E6E0"
FILL, LINE, GAP = "#C9CDD3", "#5E6873", "#F6E2C6"
SHORT = {
    "Gemma 4 31B": "Gemma",
    "Inkling 2 Mini": "Inkling",
    "Llama 3.3 70B": "Llama",
    "Mistral Small 24B": "Mistral",
    "Muse Glimmer 30B": "Muse",
    "Nemotron 3.5 30B": "Nemotron",
    "Olmo 3.1 32B": "Olmo",
    "Qwen3.8 27B": "Qwen3.8",
    "Qwen4 35B-A3B": "Qwen4",
}


def main(out_dir: pathlib.Path) -> pathlib.Path:
    models = core_model_dirs(CACHE_DIR)
    assert len(models) == 9, [m for m, _ in models]
    readouts = [("normalized", "Position along the curve"), (SCORE, "Stakes score")]
    rows, centres = {}, {}
    for lbl, mdir in models:
        tr, model, scale = load_training_geometry(mdir)
        rows[lbl], centres[lbl] = tr, class_centres(tr, model, scale)
    labels = [lbl for lbl, _ in models]
    all_vals = np.concatenate([rows[m][rk].to_numpy() for m in labels for rk, _ in readouts])
    all_c = np.concatenate([centres[m].to_numpy().ravel() for m in labels])
    lo = min(float(np.quantile(all_vals, 0.001)), float(all_c.min()))
    hi = max(float(np.quantile(all_vals, 0.999)), float(all_c.max()))
    pad = 0.04 * (hi - lo)
    edges = np.linspace(lo - pad, hi + pad, 76)
    mids = 0.5 * (edges[:-1] + edges[1:])
    dens = {
        (m, rk): np.histogram(rows[m][rk].to_numpy(), bins=edges, density=True)[0] for m in labels for rk, _ in readouts
    }
    y_top = max(2.0, np.ceil(max(h.max() for h in dens.values()) * 10) / 10)

    plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 7, "pdf.fonttype": 42})
    fig, axs = plt.subplots(len(labels), 2, figsize=(3.25, 5.4), sharex=True, sharey=True)
    for i, lbl in enumerate(labels):
        for j, (rk, title) in enumerate(readouts):
            ax = axs[i, j]
            c = centres[lbl]
            ax.axvspan(float(c.loc["medium_high", rk]), float(c.loc["high", rk]), color=GAP, lw=0, zorder=0)
            ax.fill_between(mids, dens[lbl, rk], color=FILL, lw=0, zorder=1)
            ax.plot(mids, dens[lbl, rk], color=LINE, lw=0.6, zorder=2)
            for lv in STAKES_LEVELS:
                ax.axvline(float(c.loc[lv, rk]), color=STAKES_COLORS[lv], lw=0.7, ls=(0, (1.2, 1.2)), zorder=3)
            ax.set_xlim(edges[0], edges[-1])
            ax.set_ylim(0, y_top * 1.05)
            ax.set_yticks([0, 2])
            ax.set_xticks([0, 0.5, 1])
            ax.grid(axis="y", color=GRID, lw=0.4)
            ax.set_axisbelow(True)
            for s in ("top", "right", "left"):
                ax.spines[s].set_visible(False)
            ax.spines["bottom"].set_color("#B8B8B0")
            ax.spines["bottom"].set_linewidth(0.5)
            ax.tick_params(length=0, labelsize=6.5, colors=MUTED, pad=1.5)
            if i == 0:
                ax.set_title(title, fontsize=7, fontweight="bold", color=INK, pad=3)
            if j == 0:
                ax.set_ylabel(SHORT.get(lbl, lbl), fontsize=7, color=INK, rotation=0, ha="right", va="center")
    fig.supxlabel("Readout, scaled so 5% to 95% of training is 0 to 1", fontsize=7, color=INK, y=0.045)
    handles = [Line2D([], [], color=STAKES_COLORS[lv], lw=1.2, ls=(0, (1.2, 1.2))) for lv in STAKES_LEVELS]
    handles.append(Patch(facecolor=GAP, lw=0))
    fig.legend(
        handles,
        [STAKES_SHORT[lv] for lv in STAKES_LEVELS] + ["MH to H gap"],
        loc="lower center",
        bbox_to_anchor=(0.53, 0.0),
        ncol=8,
        frameon=False,
        fontsize=6.5,
        handlelength=1.0,
        handletextpad=0.3,
        columnspacing=0.6,
    )
    fig.subplots_adjust(left=0.17, right=0.985, top=0.955, bottom=0.095, hspace=0.25, wspace=0.08)
    out = out_dir / "readout" / "arc_length_readout_histograms.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
    print("wrote", out, "density cap", y_top)
    return out


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]))
