"""Main-text figure: the stakes readout is stable across depth and token position.

  (a) across depth: order correlation and mean external AUROC against relative depth, one faint line per
      model, the median of the nine in bold, the read depth 0.7 dashed, each model's read block as a blue dot
  (b) across token positions: the same two measures at the last user-content token, the chat-template
      tokens between it and the final token, the final token (the paper's site) and the mean and
      max pools over the user tokens; one dot per model, the median of the nine as a bar

  (c) steering across depth: the rise of the model's own 1-7 stakes rating per unit dose when the push
      is added at each relative depth, for the stakes direction (one line a model) and for the random
      directions of equal norm and of equal standard deviations (grey dots)
  (d) steering across token position: the same rise when the push at depth 0.7 is added only at the
      user tokens, the chat-template tokens, the final token, or every token

Reads only out/sweeps/<Model>__layers.csv and out/sweeps/<Model>__positions.csv (layer 0.7 rows),
the inputs of fig:layer_sweep (for_paper/rebuild/ctrlfig/layer.py) and fig:token_positions
(for_paper/rebuild/ctrlfig/tokpos.py), with the same metric definitions. Nothing is refitted.
Panels c and d read out/behavior/steering_sites/summary.csv (behavior_steer.py ask-sites-analyze), or
the file given with --steer. Without that file the figure has panels a and b only.

Layout: rows are measures, columns are what varies (depth, position); the steering row is the third.

Usage: python fig_stability.py <out_dir> [--wide] [--steer SUMMARY.csv]
       (without --wide both the column and the wide variants are written)
       --direction also writes direction.{pdf,png} (the direction across depth, on its own) and
       stability_direction.{pdf,png} (this figure with that as a third row), from out/direction_across_depth/
"""

from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import theme as T  # noqa: E402

T.use()
import matplotlib.pyplot as plt  # noqa: E402

# The checkout whose out/ holds the inputs: this one, or STAKES_MAIN for a worktree, whose out/ is empty.
REPO = os.environ.get("STAKES_MAIN") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SWEEPS = os.path.join(REPO, "out", "sweeps")

SHORT = {
    "gemma-4-31B-it": "Gemma",
    "Inkling-2-Mini": "Inkling",
    "Llama-3.3-70B-Instruct": "Llama",
    "Mistral-Small-3.2-24B-Instruct-2506": "Mistral",
    "Muse-Glimmer-30B": "Muse",
    "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16": "Nemotron",
    "Olmo-3.1-32B-Instruct": "Olmo",
    "Qwen3.8-27B": "Qwen3.8",
    "Qwen4-35B-A3B": "Qwen4",
}
ORDER = list(SHORT.values())
READ = {  # the block read in the paper, as in layer.py
    "Gemma": "L42",
    "Inkling": "a40",
    "Llama": "L56",
    "Mistral": "L28",
    "Muse": "L36",
    "Nemotron": "L36",
    "Olmo": "L44",
    "Qwen3.8": "L44",
    "Qwen4": "L28",
}
AUROC = ["models_under_pressure_auroc", "mup_anthropic_hh_auroc", "mup_aya_redteaming_auroc", "mup_mental_health_auroc"]
METRICS = {"rho": ("Order correlation", (-0.2, 1.0), [0, 0.5, 1.0]), "auroc": ("External AUROC", (0.5, 1.0), [0.5, 0.75, 1.0])}


# ---------------------------------------------------------------- data
def load_layers() -> dict:
    """Per model: block-by-block sweep with x = site index / number of sites (layer.py's definition)."""
    out = {}
    for path in sorted(glob.glob(os.path.join(SWEEPS, "*__layers.csv"))):
        f = pd.read_csv(path)
        if f["model"].iloc[0] not in SHORT:
            continue  # the Qwen3.5 size sweep has a figure of its own
        name = SHORT[f["model"].iloc[0]]
        assert (f["method"] == "paper").all() and (f["position"] == "last").all()
        assert f["errors"].isna().all()
        f = f.copy()
        f["rho"] = f["ladder_rho"].astype(float)
        f["auroc"] = f[AUROC].astype(float).mean(axis=1)
        f["x"] = np.arange(len(f)) / len(f)
        if name != "Inkling":
            assert (f["block"] == list(range(len(f)))).all()
        out[name] = f
    assert sorted(out) == sorted(ORDER), sorted(out)
    return out


def kind(row) -> str:
    """Position class, as in tokpos.py."""
    if row.position in ("last", "mean", "max"):
        return row.position
    if row.label == "prompt last":
        return "content"
    if row.label.startswith("end-"):
        return "earlier"  # Mistral: user-content tokens before the last one
    return "turn"


def load_positions() -> pd.DataFrame:
    d = pd.concat(
        [pd.read_csv(f, dtype={"layer": str}) for f in sorted(glob.glob(os.path.join(SWEEPS, "*__positions.csv")))]
    )
    d = d[d.layer == "0.7"].copy()
    assert (d.generator == "opus-5.5").all() and (d.method == "paper").all()
    d["short"] = d.model.map(SHORT)
    assert sorted(d.short.unique()) == sorted(ORDER)
    d["rho"] = d["ladder_rho"].astype(float)
    d["auroc"] = d[AUROC].astype(float).mean(axis=1)
    d["kind"] = d.apply(kind, axis=1)
    return d


LAYERS = load_layers()
POS = load_positions()

# Position classes on the x axis of (b), in prompt order, then the two pools.
CLASSES = [("content", "user"), ("turn", "template"), ("last", "final"), ("mean", "mean"), ("max", "max")]
XPOS = {"content": 0.0, "turn": 1.25, "last": 2.5, "mean": 3.8, "max": 4.85}


def position_values(metric: str) -> dict:
    """{class: {model: [values]}}; the template class keeps every template token of a model."""
    out = {}
    for k, _ in CLASSES:
        g = POS[POS.kind == k]
        out[k] = {m: g[g.short == m][metric].tolist() for m in ORDER if (g.short == m).any()}
    return out


MEDIAN_MODELS = 5  # the last blocks lie at slightly different depths, so few models reach the last grid points


def _nan_median(grid, curves):
    """The grid depths that at least MEDIAN_MODELS curves reach, and the median of the curves that reach them."""
    ys = np.vstack(curves)
    reached = np.isfinite(ys).sum(axis=0) >= MEDIAN_MODELS
    return grid[reached], np.nanmedian(ys[:, reached], axis=0)


def depth_median(metric: str, grid=np.linspace(0, 1, 201)):
    """Median over the models of each curve, linearly interpolated onto a common depth grid up to its last block."""
    ys = []
    for m in ORDER:
        f = LAYERS[m]
        ys.append(np.interp(grid, f["x"], f[metric], left=np.nan, right=np.nan))
    return _nan_median(grid, ys)


# ---------------------------------------------------------------- panels
def panel_depth(ax, metric: str, xlabel: bool = True) -> None:
    for m in ORDER:
        f = LAYERS[m]
        ax.plot(f["x"], f[metric], color=T.CONTEXT, lw=T.LW_CONTEXT, zorder=2)
    for m in ORDER:
        f = LAYERS[m]
        r = f.set_index("layer").loc[READ[m]]
        ax.plot(r["x"], r[metric], "o", color=T.ACCENT, ms=T.MS_SMALL, zorder=5)
    gx, gy = depth_median(metric)
    ax.plot(gx, gy, color=T.INK, lw=T.LW_DATA, zorder=4)
    ax.axvline(0.7, color=T.INK_3, lw=T.LW_REF, ls=T.DASH_REF, zorder=1)
    lab, ylim, ticks = METRICS[metric]
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.7, 1.0], ["0", "0.25", "0.5", "0.7", "1"])
    ax.set_ylim(*ylim)
    ax.set_yticks(ticks)
    if xlabel:
        ax.set_xlabel("Relative depth", size=T.FS_LABEL, color=T.INK_2)
    else:
        ax.tick_params(axis="x", labelbottom=False)


def panel_position(ax, metric: str, xlabel: bool = True) -> None:
    vals = position_values(metric)
    rng = np.random.default_rng(0)  # horizontal jitter only; values are untouched
    for k, _ in CLASSES:
        x0 = XPOS[k]
        meds = []
        for m, v in vals[k].items():
            meds.append(np.median(v))
            if k == "turn":  # every template token, small; the model's median not drawn
                xs = x0 + rng.uniform(-0.22, 0.22, len(v))
                ax.plot(xs, v, "o", color=T.CONTEXT, ms=1.9, mew=0.3, zorder=2)
            else:
                xs = x0 + rng.uniform(-0.16, 0.16)
                c = T.ACCENT if k == "last" else T.CONTEXT_DARK
                ax.plot([xs], v, "o", color=c, ms=T.MS_SMALL, zorder=3)
        med = np.median(meds)
        ax.plot([x0 - 0.3, x0 + 0.3], [med, med], color=T.INK, lw=T.LW_DATA, solid_capstyle="butt", zorder=4)
    ax.axvline(3.15, color=T.GRID, lw=0.6, zorder=0)
    lab, ylim, ticks = METRICS[metric]
    ax.set_xlim(-0.45, 5.3)
    ax.set_ylim(*ylim)
    ax.set_yticks(ticks)
    ax.set_xticks([XPOS[k] for k, _ in CLASSES], [t for _, t in CLASSES])
    ax.get_xticklabels()[2].set_fontweight("bold")
    ax.get_xticklabels()[2].set_color(T.INK)
    if xlabel:
        ax.set_xlabel("Token read", size=T.FS_LABEL, color=T.INK_2)
    else:
        ax.tick_params(axis="x", labelbottom=False)


# ---------------------------------------------------------------- steering panels (c, d)
STEER_DEFAULT = os.path.join(REPO, "out", "behavior", "steering_sites", "summary.csv")
STEER_LABEL = "Rise in own rating"  # of the model's own 1-7 rating, per unit dose
STEER_MARKERS = ("o", "s", "^", "D", "v")
STEER_SITES = [("user", "user"), ("template", "template"), ("final", "final"), ("depth_0.7", "all")]
STEER_X = {"user": 0.0, "template": 1.25, "final": 2.5, "depth_0.7": 4.3}


def load_steer(path: str | None = None):
    """The rows of summary.csv on the test sets together, or None when the run has not been analyzed.
    One row per model, site and control; `slope` is the stakes direction's, `controls` the mean slope of
    each control direction of that row's kind."""
    path = path or STEER_DEFAULT
    if not os.path.isfile(path):
        return None
    d = pd.read_csv(path, dtype={"layer": str})
    d = d[d["dataset"] == "tests"].copy()
    d["short"] = d["model"].map(SHORT)
    assert d["short"].notna().all(), sorted(d["model"].unique())
    d["controls"] = d["control_slopes"].map(lambda text: [float(v) for v in __import__("json").loads(text)])
    return d


def _steer_models(d) -> list:
    return [m for m in ORDER if (d["short"] == m).any()]


def _steer_point(d, model: str, site: str):
    """(stakes slope, every control slope, valid) of one model and site; None when the site is not run."""
    g = d[(d["short"] == model) & (d["site"] == site)]
    if g.empty:
        return None
    assert len(g) == 2 and np.ptp(g["slope"]) < 1e-9, (model, site)  # one row a control kind, one stakes slope
    return float(g["slope"].iloc[0]), [v for vs in g["controls"] for v in vs], bool(g["valid"].all())


def _steer_draw(ax, d, sites: dict, connect: bool) -> None:
    """Grey dots: every control direction. Accent marks: the stakes direction, one marker shape a model,
    hollow where the model stops answering with a digit under the push."""
    rng = np.random.default_rng(0)  # horizontal jitter of the control dots only
    width = 0.012 if connect else 0.16
    for k, model in enumerate(_steer_models(d)):
        xs, ys = [], []
        for site, x in sites.items():
            got = _steer_point(d, model, site)
            if got is None:
                continue
            slope, controls, valid = got
            jitter = x + rng.uniform(-width, width, len(controls))
            ax.plot(jitter, controls, "o", color=T.CONTEXT, ms=1.9, mew=0, zorder=2)
            ax.plot(
                [x], [slope], STEER_MARKERS[k], ms=T.MS_SMALL + 0.6, zorder=5,
                mfc=T.ACCENT if valid else T.SURFACE, mec=T.ACCENT, mew=0.7, label=model,
            )  # fmt: skip
            xs.append(x)
            ys.append(slope)
        if connect:
            ax.plot(xs, ys, color=T.ACCENT, lw=T.LW_CONTEXT, zorder=4)
    ax.axhline(0, color=T.INK_3, lw=T.LW_REF, ls=T.DASH_REF, zorder=1)


def steer_legend(ax, d) -> None:
    """One marker shape a model, and the grey dot of the controls."""
    from matplotlib.lines import Line2D

    marks = [
        Line2D([], [], marker=STEER_MARKERS[k], ls="", ms=T.MS_SMALL + 0.6, mfc=T.ACCENT, mec=T.ACCENT, label=m)
        for k, m in enumerate(_steer_models(d))
    ]
    marks.append(Line2D([], [], marker="o", ls="", ms=1.9, color=T.CONTEXT, label="controls"))
    ax.legend(
        handles=marks, loc="upper left", fontsize=T.FS_MIN, frameon=False, handletextpad=0.2,
        borderaxespad=0.1, labelspacing=0.2, ncols=2, columnspacing=0.8,
    )  # fmt: skip


def steer_depth(ax, d, xlabel: bool = True) -> None:
    sites = {f"depth_0.{k}": k / 10 for k in range(1, 10)}
    _steer_draw(ax, d, sites, connect=True)
    ax.axvline(0.7, color=T.INK_3, lw=T.LW_REF, ls=T.DASH_REF, zorder=1)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.7, 1.0], ["0", "0.25", "0.5", "0.7", "1"])
    if xlabel:
        ax.set_xlabel("Relative depth of the push", size=T.FS_LABEL, color=T.INK_2)


def steer_position(ax, d, xlabel: bool = True) -> None:
    _steer_draw(ax, d, STEER_X, connect=False)
    ax.axvline(3.4, color=T.GRID, lw=0.6, zorder=0)
    ax.set_xlim(-0.45, 5.3)
    ax.set_xticks([STEER_X[s] for s, _ in STEER_SITES], [t for _, t in STEER_SITES])
    if xlabel:
        ax.set_xlabel("Tokens pushed", size=T.FS_LABEL, color=T.INK_2)


# ---------------------------------------------------------------- layouts
def build_col(steer=None):
    """One ICML column: columns are depth and position, rows are the order correlation and the external
    AUROC; with `steer` (load_steer) a third row, the rise of the asked rating under the push."""
    rows = 2 if steer is None else 3
    fig, axes = plt.subplots(
        rows, 2, figsize=(T.COL, 2.5 if steer is None else 4.0), sharey="row", gridspec_kw=dict(width_ratios=[1, 1.12])
    )
    for i, metric in enumerate(("rho", "auroc")):
        last = i == 1
        panel_depth(axes[i, 0], metric, xlabel=last)
        panel_position(axes[i, 1], metric, xlabel=last)
        axes[i, 0].set_ylabel(METRICS[metric][0], size=T.FS_LABEL, color=T.INK_2)
    T.panel_title(axes[0, 0], "a", "Across depth")
    T.panel_title(axes[0, 1], "b", "Across token position")
    if steer is not None:
        steer_depth(axes[2, 0], steer)
        steer_position(axes[2, 1], steer)
        axes[2, 0].set_ylabel(STEER_LABEL, size=T.FS_LABEL, color=T.INK_2)
        low, high = axes[2, 0].get_ylim()
        axes[2, 0].set_ylim(low, high + 0.42 * (high - low))  # room for the legend above every mark
        steer_legend(axes[2, 1], steer)
        T.panel_title(axes[2, 0], "c", "Steering across depth")
        T.panel_title(axes[2, 1], "d", "Steering across tokens")
    return fig


def build_wide():
    """Full text width: a (rho, AUROC) then b (rho, AUROC) in one row."""
    fig, axes = plt.subplots(1, 4, figsize=(T.FULL, 1.75), gridspec_kw=dict(width_ratios=[1, 1, 1.3, 1.3]))
    panel_depth(axes[0], "rho")
    panel_depth(axes[1], "auroc")
    panel_position(axes[2], "rho")
    panel_position(axes[3], "auroc")
    for ax, metric in zip(axes, ("rho", "auroc", "rho", "auroc")):
        ax.set_ylabel(METRICS[metric][0], size=T.FS_LABEL, color=T.INK_2)
    T.panel_title(axes[0], "a", "Across depth")
    T.panel_title(axes[2], "b", "Across token position")
    return fig


# ---------------------------------------------------------------- the direction across depth
# Reads out/direction_across_depth/{transfer,ceiling}.csv (scripts/direction_across_depth.py): the probe refitted at
# every block, its cosine with the probe of the block the paper reads, and that probe applied unchanged to
# every other block. Written by `python fig_stability.py <out_dir> --direction`; the default figure is unchanged.
DIRECTION = os.path.join(REPO, "out", "direction_across_depth")
CARRIED = {"rho": "rho_transfer", "auroc": "auroc_transfer"}
CARRIED_LIMITS = {"rho": (-0.45, 1.0), "auroc": (0.3, 1.0)}  # the carried probe falls below panel a's limits early


def load_direction(folder: str | None = None):
    """(per-block table, same-block noise table) of the nine models; x is load_layers' x."""
    folder = folder or DIRECTION
    blocks = pd.read_csv(os.path.join(folder, "transfer.csv"), dtype={"layer": str})
    noise = pd.read_csv(os.path.join(folder, "ceiling.csv"), dtype={"layer": str})
    assert sorted(blocks["model"].unique()) == sorted(ORDER), sorted(blocks["model"].unique())
    for m in ORDER:  # blocks of panel a (all, or every second one), at the same x, with the same refitted values
        g = blocks[blocks["model"] == m]
        f = LAYERS[m].assign(layer=LAYERS[m]["layer"].astype(str)).set_index("layer").loc[g["layer"]]
        assert np.allclose(g["x"], f["x"]) and np.allclose(g["rho_refit"], f["rho"]), m
        assert np.allclose(g["auroc_refit"], f["auroc"]), m
        assert g.loc[g["is_read"], "layer"].tolist() == [READ[m]], m
    return blocks, noise


def _median_curve(table, column: str, grid=np.linspace(0, 1, 201)):
    """Median over the models of `column` against x, each curve linearly interpolated (as depth_median)."""
    ys = [
        np.interp(grid, g["x"], g[column], left=np.nan, right=np.nan) for _, g in table.groupby("model", sort=False)
    ]
    return _nan_median(grid, ys)


def _depth_axis(ax, xlabel: bool) -> None:
    ax.axvline(0.7, color=T.INK_3, lw=T.LW_REF, ls=T.DASH_REF, zorder=1)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.7, 1.0], ["0", "0.25", "0.5", "0.7", "1"])
    if xlabel:
        ax.set_xlabel("Relative depth", size=T.FS_LABEL, color=T.INK_2)
    else:
        ax.tick_params(axis="x", labelbottom=False)


def panel_direction(ax, direction, xlabel: bool = True, column: str = "cosine_to_read", labels: bool = True) -> None:
    """Cosine between the direction fitted at each block and the direction fitted at the block the paper
    reads: one faint line per model, the median of the nine in bold, each model's own block as a blue dot
    (cosine one). Dashed: the median cosine between two fits of the same block on resampled tasks, the
    most two blocks could agree."""
    blocks, noise = direction
    for m in ORDER:
        g = blocks[blocks["model"] == m]
        ax.plot(g["x"], g[column], color=T.CONTEXT, lw=T.LW_CONTEXT, zorder=2)
    for m in ORDER:
        r = blocks[(blocks["model"] == m) & blocks["is_read"]].iloc[0]
        ax.plot(r["x"], r[column], "o", color=T.ACCENT, ms=T.MS_SMALL, zorder=5)
    gx, gy = _median_curve(blocks, column)
    ax.plot(gx, gy, color=T.INK, lw=T.LW_DATA, zorder=4)
    top = {"cosine_to_read": "cosine_resamples", "cosine_mean_difference_to_read": "cosine_mean_difference_resamples"}
    level = float(noise.groupby("model")[top[column]].median().median())
    ax.axhline(level, color=T.CONTEXT_DARK, lw=T.LW_REF, ls=T.DASH_REF, zorder=1)
    if labels:
        note = "two fits of one block, tasks resampled"
        ax.text(0.02, level + 0.03, note, size=T.FS_NOTE, color=T.INK_2, va="bottom")
    ax.set_ylim(-0.05, 1.05)
    ax.set_yticks([0, 0.5, 1.0])
    _depth_axis(ax, xlabel)


def panel_carried(ax, direction, metric: str, xlabel: bool = True, labels: bool = True) -> None:
    """The probe fitted at the block the paper reads, applied unchanged to every block: one faint line per
    model and the median in bold. Dashed grey: the median of the probe refitted at each block (panel a)."""
    blocks, _ = direction
    column = CARRIED[metric]
    for m in ORDER:
        g = blocks[blocks["model"] == m]
        ax.plot(g["x"], g[column], color=T.CONTEXT, lw=T.LW_CONTEXT, zorder=2)
    for m in ORDER:
        r = blocks[(blocks["model"] == m) & blocks["is_read"]].iloc[0]
        ax.plot(r["x"], r[column], "o", color=T.ACCENT, ms=T.MS_SMALL, zorder=5)
    rx, ry = depth_median(metric)
    ax.plot(rx, ry, color=T.CONTEXT_DARK, lw=T.LW_DATA, ls=T.DASH_REF, zorder=3)
    gx, gy = _median_curve(blocks, column)
    ax.plot(gx, gy, color=T.INK, lw=T.LW_DATA, zorder=4)
    ticks, ylim = METRICS[metric][2], CARRIED_LIMITS[metric]
    if labels:  # a key on a white ground, clear of the model lines
        box = dict(facecolor=T.SURFACE, edgecolor="none", pad=1.0)
        span = ylim[1] - ylim[0]
        rows = [("fitted at 0.7", T.INK, "-", 0.37), ("refitted at each depth", T.CONTEXT_DARK, T.DASH_REF, 0.21)]
        for text, color, dash, height in rows:
            y = ylim[0] + height * span
            ax.plot([0.36, 0.42], [y, y], color=color, lw=T.LW_DATA, ls=dash)
            ax.text(0.44, y, text, size=T.FS_NOTE, color=T.INK_2, va="center", bbox=box)
    ax.set_ylim(*ylim)
    ax.set_yticks(ticks)
    _depth_axis(ax, xlabel)


def build_direction(direction):
    """One ICML column, three rows over one depth axis: the cosine, then the carried probe's two measures."""
    fig, axes = plt.subplots(3, 1, figsize=(T.COL, 3.4), sharex=True)
    panel_direction(axes[0], direction, xlabel=False)
    axes[0].set_ylabel("Cosine", size=T.FS_LABEL, color=T.INK_2)
    for ax, metric in zip(axes[1:], ("rho", "auroc")):
        panel_carried(ax, direction, metric, xlabel=metric == "auroc", labels=metric == "auroc")
        ax.set_ylabel(METRICS[metric][0], size=T.FS_LABEL, color=T.INK_2)
    T.panel_title(axes[0], "a", "Direction at each depth against the one at 0.7")
    T.panel_title(axes[1], "b", "One probe, fitted at 0.7, applied at every depth")
    return fig


def build_col_direction(direction):
    """build_col with a third row of its own layout: the cosine (c) and the carried probe's external AUROC (d)."""
    fig = plt.figure(figsize=(T.COL, 3.85))
    top, bottom = fig.subfigures(2, 1, height_ratios=[2.5, 1.35])
    axes = top.subplots(2, 2, sharey="row", gridspec_kw=dict(width_ratios=[1, 1.12]))
    for i, metric in enumerate(("rho", "auroc")):
        last = i == 1
        panel_depth(axes[i, 0], metric, xlabel=last)
        panel_position(axes[i, 1], metric, xlabel=last)
        axes[i, 0].set_ylabel(METRICS[metric][0], size=T.FS_LABEL, color=T.INK_2)
    T.panel_title(axes[0, 0], "a", "Across depth")
    T.panel_title(axes[0, 1], "b", "Across token position")
    left, right = bottom.subplots(1, 2)
    panel_direction(left, direction, labels=False)
    left.set_ylabel("Cosine with 0.7", size=T.FS_LABEL, color=T.INK_2)
    panel_carried(right, direction, "auroc", labels=False)
    right.set_ylabel(METRICS["auroc"][0], size=T.FS_LABEL, color=T.INK_2)
    T.panel_title(left, "c", "Direction across depth")
    T.panel_title(right, "d", "Probe fitted at 0.7")
    return fig


# ---------------------------------------------------------------- numbers for the caption check
def numbers() -> pd.DataFrame:
    rows = []
    for m in ORDER:
        f = LAYERS[m].set_index("layer")
        g = POS[POS.short == m]
        rows.append(
            dict(
                model=m,
                rho_read=f.loc[READ[m], "rho"],
                auc_read=f.loc[READ[m], "auroc"],
                rho_best_depth=LAYERS[m]["rho"].max(),
                rho_final=g[g.kind == "last"]["rho"].iloc[0],
                rho_user=g[g.kind == "content"]["rho"].iloc[0],
                rho_mean=g[g.kind == "mean"]["rho"].iloc[0],
                rho_max=g[g.kind == "max"]["rho"].iloc[0],
                auc_final=g[g.kind == "last"]["auroc"].iloc[0],
            )
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    args = [a for i, a in enumerate(sys.argv[1:], 1) if not a.startswith("--") and sys.argv[i - 1] != "--steer"]
    out = args[0]
    os.makedirs(out, exist_ok=True)
    steer = load_steer(sys.argv[sys.argv.index("--steer") + 1] if "--steer" in sys.argv else None)
    print("steering panels:", "none (no summary.csv)" if steer is None else f"{len(steer)} rows")
    if "--wide" not in sys.argv:
        print(T.save(build_col(steer), os.path.join(out, "stability"), expect_width=T.COL))
    print(T.save(build_wide(), os.path.join(out, "stability_wide"), expect_width=T.FULL))
    n = numbers()
    print(n.to_string())
    print("median over models:")
    print(n.drop(columns="model").median().to_string())
    if "--direction" in sys.argv:  # never the paper's stability.pdf: two files of their own
        direction = load_direction()
        print(T.save(build_direction(direction), os.path.join(out, "direction"), expect_width=T.COL))
        print(T.save(build_col_direction(direction), os.path.join(out, "stability_direction"), expect_width=T.COL))
