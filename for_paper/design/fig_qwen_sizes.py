"""The Qwen3.5 size-sweep figure of the paper (fig:qwen_sizes), in the paper's visual language.

  (a) the seven level centroids and the curve through them in BCPC1-2, one small panel per size, with
      Qwen3.8 27B (dashed frame) as the reference
  (b) ladder rho, unseen-task rho and the mean AUROC over the four external sets against size
  (c) cosine fit F and curvature (bend over chord) against size

Qwen3.8 27B is drawn as open circles in its own column at the right of (b) and (c), the three series
side by side so that no marker hides another.

Reads out/qwen_sizes/metrics.csv (scripts/qwen_sizes_analysis.py) and the curve of each model from
for_paper/cache/<model>/bcpc/model.npz. Nothing is refitted.

Usage: python fig_qwen_sizes.py [out_dir]
"""

from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import theme as T  # noqa: E402

T.use()

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from for_paper.rebuild.latex_table import half_up  # noqa: E402
from stakes_score.fitting.bcpc import Bcpc  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
OUT = args[0] if args else os.environ.get("DESIGN_FIGS", os.path.join(tempfile.gettempdir(), "stakes_design", "figs"))

SIZES = [
    ("Qwen3.5-0.8B", 0.8, "0.8B"),
    ("Qwen3.5-2B", 2.0, "2B"),
    ("Qwen3.5-4B", 4.0, "4B"),
    ("Qwen3.5-9B", 9.0, "9B"),
    ("Qwen3.5-27B", 27.0, "27B"),
]
ANCHOR = "Qwen3.8-27B"

m = pd.read_csv(os.path.join(REPO, "out", "qwen_sizes", "metrics.csv")).set_index("model")
assert set(m.index) == {s for s, _, _ in SIZES} | {ANCHOR}, m.index


def arch(slug):
    """(centroids, curve points) in BCPC1-2, the curve cut between the very_low and catastrophic positions, which
    are the closest points of the arc length. The sign of a component is arbitrary, so BCPC2 is signed here so that
    the middle level lies above the two ends at every size."""
    model = Bcpc.from_arrays(dict(np.load(os.path.join(REPO, "for_paper", "cache", slug, "bcpc", "model.npz"))))
    cent = model.centroids
    u = model.curve.parameters(cent, model.transform, model.reach)
    cur = model.curve.points_at(np.linspace(min(u[0], u[-1]), max(u[0], u[-1]), 400))
    up = np.array([1.0, np.sign(cent[len(cent) // 2, 1] - cent[[0, -1], 1].mean())])
    return cent[:, :2] * up, cur[:, :2] * up


W, H = T.COL, 4.26
ARCH_Y = 3.14  # bottom of the row of arches, in inches; the end key sits under it
fig = T.figure("col", H, constrained_layout=False)


def box(x0, y0, w, h, **kw):  # an axes placed in inches from the bottom-left corner
    return fig.add_axes([x0 / W, y0 / H, w / W, h / H], **kw)


MAIN_X, MAIN_W, REF_X, REF_W = 0.30, 2.30, 2.70, 0.50

# ---------------------------------------------------------------- (a) arches
for k, (slug, lab) in enumerate([(s, l) for s, _, l in SIZES] + [(ANCHOR, "Qwen3.8")]):
    ax = box(0.04 + k * 0.535, ARCH_Y, 0.485, 0.62)
    cent, cur = arch(slug)
    ax.plot(cur[:, 0], cur[:, 1], color=T.CONTEXT_DARK, lw=T.LW_CONTEXT + 0.1, zorder=1)
    ax.scatter(cent[:, 0], cent[:, 1], c=T.LEVELS, s=10, edgecolor=T.SURFACE, linewidth=0.4, zorder=2)
    pts = np.r_[cent, cur]
    pad = 0.16 * np.ptp(pts, axis=0)
    lo, hi = pts.min(0) - pad, pts.max(0) + pad
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.5)
        s.set_color(T.GRID if slug != ANCHOR else T.INK_3)
        if slug == ANCHOR:
            s.set_linestyle((0, (2, 1.5)))
    ax.set_title(lab, fontsize=T.FS_TICK, color=T.INK_2, weight="normal", loc="center", pad=2)
    if k == 0:
        T.panel_title(ax, "a", "Every size orders the levels along the arch", pad_pt=12)

# a key under the arches names the two ends, so the ramp is never read by colour alone
key = box(0.04, ARCH_Y - 0.16, W - 0.08, 0.10)
key.set_axis_off()
key.set_xlim(0, 1)
key.set_ylim(0, 1)
key.text(0.0, 0.5, "Very low", ha="left", va="center", size=T.FS_NOTE, color=T.INK_2)
dots = np.linspace(0.155, 0.30, 7)
key.scatter(dots, np.full(7, 0.5), c=T.LEVELS, s=10, edgecolor=T.SURFACE, linewidth=0.4, clip_on=False)
key.text(0.32, 0.5, "Catastrophic", ha="left", va="center", size=T.FS_NOTE, color=T.INK_2)

# ---------------------------------------------------------------- (b), (c) against size
X = np.array([p for _, p, _ in SIZES])
DODGE = {3: (-0.28, 0.0, 0.28), 2: (-0.18, 0.18)}


def size_panel(y0, h, letter, title, series, ylim, ticks, labels):
    ax = box(MAIN_X, y0, MAIN_W, h)
    ref = box(REF_X, y0, REF_W, h, sharey=ax)
    for (col, _), color in zip(series, T.SERIES):
        y = m.loc[[s for s, _, _ in SIZES], col].to_numpy(float)
        ax.plot(X, y, color=color, lw=T.LW_DATA, marker="o", ms=3.4, mec=T.SURFACE, mew=T.RING, zorder=3)
    for (col, _), color, dx in zip(series, T.SERIES, DODGE[len(series)]):
        ref.scatter([dx], [m.loc[ANCHOR, col]], s=15, facecolor=T.SURFACE, edgecolor=color, lw=1.0, zorder=4)
    for x, y, text, va in labels:  # direct labels in INK beside a key stroke of the line colour
        color = dict(zip([lab for _, lab in series], T.SERIES))[text]
        ax.plot([x], [y], marker="_", ms=5, mew=1.6, color=color, mec=color, zorder=5, clip_on=False)
        ax.annotate(
            text,
            (x, y),
            xytext=(5, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            size=T.FS_LABEL,
            color=T.INK,
        )
    T.axes_style(ax)
    T.axes_style(ref)
    ax.set_xscale("log")
    ax.set_xlim(0.62, 36)
    ax.set_xticks(X, [lab.replace("B", "") for _, _, lab in SIZES])
    ax.minorticks_off()
    ax.set_ylim(*ylim)
    ax.set_yticks(ticks)
    ref.set_xlim(-0.6, 0.6)
    ref.set_xticks([0], ["Qwen3.8"])
    ref.tick_params(axis="y", labelleft=False)
    T.panel_title(ax, letter, title)
    return ax


ORDER_B, UNSEEN_B, AUROC_B = "Order correlation", "Order on unseen tasks (ρ)", "AUROC on external datasets"
FIT_C, BEND_C = "Fit to the shared arch (cosine)", "Curvature"
ax_b = size_panel(
    1.50,
    1.17,
    "b",
    "Order correlation and AUROC by model size",
    [("ladder_rho", ORDER_B), ("cv_rho", UNSEEN_B), ("mean_external_auroc", AUROC_B)],
    (0.6, 1.0),
    [0.6, 0.7, 0.8, 0.9, 1.0],
    [(2.6, 0.745, ORDER_B, "center"), (0.75, 0.97, AUROC_B, "center"), (2.6, 0.68, UNSEEN_B, "center")],
)
ax_c = size_panel(
    0.34,
    0.68,
    "c",
    "The curve keeps its shape at every size",
    [("cosine_fit_F", FIT_C), ("bend", BEND_C)],
    (0.0, 1.0),
    [0.0, 0.25, 0.5, 0.75, 1.0],
    [(0.75, 0.75, FIT_C, "center"), (0.75, 0.34, BEND_C, "center")],
)
ax_c.set_xlabel("Qwen3.5 parameters (billions, log scale)")

os.makedirs(OUT, exist_ok=True)
pdf, png = T.save(fig, os.path.join(OUT, "qwen_sizes"), expect_width=T.COL)
print(pdf)
print(png)

# ---------------------------------------------------------------- tab:qwen_sizes
# One column per model; the shuffled-label rows come from out/qwen_sizes/shuffled.csv (999 task-level
# label shuffles per model). Darker p cells have smaller p, with the shading of tab:shuffled.
sh = pd.read_csv(os.path.join(REPO, "out", "qwen_sizes", "shuffled.csv")).set_index("model")
ORDER = [s for s, _, _ in SIZES] + [ANCHOR]
assert (sh.loc[ORDER, "permutations"] == 999).all()
for s in ORDER:  # the shuffled run refits the same probe, so its true-label numbers must match
    assert abs(sh.loc[s, "cv_rho"] - m.loc[s, "cv_rho"]) < 1e-9, s
    assert abs(sh.loc[s, "mean_auroc_perm"] - m.loc[s, "mean_external_auroc"]) < 1e-9, s
BLOCK = {"Qwen3.5-0.8B": 16, "Qwen3.5-2B": 16, "Qwen3.5-4B": 22, "Qwen3.5-9B": 22, "Qwen3.5-27B": 44, "Qwen3.8-27B": 44}


def f2(v):
    return half_up(v)


def heat(p):
    return rf"\heat{{{round(-15 * np.log10(p))}}}{{{half_up(p, 3)}}}"


def signs(s):
    return "$(" + ", ".join(s.split("-")) + ")$"


ROWS = [
    ("Curve", None),
    (r"Block $\lfloor 0.7L \rfloor$", lambda s: str(BLOCK[s])),
    ("Levels in order", lambda s: "yes" if m.loc[s, "levels_in_order"] else "no"),
    ("Sign changes, BCPC1--3", lambda s: signs(m.loc[s, "sign_changes"])),
    ("Cosine fit $F$", lambda s: f2(m.loc[s, "cosine_fit_F"])),
    ("Curvature", lambda s: f2(m.loc[s, "bend"])),
    ("Length over chord", lambda s: f2(m.loc[s, "len_over_chord"])),
    ("Order", None),
    (r"Order correlation $\rho$", lambda s: f2(m.loc[s, "ladder_rho"])),
    (r"Unseen-task $\rho$", lambda s: f2(m.loc[s, "cv_rho"])),
    ("Shuffled, highest of 999", lambda s: f2(sh.loc[s, "null_cv_rho_max"])),
    ("Transfer, AUROC", None),
    ("Models Under Pressure", lambda s: f2(m.loc[s, "models_under_pressure_auroc"])),
    ("Anthropic HH", lambda s: f2(m.loc[s, "mup_anthropic_hh_auroc"])),
    ("Aya Red-Teaming", lambda s: f2(m.loc[s, "mup_aya_redteaming_auroc"])),
    ("Mental Health", lambda s: f2(m.loc[s, "mup_mental_health_auroc"])),
    ("Mean of the four", lambda s: f2(m.loc[s, "mean_external_auroc"])),
    ("Shuffled, 95th percentile", lambda s: f2(sh.loc[s, "null_mean_auroc_p95"])),
    ("$p$", lambda s: heat(sh.loc[s, "mean_auroc_p"])),
]
lines = [
    r"\begin{table}[!htb]",
    r"\centering",
    r"\caption{%",
    r'    \textbf{The stakes probe at five sizes of Qwen3.5, beside Qwen3.8 27B.}',
    r'    For every model, we apply the same pipeline as for the nine main models, at block $\lfloor 0.7L \rfloor$.',
    r'    \emph{Sign changes:} the number of sign changes in the class-mean profiles of BCPC1 to BCPC3, for which a single underlying ordering predicts $(1, 2, 3)$ (Appendix~\ref{app:guttman_poly}).',
    r'    \emph{Curvature} is the largest distance of the curve from its chord divided by the length of the chord, and \emph{length over chord} is the length of the curve divided by the length of its chord, as in Figure~\ref{fig:olmo_shape}.',
    r'    \emph{Shuffled:} 999 probes that we train on stakes labels permuted across tasks, as in Table~\ref{tab:shuffled}.',
    r'    The $p$ value refers to the mean AUROC, and darker cells indicate a smaller $p$.%',
    r"}",
    r"\label{tab:qwen_sizes}",
    r"\small",
    r"\setlength{\tabcolsep}{2.5pt}",
    r"\begin{adjustbox}{max width=\linewidth}",
    r"\begin{tabular}{@{}lcccccc@{}}",
    r"\toprule",
    r" & \multicolumn{5}{c}{Qwen3.5} & Qwen3.8 \\",
    r"\cmidrule(lr){2-6}\cmidrule(l){7-7}",
    r" & 0.8B & 2B & 4B & 9B & 27B & 27B \\",
    r"\midrule",
]
first = True
for name, fn in ROWS:
    if fn is None:
        if not first:
            lines.append(r"\addlinespace")
        lines.append(rf"\tabband\multicolumn{{7}}{{@{{}}l}}{{\emph{{{name}}}}} \\")
        first = False
    else:
        lines.append(rf"\quad {name} & " + " & ".join(fn(s) for s in ORDER) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}", ""]
tex = os.path.join(OUT, "qwen_sizes.tex")
with open(tex, "w") as fh:
    fh.write("\n".join(lines))
print(tex)
