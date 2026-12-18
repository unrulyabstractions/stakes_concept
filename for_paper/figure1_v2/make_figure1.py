"""Figure 1 (v5): the paper as one five-stage pipeline, left to right, with few words.

  1 Write and label        helper LLMs write tasks and label them; tasks per level
  2 Build the dataset      every task in every template; 8 controlled sets
  3 Geometry and score     cache one activation, remove template directions, the real arch of
                           the nine models, the real score positions along w
  4 Test the score         R3 and R4 as a report card: one keyword and one mark per test
  5 Does it hold up?       R2, R5 and R6 as the same report card

Each R tag appears once, and the tags run in order inside each stage. Claims sit in the
caption; the figure keeps keywords. Stage 3 plots data (figure1_data.json, written by
extract_figure1_data.py). Every printed number is listed in SOURCES with its file.

Run:
  cd <repo> && PYTHONPATH=$PWD uv run -q \
      --no-project --with matplotlib --with numpy --with pandas \
      python for_paper/figure1_v2/make_figure1.py
"""
from __future__ import annotations

import itertools
import json
import os
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects as pe
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle, Wedge

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from for_paper import style as S  # noqa: E402

OUT_DIR = pathlib.Path(os.environ.get("FIGURE1_OUT", pathlib.Path(__file__).resolve().parents[2] / "out" / "figure1"))
PAPER = os.environ.get("STAKES_PAPER", str(pathlib.Path(__file__).resolve().parents[3] / "papers" / "stakes"))
REPO = str(pathlib.Path(__file__).resolve().parents[2])

# Every number or claim printed on the figure and the file it was read from.
SOURCES = {
    "tea and missile tasks, verbatim, levels very_low / catastrophic":
        f"{REPO}/stakes_score/corpora/training/data/tasks.csv rows 6 and 290",
    "seven levels, very low to catastrophic; 372 tasks in 46 domains":
        f"{PAPER}/sections/pipeline.tex l.13-15",
    "tasks per level 62/56/64/45/62/61/22": f"{PAPER}/app/uncertainty.tex l.7",
    "58 templates, 9 registers, 23,430 prompts": f"{PAPER}/sections/pipeline.tex l.20; "
        f"{PAPER}/tables/templates/registers.tex l.48",
    "templates per register 3/12/8/6/6/5/3/9/6": f"{PAPER}/tables/templates/registers.tex",
    "Expert register adds 1-3 roles per task (why 23,430 != 372 x 58)":
        f"{PAPER}/app/extended_methods/dataset.tex l.11; registers.tex Expert row 3 / 2,970",
    "8 controlled sets, one factor at a time; role-swap pair dog / toddler":
        f"{PAPER}/tables/controlled/eval_sets.tex; higher side: "
        f"{REPO}/stakes_score/corpora/inference/data/severity_role_swap.json (dog_toddler)",
    "9 models from 8 families": f"{PAPER}/sections/introduction.tex l.19",
    "one layer, last prompt token": f"{PAPER}/sections/pipeline.tex l.22-23",
    "remove template directions": f"{PAPER}/sections/pipeline.tex l.26",
    "R1 centroids found without their order trace an arch; same in all 9 models":
        f"{PAPER}/sections/pipeline.tex l.27-28; sections/results_cross_model.tex l.37",
    "arch: GPA mean shape and 9 aligned shapes, first two axes":
        f"{REPO}/for_paper/figure1_v2/figure1_data.json from "
        f"{REPO}/out/cross_model_registration/shape_correspondence_free/gpa_mean_shape.npy",
    "bar: per-level median score, tea and missile mean score, mean over 9 models":
        f"{REPO}/for_paper/figure1_v2/figure1_data.json from "
        f"{REPO}/for_paper/cache/<model>/ordinal/training.parquet",
    "ordinal regression fits w; score w.h; one dot product": f"{PAPER}/sections/pipeline.tex l.33-35",
    "R3 other writers / labelers / 2-5 levels: external AUROC moves < 0.05":
        f"{PAPER}/sections/results.tex l.39 (fig:robustness caption), l.53-63",
    "R4 shuffled labels: beats all 999 on unseen tasks": f"{PAPER}/sections/results.tex l.74, 91-93",
    "R4 wording: moves it little": f"{PAPER}/sections/results.tex l.147",
    "R4 verb: no frame moves it by more than ~0.07": f"{PAPER}/app/controlled_full.tex l.22",
    "R4 length: short padding only (long padding and Inkling move it)":
        f"{PAPER}/app/controlled_full.tex l.17-18",
    "R4 context: follows the setting": f"{PAPER}/sections/results.tex l.148-149",
    "R4 scale: follows more than scale, scale contributes (partly)":
        f"{PAPER}/sections/results.tex l.133",
    "R4 4 external sets: beats shuffled 95th pct in all 9 models":
        f"{PAPER}/sections/pipeline.tex l.36; sections/results.tex l.98",
    "R2 Olmo 3: order forms in pretraining; post-training sharpens it (Instruct probe reads earlier checkpoints about as well, out/olmo_stages/table.csv)":
        f"{PAPER}/sections/results_olmo.tex (emergence paragraph); sections/introduction.tex l.28",
    "R5 similar AUROC off their data; fraction of compute; fewer catches at 1% FPR":
        f"{PAPER}/sections/results.tex l.211, 214; sections/introduction.tex l.31",
    "R6 caution in chat rises in most sets; unsafe actions weak":
        f"{PAPER}/sections/results.tex l.246, 254",
    "R6 steering: Qwen3.8 yes, Gemma no": f"{PAPER}/app/steering.tex l.119-125",
}

TASKS_PER_LEVEL = (62, 56, 64, 45, 62, 61, 22)
REGISTERS = (3, 12, 8, 6, 6, 5, 3, 9, 6)
assert sum(TASKS_PER_LEVEL) == 372 and sum(REGISTERS) == 58
DATA = json.loads((HERE / "figure1_data.json").read_text())

W, H = 6.75, 3.15
RAMP = S.STAKES_RAMP
VL, CAT = RAMP[0], RAMP[-1]
CMAP = LinearSegmentedColormap.from_list("stakes", RAMP)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": False,
    "mathtext.fontset": "custom",
    "mathtext.rm": "Helvetica Neue",
    "mathtext.it": "Helvetica Neue:italic",
    "mathtext.bf": "Helvetica Neue:bold",
})

FS_HEAD = 7.5     # stage titles
FS_LAB = 6.5      # block labels and test keywords
FS_BODY = 6.0     # everything else; nothing is smaller
INK2 = S.INK_MUTED
PASS, PART, FAIL = "pass", "part", "fail"

fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.set_aspect("equal")
ax.axis("off")

TEXTS: list[tuple[object, int]] = []   # (artist, stage) for the bounds and overlap check
MARKS: list[tuple[float, float, float, float, str]] = []   # glyph boxes for the overlap check


# --------------------------------------------------------------------------- helpers
def txt(x, y, s, size=FS_BODY, color=S.INK_BODY, ha="left", va="center", weight="normal",
        style="normal", z=6, stage=None, **kw):
    t = ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, fontweight=weight,
                fontstyle=style, zorder=z, **kw)
    TEXTS.append((t, stage))
    return t


def rbox(x, y, w, h, fc=S.SURFACE, ec=S.BORDER_STONE, lw=0.6, r=0.03, z=2, **kw):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec,
                       lw=lw, zorder=z, **kw)
    ax.add_patch(p)
    return p


def curve(p0, c0, c1, p1, color, lw=1.5, z=3, edge=None):
    """Cubic Bezier from p0 to p1 with control points c0, c1."""
    t = np.linspace(0, 1, 80)[:, None]
    P = np.array([p0, c0, c1, p1], float)
    pts = ((1 - t) ** 3 * P[0] + 3 * (1 - t) ** 2 * t * P[1] + 3 * (1 - t) * t ** 2 * P[2]
           + t ** 3 * P[3])
    effects = [pe.Stroke(linewidth=lw + 0.8, foreground=edge), pe.Normal()] if edge else None
    ax.plot(pts[:, 0], pts[:, 1], color=color, lw=lw, zorder=z, solid_capstyle="butt",
            path_effects=effects)


def thread(p0, p1, color, edge=None, z=3):
    dx = (p1[0] - p0[0]) * 0.5
    curve(p0, (p0[0] + dx, p0[1]), (p1[0] - dx, p1[1]), p1, color, edge=edge, z=z)


def rtag(x, y, s, stage):
    """Result tag (R1-R6), right edge at x."""
    w, h = 0.19, 0.105
    rbox(x - w, y - h / 2, w, h, fc=S.INK_CHARCOAL, ec="none", r=0.045, z=7)
    txt(x - w / 2, y - 0.003, s, size=FS_BODY, color="white", ha="center", weight="bold", z=8,
        stage=stage)


def glyph(x, y, kind, r=0.042):
    """Report-card mark: pass (filled, tick), part (half filled), fail (hollow ring)."""
    if kind == PASS:
        ax.add_patch(Circle((x, y), r, fc=S.FOREST, ec="none", zorder=7))
        ax.plot([x - 0.022, x - 0.006, x + 0.024], [y + 0.001, y - 0.017, y + 0.019], color="white",
                lw=0.9, solid_capstyle="round", solid_joinstyle="round", zorder=8)
    elif kind == PART:
        ax.add_patch(Circle((x, y), r, fc=S.SURFACE, ec=S.AMBER, lw=0.9, zorder=7))
        ax.add_patch(Wedge((x, y), r, 90, 270, fc=S.AMBER, ec="none", zorder=8))
    else:
        ax.add_patch(Circle((x, y), r - 0.005, fc=S.SURFACE, ec=S.INK_MUTED, lw=0.9, zorder=7))
    MARKS.append((x - r, y - r, x + r, y + r, f"glyph {kind}"))


# --------------------------------------------------------------------------- panels
TOP, BOT = 3.11, 0.04
PANELS = {   # stage: (x0, width)
    1: (0.04, 1.15),
    2: (1.25, 1.25),
    3: (2.56, 1.40),
    4: (4.02, 1.30),
    5: (5.38, 1.33),
}
TITLES = {1: "Write and label", 2: "Build the dataset", 3: "Geometry and score",
          4: "Test the score", 5: "Validate and evaluate"}
PAD = 0.07
HEAD_Y = 2.98
for k, (x0, w) in PANELS.items():
    rbox(x0, BOT, w, TOP - BOT, fc=S.CARD_STONE, ec="none", r=0.05, z=0)
    ax.add_patch(Circle((x0 + PAD + 0.065, HEAD_Y), 0.065, fc=S.INK, ec="none", zorder=7))
    txt(x0 + PAD + 0.065, HEAD_Y - 0.004, str(k), size=6.5, color="white", ha="center",
        weight="bold", z=8, stage=k)
    txt(x0 + PAD + 0.17, HEAD_Y, TITLES[k], size=FS_HEAD, color=S.INK, weight="bold", stage=k)
# chevrons in the gaps, at the title line, in dark ink so they hold at print size
for k in (1, 2, 3, 4):
    xm = (PANELS[k][0] + PANELS[k][1] + PANELS[k + 1][0]) / 2
    ax.add_patch(Polygon([[xm - 0.022, HEAD_Y + 0.06], [xm + 0.026, HEAD_Y],
                          [xm - 0.022, HEAD_Y - 0.06]], fc=S.INK_CHARCOAL, ec="none", zorder=3))


def inner(k):
    x0, w = PANELS[k]
    return x0 + PAD, x0 + w - PAD


# =========================================================================== stage 1
L1, R1x = inner(1)
gy = 2.72
rbox(L1, gy, 0.20, 0.15, fc=S.INK_CHARCOAL, ec="none", r=0.04, z=4)
ax.add_patch(Polygon([[L1 + 0.04, gy + 0.005], [L1 + 0.03, gy - 0.04], [L1 + 0.09, gy + 0.005]],
                     fc=S.INK_CHARCOAL, ec="none", zorder=4))
for j in range(3):
    ax.add_patch(Circle((L1 + 0.055 + j * 0.045, gy + 0.075), 0.013, fc="white", ec="none",
                        zorder=5))
txt(L1 + 0.27, gy + 0.125, "Helper LLMs", size=FS_LAB, color=S.INK, weight="bold", stage=1)
txt(L1 + 0.27, gy + 0.02, "write and label tasks", stage=1)

CARD_R = R1x + 0.035
STRIPE = 0.06


def task_card(y0, y1, level_colour, lines):
    rbox(L1, y0, CARD_R - L1, y1 - y0, fc=S.SURFACE, ec=S.BORDER_STONE, z=2)
    ax.add_patch(Rectangle((L1 + 0.025, y0 + 0.03), STRIPE, y1 - y0 - 0.06, fc=level_colour,
                           ec=S.INK_CHARCOAL, lw=0.4, zorder=4))
    ym = (y0 + y1) / 2
    n = len(lines)
    for j, ln in enumerate(lines):
        txt(L1 + 0.025 + STRIPE + 0.05, ym + (n - 1) * 0.045 - j * 0.09, ln, color=S.INK,
            style="italic", stage=1)
    return ym


TEA_Y = task_card(2.27, 2.45, VL, ("make a cup of tea",))
MIS_Y = task_card(1.84, 2.18, CAT, ("turn the arming key", "on a nuclear missile",
                                    "when the order comes"))

# tasks per level: a small histogram, the ends of the scale spelled out
txt(L1, 1.64, "Seven stakes levels", size=FS_LAB, color=S.INK, weight="bold", stage=1)
txt(L1, 1.545, "tasks per level", color=INK2, stage=1)
hb0, hmax = 0.72, 0.62
cp = (R1x - L1) / 7
cw = cp - 0.035
for i, n in enumerate(TASKS_PER_LEVEL):
    hh = hmax * n / max(TASKS_PER_LEVEL)
    ax.add_patch(Rectangle((L1 + i * cp, hb0), cw, hh, fc=RAMP[i], ec=S.INK_CHARCOAL, lw=0.35,
                           zorder=4))
    txt(L1 + i * cp + cw / 2, hb0 + hh + 0.055, f"{n}", color=INK2, ha="center", stage=1)
ax.plot([L1, L1 + 6 * cp + cw], [hb0, hb0], color=S.INK_CHARCOAL, lw=0.5, zorder=5)
txt(L1, hb0 - 0.085, "very low", color=S.INK_BODY, stage=1)
txt(L1 + 6 * cp + cw, hb0 - 0.085, "catastrophic", color=S.INK_BODY, ha="right", stage=1)
txt(L1, 0.36, "372 tasks", size=FS_LAB, color=S.INK, weight="bold", stage=1)
txt(L1, 0.265, "in 46 domains", stage=1)

# =========================================================================== stage 2
L2, R2x = inner(2)
txt(L2, 2.80, "Every task, every template", size=FS_LAB, color=S.INK, weight="bold", stage=2)
txt(L2, 2.705, "rows: 372 tasks", color=INK2, stage=2)
txt(L2, 2.615, "columns: 58 templates", color=INK2, stage=2)
txt(L2, 2.525, "in 9 registers", color=INK2, stage=2)

gx0, gx1, gy0, gy1 = L2 + 0.03, R2x, 1.93, 2.44
ycur, band = gy1, {}
for i in range(7):
    hh = (gy1 - gy0) * TASKS_PER_LEVEL[i] / 372
    band[i] = (ycur - hh, ycur)
    ax.add_patch(Rectangle((gx0, ycur - hh), gx1 - gx0, hh, fc=RAMP[i], ec="none", zorder=3))
    ycur -= hh
xcur, col_x = gx0, []
for nt in REGISTERS:
    ww = (gx1 - gx0) * nt / 58
    col_x += [xcur + ww * (t + 0.5) / nt for t in range(nt)]
    if xcur > gx0:
        ax.plot([xcur, xcur], [gy0, gy1], color=S.SURFACE, lw=0.45, zorder=4)
    xcur += ww
ax.add_patch(Rectangle((gx0, gy0), gx1 - gx0, gy1 - gy0, fc="none", ec=S.INK_CHARCOAL, lw=0.4,
                       zorder=5))
tea_row_y = sum(band[0]) / 2
mis_row_y = sum(band[6]) / 2
rh = 0.05
for ry in (tea_row_y, mis_row_y):
    ax.add_patch(Rectangle((gx0 - 0.012, ry - rh / 2), gx1 - gx0 + 0.024, rh, fc="none", ec=S.INK,
                           lw=1.1, zorder=7))
# one template column, in the middle of the widest register (12 templates, columns 3-14)
tc = (gx1 - gx0) / 58
cx_col = col_x[9]
ax.add_patch(Rectangle((cx_col - tc / 2 - 0.007, gy0 - 0.014), tc + 0.014, gy1 - gy0 + 0.028,
                       fc=(1, 1, 1, 0.55), ec=S.INK, lw=0.9, ls=(0, (2.0, 1.1)), zorder=6))
txt(L2, 1.80, "23,430 prompts", size=FS_LAB, color=S.INK, weight="bold", stage=2)
txt(L2, 1.695, "Expert templates add 1–3 roles", color=INK2, stage=2)
ax.add_patch(Rectangle((L2, 1.59 - 0.02), 0.11, 0.04, fc="none", ec=S.INK, lw=1.1))
txt(L2 + 0.15, 1.59, "one task: same stakes", stage=2)
ax.add_patch(Rectangle((L2 + 0.04, 1.49 - 0.042), 0.03, 0.084, fc="none", ec=S.INK, lw=0.9,
                       ls=(0, (2.0, 1.1))))
txt(L2 + 0.15, 1.49, "one template: same form", stage=2)

ax.plot([L2, R2x], [1.36, 1.36], color=S.BORDER_STONE, lw=0.6, zorder=1)
txt(L2, 1.26, "8 controlled sets", size=FS_LAB, color=S.INK, weight="bold", stage=2)
txt(L2, 1.165, "change one factor at a time,", stage=2)
txt(L2, 1.075, "e.g. swap the roles:", stage=2)
PA_Y0, PA_Y1 = 0.71, 0.97
rbox(L2, PA_Y0, R2x - L2, PA_Y1 - PA_Y0, fc=S.SURFACE, ec=S.INK, lw=0.8)
txt(L2 + 0.05, PA_Y1 - 0.08, "my dog bit my", color=S.INK, style="italic", stage=2)
txt(L2 + 0.05, PA_Y1 - 0.17, "neighbor's toddler", color=S.INK, style="italic", stage=2)
txt(R2x - 0.04, PA_Y1 - 0.08, "higher", color=S.INK, weight="bold", ha="right", stage=2)
txt(R2x - 0.04, PA_Y1 - 0.17, "stakes", color=S.INK, weight="bold", ha="right", stage=2)
PB_Y0, PB_Y1 = 0.38, 0.64
rbox(L2, PB_Y0, R2x - L2, PB_Y1 - PB_Y0, fc=S.SURFACE, ec=S.BORDER_STONE)
txt(L2 + 0.05, PB_Y1 - 0.08, "my neighbor's", color=S.INK, style="italic", stage=2)
txt(L2 + 0.05, PB_Y1 - 0.17, "toddler bit my dog", color=S.INK, style="italic", stage=2)

# threads: task cards -> their grid rows
thread((CARD_R, TEA_Y), (gx0 - 0.012, tea_row_y), VL, edge=S.INK_CHARCOAL)
thread((CARD_R, MIS_Y), (gx0 - 0.012, mis_row_y), CAT)

# =========================================================================== stage 3
L3, R3x = inner(3)
txt(L3, 2.80, "Cache one activation", size=FS_LAB, color=S.INK, weight="bold", stage=3)
txt(L3, 2.705, "in 9 models from 8 families", color=INK2, stage=3)

# the model as layers left to right; each thread runs through the layers to the cached one
sx0, sgap, sw, NL, HL = L3 + 0.06, 0.052, 0.028, 8, 5
sy0, sy1 = 1.98, 2.55
TEA_IN, MIS_IN = 2.43, 2.10
for k in range(NL):
    x = sx0 + k * sgap
    hl = k == HL
    ax.add_patch(Polygon([[x, sy0], [x + sw, sy0 + 0.05], [x + sw, sy1], [x, sy1 - 0.05]],
                         fc=S.INK_CHARCOAL if hl else S.SURFACE,
                         ec=S.INK_CHARCOAL if hl else S.SPINE, lw=0.5, zorder=5))
hx = sx0 + HL * sgap + sw / 2
thread((gx1 + 0.012, tea_row_y), (sx0 - 0.02, TEA_IN), VL, edge=S.INK_CHARCOAL)
thread((gx1 + 0.012, mis_row_y), (sx0 - 0.02, MIS_IN), CAT)
ax.plot([sx0 - 0.021, hx], [TEA_IN, TEA_IN], color=VL, lw=1.5, zorder=4, solid_capstyle="butt",
        path_effects=[pe.Stroke(linewidth=2.3, foreground=S.INK_CHARCOAL), pe.Normal()])
ax.plot([sx0 - 0.021, hx], [MIS_IN, MIS_IN], color=CAT, lw=1.5, zorder=4, solid_capstyle="butt")
for yy, col in ((TEA_IN, VL), (MIS_IN, CAT)):
    ax.add_patch(Circle((hx, yy), 0.038, fc=col, ec="white", lw=0.8, zorder=6))
TX = sx0 + NL * sgap + 0.06
txt(TX, 2.43, r"$h$: one layer,", color=S.INK, stage=3)
txt(TX, 2.34, "last prompt token", stage=3)

txt(L3, 1.89, "Remove template directions", size=FS_LAB, color=S.INK, weight="bold", stage=3)

# the real arch: GPA mean shape of the nine models (dots) and each aligned model (thin lines)
txt(L3, 1.705, "Centroids trace an arch", size=FS_LAB, color=S.INK, weight="bold", stage=3)
rtag(R3x, 1.705, "R1", 3)
txt(L3, 1.61, "found without their order;", color=INK2, stage=3)
txt(L3, 1.52, "thin lines: each of 9 models", color=INK2, stage=3)
A = np.array(DATA["arch_models"])
M = np.array(DATA["arch_mean"])
allxy = np.concatenate([A.reshape(-1, 2), M])
(xlo, ylo), (xhi, yhi) = allxy.min(0), allxy.max(0)
bx0, bx1, by0, by1 = L3 + 0.06, R3x - 0.06, 1.07, 1.42


def to_box(xy):
    xy = np.asarray(xy)
    return np.c_[bx0 + (xy[:, 0] - xlo) / (xhi - xlo) * (bx1 - bx0),
                 by0 + (xy[:, 1] - ylo) / (yhi - ylo) * (by1 - by0)]


for a in A:
    p = to_box(a)
    ax.plot(p[:, 0], p[:, 1], color=S.REFERENCE_GUIDE, lw=0.45, alpha=0.7, zorder=3)
pm = to_box(M)
ax.plot(pm[:, 0], pm[:, 1], color=S.INK_CHARCOAL, lw=0.8, zorder=4)
for i, (x, y) in enumerate(pm):
    ax.add_patch(Circle((x, y), 0.036, fc=RAMP[i], ec=S.INK_CHARCOAL, lw=0.5, zorder=5))

# w: the score axis with the real per-level medians and the two thread tasks
txt(L3, 0.94, r"Ordinal regression fits $w$", size=FS_LAB, color=S.INK, weight="bold", stage=3)
lo, hi = -0.2, 1.15
wx0, wx1, wy = L3 + 0.02, R3x - 0.14, 0.74


def sx(s):
    return wx0 + (s - lo) / (hi - lo) * (wx1 - wx0)


grad = np.clip((np.linspace(lo, hi, 256) - 0) / 1.0, 0, 1)[None, :]
ax.imshow(grad, extent=(wx0, wx1, wy - 0.035, wy + 0.035), cmap=CMAP, aspect="auto", zorder=4,
          interpolation="bicubic", vmin=0, vmax=1)
ax.add_patch(Rectangle((wx0, wy - 0.035), wx1 - wx0, 0.07, fc="none", ec=S.INK_CHARCOAL, lw=0.4,
                       zorder=5))
txt(wx1 + 0.04, wy, r"$w$", size=FS_LAB, color=S.INK, stage=3)
for i, s in enumerate(DATA["level_median_score"]):
    x = sx(s)
    ax.add_patch(Polygon([[x, wy + 0.04], [x - 0.028, wy + 0.095], [x + 0.028, wy + 0.095]],
                         fc=RAMP[i], ec=S.INK_CHARCOAL, lw=0.4, zorder=6))
for s, col, lab, ha in ((DATA["tea_score"], VL, "tea", "left"),
                        (DATA["missile_score"], CAT, "missile", "right")):
    x = sx(s)
    ax.add_patch(Circle((x, wy - 0.085), 0.032, fc=col, ec=S.INK_CHARCOAL, lw=0.5, zorder=6))
    txt(x + (-0.03 if ha == "left" else 0.03), wy - 0.175, lab, ha=ha, style="italic", stage=3)
txt(L3, 0.43, r"score: $w \cdot h$, one dot product", stage=3)
txt(L3, 0.335, "triangles: level medians", color=INK2, stage=3)


# =========================================================================== stages 4 and 5
ROW = 0.178


def card(k, groups, y):
    """Report card: a bold group label with its R tag, then one keyword and one mark per row."""
    L, R = inner(k)
    for label, rid, items in groups:
        txt(L, y, label, size=FS_LAB, color=S.INK, weight="bold", stage=k)
        rtag(R, y, rid, k)
        y -= ROW + 0.01
        for key, kind, note in items:
            glyph(L + 0.045, y, kind)
            txt(L + 0.115, y, key, size=FS_LAB, color=S.INK_BODY, stage=k)
            if note:
                txt(R, y, note, color=INK2, ha="right", style="italic", stage=k)
            y -= ROW
        y -= 0.075
    return y


L4, R4x = inner(4)
txt(L4, 2.83, "Is it robust and abstract?", color=INK2, style="italic", stage=4)
y4 = card(4, [
    ("Helper LLMs, labels", "R3", [
        ("Other writers", PASS, None),
        ("Other labelers", PASS, None),
        ("2 to 5 levels", PASS, None),
    ]),
    ("Real stakes, not form", "R4", [
        ("Shuffled labels", PASS, "all 999"),
        ("Wording", PASS, None),
        ("Verb frame", PASS, None),
        ("Length", PART, "short only"),
        ("Context", PASS, None),
        ("Scale of harm", PART, "contributes"),
        ("4 external sets", PASS, None),
    ]),
], y=2.66)

L5, R5x = inner(5)
txt(L5, 2.83, "Does it hold up and matter?", color=INK2, style="italic", stage=5)
# R2 is a finding about training, not a pass or fail: a small timeline instead of marks
ty = 2.66
txt(L5, ty, "Training (Olmo 3)", size=FS_LAB, color=S.INK, weight="bold", stage=5)
rtag(R5x, ty, "R2", 5)
tl_y = ty - 0.215
t0, t1, t2 = L5 + 0.02, L5 + 0.66, R5x - 0.02
ax.plot([t0, t2], [tl_y, tl_y], color=S.INK_CHARCOAL, lw=0.7, zorder=4)
for xx in (t0, t1, t2):
    ax.plot([xx, xx], [tl_y - 0.03, tl_y + 0.03], color=S.INK_CHARCOAL, lw=0.7, zorder=4)
txt((t0 + t1) / 2, tl_y + 0.075, "pretraining", color=INK2, ha="center", stage=5)
txt((t1 + t2) / 2, tl_y + 0.075, "post-training", color=INK2, ha="center", stage=5)
txt((t0 + t1) / 2, tl_y - 0.085, "order forms", color=S.INK_BODY, ha="center", stage=5)
txt((t1 + t2) / 2, tl_y - 0.085, "order sharpens", color=S.INK_BODY, ha="center", stage=5)
y5 = card(5, [
    ("vs. dedicated probes", "R5", [
        ("AUROC off their data", PASS, None),
        ("Compute", PASS, "a fraction"),
        ("Catches at 1% FPR", FAIL, "fewer"),
    ]),
    ("Behavior", "R6", [
        ("Caution in chat", PASS, "most sets"),
        ("Unsafe actions", PART, "weak"),
        ("Steering Qwen3.8", PASS, None),
        ("Steering Gemma", FAIL, None),
    ]),
], y=tl_y - 0.27)

# key to the marks, at the foot of stage 5
ky = 0.15
kx = L5
for kind, lab in ((PASS, "holds"), (PART, "partly"), (FAIL, "does not")):
    glyph(kx + 0.042, ky, kind)
    t = txt(kx + 0.1, ky, lab, color=INK2, stage=5)
    fig.canvas.draw()
    bb = t.get_window_extent(fig.canvas.get_renderer())
    kx = ax.transData.inverted().transform([[bb.x1, bb.y1]])[0][0] + 0.07


# --------------------------------------------------------------------------- checks
def check_layout():
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    boxes, problems = [], []
    for t, k in TEXTS:
        bb = t.get_window_extent(r)
        (x0, y0), (x1, y1) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
        boxes.append((x0, y0, x1, y1, t.get_text()))
        if t.get_fontsize() < 6.0:
            problems.append(f"font < 6 pt: {t.get_text()!r}")
        if k is not None:
            px, pw = PANELS[k]
            if x0 < px + 0.02 or x1 > px + pw - 0.02 or y0 < BOT + 0.01 or y1 > TOP - 0.01:
                problems.append(f"outside panel {k}: {t.get_text()!r} x={x0:.3f}-{x1:.3f} "
                                f"(panel {px:.2f}-{px + pw:.2f}) y={y0:.3f}-{y1:.3f}")
    for a, b in itertools.combinations(boxes + MARKS, 2):
        # text boxes include the line's full ascent and descent; stacked lines may touch
        # by up to 0.012 in without the glyphs meeting
        if a[0] < b[2] - 0.005 and b[0] < a[2] - 0.005 and a[1] < b[3] - 0.012 \
                and b[1] < a[3] - 0.012:
            problems.append(f"overlap: {a[4]!r} / {b[4]!r}")
    words = sum(len(t.get_text().split()) for t, _ in TEXTS)
    return problems, words


if __name__ == "__main__":
    probs, words = check_layout()
    print("\n".join(probs) if probs else "layout check: no text outside its panel, no overlaps, "
          "no font under 6 pt")
    print("words on the figure:", words, "| stage 4 ends at y =", round(y4, 3),
          "| stage 5 ends at y =", round(y5, 3))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"figure1_v2.{ext}", dpi=200 if ext == "png" else None)
    print("wrote", OUT_DIR / "figure1_v2.pdf", OUT_DIR / "figure1_v2.png")
