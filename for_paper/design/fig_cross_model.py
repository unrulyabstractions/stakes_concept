"""Fig. 2 (fig:cross_model_headline) in the paper's visual language.

Same data and the same computation as for_paper/cross_model_headline/make_fig.py:
  a  the seven stakes-level centroids of all nine models, aligned by generalized Procrustes
     analysis and shown on the first two principal axes of the mean shape;
  b  held-out R^2 of offset + rotation + one scale on the five ordered pairs of the
     stronger-null review: true pairs, labels only, shuffled pairs (mean of five draws),
     on all coordinates and along the target's probe direction.
The asserts of the old builder are kept (GPA mean against gpa_mean_shape.npy, rho against
centroid_gpa.csv, panel b against out/cross_model_paper/figure_data.csv).

Writes OUT.pdf and OUT.png only (never the paper's headline.pdf). Prints every plotted value.
"""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import theme as T  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REG = f'{ROOT}/out/cross_model_registration'
SCF = f'{REG}/shape_correspondence_free'
U_MAX = 1.95   # inches per data unit in panel a: caps the arch's height
MODEL_LW, MODEL_ALPHA = 0.7, 0.6   # the nine model lines: the evidence, so visible at print size
OUT = os.path.join(os.environ.get("DESIGN_FIGS", os.path.join(tempfile.gettempdir(), "stakes_design", "figs")), 'cross_model')

ORDER = list(T.MODELS)
PAIRS = [('olmo', 'gemma'), ('inkling', 'qwen4'), ('mistral', 'nemotron'), ('llama', 'muse'), ('gemma', 'llama')]
COND = [('True pairs', ('similarity', 'true')), ('Labels only', ('baseline_A_stakes_means', '-')),
        ('Shuffled', ('similarity', 'shuf_all'))]
MEAS = [('r2_heldout', 'All coordinates'), ('r2_heldout_probe_dir', 'Along the probe')]


# ---------------------------------------------------------------- data (identical to the old builder)
def compute():
    sys.path.insert(0, f'{ROOT}/for_paper/rebuild/cross_model_registration')
    from common import SHORT, load_bcpc, model_dirs, preshape, procrustes

    def gpa(shapes, iters=100):
        mean = shapes[0].copy()
        for _ in range(iters):
            aligned = []
            for S in shapes:
                _, _, R, c = procrustes(mean, S)
                aligned.append(S @ R * c)
            new = preshape(np.mean(aligned, 0))
            _, _, R, _ = procrustes(mean, new)
            new = new @ R
            if np.linalg.norm(new - mean) < 1e-12:
                break
            mean = new
        return mean, aligned

    dirs = model_dirs()
    names = list(dirs)
    C = {SHORT[n]: preshape(load_bcpc(dirs[n]).centroids) for n in names}
    assert sorted(C) == sorted(ORDER), sorted(C)
    mean, aligned = gpa([C[SHORT[n]] for n in names])
    A = {SHORT[n]: a for n, a in zip(names, aligned)}
    assert np.allclose(mean, np.load(f'{SCF}/gpa_mean_shape.npy'), atol=1e-9)
    G = pd.read_csv(f'{SCF}/centroid_gpa.csv').set_index('model')
    for m in ORDER:
        assert abs(procrustes(mean, C[m])[1] - G.loc[m, 'rho_to_gpa_mean']) < 1e-9, m

    _, s, Vt = np.linalg.svd(mean, full_matrices=False)
    P = Vt[:2].T
    if (mean @ P)[0, 0] > 0:
        P[:, 0] *= -1
    if (mean @ P)[3, 1] > (mean @ P)[0, 1]:
        P[:, 1] *= -1
    P[:, 1] *= -1
    XY = {m: A[m] @ P for m in ORDER}
    MXY = mean @ P

    R = pd.read_csv(f'{REG}/known_correspondence_review/review_pairs.csv')
    R['null'] = R['null'].fillna('-')
    g = R.groupby(['a', 'b', 'method', 'null']).mean(numeric_only=True)
    val = {}
    for lab, (meth, nul) in COND:
        for col, _ in MEAS:
            val[(lab, col)] = np.array([g.loc[(a, b, meth, nul), col] for b, a in PAIRS])
    F = pd.read_csv(f'{ROOT}/out/cross_model_paper/figure_data.csv')
    fmap = {'True pairs': 'true', 'Labels only': 'label_only', 'Shuffled': 'shuf_all'}
    for lab, _ in COND:
        for col, _ in MEAS:
            assert np.allclose(F[F.cond == fmap[lab]][col].to_numpy(), val[(lab, col)]), (lab, col)
    return XY, MXY, val


# ---------------------------------------------------------------- draw
def _text_w(fig, s, size, weight='normal'):
    """Printed width of a string, in inches."""
    t = fig.text(0, 0, s, size=size, weight=weight)
    w = t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
    t.remove()
    return w


def _swarm(x_in, d_in, step_in):
    """Vertical offsets (inches) so that no two dots of one row sit closer than d_in.
    Deterministic: points are placed left to right at the first free offset 0, +s, -s, +2s, ..."""
    order = np.argsort(x_in, kind='stable')
    cand = [0.0] + [k * step_in * sgn for k in range(1, 3) for sgn in (1, -1)]  # at most two steps
    placed, off = [], np.zeros(len(x_in))
    for i in order:
        best, best_gap = 0.0, -1.0
        for c in cand:
            gap = min([np.hypot(x_in[i] - x_in[j], c - off[j]) for j in placed] or [np.inf])
            if gap >= d_in:
                best = c
                break
            if gap > best_gap + 1e-12:
                best, best_gap = c, gap
        off[i] = best
        placed.append(i)
    return off


def _ramp(c0, c1, t):
    a = np.array([int(c0[k:k + 2], 16) for k in (1, 3, 5)], float)
    b = np.array([int(c1[k:k + 2], 16) for k in (1, 3, 5)], float)
    return '#' + ''.join('%02X' % round(v) for v in a + (b - a) * t)


def draw(XY, MXY, val):
    T.use()
    import matplotlib.pyplot as plt
    from matplotlib.transforms import blended_transform_factory as blend

    W = T.COL
    fig = plt.figure(figsize=(W, 3.0), layout=None)  # height set below, once the layout is known

    # ---------------- panel a geometry: full width, one data unit the same length on both axes
    allxy = np.vstack([MXY] + [XY[m] for m in ORDER])
    x0, x1 = allxy[:, 0].min(), allxy[:, 0].max()
    y0, y1 = allxy[:, 1].min(), allxy[:, 1].max()
    off_pt = 5.5
    nw = {i: _text_w(fig, n, T.FS_LABEL) for i, n in enumerate(T.LEVEL_NAMES)}
    gap = off_pt / 72
    a_l = 0.13                     # room for the vertical "Axis 2"
    a_w = W - a_l - 0.03
    # every name sits outside the curve: left of the rising limb, above-right of the falling limb
    left_need = [(MXY[i, 0], gap + nw[i] + 0.03) for i in (0, 1, 2)]
    right_need = [(MXY[6, 0], 0.035 + nw[6] + 0.01), (x1, 0.03)]
    # solve a_w = unit * (xr - xl), xl = min(x - need/unit), xr = max(x + need/unit)
    unit = 1.0
    for _ in range(200):
        xl = min(x - n / unit for x, n in left_need + [(x0, 0.02)])
        xr = max(x + n / unit for x, n in right_need)
        unit = min(a_w / (xr - xl), U_MAX)
    xl = min(x - n / unit for x, n in left_need + [(x0, 0.02)])
    xr = max(x + n / unit for x, n in right_need)
    a_w = unit * (xr - xl)
    a_l += (W - 0.03 - a_l - a_w) / 2   # centre the plot when the height cap leaves spare width
    xlim = (min(x - n / unit for x, n in left_need + [(x0, 0.02)]), max(x + n / unit for x, n in right_need))
    ylim = (y0 - 0.05 / unit, max(y1 + 0.03 / unit, MXY[3, 1] + (off_pt + 9.5) / 72 / unit))
    a_h = unit * (ylim[1] - ylim[0])

    # ---------------- vertical budget, inches from the bottom
    pb_b, pb_h = 0.27, 0.60          # panel b plot box (three rows)
    b_sub = pb_b + pb_h + 0.035      # sub-panel titles
    b_note = b_sub + 0.155           # baseline of the note that says what one dot is
    b_title = b_note + 0.155         # baseline of the b title
    a_b = b_title + 0.33             # bottom of panel a's plot box (its axis-1 note sits under it)
    a_title = a_b + a_h + 0.035
    H = a_title + 0.135
    fig.set_size_inches(W, H)

    def box(l, b, w, h):  # inches -> figure fraction
        return [l / W, b / H, w / W, h / H]

    # ---------------- a: the shared arch
    ax = fig.add_axes(box(a_l, a_b, a_w, a_h))
    for m in ORDER:
        ax.plot(XY[m][:, 0], XY[m][:, 1], color=T.INK_3, alpha=MODEL_ALPHA, lw=MODEL_LW, zorder=2,
                solid_joinstyle='round')
    # the mean arch as a continuous gradient through the seven level colours
    sub = 16
    for i in range(6):
        for k in range(sub):
            t0, t1 = k / sub, (k + 1) / sub
            p0 = MXY[i] + (MXY[i + 1] - MXY[i]) * t0
            p1 = MXY[i] + (MXY[i + 1] - MXY[i]) * t1
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=_ramp(T.LEVELS[i], T.LEVELS[i + 1], (t0 + t1) / 2),
                    lw=2.2, zorder=3, solid_capstyle='round')
    ax.scatter(MXY[:, 0], MXY[:, 1], s=7.0 ** 2, c=list(T.LEVELS), edgecolors=T.SURFACE,
               linewidths=1.3, zorder=5)
    lab_off = {0: (-off_pt, 0, 'right', 'center'), 1: (-off_pt, 0, 'right', 'center'),
               2: (-off_pt, 0, 'right', 'center'), 3: (0, off_pt + 0.5, 'center', 'bottom'),
               4: (3.5, 4.5, 'left', 'bottom'), 5: (4.5, 6.5, 'left', 'bottom'),
               6: (2.5, 5.5, 'left', 'bottom')}
    for i, name in enumerate(T.LEVEL_NAMES):
        dx, dy, ha, va = lab_off[i]
        ax.annotate(name, MXY[i], xytext=(dx, dy), textcoords='offset points', ha=ha, va=va,
                    size=T.FS_LABEL, color=T.INK, zorder=6)
    ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    ax.set_aspect('equal', adjustable='box')
    for s in ('top', 'right', 'left', 'bottom'):
        ax.spines[s].set_visible(False)
    ax.grid(False)
    ax.set_xticks([]); ax.set_yticks([])
    tr = ax.transAxes
    ax.plot([0, 1], [0, 0], transform=tr, color=T.BASELINE, lw=T.LW_AXIS, clip_on=False)
    ax.plot([0, 0], [0, 1], transform=tr, color=T.BASELINE, lw=T.LW_AXIS, clip_on=False)
    ax.text(1, -0.03, 'Principal axis 1', transform=tr,
            ha='right', va='top', size=T.FS_NOTE, color=T.INK_3)
    ax.text(-0.012, 0, 'Principal axis 2', transform=tr, ha='right', va='bottom', rotation=90,
            size=T.FS_NOTE, color=T.INK_3)
    title(fig, 0.0, a_title, 'a', 'After alignment, nine models trace one arch')

    # key, inside the plot under the falling limb
    kx_d = MXY[3, 0] + 0.02 / unit             # data x where the key starts
    ky_d = ylim[0] + 0.30 / unit
    seg = 0.17 / unit
    ax.plot([kx_d, kx_d + seg], [ky_d] * 2, color=T.INK_3, alpha=MODEL_ALPHA, lw=MODEL_LW, zorder=4)
    ax.annotate('Each of nine models', (kx_d + seg, ky_d), xytext=(4, 0), textcoords='offset points',
                ha='left', va='center', size=T.FS_NOTE, color=T.INK_2)
    ky2 = ky_d - 0.135 / unit
    for k in range(sub):
        t0, t1 = k / sub, (k + 1) / sub
        ax.plot([kx_d + seg * t0, kx_d + seg * t1], [ky2] * 2, lw=2.2, solid_capstyle='butt', zorder=4,
                color=_ramp(T.LEVELS[1], T.LEVELS[5], (t0 + t1) / 2))
    ax.annotate('Mean shape', (kx_d + seg, ky2), xytext=(4, 0), textcoords='offset points',
                ha='left', va='center', size=T.FS_NOTE, color=T.INK_2)

    # ---------------- b: held-out R^2, two small multiples on one x range
    rows = [lab for lab, _ in COND]
    yb = {lab: k for k, lab in enumerate(rows[::-1])}  # True pairs on top
    # the two conditions the panel compares get two hues of equal weight; the null stays grey
    color = {'True pairs': T.ACCENT, 'Labels only': T.SERIES[1], 'Shuffled': T.CONTEXT_DARK}
    lab_w = max(_text_w(fig, r, T.FS_LABEL) for r in rows)
    val_w = _text_w(fig, '0.00', T.FS_NOTE)
    hdr_w = _text_w(fig, 'Median', T.FS_NOTE)
    col_w = max(val_w, hdr_w) + 0.07                       # value column right of each sub-panel
    l0 = lab_w + 0.07
    sp_gap = 0.07
    sp_w = (W - 0.01 - l0 - 2 * col_w - sp_gap) / 2
    lefts = [l0, l0 + sp_w + col_w + sp_gap]
    xlo, xhi = -0.04, 1.0
    ylo, yhi = -0.55, 2.55
    row_in = pb_h / (yhi - ylo)                            # inches per row unit
    x_in = sp_w / (xhi - xlo)                              # inches per R^2 unit
    axes_b = [fig.add_axes(box(L, pb_b, sp_w, pb_h)) for L in lefts]
    for j, (axb, (col, mname)) in enumerate(zip(axes_b, MEAS)):
        vt = blend(axb.transAxes, axb.transData)
        for lab in rows:
            v = val[(lab, col)]
            y = yb[lab]
            # no white ring here: rings of touching dots cut each other into crescents. Dots that
            # would touch are spread up and down by a deterministic swarm; overlap left over reads
            # as a darker lens, never as a broken glyph
            # one dot size for every row: size encodes nothing. Shuffled's five near-equal values
            # swarm into a short column of dots, so the row reads as data, not as a rule
            ms = 3.6
            d = ms / 72
            off = _swarm(v * x_in, d, d * 0.6) / row_in
            axb.scatter(v, y + off, s=ms ** 2, color=color[lab], edgecolors='none', alpha=0.85,
                        zorder=4)
            med = float(np.median(v))
            if lab == 'Shuffled':
                txt, tc = '≈ 0', T.INK_3
            else:
                # median: a black tick over the dots, taller than the swarm so it shows above and below
                axb.plot([med, med], [y - 0.47, y + 0.47], color=T.INK, lw=1.0,
                         solid_capstyle='butt', zorder=5)
                txt, tc = f'{med:.2f}', T.INK
            axb.text(1 + col_w / sp_w - 0.02 / sp_w, y, txt, transform=vt, ha='right', va='center',
                     size=T.FS_NOTE, color=tc)
        axb.text(1 + col_w / sp_w - 0.02 / sp_w, 1.035, 'Median', transform=axb.transAxes,
                 ha='right', va='bottom', size=T.FS_NOTE, color=T.INK_3)
        axb.set_xlim(xlo, xhi)
        axb.set_ylim(ylo, yhi)
        T.axes_style(axb, grid='x')
        axb.set_xticks([0, 0.5, 1], ['0', '0.5', '1'])
        axb.set_yticks(range(3), rows[::-1] if j == 0 else [])
        if j == 0:
            axb.tick_params(axis='y', labelsize=T.FS_LABEL, labelcolor=T.INK, pad=4)
        mname = {'Along the probe': 'Stakes probe'}.get(mname, mname)
        axb.text(0, 1.035, mname, transform=axb.transAxes, size=T.FS_LABEL, color=T.INK_2,
                 ha='left', va='bottom')
    fig.text((lefts[0] + lefts[1] + sp_w) / 2 / W, 0.0 / H, r'Held-out $R^2$ on the target model',
             ha='center', va='bottom', size=T.FS_LABEL, color=T.INK_2)
    fig.text(0.0, b_note / H, 'Each dot: one source and target model pair', size=T.FS_NOTE,
             color=T.INK_3, va='baseline')
    title(fig, 0.0, b_title, 'b', 'Labels alone match true pairs only along the probe')
    print(f'panel a plot box {a_w:.2f} x {a_h:.2f} in, {unit:.3f} in per unit on both axes; '
          f'figure {W} x {H:.2f} in')
    return fig


def _mix(a, b):
    ha, hb = a.lstrip('#'), b.lstrip('#')
    return '#' + ''.join('%02X' % round((int(ha[k:k + 2], 16) + int(hb[k:k + 2], 16)) / 2) for k in (0, 2, 4))


def title(fig, x_in, y_in, letter, text):
    """Bold lower-case letter, then the takeaway, at a fixed place in inches (theme sizes)."""
    W, H = fig.get_figwidth(), fig.get_figheight()
    fig.text(x_in / W, y_in / H, letter, size=T.FS_LETTER, weight='bold', color=T.INK, va='baseline')
    fig.text((x_in + 0.12) / W, y_in / H, text, size=T.FS_TITLE, weight='bold', color=T.INK, va='baseline')


def print_values(XY, MXY, val):
    np.set_printoptions(precision=6, suppress=True, linewidth=140)
    for m in ORDER:
        print('XY', m, XY[m].round(6).tolist())
    print('MXY', MXY.round(6).tolist())
    for lab, _ in COND:
        for col, _ in MEAS:
            print(f'R2 {lab:12s} {col:22s}', val[(lab, col)].round(6).tolist(),
                  'median', round(float(np.median(val[(lab, col)])), 6))


if __name__ == '__main__':
    XY, MXY, val = compute()
    print_values(XY, MXY, val)
    fig = draw(XY, MXY, val)
    pdf, png = T.save(fig, OUT, expect_width=T.COL)
    print('wrote', pdf, png)
