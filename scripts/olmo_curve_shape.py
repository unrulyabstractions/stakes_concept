"""Shape of the stakes curve at every Olmo 3 32B training checkpoint, and in the nine paper models.

Reads each checkpoint's saved BCPC fit (out/olmo_stages/fits/<box>/<checkpoint>/bcpc/model.npz, the
rows of out/olmo_stages/table.csv) and each paper model's fit (out/paper_tables/<model>/bcpc/model.npz).
Nothing is refitted. Writes out/olmo_stages/curve_shape/{shape_by_checkpoint.csv, paper_models.csv,
shape_by_checkpoint.pdf, shape_by_checkpoint.png}.

Measures (all in raw BCPC1-6 coordinates unless marked whitened):
  turning_deg, turning_wh_deg  Appendix M 'Turning, BCPC' and 'BCPC, wh.': total change of the
                      tangent direction of the cubic on u in [0, 1], sampled at 2001 points, in plain
                      coordinates and after x -> x @ A.T (copied from
                      out/curve_dimension/score_dimension/review/review.py: turning()).
  len_over_chord      Appendix M 'Length / chord, BCPC': curve length over the straight distance
                      between the curve points closest (Euclidean) to the very_low and catastrophic
                      centroids (out/curve_dimension/full_space_curve/run.py: geometry(),
                      level_positions()).
  turning_vc_deg      turning of the same very_low -> catastrophic segment (run.py: geometry()).
  bend                max distance of the very_low -> catastrophic segment from the line through
                      the two centroids, over the centroid distance (new).
  planarity_centroids share of the 7 centroids' variance (classes equally weighted) in their best
                      2-D plane (new; the paper reports the PC1 share and participation ratio,
                      Appendix M 'Dimension', which are also computed here as a check).
  planarity_curve     the same share for the segment sampled uniformly in arc length (new).
  guttman_r2          R^2 of BCPC2 on (1, BCPC1, BCPC1^2) over the 7 centroids (new).
  cosine_fit_F        Appendix G Eq. cosine_fit on the centroids' first three axes, with the
                      sign-change pattern (stakes_score.evaluation.guttman.statistics).
  gap_cv, end_crowding  from the paper readout's arc length a_i of the 7 centroids
                      (Bcpc.arc_length, the readout of table.csv's arc_order), oriented so
                      very_low is at 0 and catastrophic positive: the coefficient of variation
                      (population SD / mean) of the 6 signed gaps between adjacent levels, and the
                      mean of the two end gaps over the mean of the four middle gaps (new).
  closest_approach    min distance between two points of the segment at least 10% of its length
                      apart, over its length (0 = self-intersection); crossings_2d counts
                      crossings of the segment's projection on the chord / main-bend plane of
                      Appendix M's curve_arrows figure (new).

Usage: PYTHONPATH=$PWD uv run -q --no-project --with matplotlib --with pandas --with numpy
       --with scipy --with pyarrow python -P scripts/olmo_curve_shape.py
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd

from stakes_score.evaluation.guttman import statistics as guttman_statistics
from stakes_score.fitting import curve as C
from stakes_score.fitting.bcpc import Bcpc, HIGH, LOW

ROOT = Path(__file__).resolve().parents[1]
STAGES = ROOT / 'out/olmo_stages'
OUT = STAGES / 'curve_shape'
PAPER_FITS = ROOT / 'out/paper_tables'
PAPER_MODELS = {  # as in out/curve_dimension/score_dimension/review/review.py
    'Gemma': 'core/gemma-4-31B-it',
    'Inkling': 'Inkling-2-Mini',
    'Llama': 'llama/Llama-3.3-70B-Instruct',
    'Mistral': 'anchor/Mistral-Small-3.2-24B-Instruct-2506',
    'Muse': 'core/Muse-Glimmer-30B',
    'Nemotron': 'NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16',
    'Olmo': 'Olmo-3.1-32B-Instruct',
    'Qwen3.8': 'core/Qwen3.8-27B',
    'Qwen4': 'Qwen4-35B-A3B',
}
LEVELS = ['very_low', 'low', 'medium_low', 'medium_high', 'high', 'very_high', 'catastrophic']
# Appendix M, Table tab:curve_geometry_shape (turning BCPC, BCPC wh., length/chord BCPC), Table
# tab:curve_geometry_dimension (centroid participation ratio, PC1 share) and Appendix G Table
# tab:permutation (cosine fit F), as printed in the paper.
PAPER_REPORTED = {
    'Gemma': (232, 179, 1.74, 1.8, 0.73, 0.929),
    'Inkling': (208, 200, 1.58, 1.8, 0.73, 0.882),
    'Llama': (246, 261, 1.79, 2.1, 0.66, 0.894),
    'Mistral': (243, 256, 1.77, 1.9, 0.69, 0.850),
    'Muse': (218, 194, 1.67, 1.7, 0.76, 0.906),
    'Nemotron': (220, 190, 1.60, 1.8, 0.72, 0.898),
    'Olmo': (238, 239, 1.62, 1.8, 0.74, 0.893),
    'Qwen3.8': (212, 173, 1.62, 1.7, 0.75, 0.907),
    'Qwen4': (186, 137, 1.41, 1.4, 0.84, 0.923),
}
REPORTED_COLS = [
    ('turning_deg', 0),
    ('turning_wh_deg', 0),
    ('len_over_chord', 2),
    ('centroid_pr', 1),
    ('centroid_pc1', 2),
    ('cosine_fit_F', 3),
]


# ---------------------------------------------------------------- paper definitions (copied)
def turning(P, u):
    """review.py: total turning angle (deg) of a sampled curve P(u)."""
    d = np.diff(P, axis=0)
    t = d / np.linalg.norm(d, axis=1, keepdims=True)
    ang = np.arccos(np.clip((t[1:] * t[:-1]).sum(1), -1, 1))
    return float(np.degrees(ang.sum()))


def level_positions(coef, points):
    """run.py: closest parameters (Euclidean, bare polynomial on a wide domain) of level means."""
    return C.closest_on_curve(C.Polynomial(coef, (-0.5, 1.5)), points)


def geometry(coef, u0, u1, n=4001):
    """run.py geometry(): turning (deg), length and chord of polynomial coef on [u0, u1]."""
    p = C.Polynomial(coef, (0.0, 1.0))
    u = np.linspace(u0, u1, n)
    d1, d2 = p.derivative()(u), p.derivative(2)(u)
    sp = np.linalg.norm(d1, axis=1)
    cross = np.clip((sp**2) * (d2**2).sum(1) - (d1 * d2).sum(1) ** 2, 0, None)
    kappa = np.sqrt(cross) / sp**3
    ds = np.r_[0, np.cumsum((sp[1:] + sp[:-1]) / 2 * np.diff(u))]
    length = float(ds[-1])
    chord = float(np.linalg.norm(p(u1) - p(u0)))
    return dict(
        turning_deg=float(np.degrees(np.trapezoid(kappa * sp, u))),
        length=length,
        chord=chord,
        length_over_chord=length / chord,
    )


def participation_ratio(values):
    return float(values.sum() ** 2 / (values**2).sum())


# ---------------------------------------------------------------- new measures
def uniform_in_arc(p, u0, u1, n=2001, fine=20001):
    """n points of polynomial p on [u0, u1], equally spaced in arc length."""
    u = np.linspace(u0, u1, fine)
    pts = p(u)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    return p(np.interp(np.linspace(0, s[-1], n), s, u)), s[-1]


def segments_cross(a, b, c, d):
    def orient(p, q, r):
        return np.sign((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))

    return (orient(a, b, c) * orient(a, b, d) < 0) and (orient(c, d, a) * orient(c, d, b) < 0)


def crossings_2d(Q):
    """Crossings between non-adjacent segments of a 2-D polyline."""
    n, count = len(Q) - 1, 0
    lo, hi = np.minimum(Q[:-1], Q[1:]), np.maximum(Q[:-1], Q[1:])
    for i in range(n):
        j = np.arange(i + 2, n)
        box = j[(lo[j, 0] <= hi[i, 0]) & (hi[j, 0] >= lo[i, 0]) & (lo[j, 1] <= hi[i, 1]) & (hi[j, 1] >= lo[i, 1])]
        count += sum(segments_cross(Q[i], Q[i + 1], Q[k], Q[k + 1]) for k in box)
    return int(count)


def shape(model_npz):
    z = np.load(model_npz)
    g = Bcpc.from_arrays(z)
    cent, coef, A = z['centroids'], z['curve_coefficients'], z['readout_transform']
    p = C.Polynomial(coef, (0.0, 1.0))
    r = {}
    # order and spacing along the paper readout's arc length, oriented very_low -> catastrophic
    arc = g.arc_length(cent)
    sign = 1.0 if arc[HIGH] >= arc[LOW] else -1.0
    a = sign * (arc - arc[LOW])
    r['arc_reversed'] = bool(sign < 0)
    r['arc_order'] = ' '.join(LEVELS[i] for i in np.argsort(arc))
    r['oriented_order'] = ' '.join(LEVELS[i] for i in np.argsort(a))
    r['in_order_either_direction'] = bool(np.all(np.diff(a) > 0))
    gaps = np.diff(a)
    r['gap_cv'] = float(gaps.std() / gaps.mean())
    r['end_crowding'] = float(gaps[[0, 5]].mean() / gaps[1:5].mean())
    r['min_gap_share'] = float(gaps.min() / a[HIGH])
    for i, gp in enumerate(gaps):
        r[f'gap{i + 1}_share'] = float(gp / a[HIGH])
    # paper turning on [0, 1]
    uu = np.linspace(0, 1, 2001)
    P = p(uu)
    r['turning_deg'] = turning(P, uu)
    r['turning_wh_deg'] = turning(P @ A.T, uu)
    # very_low -> catastrophic segment (Euclidean closest positions, as Appendix M length / chord)
    ul = level_positions(coef, cent)
    u0, u1 = ul[LOW], ul[HIGH]
    geo = geometry(coef, min(u0, u1), max(u0, u1))
    r['len_over_chord'] = geo['length_over_chord']
    r['turning_vc_deg'] = geo['turning_deg']
    r['euclid_positions_in_order'] = bool(np.all(np.diff(ul) > 0) or np.all(np.diff(ul) < 0))
    seg, L = uniform_in_arc(p, u0, u1)
    e = cent[HIGH] - cent[LOW]
    chord = np.linalg.norm(e)
    dev = seg - cent[LOW]
    dev = dev - np.outer(dev @ (e / chord), e / chord)
    r['bend'] = float(np.linalg.norm(dev, axis=1).max() / chord)
    # planarity
    cc = cent - cent.mean(0)
    ev = np.linalg.svd(cc, compute_uv=False) ** 2
    r['planarity_centroids'] = float(ev[:2].sum() / ev.sum())
    r['centroid_pc1'] = float(ev[0] / ev.sum())
    r['centroid_pr'] = participation_ratio(ev)
    sc = seg - seg.mean(0)
    es = np.linalg.svd(sc, compute_uv=False) ** 2
    r['planarity_curve'] = float(es[:2].sum() / es.sum())
    # Guttman structure of the centroids
    X = np.column_stack([np.ones(7), cent[:, 0], cent[:, 0] ** 2])
    beta = np.linalg.lstsq(X, cent[:, 1], rcond=None)[0]
    res = cent[:, 1] - X @ beta
    r['guttman_r2'] = float(1 - (res**2).sum() / ((cent[:, 1] - cent[:, 1].mean()) ** 2).sum())
    gs = guttman_statistics(cent[:, :3], 0.0)
    r['cosine_fit_F'] = gs['cosine_fit']
    r['sign_changes'] = '-'.join(str(v) for v in gs['sign_changes'])
    # self-intersection
    sub = seg[::4]
    s_sub = np.linspace(0, L, len(sub))
    D = np.linalg.norm(sub[:, None] - sub[None], axis=-1)
    far = np.abs(s_sub[:, None] - s_sub[None]) >= 0.1 * L
    r['closest_approach'] = float(D[far].min() / L)
    e1 = e / chord
    dc = seg - cent[LOW]
    dc = dc - np.outer(dc @ e1, e1)
    e2 = np.linalg.svd(dc - dc.mean(0), full_matrices=False)[2][0]
    r['crossings_2d'] = crossings_2d(np.column_stack([(seg - cent[LOW]) @ e1, (seg - cent[LOW]) @ e2]))
    return r


# ---------------------------------------------------------------- figure layout (as olmo_stages.pdf)
PRE = 'Olmo-3-1125-32B-stage1-step'
STEPS = [0, 1000, 5000, 16000, 64000, 160000, 320000, 656000]
INIT_X, MID_X, BASE_X = 2.4, 6.5, 7.4
POST = [8.4, 9.3, 10.2, 11.1]
TRUNK = [(PRE + str(s), INIT_X if s == 0 else math.log10(s)) for s in STEPS]
TRUNK += [('Olmo-3-1125-32B-stage2-ingredient1-2-step23842', MID_X), ('Olmo-3-1125-32B', BASE_X)]
INSTRUCT = [('Olmo-3-1125-32B', BASE_X)] + list(
    zip(['Olmo-3.1-32B-Instruct-SFT', 'Olmo-3.1-32B-Instruct-DPO', 'Olmo-3.1-32B-Instruct'], POST)
)
THINK = [('Olmo-3-1125-32B', BASE_X)] + list(
    zip(['Olmo-3-32B-Think-SFT', 'Olmo-3-32B-Think-DPO', 'Olmo-3-32B-Think', 'Olmo-3.1-32B-Think'], POST)
)
PANELS = [
    ('turning_deg', 'Turning of the curve (degrees)', (150, 300), [150, 200, 250, 300]),
    ('bend', 'Bend: max distance from chord / chord', (0.2, 0.7), [0.2, 0.4, 0.6]),
    ('planarity_centroids', 'Centroid variance in best plane', (0.6, 1.0), [0.6, 0.8, 1.0]),
    ('end_crowding', 'End gaps / middle gaps (arc length)', (0.8, 2.7), [1, 1.5, 2, 2.5]),
]


def figure(df, ref, pdf, png):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    INK, SLATE, GREY, PARCH = '#2D2C28', '#3B5B85', '#9A968E', '#EFEBE3'
    plt.rcParams.update(
        {
            'font.family': 'sans-serif',
            'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'],
            'font.size': 7,
            'axes.labelsize': 7,
            'axes.titlesize': 8,
            'xtick.labelsize': 6.5,
            'ytick.labelsize': 6.5,
            'axes.edgecolor': INK,
            'axes.labelcolor': INK,
            'text.color': INK,
            'xtick.color': INK,
            'ytick.color': INK,
            'axes.linewidth': 0.6,
            'xtick.major.width': 0.6,
            'ytick.major.width': 0.6,
            'xtick.major.size': 2.5,
            'ytick.major.size': 2.5,
            'pdf.fonttype': 42,
            'ps.fonttype': 42,
        }
    )
    fig, axes = plt.subplots(len(PANELS), 1, figsize=(3.25, 3.9), sharex=True, gridspec_kw={'hspace': 0.42})
    fig.subplots_adjust(left=0.12, right=0.82, top=0.96, bottom=0.105)
    XL, XR, G = 2.05, 11.45, 0.06
    bands = [
        (XL, 2.95 - G, 'Init'),
        (2.95 + G, 6.0 - G, 'Pretraining step'),
        (6.0 + G, 7.9 - G, ''),
        (7.9 + G, XR, 'Post-training'),
    ]
    for ax, (col, title, ylim, yt) in zip(axes, PANELS):
        for a, b, _ in bands:
            ax.axvspan(a, b, color=PARCH, lw=0, zorder=0)
        for v in yt:
            ax.axhline(v, color='white', lw=0.6, zorder=0.5)
        lo, hi = ref[col].min(), ref[col].max()
        ax.axhspan(lo, hi, color=GREY, alpha=0.28, lw=0, zorder=1)
        vals = [df.loc[n, col] for n, _ in TRUNK + INSTRUCT + THINK]
        assert all(ylim[0] <= v <= ylim[1] for v in vals) and ylim[0] <= lo and hi <= ylim[1], (col, vals, lo, hi)

        def draw(seq, color, z):
            xs = [x for _, x in seq]
            ys = [df.loc[n, col] for n, _ in seq]
            ax.plot(xs, ys, color=color, lw=1.1, zorder=z, solid_capstyle='round')
            ax.scatter(xs, ys, s=7, color=color, zorder=z + 0.1, lw=0)
            return xs[-1], ys[-1]

        ax.plot(
            [TRUNK[0][1], TRUNK[1][1]],
            [df.loc[TRUNK[0][0], col], df.loc[TRUNK[1][0], col]],
            color=INK,
            lw=0.8,
            ls=(0, (1, 1.5)),
            zorder=2,
        )
        draw(TRUNK[1:], INK, 3)
        ax.scatter([TRUNK[0][1]], [df.loc[TRUNK[0][0], col]], s=7, color=INK, zorder=3.1, lw=0)
        # the 320k-step checkpoint, whose readout runs reversed, as an open marker
        rev = [(n, x) for n, x in TRUNK if bool(df.loc[n, 'arc_reversed'])]
        for n, x in rev:
            ax.scatter([x], [df.loc[n, col]], s=16, facecolor='white', edgecolor=INK, lw=0.8, zorder=5)
        xt, yt_ = draw(THINK, SLATE, 3)
        xi, yi = draw(INSTRUCT, INK, 4)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.set_ylim(*ylim)
        ax.set_yticks(yt)
        ax.set_yticklabels([f'{v:g}' for v in yt])
        ax.set_title(title, loc='left', fontsize=8, pad=3)
        if col == PANELS[0][0]:
            ax.text(XR - 0.1, ylim[1] * 0.97, 'band: nine models', color=GREY, fontsize=6.5, ha='right', va='top')
        if col == PANELS[1][0]:
            ax.text(
                XL + 0.15,
                ylim[0] + 0.04 * (ylim[1] - ylim[0]),
                'open: 320k steps, curve read reversed',
                color=GREY,
                fontsize=6.5,
                ha='left',
                va='bottom',
            )
        span = ylim[1] - ylim[0]
        l0, h0 = sorted([(yi, 'Instruct', INK, xi), (yt_, 'Think', SLATE, xt)], key=lambda r: r[0])
        ylo, yhi = l0[0], h0[0]
        if yhi - ylo < 0.16 * span:
            mid = (yhi + ylo) / 2
            ylo, yhi = mid - 0.08 * span, mid + 0.08 * span
        for (y0, lab, c, x0), y in ((l0, ylo), (h0, yhi)):
            lx = XR + 0.12
            ax.text(lx, y, lab, color=c, fontsize=7, va='center', ha='left', clip_on=False)
            if x0 < XR - 0.5:
                ax.plot([x0 + 0.15, lx - 0.06], [y0, y], color=c, lw=0.6, clip_on=False, zorder=2)
    axes[0].set_xlim(XL, XR)
    ticks = [
        (INIT_X, '0'),
        (3, '1k'),
        (4, '10k'),
        (5, '100k'),
        (MID_X, 'Mid'),
        (BASE_X, 'Base'),
        (POST[0], 'SFT'),
        (POST[1], 'DPO'),
        (POST[2], 'RL'),
        (POST[3], 'RL+'),
    ]
    axes[-1].set_xticks([t for t, _ in ticks])
    axes[-1].set_xticklabels([lab for _, lab in ticks])
    for a, b, lab in bands:
        if lab:
            axes[-1].annotate(
                lab,
                xy=(INIT_X if lab == 'Init' else (a + b) / 2, 0),
                xycoords=('data', 'axes fraction'),
                xytext=(0, -14),
                textcoords='offset points',
                ha='center',
                va='top',
                fontsize=7,
                color=INK,
            )
    fig.savefig(pdf)
    fig.savefig(png, dpi=400)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(STAGES / 'table.csv')
    rows = []
    for _, t in table.iterrows():
        r = dict(checkpoint=t.checkpoint, box=t.box)
        r.update(shape(STAGES / 'fits' / t.box / t.checkpoint / 'bcpc/model.npz'))
        r['residual_share'] = t.residual_share
        # the readout order must agree with the one table.csv reports
        assert r['arc_order'] == t.arc_order, (t.checkpoint, r['arc_order'], t.arc_order)
        assert r['in_order_either_direction'] == bool(t.arc_in_order_either_direction), t.checkpoint
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'shape_by_checkpoint.csv', index=False)

    ref = []
    for lab, rel in PAPER_MODELS.items():
        r = dict(model=lab)
        r.update(shape(PAPER_FITS / rel / 'bcpc/model.npz'))
        for (col, d), rep in zip(REPORTED_COLS, PAPER_REPORTED[lab]):
            r[f'{col}_reported'] = rep
            r[f'{col}_match'] = bool(abs(round(r[col], d) - rep) < 10**-d / 2 + 1e-9)
        ref.append(r)
    ref = pd.DataFrame(ref).set_index('model')
    ref.to_csv(OUT / 'paper_models.csv')

    # the paper's Olmo is the released Instruct checkpoint of this study
    inst = df[df.checkpoint == 'Olmo-3.1-32B-Instruct'].iloc[0]
    for col in ('turning_deg', 'bend', 'guttman_r2', 'gap_cv'):
        assert abs(inst[col] - ref.loc['Olmo', col]) < 1e-9, col

    one = df.drop_duplicates('checkpoint').set_index('checkpoint')
    figure(one, ref, OUT / 'shape_by_checkpoint.pdf', OUT / 'shape_by_checkpoint.png')
    show = [
        'turning_deg',
        'turning_wh_deg',
        'len_over_chord',
        'bend',
        'planarity_centroids',
        'planarity_curve',
        'guttman_r2',
        'cosine_fit_F',
        'gap_cv',
        'end_crowding',
        'residual_share',
        'closest_approach',
        'crossings_2d',
    ]
    pd.set_option('display.width', 250)
    print(one[['oriented_order'] + show].round(3).to_string())
    print(ref[[c for c in show if c != 'residual_share']].round(3).to_string())
    print(ref[[c for c in ref.columns if c.endswith('_match')]].to_string())


if __name__ == '__main__':
    main()
