"""How the stakes representation changes across depth and token position (appendix, part C).

Reads the per-site centroids and probe directions written by c_drift_compute.py
(out/representation_drift/sites/*.npz). For every site it compares the seven level centroids
with those at the reference site (the paper's read block, last token; about 0.7 L) and with the
previous site:
  rotation    mean principal angle between the two 6-dimensional centroid subspaces (degrees)
  translation distance between the centroid means over the geometric mean of the two spreads
  scale       spread of the site over spread of the reference (spread = RMS centroid distance
              from the centroid mean)
  residual    Procrustes disparity of the two centred, unit-norm 7-point shapes after the best
              rotation (0 = same shape, 1 = nothing shared)
  probe_cos   cosine of the site's probe direction with the reference probe direction
The null residual compares the reference shape with itself under shuffled level labels.

Writes drift.csv, null.csv and summary.csv to out/representation_drift/ and for_paper/design/data/c_drift/, and the figure
<paper>/figures/new/c_drift.pdf (paper folder from $STAKES_PAPER, default ../papers/stakes)
with a 200 dpi PNG beside it in out/representation_drift/.
"""

from __future__ import annotations

import itertools
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import theme  # noqa: E402
from c_drift_compute import SLUGS, POSITION_LAYER, path_of, sites_of  # noqa: E402

sys.path.insert(0, str(REPO))
from for_paper.rebuild.latex_table import half_up  # noqa: E402

OUT = REPO / 'out' / 'representation_drift'
DATA = HERE / 'data' / 'c_drift'  # tracked copy of the small result tables
PAPER = Path(os.environ.get('STAKES_PAPER', str(REPO.parent / 'papers' / 'stakes')))
READ = {
    'Gemma': 'L42',
    'Inkling': 'a40',
    'Llama': 'L56',
    'Mistral': 'L28',
    'Muse': 'L36',
    'Nemotron': 'L36',
    'Olmo': 'L44',
    'Qwen3.8': 'L44',
    'Qwen4': 'L28',
}
POS_ORDER = ['last'] + [f'end-{k}' for k in range(1, 10)] + ['mean', 'max']
POS_X = {p: i for i, p in enumerate(POS_ORDER[:10])} | {'mean': 12.3, 'max': 16.8}  # tick labels 4 pt apart
POS_RIGHT = 17.6  # right edge of panel b


def centred(C):
    m = C.mean(0)
    return C - m, m


def spread(A):
    return float(np.sqrt((A**2).sum(1).mean()))


def principal_angles(A, B):
    """Principal angles (degrees) between the row spaces of A and B."""
    qa = np.linalg.qr(A.T)[0][:, : np.linalg.matrix_rank(A)]
    qb = np.linalg.qr(B.T)[0][:, : np.linalg.matrix_rank(B)]
    s = np.clip(np.linalg.svd(qa.T @ qb, compute_uv=False), -1, 1)
    return np.degrees(np.arccos(s))


def disparity(A, B):
    """Orthogonal Procrustes disparity of centred shapes A, B (k x d): 1 - (sum sv)^2 after unit norm.
    The singular values of A^T B equal those of Ra Rb^T from thin QR of A^T and B^T."""
    A = A / np.linalg.norm(A)
    B = B / np.linalg.norm(B)
    ra = np.linalg.qr(A.T)[1]
    rb = np.linalg.qr(B.T)[1]
    return float(1 - np.linalg.svd(ra @ rb.T, compute_uv=False).sum() ** 2)


def compare(Ca, wa, Cb, wb):
    A, ma = centred(Ca.astype(np.float64))
    B, mb = centred(Cb.astype(np.float64))
    sa, sb = spread(A), spread(B)
    ang = principal_angles(A, B)
    return dict(
        rotation_mean_deg=float(ang.mean()),
        rotation_max_deg=float(ang.max()),
        translation=float(np.linalg.norm(ma - mb) / np.sqrt(sa * sb)),
        scale=sa / sb,
        residual=disparity(A, B),
        probe_cos=float(wa @ wb / np.linalg.norm(wa) / np.linalg.norm(wb)),
    )


def load(slug, kind, layer, position):
    z = np.load(path_of(slug, kind, layer, position))
    return z['centroids'], z['weight']


def build_tables():
    rows, nulls = [], []
    rng = np.random.default_rng(0)
    perms = [p for p in itertools.permutations(range(7)) if p != tuple(range(7))]
    for slug, name in SLUGS.items():
        sites = sites_of(slug)
        missing = [s for s in sites if not path_of(slug, *s).exists()]
        assert not missing, f'{slug}: {len(missing)} sites not fitted, e.g. {missing[:3]}'
        layer_sites = [s for s in sites if s[0] == 'layers']
        n = len(layer_sites)
        ref = load(slug, 'layers', READ[name], 'last')
        prev = None
        i_read = [s[1] for s in layer_sites].index(READ[name])
        for i, s in enumerate(layer_sites):
            cur = load(slug, *s)
            r = dict(model=name, kind='layers', site=s[1], depth=i / n, offset=(i - i_read) / n, **compare(*cur, *ref))
            if prev is not None:
                r |= {f'prev_{k}': v for k, v in compare(*cur, *prev).items()}
            rows.append(r)
            prev = cur
        pref = load(slug, 'positions', POSITION_LAYER, 'last')
        for s in sorted([s for s in sites if s[0] == 'positions'], key=lambda s: POS_ORDER.index(s[2])):
            rows.append(dict(model=name, kind='positions', site=s[2], depth=np.nan, **compare(*load(slug, *s), *pref)))
        # the read site seen by the two captures: same block, same token, separate runs
        check = compare(*pref, *ref)
        assert check['probe_cos'] > 0.99 and check['residual'] < 0.01, f'{name}: the two captures differ: {check}'
        rows.append(dict(model=name, kind='capture_check', site=READ[name], depth=np.nan, **check))
        A, _ = centred(ref[0].astype(np.float64))
        pick = rng.choice(len(perms), 500, replace=False)
        nulls.append(dict(model=name, null_residual=float(np.mean([disparity(A[list(perms[k])], A) for k in pick]))))
    drift = pd.DataFrame(rows)
    null = pd.DataFrame(nulls)
    OUT.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    for folder in (OUT, DATA):
        drift.to_csv(folder / 'drift.csv', index=False)
        null.to_csv(folder / 'null.csv', index=False)
    return drift, null


MEDIAN_MODELS = 5  # the median is drawn only at depths and tokens that at least this many models have


def draw(drift, null):
    theme.use()
    fig = theme.figure('col', 3.0)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.2, 1])
    axes = [[fig.add_subplot(gs[r, c]) for c in range(2)] for r in range(2)]
    metrics = [('probe_cos', 'Probe cosine with read site'), ('residual', 'Shape residual')]
    lay = drift[drift['kind'] == 'layers']
    pos = drift[drift['kind'] == 'positions'].copy()
    pos['x'] = pos['site'].map(POS_X)
    grid_depth = np.linspace(-0.8, 0.3, 111)
    for r, (col, ylabel) in enumerate(metrics):
        ax = axes[r][0]
        theme.axes_style(ax)
        curves = []
        for name in theme.MODELS:
            f = lay[lay['model'] == name]
            ax.plot(f['offset'], f[col], **theme.model_style(name))
            curves.append(np.interp(grid_depth, f['offset'], f[col], left=np.nan, right=np.nan))
        curves = np.array(curves)
        enough = np.isfinite(curves).sum(0) >= MEDIAN_MODELS
        ax.plot(
            grid_depth[enough], np.nanmedian(curves[:, enough], axis=0), color=theme.ACCENT, lw=theme.LW_DATA, zorder=4
        )
        ax.set_xlim(-0.85, 0.32)
        ax.set_xticks([-0.75, -0.5, -0.25, 0, 0.25], ['\u22120.75', '\u22120.5', '\u22120.25', '0', '0.25'])
        ax.set_ylabel(ylabel)
        ax2 = axes[r][1]
        theme.axes_style(ax2)
        for name in theme.MODELS:
            f = pos[pos['model'] == name].sort_values('x')
            ends = f[f['x'] <= 9]
            ax2.plot(ends['x'], ends[col], **theme.model_style(name))
            pooled = f[f['x'] > 9]
            ax2.plot(pooled['x'], pooled[col], 'o', color=theme.CONTEXT, ms=theme.MS_SMALL, zorder=2)
        by_x = pos.groupby('x')[col]
        med = by_x.median()[by_x.count() >= MEDIAN_MODELS]
        ax2.plot(med.index[med.index <= 9], med[med.index <= 9], color=theme.ACCENT, lw=theme.LW_DATA, zorder=4)
        ax2.plot(med.index[med.index > 9], med[med.index > 9], 'o', color=theme.ACCENT, ms=theme.MS, zorder=5)
        ax2.set_xticks([0, 3, 6, 9, POS_X['mean'], POS_X['max']], ['0', '3', '6', '9', 'mean', 'max'])
        ax2.set_xlim(-0.6, POS_RIGHT)
        if col == 'probe_cos':
            for a in (ax, ax2):
                a.set_ylim(-0.1, 1.05)
                a.axhline(0, color=theme.INK_3, lw=theme.LW_REF, ls=theme.DASH_REF, zorder=1)
        else:
            nv = float(null['null_residual'].median())
            for a in (ax, ax2):
                a.set_ylim(0, nv + 0.12)
            theme.ref_line(ax, nv, 'shuffled levels', axis='y', where='start')
            ax2.axhline(nv, color=theme.INK_3, lw=theme.LW_REF, ls=theme.DASH_REF, zorder=1)
        ax2.set_yticklabels([])
    axes[1][0].set_xlabel('Depth from read block')
    axes[1][1].set_xlabel('Tokens before the end')
    theme.panel_title(axes[0][0], 'a', 'By depth, last token')
    theme.panel_title(axes[0][1], 'b', 'By position, 0.7 L')
    theme.direct_labels(
        axes[0][1],
        POS_RIGHT,
        {'median': float(pos[pos['x'] == POS_X['max']]['probe_cos'].median())},
        colors={'median': theme.ACCENT},
    )
    stem = str(PAPER / 'figures' / 'new' / 'c_drift')
    return theme.save(fig, stem, png_dir=str(OUT), expect_width=theme.COL)


def summary(drift):
    """One row per model: median next-block angle, then half depth vs read and end-1 vs last."""
    out = []
    for name in theme.MODELS:
        lay = drift[(drift['model'] == name) & (drift['kind'] == 'layers')].reset_index(drop=True)
        half = lay.iloc[len(lay) // 2]
        e1 = drift[(drift['model'] == name) & (drift['kind'] == 'positions') & (drift['site'] == 'end-1')].iloc[0]
        out.append(
            dict(
                model=name,
                next_angle=float(lay['prev_rotation_mean_deg'].median()),
                next_cos=float(lay['prev_probe_cos'].median()),
                half_site=half['site'],
                half_angle=half['rotation_mean_deg'],
                half_shift=half['translation'],
                half_scale=half['scale'],
                half_cos=half['probe_cos'],
                e1_angle=e1['rotation_mean_deg'],
                e1_shift=e1['translation'],
                e1_scale=e1['scale'],
                e1_cos=e1['probe_cos'],
            )
        )
    s = pd.DataFrame(out)
    for folder in (OUT, DATA):
        s.to_csv(folder / 'summary.csv', index=False)
    lines = [
        r'\begin{table}[!htbp]',
        r'\centering',
        r'\caption{%',
        r'    \textbf{The level centroids rotate and shift between blocks and between token positions.}',
        r'    \emph{Angle} is the mean principal angle between the two centroid subspaces, in degrees.',
        r'    \emph{Shift} is the distance between the means of the two sets of centroids, divided by the geometric mean of their spreads, where the spread is the root mean square distance of the centroids from their mean.',
        r'    \emph{Scale} is the spread of the centroids divided by their spread at the layer and token position that our probe uses.',
        r'    \emph{Next block} compares consecutive blocks and reports the median over all such pairs.',
        r'    \emph{Half depth} compares the block at half depth with the block that our probe uses.',
        r'    For Inkling, the blocks are its block calls in the order of execution (Appendix~\ref{app:layer_sweep}).',
        r'    \emph{One token back} compares the token before the final token with the final token, at the block that our probe uses.%',
        r'}',
        r'\label{tab:c_drift}',
        r'\small',
        r'\setlength{\tabcolsep}{2.5pt}',
        r'\begin{tabular}{@{}lccccccc@{}}',
        r'\toprule',
        r' & Next block & \multicolumn{3}{c}{Half depth} & \multicolumn{3}{c}{One token back} \\',
        r'\cmidrule(lr){2-2}\cmidrule(lr){3-5}\cmidrule(lr){6-8}',
        r'Model & Angle & Angle & Shift & Scale & Angle & Shift & Scale \\',
        r'\midrule',
    ]
    for r in s.itertuples():
        lines.append(
            f'{r.model} & {half_up(r.next_angle, 0)} & {half_up(r.half_angle, 0)} & {half_up(r.half_shift, 1)} & '
            f'{half_up(r.half_scale)} & {half_up(r.e1_angle, 0)} & {half_up(r.e1_shift, 1)} & {half_up(r.e1_scale)} \\\\'
        )
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
    target = PAPER / 'app' / 'new' / 'c_drift_table.tex'
    target.write_text('\n'.join(lines))
    return s, target


if __name__ == '__main__':
    d, n = build_tables()
    print(draw(d, n))
    print(summary(d)[1])
