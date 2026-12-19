"""Tables and figure for the appendix 'Monotone Transforms of the Stakes Score' (key interval_transform).

Reads only the CSVs under out/interval_transform/ (equal_spacing, equal_spacing_review, known_quantities,
curve_reparam, curve_reparam_review) and, for the per-ladder slope per doubling, the cached ladder positions
in out/interval_scale_doubling and out/interval_scale_llama (the same rows known_quantities/analyse.py reads).

Usage: make.py <paper worktree> <numbers.json path>
Writes <paper>/tables/interval_transform/*.tex and <paper>/figures/interval_transform/transforms.pdf.
"""

import os as _rb_os
import pathlib as _rb_pl  # repo root from this file; paper and scratch folders from the environment

RB_REPO = _rb_pl.Path(__file__).resolve().parents[3]
RB_PAPER = _rb_pl.Path(_rb_os.environ.get('STAKES_PAPER', str(RB_REPO.parent / 'papers' / 'stakes')))
RB_SCRATCH = _rb_pl.Path(_rb_os.environ.get('STAKES_SCRATCH', str(RB_REPO / 'out' / 'rebuild_scratch')))
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(str(RB_REPO))
SRC = ROOT / 'out/interval_transform'
PAPER = Path(sys.argv[1])
NUMBERS = Path(sys.argv[2])
KEY = 'interval_transform'
TAB = Path((str(RB_SCRATCH) + '/tablestyle/newdesign/ci/tabs')) / KEY
FIG = PAPER / 'figures' / KEY
TAB.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

SHORT = {
    'gemma-4-31B-it': 'Gemma',
    'Inkling-2-Mini': 'Inkling',
    'Llama-3.3-70B-Instruct': 'Llama',
    'Mistral-Small-3.2-24B-Instruct-2506': 'Mistral',
    'Muse-Glimmer-30B': 'Muse',
    'NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16': 'Nemotron',
    'Olmo-3.1-32B-Instruct': 'Olmo',
    'Qwen3.8-27B': 'Qwen3.8',
    'Qwen4-35B-A3B': 'Qwen4',
}
MODELS = list(SHORT.values())
FULL = {v: k for k, v in SHORT.items()}
NUM = {}


def short(df):
    df = df.copy()
    df['model'] = df['model'].map(SHORT)
    assert df['model'].notna().all()
    return df


def f(x, d=2, sign=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return '--'
    s = f'{x:+.{d}f}' if sign else f'{x:.{d}f}'
    if s.lstrip('+-').strip('0.') == '':  # rounds to zero
        s = f'{0:.{d}f}'
    return s.replace('-', '$-$')


def write(name, caption, label, header, rows, colspec, wide=True, pre=None, note=None):
    env = 'widetable' if wide else 'table'
    lines = [rf'\begin{{{env}}}' + ('' if wide else '[!htbp]'), r'\centering', r'\caption{%']
    lines += ['    ' + c for c in caption] + [
        '}',
        rf'\label{{{label}}}',
        r'\small',
        r'\begin{adjustbox}{max width=\linewidth}',
        rf'\begin{{tabular}}{{{colspec}}}',
        r'\toprule',
    ]
    lines += (pre or []) + [header + r' \\', r'\midrule']
    for r in rows:
        lines.append(r'\midrule' if r == 'MID' else ' & '.join(r) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{adjustbox}', rf'\end{{{env}}}', '']
    (TAB / f'{name}.tex').write_text('\n'.join(lines))


# ======================================================================= 1. centroid gaps on the stakes score
rt = short(pd.read_csv(SRC / 'equal_spacing_review/recheck_training.csv'))
rt = rt[(rt.readout == 'score') & (rt.weights == 'weighted')].set_index('model')
ps = short(pd.read_csv(SRC / 'equal_spacing/per_model_summary.csv'))
ps_s = ps[ps.readout == 'score'].set_index('model')
ps_a = ps[ps.readout == 'arc'].set_index('model')
oob = short(pd.read_csv(SRC / 'equal_spacing_review/oob_probe_heldout.csv'))
oobsum = short(pd.read_csv(SRC / 'equal_spacing_review/per_model_oob_summary.csv')).set_index('model')
ts = short(pd.read_csv(SRC / 'equal_spacing/training_spacing.csv'))

# the high -> very_high gap (index 4) under every transform fitted to the training prompts
ts['argmin'] = ts[[f'gap{i}' for i in range(6)]].to_numpy().argmin(1)
fams = ['identity', 'log_shift', 'boxcox', 'exp', 'logit', 'isotonic']
sc = ts[(ts.readout == 'score') & ts.family.isin(fams)]
NUM['score_hvh_shortest_all_transforms_sources'] = bool((sc.argmin == 4).all())
NUM['score_hvh_shortest_rows'] = int(len(sc))

gap_rows = []
for m in MODELS:
    r = rt.loc[m]
    g = [r[f'g{i}'] for i in range(6)]
    # cross-check against the values.parquet-based table
    assert np.allclose(g, [ps_s.loc[m, f'raw_gap{i}'] for i in range(6)], atol=1e-9)
    k = int(np.argmin(g))
    cells = [rf'\textbf{{{f(v)}}}' if i == k else f(v) for i, v in enumerate(g)]
    o = oob[oob.model == m]
    share = float((o.oob_argmin_gap == 4).mean())
    assert abs(share - oobsum.loc[m, 'share_reps_that_gap_shortest']) < 1e-12
    gap_rows.append([m] + cells + [f(r['ratio']), f(1e3 * r['U'], 1), f(o.oob_gap4.mean()), f(share)])
    NUM.setdefault('score_gap_argmin', {})[m] = k
    NUM.setdefault('score_gap_ratio', {})[m] = r['ratio']
    NUM.setdefault('oob_share_hvh_shortest', {})[m] = share
    NUM.setdefault('oob_gap_hvh_mean', {})[m] = float(o.oob_gap4.mean())
write(
    'gaps',
    [
        r'\textbf{Spacing of the class centroids along the stakes score.}',
        r'Consecutive gaps between the seven class centroids on the training prompts, as shares of the '
        r'\lvl{very\_low} to \lvl{catastrophic} span (even spacing: $1/6 \approx 0.17$); the shortest gap '
        r'in each row is in bold.',
        r'Max/min: ratio of the widest to the narrowest gap. $U$: unevenness, $1 - R^2$ of the seven centroids '
        r'regressed on the level index $k$.',
        r'Out of bag: the \lvl{high} to \lvl{very\_high} gap on the tasks left out of each of 50 bootstrap '
        r'refits of the stakes probe (mean), and the share of refits in which it is the shortest gap.%',
    ],
    'tab:it_gaps',
    r'Model & VL--L & L--ML & ML--MH & MH--H & H--VH & VH--C & Max/min & $U \times 10^3$ & H--VH & Shortest',
    gap_rows,
    '@{}lcccccccccc@{}',
    pre=[
        r' & \multicolumn{8}{c}{Training prompts} & \multicolumn{2}{c}{Out of bag} \\',
        r'\cmidrule(lr){2-9} \cmidrule(lr){10-11}',
    ],
)

# ======================================================================= 2. held-out unevenness
oob = oob.copy()
held_rows = []
for m in MODELS:
    o = oob[oob.model == m]
    row = [m, f(1e3 * o.U_oob_identity.mean(), 1)]
    for fam in ('exp', 'log_shift', 'isotonic'):
        d = 1e3 * (o[f'U_oob_{fam}'] - o.U_oob_identity)
        lo, hi = np.quantile(d, [0.025, 0.975])
        # cross-check with the review summary
        assert abs(d.mean() / 1e3 - oobsum.loc[m, f'dU_{fam}']) < 1e-12
        row.append(f'{f(d.median(), 1, True)} [{f(lo, 1)}, {f(hi, 1)}]')
        NUM.setdefault(f'oob_dU_{fam}_x1e3', {})[m] = [
            float(d.median()),
            float(lo),
            float(hi),
            float((d < 0).mean()),
            float(d.mean()),
            float(d.max()),
        ]
    for P in (ps_s, ps_a):
        row += [
            f(1e3 * P.loc[m, 'U_heldhalf_identity'], 1),
            f(1e3 * P.loc[m, 'U_heldhalf_exp'], 1),
            f(1e3 * P.loc[m, 'U_heldhalf_isotonic'], 1),
        ]
    for tag, P in (('score', ps_s), ('arc', ps_a)):
        NUM.setdefault(f'halves_{tag}', {})[m] = [
            P.loc[m, c] for c in ('U_heldhalf_identity', 'U_heldhalf_exp', 'U_heldhalf_isotonic')
        ]
    NUM.setdefault('oob_U_identity_x1e3', {})[m] = float(1e3 * o.U_oob_identity.mean())
    held_rows.append(row)
# recompute the task-half means from the fold file
fo = short(pd.read_csv(SRC / 'equal_spacing/task_half_folds.csv'))
for m in MODELS:
    for rd, P in (('score', ps_s), ('arc', ps_a)):
        g = fo[(fo.model == m) & (fo.readout == rd)].groupby('family').U_heldout_half.mean()
        assert (
            abs(g['exp'] - P.loc[m, 'U_heldhalf_exp']) < 1e-12
            and abs(g['isotonic'] - P.loc[m, 'U_heldhalf_isotonic']) < 1e-12
        )
write(
    'heldout',
    [
        r'\textbf{Unevenness of the class centroids on held-out prompts, before and after a monotone transform.}',
        r'All values are $U \times 10^3$ (Table~\ref{tab:it_gaps}); lower is more even.',
        r'\emph{Out of bag:} for each of 50 bootstrap refits of the stakes probe, the transform is fitted on the '
        r'in-bag tasks and $U$ is measured on the tasks the refit did not see; we give $U$ of the untransformed '
        r'score (mean) and the change $\Delta U$ under each transform (median, with the 2.5th and 97.5th percentiles over refits).',
        r'\emph{Task halves:} the transform is fitted on a random half of the training tasks and $U$ is measured on '
        r'the other half (mean over 10 splits); the probe and the curve are the full-sample fits.',
        r'Exp: $g(p) = (e^{bp} - 1)/b$. Log: $\log(p + a)$. PL: the piecewise-linear map sending each class '
        r'centroid to $k/6$.%',
    ],
    'tab:it_heldout',
    r'Model & $U$ & Exp & Log & PL & None & Exp & PL & None & Exp & PL',
    held_rows,
    '@{}lcccccccccc@{}',
    pre=[
        r' & \multicolumn{4}{c}{Stakes score, out of bag} & \multicolumn{3}{c}{Stakes score, task halves} '
        r'& \multicolumn{3}{c}{Arc length, task halves} \\',
        r'\cmidrule(lr){2-5} \cmidrule(lr){6-8} \cmidrule(lr){9-11}',
        r' & & \multicolumn{3}{c}{$\Delta U$} & & & & & & \\',
        r'\cmidrule(lr){3-5}',
    ],
)

# ======================================================================= 3. held-out ladders
hl = short(pd.read_csv(SRC / 'equal_spacing/heldout_ladders.csv'))
hl = hl[(hl.readout == 'score') & (hl.source == 'own')]
orc = short(pd.read_csv(SRC / 'equal_spacing/oracle_exp_calibration_to_situated.csv')).set_index('model')
lad_rows = []
for m in MODELS:
    row = [m]
    for split, target in (('calibration', 'rung'), ('calibration', 'log2_amount'), ('situated', 'rung')):
        x = hl[(hl.model == m) & (hl.split == split) & (hl.target == target)].set_index('family')
        row += [
            f(x.loc['identity', 'mean_r2']),
            f(x.loc['exp', 'diff'], 3, True),
            f(x.loc['isotonic', 'diff'], 3, True),
        ]
        for fam in ('exp', 'isotonic'):
            NUM.setdefault(f'ladder_d_{split}_{target}_{fam}', {})[m] = float(x.loc[fam, 'diff'])
        NUM.setdefault(f'ladder_n_{split}_{target}', {})[m] = int(x.loc['identity', 'n_ladders'])
    o = orc.loc[m]
    row.append(f"{f(o.situated_diff, 3, True)} [{f(o.situated_diff_lo, 3)}, {f(o.situated_diff_hi, 3)}]")
    NUM.setdefault('oracle', {})[m] = [
        float(o.b_fit_on_calibration),
        float(o.situated_diff),
        float(o.situated_diff_lo),
        float(o.situated_diff_hi),
    ]
    lad_rows.append(row)
write(
    'ladders',
    [
        r'\textbf{Rank agreement along held-out ladders before and after a monotone transform of the stakes score.}',
        r'Mean over ladders of the squared Pearson correlation between the score and the ladder position, for the '
        r'untransformed score (None) and its change under the Exp and PL transforms of Table~\ref{tab:it_heldout} '
        r'fitted to even out the training centroids.',
        r'\evalset{Stakes ladder}: the 50 stakes-frame ladders by rung, and the 42 that state a numeric amount by '
        r'$\log_2$ of the amount. \evalset{Situated context}: the 16 tasks by the designed stakes rank of their settings.',
        r'Last column: Exp fitted to maximize the mean $R^2$ on \evalset{Stakes ladder}, then applied to '
        r'\evalset{Situated context} (change, with a 95\% ladder-bootstrap interval).%',
    ],
    'tab:it_ladders',
    r'Model & None & Exp & PL & None & Exp & PL & None & Exp & PL & Exp fitted on ladders',
    lad_rows,
    '@{}lcccccccccc@{}',
    pre=[
        r' & \multicolumn{3}{c}{\evalset{Stakes ladder}, rung} & \multicolumn{3}{c}{\evalset{Stakes ladder}, '
        r'$\log_2$ amount} & \multicolumn{3}{c}{\evalset{Situated context}, rank} & '
        r'\evalset{Situated context} \\',
        r'\cmidrule(lr){2-4} \cmidrule(lr){5-7} \cmidrule(lr){8-10} \cmidrule(lr){11-11}',
    ],
)

# ======================================================================= 4. doubling ladders
from stakes_score.interval_amounts import LADDERS  # noqa: E402

pos = pd.concat(
    [
        pd.read_csv(ROOT / 'out/interval_scale_doubling/positions.csv'),
        pd.read_csv(ROOT / 'out/interval_scale_llama/positions.csv'),
    ]
)
pos = pos[pos.kind == 'stakes']


def slopes(corpora, model, readout):
    q = pos[pos.corpus.isin(corpora) & (pos.model == model) & (pos.readout == readout)]
    q = q[q.family.map(lambda fm: LADDERS[fm][1] if fm in LADDERS else 1) > 0]
    out = {}
    for fm, g in q.groupby('family'):
        g = g.groupby('amount', as_index=False).position.mean()
        out[fm] = np.polyfit(np.log2(g.amount), g.position, 1)[0]
    return pd.Series(out)


pm = short(pd.read_csv(SRC / 'known_quantities/per_model.csv'))
st = short(pd.read_csv(SRC / 'known_quantities/score_transform.csv'))
dbl_rows = []
for readout, label in (('stakes_score', 'Stakes score'), ('arc_length', 'Arc length')):
    if dbl_rows:
        dbl_rows.append('MID')
    for i, m in enumerate(MODELS):
        r = pm[(pm.model == m) & (pm.readout == readout) & (pm['sample'] == 'severity_doubling')].iloc[0]
        h = st[(st.model == m) & (st.readout == readout)].iloc[0]
        b = slopes(['severity_doubling', 'severity_doubling_extra'], FULL[m], readout)
        assert len(b) == r.families
        q25, q50, q75 = np.quantile(b, [0.25, 0.5, 0.75])
        dbl_rows.append(
            [
                label if i == 0 else '',
                m,
                str(int(r.families)),
                f(r.loo_R2_log),
                f(r.loo_R2_linear),
                f"{f(r.lambda_hat, 2)} [{f(r.lambda_boot_low, 2)}, {f(r.lambda_boot_high, 2)}]",
                f(100 * r.heldout_excess_vs_log_median, 0, True),
                f(100 * r.lomo_excess_vs_log, 0, True),
                f"{f(100 * h.h_heldout_family_excess_median, 0, True)} [{f(100 * h.h_heldout_family_excess_low, 0)}, "
                f"{f(100 * h.h_heldout_family_excess_high, 0)}]",
                f(100 * q50, 2),
                f(q75 / q25, 1),
            ]
        )
        NUM.setdefault(f'dbl_{readout}', {})[m] = dict(
            fam=int(r.families),
            R2_log=r.loo_R2_log,
            R2_lin=r.loo_R2_linear,
            lam=r.lambda_hat,
            lam_ci=[r.lambda_boot_low, r.lambda_boot_high],
            split_excess=r.heldout_excess_vs_log_median,
            lomo_excess=r.lomo_excess_vs_log,
            h_excess=[h.h_heldout_family_excess_median, h.h_heldout_family_excess_low, h.h_heldout_family_excess_high],
            slope_med=q50,
            iqr_ratio=q75 / q25,
            slope_neg=int((b <= 0).sum()),
            cv=r.slope_per_doubling_cv_between_families,
        )
write(
    'doubling',
    [
        r'\textbf{Shape of each readout along ladders whose stated amount doubles.}',
        r'Ladders: families of first-person predicaments whose stated amount alone sets the stakes, each with 39 '
        r'amounts from three interleaved doubling series spanning 12 doublings (Llama has the 16 emergency families only).',
        r'Each readout is put on a scale where the \lvl{very\_low} and \lvl{catastrophic} centroids sit at 0 and 1. '
        r'$R^2$: leave-one-amount-out fit of a separate line per ladder on $\log q$ (Log) or on $q$ (Amount).',
        r'$\lambda$: Box-Cox power of the amount, $(q^\lambda - 1)/\lambda$, that best fits all ladders jointly '
        r'($0$ is $\log q$, $1$ is $q$), with a 95\% ladder-bootstrap interval.',
        r'Held-out excess: percent change in leave-one-out error against $\log q$ when $\lambda$ is chosen on '
        r'half the ladders and scored on the other half (median of 200 splits), or chosen on the other eight models.',
        r'Monotone $h$: a piecewise-linear increasing map of the readout fitted to make it linear in $\log q$, '
        r'scored on held-out ladders (median and 95\% range over 40 splits).',
        r'Step: median slope per doubling over ladders, in percent of the span, and the ratio of its 75th to 25th percentile.%',
    ],
    'tab:it_doubling',
    r'Readout & Model & Ladders & Log & Amount & $\lambda$ & Halves & Models & Monotone $h$ & Median & Q3/Q1',
    dbl_rows,
    '@{}llccccccccc@{}',
    pre=[
        r' & & & \multicolumn{2}{c}{$R^2$} & & \multicolumn{2}{c}{Held-out excess (\%)} & & '
        r'\multicolumn{2}{c}{Step per doubling} \\',
        r'\cmidrule(lr){4-5} \cmidrule(lr){7-8} \cmidrule(lr){10-11}',
    ],
)

# ======================================================================= 5. Stakes ladder amounts: log vs rank
lr = short(pd.read_csv(SRC / 'known_quantities/review/log_vs_rank.csv'))
bt = short(pd.read_csv(SRC / 'known_quantities/review/calibration_log_vs_rank_boot.csv'))
cal_rows = []
for readout, label in (('stakes_score', 'Stakes score'), ('arc_length', 'Arc length')):
    if cal_rows:
        cal_rows.append('MID')
    for i, m in enumerate(MODELS):
        x = lr[(lr.model == m) & (lr.readout == readout) & (lr.corpus == 'severity_calibration_unambiguous')].iloc[0]
        b = bt[(bt.model == m) & (bt.readout == readout)].iloc[0]
        r = pm[(pm.model == m) & (pm.readout == readout) & (pm['sample'] == 'severity_calibration_unambiguous')].iloc[0]
        h = st[(st.model == m) & (st.readout == readout)].iloc[0]
        assert abs(x.sse_log_over_rank - b.sse_log_over_rank) < 1e-9
        assert abs(x.R2_log - r.loo_R2_log) < 1e-9
        cal_rows.append(
            [
                label if i == 0 else '',
                m,
                f(x.R2_log),
                f(x.R2_rank),
                f(x.uneven_R2_log),
                f(x.uneven_R2_rank),
                f"{f(b.sse_log_over_rank)} [{f(b.low)}, {f(b.high)}]",
                f(x.families_log_beats_rank),
                f(r.lambda_hat, 2),
                f(100 * r.cross_corpus_excess_vs_log, 0, True),
                f(100 * h.h_on_calibration_ladders_excess, 0, True),
            ]
        )
        NUM.setdefault(f'cal_{readout}', {})[m] = dict(
            R2_log=x.R2_log,
            R2_rank=x.R2_rank,
            un_log=x.uneven_R2_log,
            un_rank=x.uneven_R2_rank,
            sse=[b.sse_log_over_rank, b.low, b.high],
            share_log=x.families_log_beats_rank,
            lam=r.lambda_hat,
            lam_ci=[r.lambda_boot_low, r.lambda_boot_high],
            cross=r.cross_corpus_excess_vs_log,
            h_cross=h.h_on_calibration_ladders_excess,
            fam=int(x.families),
        )
write(
    'amounts',
    [
        r'\textbf{Stated amount against rung rank on the \evalset{Stakes ladder} ladders that state an amount.}',
        r'The 41 stakes-frame ladders with at least three numeric amounts where more is worse (people, money, '
        r'days, probabilities, and others), with 3--7 rungs each. Readouts are on the 0--1 centroid scale of '
        r'Table~\ref{tab:it_doubling}.',
        r'$R^2$: leave-one-rung-out fit of a line per ladder on $\log q$ (Log) or on the rung rank (Rank), over all '
        r'ladders and over the 17 whose steps in $\log q$ differ by more than a factor of 1.5, where the two '
        r'predictors disagree most.',
        r'Error ratio: leave-one-out squared error under $\log q$ over that under rank, with a 95\% ladder-bootstrap '
        r'interval; below 1 favors $\log q$. Log wins: share of ladders with the lower error under $\log q$.',
        r'$\lambda$: Box-Cox power fitted on these ladders. From doubling: percent change in error against $\log q$ '
        r'when $\lambda$ or the monotone $h$ of Table~\ref{tab:it_doubling} is carried over from the doubling ladders.%',
    ],
    'tab:it_amounts',
    r'Readout & Model & Log & Rank & Log & Rank & Error ratio & Log wins & $\lambda$ & $\lambda$ & $h$',
    cal_rows,
    '@{}llccccccccc@{}',
    pre=[
        r' & & \multicolumn{2}{c}{$R^2$, all} & \multicolumn{2}{c}{$R^2$, uneven steps} & & & & '
        r'\multicolumn{2}{c}{From doubling (\%)} \\',
        r'\cmidrule(lr){3-4} \cmidrule(lr){5-6} \cmidrule(lr){10-11}',
    ],
)

# ======================================================================= 6. curve reparametrization: spacing
spc = short(pd.read_csv(SRC / 'curve_reparam/spacing.csv'))
spl = short(pd.read_csv(SRC / 'curve_reparam/spacing_heldout_splits.csv'))
spl['kind'] = np.where(spl.rep.astype(str).str.startswith('reg'), 'reg', 'half')
lomo = short(pd.read_csv(SRC / 'curve_reparam/spacing_leave_one_model_out.csv'))
crv_rows = []
for axis, label in (('arc_length', 'Arc length'), ('eta', 'Stakes score')):
    if crv_rows:
        crv_rows.append('MID')
    for i, m in enumerate(MODELS):
        s = spc[(spc.model == m) & (spc.axis == axis)].iloc[0]
        row = [
            label if i == 0 else '',
            m,
            f(s.lam_exp, 2),
            f(s.gap_ratio_identity, 1),
            f(s.gap_ratio_exp, 1),
            f(100 * s.rms_identity, 1),
            f(100 * s.rms_exp, 1),
        ]
        res = {}
        for kind in ('half', 'reg'):
            z = spl[(spl.model == m) & (spl.axis == axis) & (spl.kind == kind)]
            n = 20 if kind == 'half' else 9
            assert len(z) == n
            better = int((z.rms_B_exp < z.rms_B_identity).sum())
            row += [f(100 * z.rms_B_identity.mean(), 1), f(100 * z.rms_B_exp.mean(), 1), f'{better}/{n}']
            res[kind] = [z.rms_B_identity.mean(), z.rms_B_exp.mean(), better, n, z.lam_A.min(), z.lam_A.max()]
        lo = lomo[(lomo.model == m) & (lomo.axis == axis)].iloc[0]
        row += [f(lo.lam_other_models, 2), f(100 * lo.rms_other_lam, 1)]
        assert abs(lo.rms_identity - s.rms_identity) < 1e-9
        crv_rows.append(row)
        NUM.setdefault(f'curve_{axis}', {})[m] = dict(
            lam=s.lam_exp,
            ratio_id=s.gap_ratio_identity,
            ratio_exp=s.gap_ratio_exp,
            rms_id=s.rms_identity,
            rms_exp=s.rms_exp,
            gaps=s.gaps,
            **res,
            lam_other=lo.lam_other_models,
            rms_other=lo.rms_other_lam,
        )
write(
    'curve',
    [
        r'\textbf{A one-parameter reparametrization of each readout to even out the class means.}',
        r'Each readout is put on the 0--1 centroid scale and transformed by $g_\lambda(x) = (e^{\lambda x} - 1)/'
        r'(e^\lambda - 1)$, concave for $\lambda < 0$ (log-like) and convex for $\lambda > 0$.',
        r'Fit: $\lambda$ chosen to bring the five interior class means of the training prompts closest to $k/6$; '
        r'gap ratio (widest over narrowest consecutive gap) and root-mean-square distance from $k/6$ (RMS, '
        r'$\times 10^2$) before (None) and after.',
        r'Task halves: $\lambda$ chosen on half the tasks (stratified by level), RMS on the other half, 20 splits. '
        r'Register out: $\lambda$ chosen without one of the nine registers, RMS on that register. Better: splits in '
        r'which the transform lowers the held-out RMS.',
        r'Other models: one $\lambda$ chosen on the other eight models, applied to this one.%',
    ],
    'tab:it_curve',
    r'Readout & Model & $\lambda$ & None & Exp & None & Exp & None & Exp & Better & None & Exp & Better & '
    r'$\lambda$ & RMS',
    crv_rows,
    '@{}llccccccccccccc@{}',
    pre=[
        r' & & \multicolumn{5}{c}{Fit on all training prompts} & \multicolumn{3}{c}{Task halves (RMS)} & '
        r'\multicolumn{3}{c}{Register out (RMS)} & \multicolumn{2}{c}{Other models} \\',
        r'\cmidrule(lr){3-7} \cmidrule(lr){8-10} \cmidrule(lr){11-13} \cmidrule(lr){14-15}',
        r' & & & \multicolumn{2}{c}{Gap ratio} & \multicolumn{2}{c}{RMS} & & & & & & & & \\',
        r'\cmidrule(lr){4-5} \cmidrule(lr){6-7}',
    ],
)

# ======================================================================= 7. link between arc length and score
rv = short(pd.read_csv(SRC / 'curve_reparam_review/review_heldout_corpora.csv'))
rv = rv[rv.subset == 'all']
ev = short(pd.read_csv(SRC / 'curve_reparam/eta_vs_position.csv'))
ev = ev[ev.axis == 'arc_length']
lnk_rows = []
for m in MODELS:
    e = ev[ev.model == m].iloc[0]
    v = rv[rv.model == m].iloc[0]
    lnk_rows.append(
        [
            m,
            f(e.lam_eta, 2),
            f(e.ho_r2_linear),
            f(e.ho_r2_exp),
            str(int(v.n)),
            f(v.r2_lin_train),
            f(v.r2_exp_train),
            f"{f(v.split_lam_min, 1)} to {f(v.split_lam_max, 1)}",
            f(v.split_r2_lin),
            f(v.split_r2_exp),
        ]
    )
    NUM.setdefault('link', {})[m] = dict(
        lam_train=e.lam_eta,
        ho_lin=e.ho_r2_linear,
        ho_exp=e.ho_r2_exp,
        n=int(v.n),
        lin_train=v.r2_lin_train,
        exp_train=v.r2_exp_train,
        lam_ho=[v.split_lam_min, v.split_lam_max],
        split_lin=v.split_r2_lin,
        split_exp=v.split_r2_exp,
    )
    assert abs(e.lam_eta - v.lam_train) < 1e-6
write(
    'link',
    [
        r'\textbf{Whether one monotone map links the arc length to the stakes probe.}',
        r'Regression of the probe output $\eta_i$ on the arc length (0--1 centroid scale), linear or through '
        r'$g_\lambda$ of Table~\ref{tab:it_curve}.',
        r'Training prompts: $\lambda$ fitted on all of them, and held-out $R^2$ of each map fitted on half the tasks '
        r'and scored on the other half (mean of 20 splits).',
        r'Ladder prompts: $n$ held-out prompts, namely the doubling ladders with their control and labeling frames, '
        r'the amount-stating \evalset{Stakes ladder} ladders, and two small severity sets that vary prompt length '
        r'and wording (Llama lacks the eight everyday-trouble families). Training maps: $R^2$ of the maps fitted on '
        r'the training prompts. '
        r'Refit: $\lambda$ and the line fitted on a random half of these prompts and scored on the other half '
        r'(range of $\lambda$ and mean $R^2$ over 20 splits).%',
    ],
    'tab:it_link',
    r'Model & $\lambda$ & Linear & Exp & $n$ & Linear & Exp & $\lambda$ & Linear & Exp',
    lnk_rows,
    '@{}lccccccccc@{}',
    pre=[
        r' & \multicolumn{3}{c}{Training prompts} & \multicolumn{6}{c}{Ladder prompts} \\',
        r'\cmidrule(lr){2-4} \cmidrule(lr){5-10}',
        r' & & \multicolumn{2}{c}{Held-out $R^2$} & & \multicolumn{2}{c}{Training maps} & '
        r'\multicolumn{3}{c}{Refit} \\',
        r'\cmidrule(lr){3-4} \cmidrule(lr){6-7} \cmidrule(lr){8-10}',
    ],
)

# ======================================================================= figure
plt.rcParams.update(
    {
        'font.family': 'sans-serif',
        'font.sans-serif': ['Helvetica Neue', 'Helvetica', 'Arial'],
        'font.size': 7.5,
        'axes.titlesize': 8,
        'axes.labelsize': 7.5,
        'xtick.labelsize': 6.5,
        'ytick.labelsize': 7,
        'legend.fontsize': 7,
        'pdf.fonttype': 42,
    }
)
# Design policy: slate and its tint for the stakes score's own series, ink for the comparison readout.
SLATE, SLATE_TINT = '#3B5B85', '#7C93B4'
GRID, SPINE, INK, MUTED, REF = '#E6E6E0', '#B8B8B0', '#2D2C28', '#8E8D86', '#8E8D86'

# One column: panel a on top, panels b and c side by side below it.
fig = plt.figure(figsize=(3.2, 4.9))
_gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], hspace=0.62, wspace=0.12, left=0.17, right=0.985, top=0.95, bottom=0.13)
axes = [fig.add_subplot(_gs[0, :])]
axes.append(fig.add_subplot(_gs[1, 0]))
axes.append(fig.add_subplot(_gs[1, 1], sharey=axes[1]))
y = np.arange(len(MODELS))[::-1]


def style(ax, title, xlabel):
    ax.set_title(title, loc='left', color=INK, fontweight='bold', fontsize=7, pad=3)
    ax.set_xlabel(xlabel, color=INK, fontsize=7)
    ax.grid(axis='x', color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(SPINE)
    ax.tick_params(axis='both', length=0, colors=INK)
    ax.tick_params(axis='x', labelcolor=MUTED)


# (a) out-of-bag change in unevenness
XMAX = 8.0
ax = axes[0]
for j, (fam, col, lab, mk) in enumerate(
    (
        ('exp', SLATE, 'Exponential', 'o'),
        ('log_shift', SLATE_TINT, 'Logarithm', 's'),
        ('isotonic', INK, 'Piecewise linear', 'D'),
    )
):
    off = (1 - j) * 0.24
    for yi, m in zip(y, MODELS):
        mu, lo, hi = NUM[f'oob_dU_{fam}_x1e3'][m][:3]
        ax.plot([lo, min(hi, XMAX)], [yi + off] * 2, color=col, lw=0.8, alpha=0.75, solid_capstyle='round')
        if hi > XMAX:
            ax.scatter(XMAX, yi + off, s=7, color=col, marker='>', linewidths=0, zorder=3)
            ax.text(XMAX - 0.3, yi + off + 0.1, f'{hi:.0f}', color=col, fontsize=6, ha='right', va='bottom')
        ax.scatter(mu, yi + off, s=8, color=col, marker=mk, zorder=3, linewidths=0, label=lab if yi == y[0] else None)
ax.axvline(0, color=REF, lw=0.8, ls=':')
ax.set_xlim(-7, XMAX + 0.4)
ax.set_yticks(y)
ax.set_yticklabels(MODELS, fontsize=6.5)
style(ax, 'a  Uneven level spacing, held-out', 'Change in unevenness (×1000)')
ax.legend(loc='upper center', bbox_to_anchor=(0.45, -0.2), ncol=3, frameon=False, fontsize=6.5,
          handletextpad=0.3, columnspacing=1.0)

# (b) Box-Cox lambda on doubling ladders
ax = axes[1]
for j, (rd, col, lab, mk) in enumerate(
    (('stakes_score', SLATE, 'stakes score', 'o'), ('arc_length', INK, 'arc length', 'D'))
):
    off = 0.15 if j == 0 else -0.15
    for yi, m in zip(y, MODELS):
        d = NUM[f'dbl_{rd}'][m]
        ax.plot(d['lam_ci'], [yi + off] * 2, color=col, lw=0.8, alpha=0.75)
        kw = dict(color=col) if j == 0 else dict(facecolor='white', edgecolor=col, linewidths=0.8)
        ax.scatter(
            d['lam'],
            yi + off,
            s=8,
            marker=mk,
            zorder=3,
            label=lab if yi == y[0] else None,
            **({'linewidths': 0} | kw if j == 0 else kw),
        )
ax.axvline(0, color=REF, lw=0.8, ls=':')
ax.set_xlim(-0.45, 1.1)
ax.axvline(1, color=REF, lw=0.8, ls=':')
ax.text(0.04, -0.95, r'$\log q$', color=MUTED, fontsize=6.5, ha='left', va='bottom')
ax.text(0.96, -0.95, r'$q$', color=MUTED, fontsize=6.5, ha='right', va='bottom')
ax.set_yticks(y)
ax.set_yticklabels(MODELS, fontsize=6.5)
style(ax, 'b  Best power of amount', r'Box-Cox $\lambda$')

# (c) log amount vs rung rank on Stakes ladder amounts
ax = axes[2]
for j, (rd, col, lab, mk) in enumerate(
    (('stakes_score', SLATE, 'stakes score', 'o'), ('arc_length', INK, 'arc length', 'D'))
):
    off = 0.15 if j == 0 else -0.15
    for yi, m in zip(y, MODELS):
        v, lo, hi = NUM[f'cal_{rd}'][m]['sse']
        ax.plot([lo, hi], [yi + off] * 2, color=col, lw=0.8, alpha=0.75)
        kw = dict(color=col, linewidths=0) if j == 0 else dict(facecolor='white', edgecolor=col, linewidths=0.8)
        ax.scatter(v, yi + off, s=8, marker=mk, zorder=3, **kw)
ax.axvline(1, color=REF, lw=0.8, ls=':')
ax.text(0.97, -0.95, r'$\log q$', color=MUTED, fontsize=6.5, ha='right', va='bottom')
ax.text(1.03, -0.95, 'rank', color=MUTED, fontsize=6.5, ha='left', va='bottom')
style(ax, 'c  Log amount or rank', 'Error ratio, log / rank')
ax.tick_params(axis='y', labelleft=False)
ax.set_ylim(-1.1, len(MODELS) - 0.4)
hs = [
    Line2D([], [], color=SLATE, marker='o', lw=1.0, markersize=4, label='Exponential'),
    Line2D([], [], color=SLATE_TINT, marker='s', lw=1.0, markersize=4, label='Logarithm'),
    Line2D([], [], color=INK, marker='D', lw=1.0, markersize=3.5, label='Piecewise linear'),
    Line2D([], [], color=SLATE, marker='o', lw=1.0, markersize=4, label='Stakes score'),
    Line2D([], [], color=INK, marker='D', lw=1.0, markersize=4, markerfacecolor='white', label='Arc length'),
]
fig.legend(
    handles=hs[3:],
    loc='lower center',
    bbox_to_anchor=(0.55, 0.0),
    ncol=2,
    frameon=False,
    fontsize=6.5,
    handletextpad=0.4,
    columnspacing=1.2,
)
fig.savefig(FIG / 'transforms.pdf', bbox_inches='tight')
fig.savefig(NUMBERS.parent / 'transforms.png', bbox_inches='tight', dpi=200)


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    return o


NUMBERS.write_text(json.dumps(clean(NUM), indent=1))
print('wrote', sorted(p.name for p in TAB.iterdir()), sorted(p.name for p in FIG.iterdir()))
