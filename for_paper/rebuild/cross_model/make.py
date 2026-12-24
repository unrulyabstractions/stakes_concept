"""Tables and figure for the paper appendix 'Comparing the Geometry Across Models'.

Reads only the saved outputs of out/cross_model_registration/ (no refits) and writes:
  tables/cross_model/{maps,fitfree,nulls,ridge,within_task,shared_space,blind}.tex
  figures/cross_model/nulls.pdf
into the paper tree given by PAPER (default: the table-style worktree). Prints every number it writes.
"""

import os as _rb_os
import pathlib as _rb_pl  # repo root from this file; paper and scratch folders from the environment

RB_REPO = _rb_pl.Path(__file__).resolve().parents[3]
RB_PAPER = _rb_pl.Path(_rb_os.environ.get('STAKES_PAPER', str(RB_REPO.parent / 'papers' / 'stakes')))
RB_SCRATCH = _rb_pl.Path(_rb_os.environ.get('STAKES_SCRATCH', str(RB_REPO / 'out' / 'rebuild_scratch')))
import sys as _rb_sys

_rb_sys.path.insert(0, str(RB_REPO))
from for_paper.rebuild.latex_table import half_up  # noqa: E402

import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = str(RB_REPO) + '/out/cross_model_registration'
PAPER = os.environ.get('PAPER', str(RB_PAPER))
TAB = f'{PAPER}/tables/cross_model'
FIG = f'{PAPER}/figures/cross_model'
HERE = str(RB_SCRATCH / 'cross_model')  # figure_data.csv and a preview
os.makedirs(HERE, exist_ok=True)
os.makedirs(TAB, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

NAME = {
    'gemma': 'Gemma',
    'inkling': 'Inkling',
    'llama': 'Llama',
    'mistral': 'Mistral',
    'muse': 'Muse',
    'nemotron': 'Nemotron',
    'olmo': 'Olmo',
    'qwen3.8': 'Qwen3.8',
    'qwen4': 'Qwen4',
}
# ordered pairs of the stronger-null review, as (source B, target A)
PAIRS = [('olmo', 'gemma'), ('inkling', 'qwen4'), ('mistral', 'nemotron'), ('llama', 'muse'), ('gemma', 'llama')]


def f2(x, d=2):
    if pd.isna(x):
        return '--'
    s = half_up(x, d)
    if s.startswith('-'):
        s = '$-$' + s[1:]
    if s in ('$-$0.00', '$-$0.000'):
        s = s[3:]
    return s


def heat(x, lo, hi, d=2, top=45):
    """Slate shade, darker = higher (better). Values at or below lo get no shade."""
    if pd.isna(x):
        return '--'
    p = int(round(top * min(max((x - lo) / (hi - lo), 0), 1)))
    return f'\\heat{{{p}}}{{{f2(x, d)}}}' if p > 0 else f2(x, d)


def write(name, body):
    with open(f'{TAB}/{name}.tex', 'w') as fh:
        fh.write(body)
    print(f'--- wrote {TAB}/{name}.tex')


def table(label, caption, colspec, head, rows, sep='4pt', wide=True):
    env, place = ('widetable', '') if wide else ('table', '[!htbp]')
    return (
        f'\\begin{{{env}}}{place}\n'
        '\\centering\n\\caption{%\n' + caption + '%\n}\n'
        f'\\label{{{label}}}\n\\small\n\\setlength{{\\tabcolsep}}{{{sep}}}\n'
        f'\\begin{{tabular}}{{{colspec}}}\n\\toprule\n'
        + head
        + '\\midrule\n'
        + rows
        + f'\\bottomrule\n\\end{{tabular}}\n\\end{{{env}}}\n'
    )


# ---------------------------------------------------------------- 1. maps over all 72 ordered pairs
P = pd.read_parquet(f'{ROOT}/known_correspondence/pairs.parquet')
P = P[P.space == 'pca']
assert P.groupby('method').size().eq(72).all(), P.groupby('method').size()
med = P.groupby('method').median(numeric_only=True)
own = pd.read_csv(f'{ROOT}/known_correspondence/per_pair_pca.csv')
assert len(own) == 72
own_lad, own_au = own.own_B_ladder.median(), own.own_B_auroc.median()
# cross-check against the angle's saved summaries
sm = pd.read_csv(f'{ROOT}/known_correspondence/summary_methods_median.csv').query("space=='pca'").set_index('method')
ss = pd.read_csv(f'{ROOT}/known_correspondence/summary_subspace.csv').set_index('method')
for m in ['offset', 'procrustes', 'similarity', 'ridge', 'null_shuffled_similarity']:
    for c in ['r2_heldout', 'r2_eval', 'stitch_ladder_rho', 'stitch_mup_auroc']:
        assert abs(med.loc[m, c] - sm.loc[m, c]) < 1e-9, (m, c)
    for c in ['r2_heldout_probe_dir', 'r2_eval_probe_dir']:
        assert abs(med.loc[m, c] - ss.loc[m, c]) < 1e-9, (m, c)
MAPS = [
    ('offset', 'Offset only'),
    ('procrustes', 'Offset and rotation'),
    ('similarity', 'Offset, rotation and one scale'),
    ('ridge', 'Affine ridge'),
    ('null_shuffled_similarity', 'Rotation and scale, fully shuffled pairs'),
]
cols = ['r2_heldout', 'r2_heldout_probe_dir', 'r2_eval', 'r2_eval_probe_dir', 'stitch_ladder_rho', 'stitch_mup_auroc']
print(med.loc[[m for m, _ in MAPS], cols].round(3).to_string())
print('own B median ladder, auroc', round(own_lad, 3), round(own_au, 3))
rows = '\\tabband\\multicolumn{7}{@{}l}{\\emph{Maps fitted on true prompt pairs}} \\\\\n'
for m, lab in MAPS:
    if m.startswith('null'):
        rows += '\\addlinespace\n\\tabband\\multicolumn{7}{@{}l}{\\emph{Null}} \\\\\n'
    r = med.loc[m]
    rows += (
        f'\\quad {lab} & '
        + ' & '.join(heat(r[c], 0, 1) for c in cols[:4])
        + ' & '
        + ' & '.join(heat(r[c], 0.5, 1) if c == 'stitch_mup_auroc' else heat(r[c], 0, 1) for c in cols[4:])
        + ' \\\\\n'
    )
rows += '\\addlinespace\n\\tabband\\multicolumn{7}{@{}l}{\\emph{Reference}} \\\\\n'
rows += f'\\quad Source model\'s own probe & -- & -- & -- & -- & {f2(own_lad)} & {f2(own_au)} \\\\\n'
write(
    'maps',
    table(
        'tab:cross_model_maps',
        '    \\textbf{Maps from the principal coordinates of one model to those of another model.}\n'
        '    We report medians over the 72 ordered pairs of models.\n'
        '    \\emph{$R^2$:} the share of the variance of the target activations that the mapped source activations explain, over all coordinates or along the stakes probe direction of the target model.\n'
        '    \\emph{Held-out tasks:} 5-fold cross-validation grouped by task.\n'
        '    \\emph{Evaluation sets:} maps fitted on all training prompts and applied to the eight controlled sets and the four external datasets.\n'
        '    \\emph{Stitched:} we apply the stakes probe of the target model to the mapped source activations, and we report the order correlation $\\rho$ and the mean AUROC over the four external datasets.\n'
        '    \\emph{Source model\'s own probe:} computed from the fits on the full sample, as in Table~\\ref{tab:curve_vs_score_evals}.\n'
        '    Darker cells indicate higher values.',
        '@{}lcccccc@{}',
        ' & \\multicolumn{2}{c}{Held-out tasks} & \\multicolumn{2}{c}{Evaluation sets} & \\multicolumn{2}{c}{Stitched} \\\\\n'
        '\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(l){6-7}\n'
        'Map & $R^2$ & $R^2$ on probe & $R^2$ & $R^2$ on probe & Order $\\rho$ & AUROC \\\\\n',
        rows,
    ),
)

# ---------------------------------------------------------------- 2. fit-free similarity, 36 unordered pairs
S = pd.read_parquet(f'{ROOT}/known_correspondence/sim.parquet')
assert len(S) == 36
sumsim = pd.read_csv(f'{ROOT}/known_correspondence/summary_similarity.csv', index_col=0)
FF = [
    (
        'Linear CKA',
        [
            ('cka_train', 'Training prompts'),
            ('cka_within_class_train', 'Training, level means removed'),
            ('cka_bcpc_complement_train', 'Training, outside BCPC1--6'),
            ('cka_eval', 'Evaluation sets'),
            ('cka_train_shuffled', 'Training, rows shuffled'),
        ],
    ),
    (
        'RSA',
        [
            ('rsa_train', 'Training prompts'),
            ('rsa_eval', 'Evaluation sets'),
            ('rsa_eval_shuffled', 'Evaluation sets, rows shuffled'),
        ],
    ),
]
rows = ''
for g, items in FF:
    if rows:
        rows += '\\addlinespace\n'
    rows += f'\\tabband\\multicolumn{{4}}{{@{{}}l}}{{\\emph{{{g}}}}} \\\\\n'
    for c, lab in items:
        v = S[c]
        assert abs(v.median() - sumsim.loc[c, 'median']) < 1e-9
        print(c, round(v.median(), 3), round(v.min(), 3), round(v.max(), 3))
        rows += f'\\quad {lab} & {heat(v.median(), 0, 1)} & {f2(v.min())} & {f2(v.max())} \\\\\n'
write(
    'fitfree',
    table(
        'tab:cross_model_fitfree',
        '    \\textbf{Similarity of the principal coordinates without a fitted map.}\n'
        '    We give the median, minimum and maximum over the 36 unordered pairs of models.\n'
        '    \\emph{RSA:} the Spearman correlation between the two models\' pairwise Euclidean distances among 1,500 prompts that we draw at random.\n'
        '    Darker cells mark higher values.',
        '@{}lccc@{}',
        'Measure & Median & Min & Max \\\\\n',
        rows,
        sep='2.5pt',
        wide=False,
    ),
)

# ---------------------------------------------------------------- 3. stronger nulls, rotation and one scale
R = pd.read_csv(f'{ROOT}/known_correspondence_review/review_pairs.csv')
R['null'] = R['null'].fillna('-')
g = R.groupby(['a', 'b', 'method', 'null']).mean(numeric_only=True)
nd = R.groupby(['a', 'b', 'method', 'null']).size()
COND = [
    ('true', 'True pairs'),
    ('shuf_within_task', 'Within task'),
    ('shuf_within_stakes', 'Within level'),
    ('shuf_all', 'Fully shuffled'),
]
NC = ['r2_heldout', 'r2_heldout_probe_dir', 'r2_eval', 'cos_readout_vs_wB', 'stitch_ladder_rho', 'stitch_mup_auroc']
rows = ''
fig_rows = []
for b, a in PAIRS:
    assert nd[(a, b, 'similarity', 'true')] == 1
    for k in ['shuf_all', 'shuf_within_stakes', 'shuf_within_task']:
        assert nd[(a, b, 'similarity', k)] == 5 and nd[(a, b, 'ridge', k)] == 5
    if rows:
        rows += '\\addlinespace\n'
    rows += f'\\tabband\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{NAME[b]} $\\to$ {NAME[a]}}}}} \\\\\n'
    for k, lab in COND:
        r = g.loc[(a, b, 'similarity', k)]
        fig_rows.append(dict(pair=f'{NAME[b]} $\\rightarrow$ {NAME[a]}', cond=k, **{c: r[c] for c in NC}))
        print(NAME[b], '->', NAME[a], k, [round(r[c], 3) for c in NC])
        rows += (
            f'\\quad {lab} & '
            + ' & '.join(heat(r[c], 0, 1) for c in NC[:5])
            + ' & '
            + heat(r[NC[5]], 0.5, 1)
            + ' \\\\\n'
        )
    base = g.loc[(a, b, 'baseline_A_stakes_means', '-')]
    ownB = g.loc[(a, b, f'own_probe_{b}', '-')]
    fig_rows.append(
        dict(
            pair=f'{NAME[b]} $\\rightarrow$ {NAME[a]}',
            cond='label_only',
            r2_heldout=base.r2_heldout,
            r2_heldout_probe_dir=base.r2_heldout_probe_dir,
        )
    )
    fig_rows.append(
        dict(
            pair=f'{NAME[b]} $\\rightarrow$ {NAME[a]}',
            cond='own_B',
            stitch_ladder_rho=ownB.stitch_ladder_rho,
            stitch_mup_auroc=ownB.stitch_mup_auroc,
        )
    )
    print(
        '  label-only',
        round(base.r2_heldout, 3),
        round(base.r2_heldout_probe_dir, 3),
        ' own B',
        round(ownB.stitch_ladder_rho, 3),
        round(ownB.stitch_mup_auroc, 3),
    )
    rows += (
        f'\\quad Level means & {heat(base.r2_heldout, 0, 1)} & {heat(base.r2_heldout_probe_dir, 0, 1)} '
        '& -- & -- & -- & -- \\\\\n'
    )
    rows += f'\\quad Own probe & -- & -- & -- & -- & {f2(ownB.stitch_ladder_rho)} & {f2(ownB.stitch_mup_auroc)} \\\\\n'
write(
    'nulls',
    table(
        'tab:cross_model_nulls',
        '    \\textbf{Maps with an offset, a rotation and one scale, compared with null maps that keep the labels.}\n'
        '    We use five ordered pairs of models, source $\\to$ target.\n'
        '    For each null, we shuffle the prompt pairs before we fit the map, and we test the map on the true pairs.\n'
        '    The null values are means over five draws.\n'
        '    \\emph{Within task}, \\emph{within level} and \\emph{fully shuffled:} pairs shuffled within each task, within each stakes level, or over all prompts.\n'
        '    \\emph{Held-out $R^2$:} over all coordinates or along the probe direction of the target, on held-out tasks.\n'
        '    \\emph{Eval.\\ $R^2$:} over all coordinates on the evaluation sets.\n'
        '    \\emph{Level means:} the target\'s training mean of each stakes level, used as the prediction without any input from the source model.\n'
        '    \\emph{Probe cos:} cosine similarity between the probe direction of the target, mapped back into the source space by the fitted rotation, and the probe direction of the source.\n'
        '    \\emph{Own probe:} the stakes probe of the source model.\n'
        '    \\emph{Order $\\rho$:} the order correlation.\n'
        '    The other columns are as in Table~\\ref{tab:cross_model_maps}.\n'
        '    Darker shading marks higher values.',
        '@{}lcccccc@{}',
        ' & \\multicolumn{2}{c}{Held-out $R^2$} & Eval. & Probe & \\multicolumn{2}{c}{Stitched} \\\\\n'
        '\\cmidrule(lr){2-3}\\cmidrule(l){6-7}\n'
        'Fit & All & Probe & $R^2$ & cos & Order $\\rho$ & AUROC \\\\\n',
        rows,
        sep='2pt',
        wide=False,
    ),
)

# ---------------------------------------------------------------- 4. affine ridge against the nulls and the label-only baseline
rows = ''
for b, a in PAIRS:
    t, w = g.loc[(a, b, 'ridge', 'true')], g.loc[(a, b, 'ridge', 'shuf_within_stakes')]
    base = g.loc[(a, b, 'baseline_A_stakes_means', '-')]
    ownB = g.loc[(a, b, f'own_probe_{b}', '-')]
    vals = [
        t.r2_heldout_probe_dir,
        w.r2_heldout_probe_dir,
        base.r2_heldout_probe_dir,
        t.cos_readout_vs_wB,
        w.cos_readout_vs_wB,
        t.stitch_ladder_rho,
        w.stitch_ladder_rho,
        ownB.stitch_ladder_rho,
        t.stitch_mup_auroc,
        w.stitch_mup_auroc,
        ownB.stitch_mup_auroc,
    ]
    print('ridge', NAME[b], '->', NAME[a], [round(v, 3) for v in vals])
    rows += f'{NAME[b]} $\\to$ {NAME[a]} & ' + ' & '.join(f2(v) for v in vals) + ' \\\\\n'
write(
    'ridge',
    table(
        'tab:cross_model_ridge',
        '    \\textbf{Affine ridge maps compared with the within-level null maps and the label-only baseline.}\n'
        '    \\emph{True:} the map fitted on the true pairs of prompts.\n'
        '    \\emph{Level:} the map fitted on pairs shuffled within each stakes level (mean of five draws).\n'
        '    \\emph{Means:} the label-only baseline, which predicts the activations of the target model by its mean for each stakes level and does not use the source activations.\n'
        '    \\emph{Own:} the source model\'s own probe.\n'
        '    \\emph{Probe cos:} the cosine similarity between the probe direction of the source model and the stitched probe direction, which we obtain when we compose the map with the probe of the target model.\n'
        '    The other columns are as in Table~\\ref{tab:cross_model_nulls}.',
        '@{}lccccccccccc@{}',
        ' & \\multicolumn{3}{c}{$R^2$ on probe} & \\multicolumn{2}{c}{Probe cos} & \\multicolumn{3}{c}{Order $\\rho$} & \\multicolumn{3}{c}{AUROC} \\\\\n'
        '\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-9}\\cmidrule(l){10-12}\n'
        'Source $\\to$ target & True & Level & Means & True & Level & True & Level & Own & True & Level & Own \\\\\n',
        rows,
        sep='4pt',
    ),
)

# ---------------------------------------------------------------- 5. between-task and within-task parts
W = pd.read_csv(f'{ROOT}/known_correspondence_review/within_task.csv').set_index(['a', 'b', 'method', 'fit'])
rows = ''
chance = None
for b, a in PAIRS:
    t, s = W.loc[(a, b, 'similarity', 'true')], W.loc[(a, b, 'similarity', 'shuf_within_task')]
    chance = t.within_task_chance
    vals = [
        t.within_task_var_share,
        t.r2_total,
        t.r2_between,
        t.r2_within,
        s.r2_within,
        t.r2_within_testperm_null_max,
        t.within_task_top1,
        s.within_task_top1,
    ]
    print('within', NAME[b], '->', NAME[a], [round(v, 3) for v in vals])
    rows += (
        f'{NAME[b]} $\\to$ {NAME[a]} & {f2(vals[0])} & {f2(vals[1])} & {f2(vals[2])} & {f2(vals[3])} & {f2(vals[4])} & {f2(vals[5])} '
        f'& {f2(vals[6])} & {f2(vals[7])} \\\\\n'
    )
print('within-task retrieval chance', round(chance, 4))
write(
    'within_task',
    table(
        'tab:cross_model_within',
        '    \\textbf{Between-task and within-task parts of the held-out fit.}\n'
        '    We fit maps with an offset, a rotation and one scale, under 5-fold cross-validation grouped by task.\n'
        '    \\emph{Within share:} share of the variance of the target model that remains after we remove the mean of each task.\n'
        '    \\emph{Between $R^2$:} $R^2$ of the task means.\n'
        '    \\emph{Within $R^2$:} $R^2$ of the deviations from each task\'s mean; a value at or below 0 means that the map predicts these deviations no better than the task mean does.\n'
        '    \\emph{Permuted:} the largest within-task $R^2$ over five draws that permute the predictions among the prompts of each task.\n'
        '    \\emph{Same-prompt top-1:} share of held-out prompts whose nearest target prompt within the same task is the same prompt (chance '
        + f2(chance, 3)
        + ').\n'
        '    \\emph{True} and \\emph{task-shuffled} denote maps fitted on the true pairs and on pairs shuffled within each task.',
        '@{}lcccccccc@{}',
        ' & & \\multicolumn{2}{c}{$R^2$} & \\multicolumn{3}{c}{Within $R^2$} & \\multicolumn{2}{c}{Same-prompt top-1} \\\\\n'
        '\\cmidrule(lr){3-4}\\cmidrule(lr){5-7}\\cmidrule(l){8-9}\n'
        'Source $\\to$ target & Within share & Total & Between & True & Task-shuffled & Permuted & True & Task-shuffled \\\\\n',
        rows,
        sep='3.5pt',
    ),
)

# ---------------------------------------------------------------- 6. shared-space Procrustes, review pairs
Q = pd.read_csv(f'{ROOT}/shared_space_review/pairs_recheck.csv')
rows = ''
QC = [
    'proc_train',
    'proc_test',
    'null_within_task',
    'null_within_stakes',
    'null_global',
    'B_vs_its_stakes_class_means',
    'resid_proc_test',
    'resid_null_global',
]
for _, r in Q.iterrows():
    print('shared', r.a, r.b, [round(r[c], 3) for c in QC], round(r.B_test_var_frac_task_means, 3))
    rows += f'{r.a} \\& {r.b} & ' + ' & '.join(f2(r[c]) for c in QC) + ' \\\\\n'
write(
    'shared_space',
    table(
        'tab:cross_model_shared',
        '    \\textbf{Rotation between the leading principal axes of two models.}\n'
        '    We fix the dimension at the first 88 principal axes of every model, so that all pairs are compared in spaces of the same size.\n'
        '    Each cell gives the trace correlation between the rotated activations and the target activations, where 1 is a perfect match up to rotation, as the mean over five folds grouped by task.\n'
        '    \\emph{Training} and \\emph{held-out:} we fit the rotation on the true pairs of prompts.\n'
        '    \\emph{Task}, \\emph{level} and \\emph{all:} we fit the rotation on pairs that we shuffle within each task, within each stakes level, or over all prompts (mean of three draws), and we test it on held-out tasks.\n'
        '    \\emph{Level means:} the trace correlation between the held-out activations of the target model and its own stakes-level means.\n'
        '    \\emph{Task-demeaned:} we fit and test the rotation after we remove the mean of each task, with true or fully shuffled pairs.',
        '@{}lcccccccc@{}',
        ' & \\multicolumn{2}{c}{True pairs} & \\multicolumn{3}{c}{Shuffled pairs} & & \\multicolumn{2}{c}{Task-demeaned} \\\\\n'
        '\\cmidrule(lr){2-3}\\cmidrule(lr){4-6}\\cmidrule(l){8-9}\n'
        'Models & Training & Held-out & Task & Level & All & Level means & True & All \\\\\n',
        rows,
        sep='4pt',
    ),
)

# ---------------------------------------------------------------- 7. registration without correspondences
G = pd.read_csv(f'{ROOT}/shape_correspondence_free/registration_pairs.csv').query("space=='pca8'")
summ = (
    pd.read_csv(f'{ROOT}/shape_correspondence_free/registration_summary_by_method.csv')
    .query("space=='pca8'")
    .set_index('method')
)
BL = [
    ('supervised_procrustes', 'Procrustes, true pairs'),
    ('icp', 'Iterative closest point'),
    ('cpd_rigid', 'Point drift, rigid'),
    ('cpd_affine', 'Point drift, affine'),
    ('gw_procrustes', 'Gromov--Wasserstein'),
    ('shuffled_procrustes', 'Procrustes, shuffled'),
]
rows = ''
for m, lab in BL:
    d = G[G.method == m]
    assert len(d) == 36, (m, len(d))
    v = [d.level_knn_rho.median(), d.twin_rank.median(), d.eval_twin_rank.median(), int((d.level_knn_rho < 0).sum())]
    for c, x in zip(['level_knn_rho', 'twin_rank', 'eval_twin_rank'], v[:3]):
        assert abs(summ.loc[m, c] - round(x, 3)) < 1e-3 + 1e-9, (m, c, x, summ.loc[m, c])
    assert v[3] == summ.loc[m, 'pairs_level_rho_negative']
    print('blind', m, [round(x, 3) for x in v[:3]], v[3])
    if m == 'icp':
        rows += '\\addlinespace\n\\tabband\\multicolumn{5}{@{}l}{\\emph{Without prompt pairs}} \\\\\n'
    if m == 'shuffled_procrustes':
        rows += '\\addlinespace\n\\tabband\\multicolumn{5}{@{}l}{\\emph{Null}} \\\\\n'
    if m == 'supervised_procrustes':
        rows += '\\tabband\\multicolumn{5}{@{}l}{\\emph{With prompt pairs}} \\\\\n'
    rows += f'\\quad {lab} & {f2(v[0])} & {f2(v[1])} & {f2(v[2])} & {v[3]}/36 \\\\\n'
write(
    'blind',
    table(
        'tab:cross_model_blind',
        '    \\textbf{Alignment of the activations of two models without prompt pairs.}\n'
        '    Each cloud is the principal coordinates of one model, projected onto their top eight principal axes, centered and scaled.\n'
        '    We report medians over the 36 pairs of models.\n'
        '    \\emph{Point drift:} coherent point drift.\n'
        '    \\emph{Gromov--Wasserstein:} followed by a Procrustes rotation on the matched points.\n'
        '    \\emph{Level $\\rho$:} Spearman correlation, on held-out tasks, between the stakes level of a mapped prompt and the mean level of its 15 nearest target prompts.\n'
        '    \\emph{Prompt rank:} the share of target prompts that lie closer to a mapped prompt than the same prompt in the target model, as a median over prompts (0 best, 0.5 chance), on held-out tasks and evaluation sets.\n'
        '    \\emph{Reversed:} pairs of models whose level $\\rho$ is negative.',
        '@{}lcccc@{}',
        ' & & \\multicolumn{2}{c}{Prompt rank} & \\\\\n\\cmidrule(lr){3-4}\n'
        'Alignment & Level $\\rho$ & Held-out & Eval. sets & Reversed \\\\\n',
        rows,
        sep='2.5pt',
        wide=False,
    ),
)

# ---------------------------------------------------------------- figure
F = pd.DataFrame(fig_rows)
F.to_csv(f'{HERE}/figure_data.csv', index=False)
INK, GREY, SLATE = '#2D2C28', '#8E8D86', '#3B5B85'
plt.rcParams.update({'font.family': 'Helvetica Neue', 'font.size': 7})
pairs = list(dict.fromkeys(F.pair))
STY = {
    'true': dict(marker='o', s=18, facecolor=SLATE, edgecolor=SLATE, lw=0.8, zorder=5, label='True pairs'),
    'shuf_within_task': dict(
        marker='o', s=38, facecolor='none', edgecolor=SLATE, lw=0.8, zorder=4, label='Shuffled within task'
    ),
    'shuf_within_stakes': dict(
        marker='s', s=14, facecolor=GREY, edgecolor=GREY, lw=0.6, zorder=4, label='Shuffled within level'
    ),
    'shuf_all': dict(
        marker='X',
        s=16,
        facecolor=(0.176, 0.173, 0.157, 0.22),
        edgecolor='none',
        zorder=3,
        label='Fully shuffled',
    ),
    'label_only': dict(marker='D', s=13, facecolor='white', edgecolor=INK, lw=0.7, zorder=6, label='Level means only'),
    'own_B': dict(marker='|', s=60, color=INK, lw=1.2, zorder=6, label="Source model's own probe"),
}
PANELS = [
    ('r2_heldout', 'Held-out $R^2$', (-0.1, 1.0)),
    ('r2_heldout_probe_dir', '$R^2$ along the probe', (-0.1, 1.0)),
    ('cos_readout_vs_wB', 'Probe cosine', (-0.1, 1.0)),
    ('stitch_mup_auroc', 'AUROC through the map', (0.4, 1.0)),
]
# One column: a 2 x 2 grid; the pair names sit on the left column.
fig, axes2 = plt.subplots(2, 2, figsize=(3.25, 3.0), sharey=True)
axes = axes2.flat
for ax, (c, title, xl) in zip(axes, PANELS):
    for i, p in enumerate(pairs):
        y = len(pairs) - 1 - i
        ax.axhline(y, color=INK, alpha=0.08, lw=0.6, zorder=0)
        for k, st in STY.items():
            d = F[(F.pair == p) & (F.cond == k)]
            if d.empty or d[c].isna().all():
                continue
            ax.scatter(d[c], [y], **{kk: vv for kk, vv in st.items() if kk != 'label'})
    ax.set_xlim(*xl)
    ax.set_title(title, fontsize=7, fontweight='bold', color=INK, loc='left', pad=3)
    ax.tick_params(labelsize=6.5, colors=INK, length=2)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(GREY)
    ax.tick_params(axis='y', length=0)
for a0 in axes2[:, 0]:
    a0.set_yticks(range(len(pairs)))
    a0.set_yticklabels(pairs[::-1], fontsize=6.5, color=INK)
axes2[0, 0].set_ylim(-0.6, len(pairs) - 0.4)
h = []
for k, st in STY.items():
    if k == 'own_B':
        h.append(Line2D([], [], marker='|', ls='', color=INK, markersize=7, markeredgewidth=1.2, label=st['label']))
    else:
        h.append(
            Line2D(
                [],
                [],
                marker=st['marker'],
                ls='',
                markerfacecolor=st['facecolor'],
                markeredgecolor=st.get('edgecolor', 'none'),
                markeredgewidth=st.get('lw', 0),
                markersize=np.sqrt(st['s']),
                label=st['label'],
            )
        )
fig.tight_layout(rect=(0, 0.17, 1, 1), w_pad=0.6, h_pad=0.6)
fig.legend(
    handles=h,
    loc='lower center',
    bbox_to_anchor=(0.5, 0.0),
    ncol=2,
    frameon=False,
    fontsize=6.5,
    handletextpad=0.3,
    columnspacing=1.2,
    labelspacing=0.3,
)
fig.savefig(f'{FIG}/nulls.pdf', bbox_inches='tight', pad_inches=0.02)
fig.savefig(f'{HERE}/nulls.png', dpi=220, bbox_inches='tight', pad_inches=0.02)
print('--- wrote', f'{FIG}/nulls.pdf')
