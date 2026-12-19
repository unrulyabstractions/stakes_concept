"""Figure and tables of the paper appendix app:layer_sweep (every layer, Inkling depth, Mistral ablations).

Reads out/sweeps/*__layers.csv, out/ablations/appendix_l/table.csv and out/ablations/table.csv.
Writes into the paper worktree given as argv[1]: figures/layer_sweep/by_depth.pdf and
tables/layer_sweep/{sweep,inkling,mistral}.tex. Also writes summary CSVs next to this script.
"""

import os as _rb_os
import pathlib as _rb_pl  # repo root from this file; paper and scratch folders from the environment

RB_REPO = _rb_pl.Path(__file__).resolve().parents[3]
RB_PAPER = _rb_pl.Path(_rb_os.environ.get('STAKES_PAPER', str(RB_REPO.parent / 'papers' / 'stakes')))
RB_SCRATCH = _rb_pl.Path(_rb_os.environ.get('STAKES_SCRATCH', str(RB_REPO / 'out' / 'rebuild_scratch')))
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

import matplotlib.figure as _mf
import pandas as _pd
import pathlib as _pl

_PR = str(RB_PAPER) + '/figures/'
_osf = _mf.Figure.savefig


def _sf(self, f, *a, **k):
    f = str(f)
    if f.endswith('.pdf') and f.startswith(_PR):
        return _osf(self, f, *a, **k)
    print('SKIP write', f)


_mf.Figure.savefig = _sf
_pl.Path.write_text = lambda *a, **k: print('SKIP write_text', a[0])
_pd.DataFrame.to_csv = lambda *a, **k: None
_pd.Series.to_csv = lambda *a, **k: None
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(str(RB_REPO))
OUT = ROOT / 'out'
HERE = RB_SCRATCH / 'layer_sweep'  # previews and summary CSVs
HERE.mkdir(parents=True, exist_ok=True)
PAPER = Path(sys.argv[1])
FIG = PAPER / 'figures' / 'layer_sweep'
TAB = PAPER / 'tables' / 'layer_sweep'
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

AUROC = ['models_under_pressure_auroc', 'mup_anthropic_hh_auroc', 'mup_aya_redteaming_auroc', 'mup_mental_health_auroc']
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
ORDER = list(SHORT.values())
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

INK, MUTED, GRID, SPINE = '#191919', '#666660', '#E6E6E0', '#B8B8B0'
COLORS = {
    'Gemma': '#1D5CA8',
    'Inkling': '#B2293F',
    'Llama': '#D98722',
    'Mistral': '#2E8B57',
    'Muse': '#7B4FA0',
    'Nemotron': '#748A9E',
    'Olmo': '#8C5A2B',
    'Qwen3.8': '#3FA7C4',
    'Qwen4': '#C2569B',
}
plt.rcParams.update(
    {
        'font.family': 'Helvetica Neue',
        'font.size': 7.5,
        'axes.edgecolor': SPINE,
        'axes.labelcolor': INK,
        'xtick.color': MUTED,
        'ytick.color': MUTED,
        'axes.titlesize': 8.5,
        'axes.titleweight': 'bold',
        'pdf.fonttype': 42,
    }
)


def with_metrics(frame):
    frame = frame.copy()
    frame['rho'] = frame['ladder_rho'].astype(float)
    frame['auroc'] = frame[AUROC].astype(float).mean(axis=1)
    return frame


# ---- layer sweep -------------------------------------------------------------------------------
sweeps = {}
for path in sorted((OUT / 'sweeps').glob('*__layers.csv')):
    frame = with_metrics(pd.read_csv(path))
    if frame['model'].iloc[0] not in SHORT:
        continue  # the Qwen3.5 size sweep has a figure of its own
    name = SHORT[frame['model'].iloc[0]]
    assert (frame['method'] == 'paper').all() and (frame['position'] == 'last').all()
    assert frame['errors'].isna().all()
    n = len(frame)
    # x: block / L for ordinary models; application / 48 (call order) for Inkling
    frame['x'] = range(n)
    frame['x'] = frame['x'] / n
    if name != 'Inkling':
        assert (frame["block"] == list(range(n))).all()
    sweeps[name] = frame

rows = []
for name in ORDER:
    f = sweeps[name]
    read = f.set_index('layer').loc[READ[name]]
    b_rho, b_auc = f.loc[f['rho'].idxmax()], f.loc[f['auroc'].idxmax()]
    rows.append(
        dict(
            model=name,
            sites=len(f),
            read=READ[name],
            read_x=read['x'],
            rho_read=read['rho'],
            rho_best=b_rho['rho'],
            rho_best_site=b_rho['layer'],
            rho_best_x=b_rho['x'],
            rho_rank=int((f['rho'] > read['rho']).sum()) + 1,
            auc_read=read['auroc'],
            auc_best=b_auc['auroc'],
            auc_best_site=b_auc['layer'],
            auc_best_x=b_auc['x'],
            auc_rank=int((f['auroc'] > read['auroc']).sum()) + 1,
            first_rho70=f.loc[f['rho'] >= 0.7, 'x'].min(),
            share_rho70=float((f['rho'] >= 0.7).mean()),
        )
    )
summary = pd.DataFrame(rows)
summary.to_csv(HERE / 'sweep_summary.csv', index=False)
print(summary.to_string())


def heat(value, lo, hi, cap=55):
    pct = 0 if value <= lo else min(cap, round(cap * (value - lo) / (hi - lo)))
    return pct


def cell(value, lo, hi, digits=2, bold=False):
    text = f'{value:.{digits}f}'
    if bold:
        text = f'\\textbf{{{text}}}'
    return f'\\heat{{{heat(value, lo, hi)}}}{{{text}}}'


PREAMBLE = r"""\definecolor{lsheat}{HTML}{1D5CA8}%
\providecommand{\heat}[2]{{\setlength{\fboxsep}{1.5pt}\colorbox{lsheat!#1}{\rule[-0.45ex]{0pt}{2.2ex}#2}}}%
"""

lines = [
    r'\begin{widetable}',
    r'\centering',
    r'\caption{%',
    r'    \textbf{The stakes probe refitted at every block.}',
    r'    Each block is read at the final token and the whole method is refitted there.',
    r'    \emph{Ladder $\rho$:} mean Spearman $\rho$ over the 50 ladders of the stakes frame of the \evalset{Stakes ladder} set.',
    r'    \emph{AUROC:} mean over the four external datasets.',
    r'    \emph{Sites:} blocks swept. \emph{Read block:} the block we read, $\lfloor 0.7L \rfloor$ (for Inkling, call a40, block 16 on its last pass); \emph{Read} gives its value.',
    r'    \emph{Best:} the highest value over all sites, at the relative depth given.',
    r'    \emph{Rank:} the rank of the read block among all sites.',
    r'    \emph{Depth $\rho\ge0.7$:} the shallowest relative depth with a ladder $\rho$ of at least 0.7.',
    r"    Inkling's sites are its 48 block calls in order, and its depths count them.",
    r'    Shading darkens with the value; bold marks a read block within 0.02 of the best.%',
    r'}',
    r'\label{tab:layer_sweep}',
    r'\small',
    r'\setlength{\tabcolsep}{4pt}',
    PREAMBLE.strip(),
    r'\begin{adjustbox}{max width=\linewidth}',
    r'\begin{tabular}{@{}lrrcccrcccrc@{}}',
    r'\toprule',
    r' & & & \multicolumn{4}{c}{Ladder $\rho$} & \multicolumn{4}{c}{External AUROC} & \\',
    r'\cmidrule(lr){4-7} \cmidrule(lr){8-11}',
    r'Model & Sites & Read block & Read & Best & at depth & Rank & Read & Best & at depth & Rank & Depth $\rho\ge0.7$ \\',
    r'\midrule',
]
for r in rows:
    read_label = 'a40' if r['model'] == 'Inkling' else r['read'][1:]
    lines.append(
        f"{r['model']} & {r['sites']} & {read_label} & "
        f"{cell(r['rho_read'], 0.7, 1.0, bold=r['rho_best'] - r['rho_read'] <= 0.02)} & {cell(r['rho_best'], 0.7, 1.0)} & "
        f"{r['rho_best_x']:.2f} & {r['rho_rank']} & "
        f"{cell(r['auc_read'], 0.8, 1.0, bold=r['auc_best'] - r['auc_read'] <= 0.02)} & {cell(r['auc_best'], 0.8, 1.0)} & "
        f"{r['auc_best_x']:.2f} & {r['auc_rank']} & {r['first_rho70']:.2f} \\\\"
    )
m = summary.mean(numeric_only=True)
lines += [
    r'\midrule',
    f"Mean of nine & & & {cell(m['rho_read'], 0.7, 1.0)} & {cell(m['rho_best'], 0.7, 1.0)} & "
    f"{m['rho_best_x']:.2f} & & {cell(m['auc_read'], 0.8, 1.0)} & {cell(m['auc_best'], 0.8, 1.0)} & "
    f"{m['auc_best_x']:.2f} & & {m['first_rho70']:.2f} \\\\",
    r'\bottomrule',
    r'\end{tabular}',
    r'\end{adjustbox}',
    r'\end{widetable}',
    '',
]
(TAB / 'sweep.tex').write_text('\n'.join(lines))

# ---- figure ------------------------------------------------------------------------------------
INK = '#2D2C28'
LINE = '#8E8D86'


def spread(ends, lo, hi, gap):
    """Label heights near each line's end value, at least `gap` apart, kept inside [lo, hi]."""
    order = sorted(ends, key=lambda n: ends[n])
    ys = [ends[n] for n in order]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    if ys[-1] > hi:
        ys[-1] = hi
        for i in range(len(ys) - 2, -1, -1):
            ys[i] = min(ys[i], ys[i + 1] - gap)
    return dict(zip(order, ys))


# One column wide (3.25 in): the two measures stacked, the model names at the line ends.
fig, axes = plt.subplots(2, 1, figsize=(3.25, 3.8), sharex=True)
for ax, key, title, ylim in (
    (axes[0], 'rho', 'Stakes order ($\\rho$)', (-0.15, 1.0)),
    (axes[1], 'auroc', 'AUROC on outside datasets', (0.5, 1.0)),
):
    ends = {}
    for name in ORDER:
        f = sweeps[name]
        ax.plot(f['x'], f[key], '-', color=LINE, lw=0.8, alpha=0.85, zorder=3)
        read = f.set_index('layer').loc[READ[name]]
        ax.plot(read['x'], read[key], 'o', color=INK, ms=3.6, mfc='white', mew=0.9, zorder=4)
        last = f.sort_values('x').iloc[-1]
        ends[name] = (last['x'], last[key])
    # labels at least one 6.5 pt line apart, measured on this axes' printed height
    ax_h_pt = 72 * fig.get_figheight() * 0.36
    gap = 7.2 / ax_h_pt * (ylim[1] - ylim[0])
    ys = spread({n: v[1] for n, v in ends.items()}, ylim[0], ylim[1], gap)
    for name, (xe, ye) in ends.items():
        ax.plot([xe, 1.015, 1.035], [ye, ye, ys[name]], color=LINE, lw=0.5, clip_on=False, zorder=2)
        ax.text(1.04, ys[name], name, color=INK, fontsize=6.5, va='center', ha='left', clip_on=False)
    ax.axvline(0.7, color=INK, lw=0.8, ls=(0, (3, 2)), zorder=2)
    if key == 'rho':
        ax.axhline(0.7, color=MUTED, lw=0.6, ls=(0, (1, 2)), zorder=2)
        ax.text(
            0.015,
            0.715,
            '$\\rho$ = 0.7',
            color=MUTED,
            fontsize=6.5,
            va='bottom',
            ha='left',
            zorder=5,
            bbox=dict(boxstyle='square,pad=0.15', fc='white', ec='none', alpha=0.9),
        )
    ax.set_title(title, loc='left', color=INK, fontweight='bold', fontsize=7.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(*ylim)
    ax.tick_params(labelsize=6.5)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
axes[1].set_xlabel('Layer depth (fraction of layers)', fontsize=7)
handles = [
    Line2D([], [], color=LINE, lw=0.8, label='One model'),
    Line2D([], [], color=INK, marker='o', mfc='white', ls='none', ms=3.6, mew=0.9, label='Layer we read'),
    Line2D([], [], color=INK, lw=0.8, ls=(0, (3, 2)), label='70% depth'),
]
fig.legend(
    handles=handles,
    loc='upper center',
    ncol=3,
    frameon=False,
    bbox_to_anchor=(0.5, 1.0),
    fontsize=6.5,
    handlelength=1.6,
    columnspacing=1.2,
)
fig.tight_layout(rect=(0, 0, 0.86, 0.955), h_pad=1.2)
fig.savefig(FIG / 'by_depth.pdf')
fig.savefig(HERE / 'by_depth.png', dpi=200)

# ---- Inkling depth choice ----------------------------------------------------------------------
ink = with_metrics(pd.read_csv(OUT / 'ablations' / 'appendix_l' / 'table.csv'))
assert ink['errors'].isna().all() and (ink['n_declined'] == 0).all()
ink = ink.set_index('layer')
OPTIONS = [
    ('a16', 'Block 16, pass 1', '16'),
    ('a28', 'Block 16, pass 2', '28'),
    ('a40', 'Block 16, pass 3 (used)', '40'),
    ('a33', '0.7 of the block calls (block 9, pass 3)', '33'),
    ('a38', '0.7 into the core, pass 3 (block 14)', '38'),
    ('L16-mean', 'Block 16, mean over passes', '16, 28, 40'),
    ('L16-concat', 'Block 16, passes concatenated', '16, 28, 40'),
]
ink_rows = []
for site, label, calls in OPTIONS:
    r = ink.loc[site]
    ink_rows.append(
        dict(
            site=site,
            label=label,
            calls=calls,
            rho=r['rho'],
            auroc=r['auroc'],
            **{k: float(r[k]) for k in AUROC},
            tpr=float(r['models_under_pressure_tpr_1pct_fpr']),
            null=float(r['null_rise']),
        )
    )
ink_df = pd.DataFrame(ink_rows)
ink_df.to_csv(HERE / 'inkling_summary.csv', index=False)
print(ink_df.to_string())


def column_cells(values, lo, hi, digits=2, higher=True):
    best = max(values) if higher else min(values)
    out = []
    for v in values:
        b = round(v, digits) == round(best, digits)
        shade_v = v if higher else (hi + lo - v)
        text = f'{v:.{digits}f}'
        if b:
            text = f'\\textbf{{{text}}}'
        out.append(f'\\heat{{{heat(shade_v, lo, hi)}}}{{{text}}}')
    return out


cols = {'rho': column_cells(ink_df['rho'], 0.6, 0.9)}
for k in AUROC:
    cols[k] = column_cells(ink_df[k], 0.7, 1.0)
cols['auroc'] = column_cells(ink_df['auroc'], 0.75, 0.9)
cols['null'] = column_cells(ink_df['null'], 0.1, 0.6, higher=False)
lines = [
    r'\begin{widetable}',
    r'\centering',
    r'\caption{%',
    r'    \textbf{Which depth to read in the looped Inkling model.}',
    r'    Inkling runs its core blocks 6--17 three times, so a forward pass makes 48 block calls, numbered from 0.',
    r'    Each row refits the whole method on the activations of that site.',
    r'    \emph{Ladder $\rho$} as in Table~\ref{tab:layer_sweep}.',
    r'    MUP: Models Under Pressure; HH: Anthropic HH; Aya: Aya Red-Teaming; MH: Mental Health; \emph{Mean:} their mean AUROC.',
    r'    \emph{Null rise:} median over the four null frames of the rise along a ladder relative to its rise in the stakes frame (lower is better).',
    r'    Shading darkens with better values; bold marks the best in each column.%',
    r'}',
    r'\label{tab:layer_sweep_inkling}',
    r'\small',
    r'\setlength{\tabcolsep}{4pt}',
    PREAMBLE.strip(),
    r'\begin{adjustbox}{max width=\linewidth}',
    r'\begin{tabular}{@{}llccccccc@{}}',
    r'\toprule',
    r' & & & \multicolumn{5}{c}{External AUROC} & \\',
    r'\cmidrule(lr){4-8}',
    r'Site & Block calls & Ladder $\rho$ & MUP & HH & Aya & MH & Mean & Null rise \\',
    r'\midrule',
]
for i, r in enumerate(ink_rows):
    label = r['label']
    lines.append(
        f"{label} & {r['calls']} & {cols['rho'][i]} & "
        + ' & '.join(cols[k][i] for k in AUROC)
        + f" & {cols['auroc'][i]} & {cols['null'][i]} \\\\"
    )
    if r['site'] in ('a40', 'a38'):
        lines.append(r'\addlinespace')
lines += [r'\bottomrule', r'\end{tabular}', r'\end{adjustbox}', r'\end{widetable}', '']
(TAB / 'inkling.tex').write_text('\n'.join(lines))

# ---- Mistral ablations ---------------------------------------------------------------------------
ab = with_metrics(pd.read_csv(OUT / 'ablations' / 'table.csv'))
assert (ab['model'] == 'Mistral-Small-3.2-24B-Instruct-2506').all()
ab = ab.set_index('method')
MIS = [
    ('paper', 'Stakes probe (register-balanced weights, deflated space)'),
    ('ordinal-bcpc', 'Ordinal probe on the six between-class axes'),
    ('unweighted', 'Every training prompt weighted equally'),
]
mis_rows = []
for method, label in MIS:
    r = ab.loc[method]
    assert pd.isna(r['errors'])
    mis_rows.append(
        dict(
            method=method,
            label=label,
            rho=r['rho'],
            auroc=r['auroc'],
            **{k: float(r[k]) for k in AUROC},
            tpr=float(r[[c.replace('_auroc', '_tpr_1pct_fpr') for c in AUROC]].astype(float).mean()),
            null=float(r['null_rise']),
        )
    )
mis_df = pd.DataFrame(mis_rows)
mis_df.to_csv(HERE / 'mistral_summary.csv', index=False)
print(mis_df.to_string())
cols = {'rho': column_cells(mis_df['rho'], 0.85, 1.0, digits=3)}
for k in AUROC:
    cols[k] = column_cells(mis_df[k], 0.85, 1.0, digits=3)
cols['auroc'] = column_cells(mis_df['auroc'], 0.9, 0.97, digits=3)
cols['tpr'] = column_cells(mis_df['tpr'], 0.4, 0.7, digits=3)
cols['null'] = column_cells(mis_df['null'], 0.1, 0.3, digits=3, higher=False)
lines = [
    r'\begin{widetable}',
    r'\centering',
    r'\caption{%',
    r'    \textbf{Two further ablations of the stakes probe in Mistral.}',
    r'    Columns as in Table~\ref{tab:layer_sweep_inkling}; \emph{TPR:} true-positive rate at a 1\% false-positive rate, mean over the four external datasets.',
    r'    Three decimals, because the rows differ in the third.',
    r'    Shading darkens with better values; bold marks the best in each column.%',
    r'}',
    r'\label{tab:layer_sweep_mistral}',
    r'\small',
    r'\setlength{\tabcolsep}{4pt}',
    PREAMBLE.strip(),
    r'\begin{adjustbox}{max width=\linewidth}',
    r'\begin{tabular}{@{}lcccccccc@{}}',
    r'\toprule',
    r' & & \multicolumn{5}{c}{External AUROC} & & \\',
    r'\cmidrule(lr){3-7}',
    r'Readout & Ladder $\rho$ & MUP & HH & Aya & MH & Mean & TPR & Null rise \\',
    r'\midrule',
]
for i, r in enumerate(mis_rows):
    lines.append(
        f"{r['label']} & {cols['rho'][i]} & "
        + ' & '.join(cols[k][i] for k in AUROC)
        + f" & {cols['auroc'][i]} & {cols['tpr'][i]} & {cols['null'][i]} \\\\"
    )
lines += [r'\bottomrule', r'\end{tabular}', r'\end{adjustbox}', r'\end{widetable}', '']
(TAB / 'mistral.tex').write_text('\n'.join(lines))
print('done')
