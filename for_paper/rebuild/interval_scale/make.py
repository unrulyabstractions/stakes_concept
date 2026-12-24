"""Tables and figure for the appendix 'The Stakes Score Against Stated Amounts' (key interval_scale).

Reads only the CSVs that interval_scale.py wrote: out/interval_scale_nine (nine models, every corpus, one run, so
the pooled rows cover all nine). out/interval_scale holds the first run on the default corpora; its per-model rows
are identical to the matching rows of interval_scale_nine (checked below).

Usage: make.py <paper worktree> <numbers.json path>
Writes <scratch>/tablestyle/newdesign/ci/tabs/interval_scale/*.tex and <paper>/figures/interval_scale/amounts.pdf.
"""

import os as _rb_os
import pathlib as _rb_pl  # repo root from this file; paper and scratch folders from the environment

RB_REPO = _rb_pl.Path(__file__).resolve().parents[3]
RB_PAPER = _rb_pl.Path(_rb_os.environ.get('STAKES_PAPER', str(RB_REPO.parent / 'papers' / 'stakes')))
RB_SCRATCH = _rb_pl.Path(_rb_os.environ.get('STAKES_SCRATCH', str(RB_REPO / 'out' / 'rebuild_scratch')))
import sys as _rb_sys

_rb_sys.path.insert(0, str(RB_REPO))
from for_paper.rebuild.latex_table import half_up  # noqa: E402

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(str(RB_REPO))
DBL, FIRST = (ROOT / 'out' / d for d in ('interval_scale_nine', 'interval_scale'))
PAPER = Path(sys.argv[1])
NUMBERS = Path(sys.argv[2])
KEY = 'interval_scale'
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
    'mean over models': 'Pooled',
}
MODELS = [m for m in SHORT.values() if m != 'Pooled']
LADDER, EMERG, EVERY = 'severity_calibration_unambiguous', 'severity_doubling', 'severity_doubling_extra'
SETS = (LADDER, EMERG, EVERY)
NUM = {}


def load(name):
    out = pd.read_csv(DBL / name)
    out['model'] = out['model'].map(SHORT)
    assert out['model'].notna().all(), name
    return out


# the first run agrees with this run on every shared row of a single model (its pooled rows cover eight models)
first, dbl = pd.read_csv(FIRST / 'summary.csv'), pd.read_csv(DBL / 'summary.csv')
first = first[first.model != 'mean over models']
keys = ['model', 'readout', 'corpus', 'kind', 'sample', 'quantity']
both = first.merge(dbl, on=keys, suffixes=('_a', '_b'))
assert len(both) == len(first)
for c in ('estimate', 'low', 'high'):
    a, b = both[f'{c}_a'].to_numpy(float), both[f'{c}_b'].to_numpy(float)
    assert np.allclose(a, b, equal_nan=True), c

S = load('summary.csv')
S = S[S['sample'] == 'all']
SL = load('slopes.csv')
DR = load('drift.csv')
PW = pd.read_csv(DBL / 'power.csv')
PW['model'] = PW['model'].map(SHORT)


def q(model, readout, corpus, kind, quantity):
    r = S[
        (S.model == model) & (S.readout == readout) & (S.corpus == corpus) & (S.kind == kind) & (S.quantity == quantity)
    ]
    if len(r) == 0:
        return None
    assert len(r) == 1, (model, readout, corpus, kind, quantity)
    return r.iloc[0]


# ----------------------------------------------------------------------------- formatting
def f(x, d=2, sign=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return '--'
    if np.isinf(x):
        return r'$\infty$'
    s = half_up(x, d)
    if sign and not s.startswith('-'):
        s = '+' + s
    if s.lstrip('+-').strip('0.') == '':
        s = f'{0:.{d}f}'
    return s.replace('-', '$-$')


def heat(text, pct):
    """A cell shaded cobalt at `pct` percent; white text on the darker shades."""
    pct = int(round(float(np.clip(pct, 0, 70))))
    return rf'\ish{{{pct}}}{{{text}}}' if pct < 45 else rf'\ishw{{{pct}}}{{{text}}}'


PREAMBLE = [
    r'\definecolor{iscobalt}{HTML}{3B5B85}\definecolor{iscrimson}{HTML}{B5473A}',
    r"% Shading scaled to the paper's maximum of 45 (char codes: 45/70), with black text throughout.",
    r'\def\ish#1#2{{\setlength{\fboxsep}{1.5pt}\colorbox{iscobalt!\the\numexpr#1*`\-/`\F\relax}{\strut #2}}}',
    r'\def\ishw#1#2{{\setlength{\fboxsep}{1.5pt}\colorbox{iscobalt!\the\numexpr#1*`\-/`\F\relax}{\strut{#2}}}}',
    r'\def\isr#1#2{{\setlength{\fboxsep}{1.5pt}\colorbox{iscrimson!\the\numexpr#1*`\-/`\F\relax}{\strut #2}}}',
]


def write(name, caption, label, pre_header, header, rows, colspec, sep=None):
    lines = [r'\begin{widetable}', r'\centering'] + PREAMBLE[:5] + [r'\caption{%']
    lines += ['    ' + c for c in caption] + [
        '}',
        rf'\label{{{label}}}',
        r'\small',
        *([rf'\setlength{{\tabcolsep}}{{{sep}}}'] if sep else []),
        rf'\begin{{tabular}}{{{colspec}}}',
        r'\toprule',
    ]
    lines += pre_header + [header + r' \\', r'\midrule']
    for r in rows:
        lines.append(r if isinstance(r, str) else ' & '.join(r) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{widetable}', '']
    (TAB / f'{name}.tex').write_text('\n'.join(lines))


# ============================================================================ 1. rise and linearity
def rise_counts(model, readout, corpus):
    d = SL[(SL.model == model) & (SL.readout == readout) & (SL.corpus == corpus) & (SL.kind == 'stakes')]
    return int((d.slope > 0).sum()), len(d)


NUM['rise'] = {}
rows = []
for readout, title in (('stakes_score', 'Stakes score'), ('arc_length', 'Arc length')):
    rows.append(rf'\tabband\multicolumn{{7}}{{@{{}}l}}{{\emph{{{title}}}}} \\')
    tot = {c: [0, 0] for c in SETS}
    lins = {c: [] for c in SETS}
    for m in MODELS:
        cells = [m]
        for c in SETS:
            share = q(m, readout, c, 'stakes', 'rising_share')
            lin = q(m, readout, c, 'stakes', 'linearity')
            if share is None:
                cells += ['--', '--']
                continue
            k, n = rise_counts(m, readout, c)
            assert abs(k / n - share.estimate) < 1e-9, (m, readout, c)
            tot[c][0] += k
            tot[c][1] += n
            lins[c].append(lin.estimate)
            NUM['rise'][f'{readout}|{c}|{m}'] = dict(k=k, n=n, lin=lin.estimate, lin_low=lin.low, lin_high=lin.high)
            cells += [
                heat(f'{k}/{n}', 70 * (k / n - 0.7) / 0.3),
                heat(f(lin.estimate), 70 * (lin.estimate - 0.6) / 0.4),
            ]
        rows.append(['\\quad ' + cells[0]] + cells[1:])
    cells = [r'\quad \textbf{All}']
    for c in SETS:
        k, n = tot[c]
        mean_lin = float(np.mean(lins[c]))
        NUM['rise'][f'{readout}|{c}|all'] = dict(k=k, n=n, share=k / n, mean_lin=mean_lin, models=len(lins[c]))
        cells += [rf'\textbf{{{k}/{n}}}', rf'\textbf{{{f(mean_lin)}}}']
    rows.append(cells)
    if readout == 'stakes_score':
        rows.append(r'\addlinespace')
kall = sum(NUM['rise'][f'stakes_score|{c}|all']['k'] for c in SETS)
nall = sum(NUM['rise'][f'stakes_score|{c}|all']['n'] for c in SETS)
NUM['rise']['stakes_score|every set|all'] = dict(k=kall, n=nall, share=kall / nall)
write(
    'rise',
    [
        r'\textbf{Rise and linearity of the stakes score and the arc length as the stated amount grows.}',
        r'\emph{Rise:} the number of scenarios of the \evalset{Stakes ladder} set, or of doubling families, in which the least-squares slope on $\log_2$ of the amount is positive.',
        r'\emph{Linearity:} the variance over the scenarios or families of a model that a rising line in $\log_2$ of the amount explains, divided by the variance that a rising monotone fit explains.',
        r'A value of 1 means that the monotone trend is entirely linear.',
        r'\emph{All:} the rises summed over models, and the linearity averaged over models.',
        r'Darker shading marks more rising scenarios or families and a higher linearity.%',
    ],
    'tab:is_rise',
    [
        r' & \multicolumn{2}{c}{\evalset{Stakes ladder}} & \multicolumn{2}{c}{Emergency doubling} & \multicolumn{2}{c}{Everyday doubling} \\',
        r'\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7}',
    ],
    'Model & Rise & Linearity & Rise & Linearity & Rise & Linearity',
    rows,
    '@{}lcccccc@{}',
    sep='4pt',
)

# ============================================================================ 1b. slopes of the arc length
NUM['arc_slope'] = {}
lines = []
for m in MODELS:
    cells = [m]
    for c in SETS:
        r = q(m, 'arc_length', c, 'stakes', 'mean_slope')
        NUM['arc_slope'][f'{c}|{m}'] = dict(est=r.estimate, low=r.low, high=r.high)
        text = f'{f(100 * r.estimate)} [{f(100 * r.low)}, {f(100 * r.high)}]'
        cells.append(rf'\textcolor{{black!45}}{{{text}}}' if r.low <= 0 <= r.high else text)
    lines.append(' & '.join(cells) + r' \\')
(TAB / 'arc_slope.tex').write_text(
    '\n'.join(
        [
            r'\begin{table}[!htbp]',
            r'\centering',
            r'\caption{%',
            r'    \textbf{Slope of the arc length on the stated amount.}',
            r'    Each cell is the least-squares slope of the arc length per doubling of the amount, averaged over the scenarios of the set, with its 95\% interval.',
            r'    The slopes are in percent of the span from the \lvl{very\_low} centroid to the \lvl{catastrophic} centroid.',
            r'    Gray values have an interval that includes zero.%',
            r'}',
            r'\label{tab:is_arc_slope}',
            r'\scriptsize',
            r'\setlength{\tabcolsep}{3pt}',
            r'\begin{tabular}{@{}lccc@{}}',
            r'\toprule',
            r'Model & \evalset{Stakes ladder} & Emergency & Everyday \\',
            r'\midrule',
            *lines,
            r'\bottomrule',
            r'\end{tabular}',
            r'\end{table}',
            '',
        ]
    )
)

# ============================================================================ 2. how much is the number
NUM['number'] = {}
rows = []
cols = [
    (EMERG, 'stakes', 'pooled_slope'),
    (EMERG, 'control', 'pooled_slope'),
    (EMERG, 'stakes net of control', 'pooled_slope'),
    (EMERG, 'control', 'slope_over_stakes_slope'),
    (EMERG, 'stakes net of control', 'rising_share'),
    (EVERY, 'stakes', 'pooled_slope'),
    (EVERY, 'control', 'pooled_slope'),
    (EVERY, 'stakes net of control', 'pooled_slope'),
    (EVERY, 'stakes net of label', 'pooled_slope'),
    (EVERY, 'label', 'pooled_slope'),
]
means = {i: [] for i in range(len(cols))}
for m in MODELS:
    cells = [m]
    for i, (c, kind, quantity) in enumerate(cols):
        r = q(m, 'stakes_score', c, kind, quantity)
        if r is None:
            cells.append('--')
            continue
        NUM['number'][f'{c}|{kind}|{quantity}|{m}'] = dict(est=r.estimate, low=r.low, high=r.high)
        means[i].append(r.estimate)
        zero = r.low <= 0 <= r.high
        if quantity == 'pooled_slope':
            text = f(100 * r.estimate)
            text = rf'\textcolor{{black!45}}{{{text}}}' if zero else text
            if kind in ('control', 'label'):
                cells.append(rf'\isr{{{int(round(np.clip(45 * 100 * r.estimate / 1.2, 0, 45)))}}}{{{text}}}')
            else:
                cells.append(heat(text, 70 * 100 * r.estimate / 2.5))
        elif quantity == 'slope_over_stakes_slope':
            cells.append(rf'\isr{{{int(round(np.clip(45 * r.estimate, 0, 45)))}}}{{{f(r.estimate)}}}')
        else:
            d = SL[(SL.model == m) & (SL.readout == 'stakes_score') & (SL.corpus == c) & (SL.kind == kind)]
            k, n = int((d.slope > 0).sum()), len(d)
            assert abs(k / n - r.estimate) < 1e-9
            cells.append(heat(f'{k}/{n}', 70 * (k / n - 0.4) / 0.6))
    rows.append(cells)
cells = [r'\textbf{Mean}']
for i, (c, kind, quantity) in enumerate(cols):
    v = float(np.mean(means[i]))
    NUM['number'][f'{c}|{kind}|{quantity}|mean'] = dict(mean=v, models=len(means[i]))
    if quantity == 'pooled_slope':
        cells.append(rf'\textbf{{{f(100 * v)}}}')
    elif quantity == 'slope_over_stakes_slope':
        cells.append(rf'\textbf{{{f(v)}}}')
    else:
        d = SL[(SL.readout == 'stakes_score') & (SL.corpus == c) & (SL.kind == kind)]
        cells.append(rf'\textbf{{{int((d.slope > 0).sum())}/{len(d)}}}')
        NUM['number'][f'{c}|{kind}|rise|all'] = dict(k=int((d.slope > 0).sum()), n=len(d))
rows.append(r'\midrule')
rows.append(cells)
write(
    'number',
    [
        r'\textbf{How much of the rise of the stakes score comes from the number itself.}',
        r'We pool the slopes over the scenarios and report them per doubling of the amount, in percent of the span from the \lvl{very\_low} centroid to the \lvl{catastrophic} centroid.',
        r'Gray values have a 95\% interval that includes zero.',
        r'\emph{Stakes:} the predicament states the amount.',
        r'\emph{Control:} the same amount and unit appear in a question about conversion, spelling or formatting.',
        r'\emph{Net:} the slope of the difference between the score of each stakes prompt and the score of its matched control prompt (or label prompt), which we center within the scenario.',
        r'\emph{Ratio:} the control slope divided by the stakes slope.',
        r'\emph{Rise, net:} the number of scenarios whose net slope is positive.',
        r'\emph{Label:} we hold all 24 predicaments at their middle step and add the number of each scenario as a reference number, so that only the number changes.',
        r'\emph{Mean:} the unweighted mean over the models in the column, except for \emph{Rise, net}, where it is the total over the models.',
        r'Slate shading marks slopes that reflect the stakes, and red shading marks slopes and ratios that reflect the number alone.%',
    ],
    'tab:is_number',
    [
        r' & \multicolumn{5}{c}{Emergency doubling (16 scenarios)} & \multicolumn{4}{c}{Everyday doubling (8 scenarios)} & Label \\',
        r'\cmidrule(lr){2-6} \cmidrule(lr){7-10} \cmidrule(lr){11-11}',
    ],
    r'Model & Stakes & Control & Net & Ratio & Rise, net & Stakes & Control & Net of control & Net of label & 24 scenarios',
    rows,
    '@{}lcccccccccc@{}',
)

# ============================================================================ 3. equal steps within a level
MARGIN = (0.8, 1.25)
NUM['spacing'] = {}


def ratio_cell(r):
    est, lo, hi = r.estimate, r.low, r.high
    inside = lo >= MARGIN[0] and hi <= MARGIN[1]
    width = np.log(hi / lo) if (np.isfinite(hi) and lo > 0) else np.inf
    pct = 0 if not np.isfinite(width) else 70 * np.clip((np.log(16) - width) / (np.log(16) - np.log(1.25 / 0.8)), 0, 1)
    text = f'{f(est)} [{f(lo)}, {f(hi)}]'
    text = rf'\textbf{{{text}}}' if inside else text
    return heat(text, pct), inside


rows = []
for m in MODELS + ['Pooled']:
    cells = [r'\textbf{Pooled}' if m == 'Pooled' else m]
    for c in SETS:
        for quantity in ('upper_over_lower', 'edge_over_middle'):
            r = q(m, 'stakes_score', c, 'stakes', quantity)
            if r is None:
                cells.append('--')
                continue
            text, inside = ratio_cell(r)
            NUM['spacing'][f'{c}|{quantity}|{m}'] = dict(
                est=r.estimate,
                low=r.low,
                high=r.high,
                verdict=r.verdict,
                verdict_this_fit=r.verdict_this_fit,
                inside=inside,
            )
            cells.append(text)
    if m != 'Pooled':
        ps = []
        for c in SETS:
            r = q(m, 'stakes_score', c, 'stakes', 'one_distance_per_level')
            v = q(m, 'stakes_score', c, 'stakes', 'verdict')
            if r is not None:
                ps.append(r.estimate)
                NUM['spacing'][f'{c}|one_step|{m}'] = dict(p=r.estimate, verdict=r.verdict)
                NUM['spacing'][f'{c}|verdict|{m}'] = dict(verdict=v.verdict, verdict_this_fit=v.verdict_this_fit)
        cells.append(heat(f(max(ps), 3), 70 * (max(ps) < 0.05)))
    else:
        cells.append('--')
    if m == 'Pooled':
        rows.append(r'\midrule')
    rows.append(cells)
write(
    'spacing',
    [
        r'\textbf{Whether each doubling changes the stakes score by the same amount within a stakes level.}',
        r'\emph{U/L:} the distance per doubling in the upper half of a level divided by the distance per doubling in its lower half.',
        r'\emph{E/M:} the distance per doubling in the outer quarters of a level divided by the distance per doubling in its middle half.',
        r'A score that changes little within each level and changes abruptly between levels would raise E/M.',
        r'We report the estimates with 95\% intervals that combine the bootstrap over scenarios and the refits of the probe.',
        r'We determine the position of a prompt within its level from the other prompts of its scenario.',
        r'Bold marks an interval that lies inside the margin $[0.8, 1.25]$ that we fixed in advance, which indicates equal steps.',
        r'No interval excludes 1, which would indicate unequal steps.',
        r'Darker shading indicates a narrower interval.',
        r'\emph{Pooled:} the inverse-variance mean of the nine models.',
        r"\emph{One slope:} within each level, we test the null hypothesis that all scenarios with a prompt in the level share one slope per doubling, and we adjust the $p$ values over the levels by Holm's method.",
        r'For each set, we take the smallest adjusted $p$ over the levels, and we report the largest of these values over the three sets.',
        r'We shade this value where it is below 0.05, which means that, in every set, the test rejects one shared slope in at least one level.%',
    ],
    'tab:is_spacing',
    [
        r' & \multicolumn{2}{c}{\evalset{Stakes ladder}} & \multicolumn{2}{c}{Emergency doubling} & \multicolumn{2}{c}{Everyday doubling} & \\',
        r'\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7}',
    ],
    r'Model & U/L & E/M & U/L & E/M & U/L & E/M & One slope $p$',
    rows,
    '@{}lccccccc@{}',
    sep='2.3pt',
)

# ============================================================================ 4. what the test can see
NUM['power'] = {}
rows = []
P = PW[(PW.readout == 'stakes_score') & (PW['sample'] == 'all') & (PW.design == 'these ladders')]
for m in MODELS:
    cells = [m]
    for c in SETS:
        d = P[(P.model == m) & (P.corpus == c)]
        if len(d) == 0:
            cells += ['--'] * 3
            continue

        def pick(shape, contrast, col):
            r = d[(d['shape'] == shape) & (d.contrast == contrast)]
            assert len(r) == 1
            return float(r.iloc[0][col])

        eq = pick('interval', 'half', 'equal')
        sat = pick('saturating', 'half', 'unequal')
        stair = pick('staircase', 'edge', 'unequal')
        NUM['power'][f'{c}|{m}'] = dict(
            equal_interval=eq, unequal_saturating=sat, unequal_staircase=stair, sims=int(d.simulations.iloc[0])
        )
        cells += [heat(f(eq), 70 * eq), heat(f(sat), 70 * sat), heat(f(stair), 70 * stair)]
    rows.append(cells)
write(
    'power',
    [
        r'\textbf{Power of the equal-step test on simulated stakes scores.}',
        r'We simulate stakes scores that keep the scenarios, levels, fitted lines and residual noise of each model, and we build one known shape at a time into the simulated scores (300 simulations per shape).',
        r'\emph{Interval:} every doubling changes the score by the same amount, and we give the share of simulated scores in which the test finds equal steps in the upper and the lower half of a level (U/L).',
        r'\emph{Saturating:} per doubling, the score changes a third as much in the upper half of each level as in its lower half, and we give the share in which the test finds unequal steps in the two halves (U/L).',
        r'\emph{Staircase:} the score changes nine times as much in the outer quarters of each level as in its middle half, and we give the share in which the test finds unequal steps in the outer quarters and the middle half (E/M).',
        r'Darker shading marks a larger share.%',
    ],
    'tab:is_power',
    [
        r' & \multicolumn{3}{c}{\evalset{Stakes ladder}} & \multicolumn{3}{c}{Emergency doubling} & \multicolumn{3}{c}{Everyday doubling} \\',
        r'\cmidrule(lr){2-4} \cmidrule(lr){5-7} \cmidrule(lr){8-10}',
    ],
    r'Model & Interval & Saturating & Staircase & Interval & Saturating & Staircase & Interval & Saturating & Staircase',
    rows,
    '@{}lccccccccc@{}',
)

# ============================================================================ 5. drift between captures
NUM['drift'] = {}
rows = []
fit = DR[DR.against == "the fit's capture"]
rb = DR[DR.against != "the fit's capture"]
flag_verdict = S[(S.quantity == 'verdict') & S.corpus.isin([EMERG, EVERY]) & (S.kind == 'stakes')]
for m in MODELS:
    cells = [m]
    for readout in ('stakes_score', 'arc_length'):
        a = fit[(fit.model == m) & (fit.readout == readout)]
        b = rb[(rb.model == m) & (rb.readout == readout)]
        assert a.one_doubling.nunique() == 1, (m, readout)
        step = float(a.one_doubling.iloc[0])
        sd, big = float(a.sd.max()), float(a.largest.max())
        shift = float(a.mean_shift.abs().max())
        bsd = float(b.sd.max()) if len(b) else np.nan
        flagged = bool(a.flagged.any())
        marked = (
            flag_verdict[(flag_verdict.model == m) & (flag_verdict.readout == readout)]
            .verdict.str.startswith('drifted')
            .all()
        )
        assert flagged == marked, (m, readout)
        NUM['drift'][f'{readout}|{m}'] = dict(
            step=step,
            shift=shift,
            sd=sd,
            largest=big,
            batch_sd=bsd,
            batch_flagged=bool(b.flagged.any()) if len(b) else None,
            flagged=flagged,
        )
        s = lambda x: rf'\isr{{40}}{{{f(100 * x)}}}' if flagged else f(100 * x)
        cells += [
            f(100 * step),
            f(100 * shift),
            s(sd),
            f(100 * big),
            '--' if np.isnan(bsd) else (rf'\isr{{20}}{{{f(100 * bsd)}}}' if bsd > step else f(100 * bsd)),
        ]
    rows.append(cells)
write(
    'drift',
    [
        r'\textbf{How far the positions of the prompts drift between the extraction with the doubling families and the extraction on which we fitted the probe.}',
        r'We extracted the activations of 118 prompts of the \evalset{Non-monotonic} set together with the training prompts, and again together with the doubling families. We exclude the two prompts of this set whose reading is zero, since zero has no logarithm. All values are percentages of the distance from the \lvl{very\_low} centroid to the \lvl{catastrophic} centroid.',
        r'\emph{Step:} the pooled distance per doubling over the scenarios of the \evalset{Stakes ladder} set. \emph{Shift} and \emph{SD:} the absolute value of the mean change in position and the standard deviation of the change, each taking the largest value over the separate extraction and its two passes in random batch order.',
        r'\emph{Largest:} the largest change of a single prompt.',
        r'\emph{Batches:} the standard deviation of the change in position between each of the two passes of the doubling families in random batch order and the mean of the two passes, taking the largest value over both passes and both sets of doubling families.',
        r"Shaded cells in the SD and Batches columns exceed one step, which means that the extraction is flagged as drifted (SD) or that the two passes disagree (Batches). We do not shade the Shift column. In Inkling, the shift of the arc length also exceeds one step, and the SD column already flags the arc length of this model. Llama's two extractions give identical positions of the \evalset{Non-monotonic} prompts.%",
    ],
    'tab:is_drift',
    [
        r' & \multicolumn{5}{c}{Stakes score} & \multicolumn{5}{c}{Arc length} \\',
        r'\cmidrule(lr){2-6} \cmidrule(lr){7-11}',
    ],
    r'Model & Step & Shift & SD & Largest & Batches & Step & Shift & SD & Largest & Batches',
    rows,
    '@{}lcccccccccc@{}',
    sep='4pt',
)

# ============================================================================ figure
plt.rcParams.update(
    {
        'font.family': 'sans-serif',
        'font.sans-serif': ['Helvetica Neue', 'Helvetica', 'Arial'],
        'font.size': 7.5,
        'axes.titlesize': 8,
        'axes.labelsize': 7.5,
        'xtick.labelsize': 6.5,
        'ytick.labelsize': 6.5,
        'legend.fontsize': 7,
        'pdf.fonttype': 42,
    }
)
# Design policy: slate and its tint for the stakes score's own series, ink and grey for comparisons and structure.
SLATE, SLATE_TINT, GREY = '#3B5B85', '#7C93B4', '#8E8D86'
GRID, SPINE, INK, MUTED, REF = '#E6E6E0', '#B8B8B0', '#2D2C28', '#8E8D86', '#8E8D86'

POS = pd.read_csv(
    DBL / 'positions.csv', usecols=['model', 'readout', 'corpus', 'family', 'kind', 'log2_amount', 'position']
)
POS['model'] = POS['model'].map(SHORT)
POS = POS[POS.readout == 'stakes_score']
emerg_families = set(POS[(POS.corpus == EMERG) & (POS.kind == 'stakes')].family)
assert len(emerg_families) == 16


def trajectory(d):
    """Mean over ladders of position less the ladder mean, by doublings above the ladder's smallest amount."""
    d = d.copy()
    d['x'] = d.log2_amount - d.groupby('family').log2_amount.transform('min')
    d['y'] = d.position - d.groupby('family').position.transform('mean')
    d['bin'] = (d.x * 3).round() / 3
    g = d.groupby('bin').y.mean()
    return g.index.to_numpy(), g.to_numpy()


TRAJ = {}
for m in MODELS:
    for kind, corpus in (('stakes', EMERG), ('control', EMERG), ('label', EVERY)):
        d = POS[(POS.model == m) & (POS.corpus == corpus) & (POS.kind == kind) & POS.family.isin(emerg_families)]
        if len(d):
            TRAJ[m, kind] = trajectory(d)
YLIM = 1.08 * 100 * max(np.abs(v[1]).max() for v in TRAJ.values())
# One column: panel a is a 3 x 3 grid of models; panels b and c sit side by side below it.
fig = plt.figure(figsize=(3.1, 6.3), layout='constrained')
fig.get_layout_engine().set(h_pad=0.03, w_pad=0.02, hspace=0.03, wspace=0.03)
sfa, sfb = fig.subfigures(2, 1, height_ratios=[1.12, 1.0], hspace=0.03)
top_axes = sfa.subplots(3, 3, sharex=True, sharey=True)
NUM['figure'] = {}
for i, m in enumerate(MODELS):
    ax = top_axes.flat[i]
    for kind, corpus, col, lab in (
        ('stakes', EMERG, SLATE, 'stakes'),
        ('control', EMERG, INK, 'control'),
        ('label', EVERY, GREY, 'label'),
    ):
        d = POS[(POS.model == m) & (POS.corpus == corpus) & (POS.kind == kind) & POS.family.isin(emerg_families)]
        if len(d) == 0:
            continue
        assert d.family.nunique() == 16, (m, kind)
        x, y = trajectory(d)
        NUM['figure'][f'{m}|{kind}'] = dict(rise=float(y[-1] - y[0]), points=len(x))
        ax.plot(x, 100 * y, color=col, lw=0.9, label=lab)
    ax.axhline(0, color=REF, lw=0.6, ls=':')
    ax.set_ylim(-YLIM, YLIM)
    ax.set_xlim(0, 13.4)
    ax.set_xticks([0, 6, 12])
    ax.set_title(m, color=INK, fontsize=7, pad=2)
    ax.grid(axis='y', color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(SPINE)
    ax.tick_params(length=0, colors=MUTED, labelsize=6.5)
sfa.supylabel('Score minus ladder mean (% of range)', color=INK, fontsize=7)
sfa.supxlabel('Doublings above the smallest amount', color=INK, fontsize=7)
hs = [
    Line2D([], [], color=SLATE, lw=1.1, label='Stakes'),
    Line2D([], [], color=INK, lw=1.1, label='Control'),
    Line2D([], [], color=GREY, lw=1.1, label='Label'),
]
sfa.legend(
    handles=hs,
    loc='outside upper left',
    title='a  Score along the 16 emergency doubling ladders',
    title_fontproperties=dict(weight='bold', size=7),
    alignment='left',
    ncol=3,
    frameon=False,
    handlelength=1.1,
    handletextpad=0.3,
    columnspacing=1.0,
    fontsize=6.5,
)

bottom_axes = sfb.subplots(1, 2, sharey=True)
y = np.arange(len(MODELS))[::-1]
XL, XH = 0.25, 4.0
setstyle = (
    (LADDER, INK, 'D', 'Stakes ladder'),
    (EMERG, SLATE, 'o', 'Emergency doubling'),
    (EVERY, SLATE_TINT, 's', 'Everyday doubling'),
)
for j, (quantity, title) in enumerate(
    (
        ('upper_over_lower', 'b  Upper over lower half'),
        ('edge_over_middle', 'c  Outer over middle'),
    )
):
    ax = bottom_axes[j]
    ax.axvspan(*MARGIN, color=SLATE, alpha=0.10, lw=0)
    ax.axvline(1, color=REF, lw=0.8, ls=':')
    for k, (c, col, mk, lab) in enumerate(setstyle):
        off = (1 - k) * 0.24
        for yi, m in zip(y, MODELS):
            r = q(m, 'stakes_score', c, 'stakes', quantity)
            if r is None:
                continue
            lo, hi = max(r.low, XL), min(r.high, XH)
            ax.plot([lo, hi], [yi + off] * 2, color=col, lw=0.8, alpha=0.75, solid_capstyle='round')
            if r.high > XH:
                ax.scatter(XH, yi + off, s=9, color=col, marker='>', linewidths=0, zorder=3)
            if r.low < XL:
                ax.scatter(XL, yi + off, s=9, color=col, marker='<', linewidths=0, zorder=3)
            if XL <= r.estimate <= XH:
                ax.scatter(r.estimate, yi + off, s=8, color=col, marker=mk, linewidths=0, zorder=3)
    ax.set_xscale('log')
    ax.set_xlim(XL * 0.95, XH * 1.05)
    ax.set_xticks([0.25, 0.5, 1, 2, 4])
    ax.set_xticklabels(['0.25', '0.5', '1', '2', '4'], fontsize=6.5)
    ax.minorticks_off()
    ax.set_yticks(y)
    ax.set_yticklabels(MODELS, fontsize=6.5)
    if j:
        ax.tick_params(axis='y', labelleft=False)
    ax.set_ylim(-0.6, len(MODELS) - 0.4)
    ax.set_title(title, loc='left', color=INK, fontweight='bold', fontsize=7, pad=3)
    ax.set_xlabel('Ratio per doubling', color=INK, fontsize=7)
    ax.grid(axis='x', color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(SPINE)
    ax.tick_params(axis='both', length=0, colors=INK)
    ax.tick_params(axis='x', labelcolor=MUTED)
hs = [Line2D([], [], color=col, marker=mk, lw=1.0, markersize=4, label=lab) for _, col, mk, lab in setstyle]
hs.append(Patch(facecolor=SLATE, alpha=0.10, label='Equal steps'))
sfb.legend(
    handles=hs,
    loc='outside lower center',
    ncol=2,
    frameon=False,
    fontsize=6.5,
    handletextpad=0.4,
    columnspacing=1.2,
    labelspacing=0.3,
)
fig.savefig(FIG / 'amounts.pdf', bbox_inches='tight')
fig.savefig(NUMBERS.parent / 'amounts.png', bbox_inches='tight', dpi=200)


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
