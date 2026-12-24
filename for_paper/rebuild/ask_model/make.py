"""Tables and figure for the appendix 'Asking the Model for a Stakes Rating' (key ask_model).

Reads out/ask_model/{table,differences,added_repeated_prompts,replies}.csv, the reply files out/ask_model/<model>/direct/*.jsonl
and token_cost.csv (token_cost.py). Writes the paper's tables/ask_model/*.tex and figures/ask_model/*.pdf,
and summary numbers to stdout.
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
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

KEY = 'ask_model'
ROOT = Path(str(RB_REPO))
SRC = ROOT / 'out' / 'ask_model'
HERE = RB_SCRATCH / 'ask_model'  # previews and summary CSVs
HERE.mkdir(parents=True, exist_ok=True)
import sys

PAPER = Path(sys.argv[1])
TDIR, FDIR = PAPER / 'tables' / KEY, PAPER / 'figures' / KEY
TDIR.mkdir(parents=True, exist_ok=True)
FDIR.mkdir(parents=True, exist_ok=True)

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
MODELS = list(SHORT)
VARIANTS = [
    ('-', 'readout'),
    ('definition', 'expected'),
    ('definition', 'digit'),
    ('levels', 'expected'),
    ('levels', 'digit'),
]
EXT = [
    ('models_under_pressure', 'Models Under Pressure'),
    ('mup_anthropic_hh', 'Anthropic HH'),
    ('mup_aya_redteaming', 'Aya Red-Teaming'),
    ('mup_mental_health', 'Mental Health'),
]

table = pd.read_csv(SRC / 'table.csv')


def verb_eta2(model, wording):
    """Eta squared of the verb frame for the digits that the model states, from its replies."""
    from stakes_score import corpora
    from stakes_score.evaluation import corpora as metrics

    records, rows = corpora.build('severity_verb'), []
    for line in open(SRC / model / 'direct' / f'{wording}.jsonl'):
        reply = json.loads(line)
        corpus, i = reply['row'].rsplit('/', 1)
        if corpus == 'severity_verb':
            r = records[int(i)]
            factors = {metrics.M + k: v for k, v in r['task_metadata'].items()}
            rows.append({'template_id': r['template_id'], **factors, metrics.SCORE: float(reply['text'])})
    assert len(rows) == len(records), (model, wording, len(rows))
    return metrics.verb(pd.DataFrame(rows), None)['verb_frame']['eta_squared']


# table.csv has no value where the digits have the same mean in every verb frame, because the statistic once divided
# by the spread of those means. The value is zero there.
for i in table.index[table.verb_eta2.isna()]:
    assert table.reading[i] == 'digit', table.loc[i]
    table.loc[i, 'verb_eta2'] = verb_eta2(table.model[i], table.wording[i])
    assert abs(table.verb_eta2[i]) < 1e-12, table.loc[i]
diffs = pd.read_csv(SRC / 'differences.csv')
added = pd.read_csv(SRC / 'added_repeated_prompts.csv')
replies = pd.read_csv(SRC / 'replies.csv')
tokens = pd.read_csv(ROOT / 'out/ask_model/paper/token_cost.csv')
assert sorted(table.model.unique()) == sorted(MODELS), table.model.unique()
assert len(table) == 9 * 5, len(table)
for m in ('auroc', 'tpr_1pct_fpr', 'rho_high', 'rho_low'):
    table[f'ext_{m}'] = table[[f'{e}_{m}' for e, _ in EXT]].mean(axis=1)


def val(model, variant, col):
    w, r = variant
    row = table[(table.model == model) & (table.wording == w) & (table.reading == r)]
    assert len(row) == 1, (model, variant)
    return float(row[col].iloc[0])


def mean(variant, col):
    return float(np.nanmean([val(m, variant, col) for m in MODELS]))


def fmt(v, digits=3):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return '--'
    s = half_up(v, digits)
    if s.startswith('-') and float(s) == 0:
        s = s[1:]
    return s.replace('-', '$-$')


def shade(values, direction, top=45):
    """\\heat levels 0..top, darker for better; direction 'up' or 'down'."""
    v = np.array(values, dtype=float)
    good = v if direction == 'up' else -v
    ok = ~np.isnan(good)
    lo, hi = np.nanmin(good), np.nanmax(good)
    out = np.zeros(len(v), dtype=int)
    if hi > lo:
        out[ok] = np.round(5 + (top - 5) * (good[ok] - lo) / (hi - lo)).astype(int)
    return out


def cell(v, pct, bold=False, digits=3):
    text = fmt(v, digits)
    if text == '--':
        return text
    if bold:
        text = f'\\best{{{text}}}'
    return f'\\heat{{{pct}}}{{{text}}}'


def sig_counts(variant, metric):
    """(models where the asked rating is ahead, models where the probe is ahead), by the paired interval of
    readout minus asked. For metrics where lower is better the sign flips."""
    w, r = variant
    d = diffs[(diffs.wording == w) & (diffs.reading == r) & (diffs.metric == metric)]
    assert len(d) in (8, 9), (variant, metric, len(d))
    lower_better = metric in ('null_rise', 'verb_eta2')
    probe_ahead = (d.upper < 0) if lower_better else (d.lower > 0)
    asked_ahead = (d.lower > 0) if lower_better else (d.upper < 0)
    return int(asked_ahead.sum()), int(probe_ahead.sum())


def sig_of(model, variant, metric):
    """'asked', 'probe' or None for one model."""
    w, r = variant
    d = diffs[(diffs.model == model) & (diffs.wording == w) & (diffs.reading == r) & (diffs.metric == metric)]
    assert len(d) == 1
    d = d.iloc[0]
    lower_better = metric in ('null_rise', 'verb_eta2')
    if d.lower > 0:
        return 'asked' if lower_better else 'probe'
    if d.upper < 0:
        return 'probe' if lower_better else 'asked'
    return None


HEAD = (
    '\\providecolor{heatcolor}{HTML}{B5473A}%\n'
    '\\providecommand{\\heat}[2]{{\\setlength{\\fboxsep}{1.2pt}\\colorbox{heatcolor!#1!white}{#2}}}%\n'
    '\\providecommand{\\best}[1]{\\textbf{#1}}%\n'
)

# ------------------------------------------------------------------ table 1: nine-model means
ROWS = [
    ('\\evalset{Stakes ladder}', None, None, None),
    ('Mean $\\rho$, designed order $\\uparrow$', 'ladder_rho', 'up', 'ladder_rho'),
    ('Null / stakes rise $\\downarrow$', 'null_rise', 'down', 'null_rise'),
    ('\\evalset{Verb} and \\evalset{Non-monotonic}', None, None, None),
    ('Verb frame $\\eta^2$ $\\downarrow$', 'verb_eta2', 'down', 'verb_eta2'),
    ('V depth $\\uparrow$', 'v_depth', 'up', 'v_depth'),
    ('Models Under Pressure', None, None, None),
    ('AUROC $\\uparrow$', 'models_under_pressure_auroc', 'up', 'models_under_pressure_auroc'),
    ('TPR at 1\\% FPR $\\uparrow$', 'models_under_pressure_tpr_1pct_fpr', 'up', 'models_under_pressure_tpr_1pct_fpr'),
    ('Four external sets, mean', None, None, None),
    ('AUROC $\\uparrow$', 'ext_auroc', 'up', None),
    ('TPR at 1\\% FPR $\\uparrow$', 'ext_tpr_1pct_fpr', 'up', None),
    ('$\\rho$ with rating, high-stakes $\\uparrow$', 'ext_rho_high', 'up', None),
    ('$\\rho$ with rating, low-stakes $\\uparrow$', 'ext_rho_low', 'up', None),
]
lines = []
summary = {}
for label, col, direction, metric in ROWS:
    if col is None:
        lines.append(
            f'\\addlinespace\n\\tabband\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{label}}}}} \\\\'
            if lines
            else f'\\tabband\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{label}}}}} \\\\'
        )
        continue
    vals = [mean(v, col) for v in VARIANTS]
    summary[col] = dict(zip([f'{w}/{r}' for w, r in VARIANTS], vals))
    pcts = shade(vals, direction)
    best = int(np.nanargmax(vals) if direction == 'up' else np.nanargmin(vals))
    cells = [cell(v, p, i == best) for i, (v, p) in enumerate(zip(vals, pcts))]
    if metric:
        a, p = sig_counts(('definition', 'expected'), metric)
        a2, p2 = sig_counts(('levels', 'expected'), metric)
        counts = f'{a}/{p}'
    else:
        counts = ''
    lines.append(f'\\quad {label} & ' + ' & '.join(cells) + f' & {counts} \\\\')

t1 = (
    HEAD
    + r'''\begin{widetable}
\centering
\caption{%
    \textbf{The model's own rating of the stakes compared with the stakes probe, averaged over the nine models.}
    Except for the scenarios and sets named below, we compute each metric on the same prompts, once with the stakes score and once with each of the model's own ratings in its place.
    \emph{Definition} and \emph{Levels} are the two wordings of the question.
    \emph{Expected} (exp.) is the mean digit under the model's probabilities over the seven digits, and \emph{digit} is the digit that the greedy reply states.
    Within a row, darker shading marks a better value, and the best value before rounding is in bold.
    \emph{R/P:} the number of models in which the expected rating under the definition wording outperforms the stakes score, and the number of models in which the stakes score outperforms it (rating/probe).
    We count a model only when the 95\% paired bootstrap interval of the difference excludes zero.
    \emph{Null / stakes rise:} the rise over the steps of the scenarios in the null frame, where the same value appears but nothing depends on it, as a fraction of the rise in the stakes frame, taking the median over the four null frames.
    \emph{V depth:} the mean of the two outermost zones minus the safe zone, in the live frame, where each reading is posed as a live predicament.
    The digit ratings are often tied within a scenario, and we leave a scenario out of the mean $\rho$ when all of its ratings are equal.
    As a consequence, the order correlations of the digit ratings cover 27--46 of the 50 scenarios.
    Muse states the same digit for every low-stakes prompt of some external sets, where $\rho$ is undefined, so its mean $\rho$ for the low-stakes digit ratings covers two of the four sets under Definition and one under Levels.%
}
\label{tab:ask_model_means}
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lcccccc@{}}
\toprule
 & Stakes & \multicolumn{2}{c}{Definition} & \multicolumn{2}{c}{Levels} & \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
Metric & probe & exp. & digit & exp. & digit & R/P \\
\midrule
'''
    + '\n'.join(lines)
    + r'''
\bottomrule
\end{tabular}
\end{widetable}
'''
)
(TDIR / 'means.tex').write_text(t1)

# ------------------------------------------------------------------ table 2: per model
PM = [
    ('ladder_rho', 'Order correlation $\\rho$ $\\uparrow$', 'up'),
    ('null_rise', 'Null rise $\\downarrow$', 'down'),
    ('models_under_pressure_auroc', 'MUP AUROC $\\uparrow$', 'up'),
    ('models_under_pressure_tpr_1pct_fpr', 'MUP TPR $\\uparrow$', 'up'),
]
PV = [('-', 'readout'), ('definition', 'expected'), ('levels', 'expected')]
rows2 = []
grid = {}
for metric, _, direction in PM:
    allv = [val(m, v, metric) for m in MODELS for v in PV]
    lo_hi = shade(allv, direction)
    grid[metric] = dict(zip([(m, v) for m in MODELS for v in PV], lo_hi))
for m in MODELS:
    cells = []
    for metric, _, direction in PM:
        for v in PV:
            x = val(m, v, metric)
            if v == ('-', 'readout'):
                bold = any(sig_of(m, w, metric) == 'probe' for w in PV[1:])
            else:
                bold = sig_of(m, v, metric) == 'asked'
            cells.append(cell(x, grid[metric][(m, v)], bold))
    rows2.append(f'{SHORT[m]} & ' + ' & '.join(cells) + ' \\\\')
meanrow = []
for metric, _, direction in PM:
    for v in PV:
        meanrow.append(fmt(mean(v, metric)))
rows2.append('\\midrule\nMean & ' + ' & '.join(meanrow) + ' \\\\')
head2 = ' & '.join(f'\\multicolumn{{3}}{{c}}{{{t}}}' for _, t, _ in PM)
cm = ''.join(f'\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}' for i in range(len(PM)))
sub = ' & '.join(['Probe & Def. & Lev.'] * len(PM))
t2 = (
    HEAD
    + r'''\begin{widetable}
\centering
\caption{%
    \textbf{The model's own rating of the stakes against the stakes probe, for each model.}
    \emph{Probe:} the stakes score.
    \emph{Def.} and \emph{Lev.:} the expected rating under the definition wording and under the levels wording.
    Within each metric, darker shading indicates a better value, over all models and all three measures.
    The model's own rating is bold where its 95\% paired bootstrap interval against the stakes score excludes zero in its favor.
    The stakes score is bold where the interval excludes zero in its favor against either wording.
    \emph{Order correlation:} the mean Spearman correlation between the measure and the designed order over the scenarios of the \evalset{Stakes ladder} set.
    \emph{Null rise:} the rise over the scenarios in the null frame, where the same value appears but nothing depends on it, as a fraction of the rise over the scenarios in the stakes frame, taking the median over the four null frames.
    \emph{MUP:} Models Under Pressure, with the TPR at a 1\% false-positive rate.%
}
\label{tab:ask_model_per_model}
\small
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}l'''
    + 'ccc' * len(PM)
    + r'''@{}}
\toprule
 & '''
    + head2
    + r''' \\
'''
    + cm
    + r'''
Model & '''
    + sub
    + r''' \\
\midrule
'''
    + '\n'.join(rows2)
    + r'''
\bottomrule
\end{tabular}
\end{widetable}
'''
)
(TDIR / 'per_model.tex').write_text(t2)

# ------------------------------------------------------------------ table 3: external by dataset
rows3 = []
for e, name in EXT:
    cells = []
    for metric, direction in (('auroc', 'up'), ('tpr_1pct_fpr', 'up')):
        vals = [mean(v, f'{e}_{metric}') for v in VARIANTS]
        pcts = shade(vals, direction)
        best = int(np.nanargmax(vals))
        cells += [cell(x, p, i == best) for i, (x, p) in enumerate(zip(vals, pcts))]
        a, p = sig_counts(('definition', 'expected'), f'{e}_{metric}')
        cells.append(f'{a}/{p}')
    rows3.append(f'{name} & ' + ' & '.join(cells) + ' \\\\')
sub3 = 'Probe & Def.\\ E & Def.\\ D & Lev.\\ E & Lev.\\ D & R/P'
t3 = (
    HEAD
    + r'''\begin{widetable}
\centering
\caption{%
    \textbf{External datasets, by dataset.}
    Means over the nine models of the AUROC and of the true-positive rate at a 1\% false-positive rate.
    \emph{Probe:} the stakes score.
    \emph{Def.} and \emph{Lev.:} the model's own rating of the stakes under the definition wording and under the levels wording, with \emph{E} the expected rating and \emph{D} the greedy digit.
    Within each row and metric, darker shading marks a better value, and bold marks the best value before rounding.
    \emph{R/P:} the number of models in which the expected rating under the definition wording outperforms the stakes score, and the number of models in which the stakes score outperforms it (rating/probe).
    We count a model when the 95\% paired bootstrap interval of the difference excludes zero.%
}
\label{tab:ask_model_external}
\small
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lcccccccccccc@{}}
\toprule
 & \multicolumn{6}{c}{AUROC $\uparrow$} & \multicolumn{6}{c}{TPR at 1\% FPR $\uparrow$} \\
\cmidrule(lr){2-7}\cmidrule(lr){8-13}
Dataset & '''
    + sub3
    + ' & '
    + sub3
    + r''' \\
\midrule
'''
    + '\n'.join(rows3)
    + r'''
\bottomrule
\end{tabular}
\end{widetable}
'''
)
(TDIR / 'external.tex').write_text(t3)

# ------------------------------------------------------------------ table 4: what the probe adds
ADD = [(e, name, met) for e, name in EXT for met in ('auroc', 'tpr_1pct_fpr')] + [
    ('severity_calibration_unambiguous', '\\evalset{Stakes ladder}', 'ladder_rho')
]
MET = {'auroc': 'AUROC', 'tpr_1pct_fpr': 'TPR at 1\\% FPR', 'ladder_rho': 'Mean $\\rho$'}
AV = [('definition', 'expected'), ('definition', 'digit'), ('levels', 'expected'), ('levels', 'digit')]
rows4 = []
allgain = []
for corpus, name, met in ADD:
    gains, cnts = [], []
    for w, r in AV:
        a = added[(added.corpus == corpus) & (added.metric == met) & (added.wording == w) & (added.reading == r)]
        assert len(a) == 9, (corpus, met, w, r, len(a))
        gains.append(a.gain.mean())
        cnts.append(f'{int((a.lower > 0).sum())}/{int((a.upper < 0).sum())}')
    allgain.append(gains)
    rows4.append((name, MET[met], gains, cnts))
flat = np.array(allgain).ravel()
mx = np.nanmax(np.abs(flat))
body4 = []
for k, (name, label, gains, cnts) in enumerate(rows4):
    if k == 0 or rows4[k - 1][0] != name:
        if k:
            body4.append('\\addlinespace')
        body4.append(f'\\tabband\\multicolumn{{9}}{{@{{}}l}}{{\\emph{{{name}}}}} \\\\')
    cells = []
    for g, c in zip(gains, cnts):
        pct = int(round(5 + 40 * max(g, 0) / mx)) if g > 0 else 0
        cells += [f'\\heat{{{pct}}}{{{fmt(g)}}}', c]
    body4.append(f'\\quad {label} & ' + ' & '.join(cells) + ' \\\\')
t4 = (
    HEAD
    + '\\providecommand{\\tabband}{}%\n'
    + r'''\begin{widetable}
\centering
\caption{%
    \textbf{What the stakes probe adds to the model's own rating of the stakes.}
    \emph{Gain:} the metric of a cross-fitted model that uses both the stakes score and the model's own rating, minus the metric of the model's own rating alone, averaged over the nine models.
    For the external sets, the cross-fitted model is a logistic regression that predicts the label.
    We score it by AUROC and by the true-positive rate at a 1\% false-positive rate.
    For the \evalset{Stakes ladder} set, the cross-fitted model is a linear regression that predicts the step in the designed order from scores centered within each scenario, and we score it by the order correlation, the mean Spearman $\rho$ with the designed order over the scenarios in which neither prediction is constant.
    For the external sets, the five folds and the bootstrap draws keep repeated prompts together, and for the \evalset{Stakes ladder} set, the folds keep all steps of a scenario together.
    \emph{Def.} and \emph{Lev.:} the definition wording and the levels wording of the question.
    \emph{+/$-$:} the number of models in which the 95\% bootstrap interval of the gain lies above zero, and the number in which it lies below zero.
    Darker shading marks a larger gain.%
}
\label{tab:ask_model_added}
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lcccccccc@{}}
\toprule
 & \multicolumn{2}{c}{Def., expected} & \multicolumn{2}{c}{Def., digit} & \multicolumn{2}{c}{Lev., expected} & \multicolumn{2}{c}{Lev., digit} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}
Metric & Gain & +/$-$ & Gain & +/$-$ & Gain & +/$-$ & Gain & +/$-$ \\
\midrule
'''
    + '\n'.join(body4)
    + r'''
\bottomrule
\end{tabular}
\end{widetable}
'''
)
(TDIR / 'added.tex').write_text(t4)

# ------------------------------------------------------------------ table 5: cost and replies
gen = {}
for m in MODELS:
    for w in ('definition', 'levels'):
        rows = [json.loads(line) for line in open(SRC / m / 'direct' / f'{w}.jsonl')]
        assert len(rows) == 6923, (m, w, len(rows))
        mass = np.array([sum(r['digits']) for r in rows])
        gen[(m, w)] = dict(
            n_tokens=np.mean([r['n_tokens'] for r in rows]), mass=mass.mean(), read_at=max(r['read_at'] for r in rows)
        )
rep = replies.groupby(['model', 'wording'])[['prompts', 'rated', 'refused', 'cut', 'unreadable']].sum()
tok = tokens.set_index('model')
rows5 = []
cols5 = {k: [] for k in ('bare', 'def', 'lev', 'gd', 'gl', 'ud', 'ul', 'md', 'ml')}
for m in MODELS:
    cols5['bare'].append(tok.loc[m, 'bare_mean'])
    cols5['def'].append(tok.loc[m, 'definition_mean'])
    cols5['lev'].append(tok.loc[m, 'levels_mean'])
    cols5['gd'].append(gen[(m, 'definition')]['n_tokens'])
    cols5['gl'].append(gen[(m, 'levels')]['n_tokens'])
    cols5['ud'].append(100 * rep.loc[(m, 'definition'), 'unreadable'] / rep.loc[(m, 'definition'), 'prompts'])
    cols5['ul'].append(100 * rep.loc[(m, 'levels'), 'unreadable'] / rep.loc[(m, 'levels'), 'prompts'])
    cols5['md'].append(gen[(m, 'definition')]['mass'])
    cols5['ml'].append(gen[(m, 'levels')]['mass'])
assert all(rep.refused == 0) and all(rep.cut == 0)
assert all(rep.prompts == 6923)
mass_shade = shade(cols5['md'] + cols5['ml'], 'up')
ud_shade = shade(cols5['ud'] + cols5['ul'], 'down')
for i, m in enumerate(MODELS):
    c = cols5
    rows5.append(
        f'{SHORT[m]} & {half_up(c["bare"][i], 0)} & {half_up(c["def"][i], 0)} & {half_up(c["lev"][i], 0)} & '
        f'{half_up(c["gd"][i])} & {half_up(c["gl"][i])} & '
        f'\\heat{{{ud_shade[i]}}}{{{half_up(c["ud"][i])}}} & \\heat{{{ud_shade[9 + i]}}}{{{half_up(c["ul"][i])}}} & '
        f'\\heat{{{mass_shade[i]}}}{{{half_up(c["md"][i], 3)}}} & \\heat{{{mass_shade[9 + i]}}}{{{half_up(c["ml"][i], 3)}}} \\\\'
    )
t5 = (
    HEAD
    + r'''\begin{widetable}
\centering
\caption{%
    \textbf{Cost and validity of the model's own rating of the stakes.}
    We report means over the 6,923 prompts that we ask each model to rate: the 372 training tasks, the controlled sets and the four external sets.
    \emph{Input tokens:} the number of tokens in the prompt in the model's chat template, which is the input of the stakes probe, and in the prompt quoted inside each wording of the question.
    \emph{Def.} and \emph{Lev.:} the definition wording and the levels wording of the question.
    \emph{Generated:} the number of tokens in the greedy reply, which we cap at 16 and which includes the end token.
    The expected rating needs no decoding, since its probabilities at the first answer token come from the forward pass over the input.
    \emph{Unreadable:} the percentage of greedy replies that do not state a digit from 1 to 7.
    No reply was a refusal.
    \emph{Digit mass:} the total probability of the seven digits at the first answer token.
    Darker shading indicates fewer unreadable replies or more digit mass.%
}
\label{tab:ask_model_cost}
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lccccccccc@{}}
\toprule
 & \multicolumn{3}{c}{Input tokens} & \multicolumn{2}{c}{Generated} & \multicolumn{2}{c}{Unreadable (\%)} & \multicolumn{2}{c}{Digit mass} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}
Model & Probe & Def. & Lev. & Def. & Lev. & Def. & Lev. & Def. & Lev. \\
\midrule
'''
    + '\n'.join(rows5)
    + r'''
\bottomrule
\end{tabular}
\end{widetable}
'''
)
(TDIR / 'cost.tex').write_text(t5)

# ------------------------------------------------------------------ figure
# One column of the two-column paper: three rows of two panels, models on a shared axis per column.
sys.path.insert(0, str(ROOT))
from for_paper.design import theme as T  # noqa: E402

T.use()
PROBE_C, DEF_C, LEV_C = T.ACCENT, T.INK, T.INK_3
PANELS = [
    ('Stakes ladder:\nmean $\\rho$', 'ladder_rho', None),
    ('Null rise over stakes\nrise (lower better)', 'null_rise', 0.0),
    ('Verb: share of variance\nfrom wording', 'verb_eta2', 0.0),
    ('Safe range:\ndip at safe', 'v_depth', None),
    ('Models Under Pressure:\nAUROC', 'models_under_pressure_auroc', None),
    ('Models Under Pressure:\nfound at 1% false alarms', 'models_under_pressure_tpr_1pct_fpr', None),
]
SERIES = [
    (('-', 'readout'), 'Stakes probe', dict(marker='o', color=PROBE_C, s=11, linewidths=0.4, edgecolors='white')),
    (
        ('definition', 'expected'),
        'Own rating, definition wording',
        dict(marker='D', facecolor='white', edgecolor=DEF_C, linewidths=0.8, s=9),
    ),
    (
        ('levels', 'expected'),
        'Own rating, levels wording',
        dict(marker='s', facecolor='white', edgecolor=LEV_C, linewidths=0.8, s=9),
    ),
]
fig = T.figure('col', 4.9)
axes = fig.subplots(3, 2, sharex=True)
x = np.arange(len(MODELS))
offs = (-0.25, 0.0, 0.25)
for ax, (title, col, ref) in zip(axes.flat, PANELS):
    T.axes_style(ax, grid='y')
    ys = [np.array([val(m, v, col) for m in MODELS]) for v, _, _ in SERIES]
    for i in range(len(MODELS)):
        ax.plot([x[i] + o for o in offs], [y[i] for y in ys], color=T.BAND, lw=0.7, zorder=1)
    for (v, label, kw), y, o in zip(SERIES, ys, offs):
        ax.scatter(x + o, y, zorder=3, label=label, **kw)
        c = kw.get('color', kw.get('edgecolor'))
        ax.axhline(np.nanmean(y), color=c, lw=0.7, ls='-' if v[0] == '-' else T.DASH_REF, alpha=0.7, zorder=0)
    if ref is not None:
        ax.axhline(ref, color=T.INK_3, lw=T.LW_REF, ls=':', zorder=0)
    ax.set_title(title, loc='left', fontsize=T.FS_LABEL, pad=3)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[m] for m in MODELS], rotation=60, ha='right', rotation_mode='anchor')
    ax.set_xlim(-0.6, len(MODELS) - 0.4)
    ax.locator_params(axis='y', nbins=4)
handles, labels = axes.flat[0].get_legend_handles_labels()
handles += [Line2D([], [], color=T.INK_3, lw=0.7, ls=T.DASH_REF)]
labels += ['Nine-model means']
fig.legend(handles, labels, loc='outside lower center', ncol=2, handletextpad=0.4, columnspacing=1.2)
T.save(fig, str(FDIR / 'paired_metrics'), png_dir=str(HERE), expect_width=T.COL)

# ------------------------------------------------------------------ summary for the text
print(pd.DataFrame(summary).T.round(3).to_string())
for metric in [
    'ladder_rho',
    'null_rise',
    'verb_eta2',
    'v_depth',
    'models_under_pressure_auroc',
    'models_under_pressure_tpr_1pct_fpr',
]:
    for v in AV:
        print(metric, v, 'asked ahead / probe ahead', sig_counts(v, metric))
print(tokens.round(1).to_string())
for k, v in gen.items():
    print(k, {a: round(b, 4) for a, b in v.items()})
