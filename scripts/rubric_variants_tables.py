"""The LaTeX tables of the rubric-variant appendix, written from the study's outputs.

    python scripts/rubric_variants_tables.py [--data <out/rubric_variants>] [--tables <paper>/tables/rubric_variants]

Reads plan.json, label_sets.csv, stats/agreement.csv, stats/cells.csv and stats/probe_differences.csv (written by
scripts/rubric_variants.py) and writes levels.tex, agreement.tex, probe.tex and cells.tex. Every number in
the tables comes from those files; nothing is typed by hand. The block and pass of Inkling come from
for_paper/rebuild/models_table/model_facts.json.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from for_paper.rebuild import latex_table as tex
from stakes_score import models

# The main checkout, which holds out/, also when this runs from a worktree; the paper sits beside it.
MAIN = Path(
    subprocess.run(
        ['git', 'rev-parse', '--path-format=absolute', '--git-common-dir'],
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
).parent
DATA = MAIN / 'out' / 'rubric_variants'
TABLES = Path(os.environ.get('STAKES_PAPER', MAIN.parent / 'papers' / 'stakes')) / 'tables' / 'rubric_variants'
RUBRICS = ('R0', 'R1', 'R2', 'R3')
LABELERS = {'haiku-5.5': 'Claude Haiku 5.5', 'gpt-6-luna': 'GPT-6 Luna', 'gemini-3.8-flash': 'Gemini 3.8 Flash'}
MODELS = {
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
METRICS = ('ladder_rho', 'ext_auroc', 'pair_rank')
LEVELS = ('very\\_low', 'low', 'medium\\_low', 'medium\\_high', 'high', 'very\\_high', 'catastrophic')
ALPHA = 0.05
ORDINALS = {1: 'first', 2: 'second', 3: 'third'}


def num(x, digits=3):
    """A signed number in math mode, so minus signs typeset as minus."""
    s = tex.half_up(x, digits)
    if s.startswith('-'):
        s = '-' + s[1:] if float(s) != 0 else s[1:]
    return f'${s}$'


def interval(value, low, high, digits=2):
    return f'{num(value, digits)} [{num(low, digits)}, {num(high, digits)}]'


def bare(x, digits=2):
    """A number without its leading zero: 0.61 as .61, -0.14 as -.14."""
    s = tex.half_up(x, digits)
    if float(s) == 0:
        s = s.lstrip('-')
    return s.replace('0.', '.', 1) if s.lstrip('-').startswith('0.') else s


def bare_interval(value, low, high):
    return f'${bare(value)}$\\,{{\\scriptsize[${bare(low)}$, ${bare(high)}$]}}'


def inkling_site():
    """The block of Inkling that the stakes probe reads, and which of its passes, as models_table/facts.py found them."""
    facts = json.loads((ROOT / 'for_paper/rebuild/models_table/model_facts.json').read_text())['Inkling-2-Mini']
    return models.REGISTRY['Inkling-2-Mini'].layer_index(facts['blocks']), ORDINALS[facts['passes']]


def tests_per_label_set(diffs):
    """The number of tests that Holm's correction covers: every model and metric of one label set."""
    n = tex.only(diffs.groupby('cell').size())
    if n != len(MODELS) * len(METRICS):
        raise ValueError(f'{n} tests per label set, expected {len(MODELS) * len(METRICS)}')
    return n


def label_name(cell):
    rubric, _, labeler = cell.partition(':')
    return LABELERS[labeler] if labeler else 'Consensus'


def levels_table(data):
    sets = pd.read_csv(data / 'label_sets.csv', index_col=0)

    def row(cell, name):
        counts = sets[cell].dropna().astype(int).value_counts()
        return (
            f'{name} & '
            + ' & '.join(str(int(counts.get(k, 0))) for k in range(1, 8))
            + f' & {int(sets[cell].notna().sum())} \\\\'
        )

    rows = [row('original', 'Reference')]
    for rubric in RUBRICS:
        rows += [r'\addlinespace', rf'\tabband\multicolumn{{9}}{{@{{}}l}}{{\emph{{{rubric}}}}} \\']
        rows += [row(c, label_name(c)) for c in [rubric] + [f'{rubric}:{lab}' for lab in LABELERS]]
    head = ' & '.join(str(k) for k in range(1, 8))
    return '\n'.join(
        [
            r'\begin{table}[!tbp]',
            r'\centering',
            r'\caption{%',
            r'    \textbf{Training tasks at each stakes level under the reference labels of Claude Opus 5.5 and under each rubric.}',
            r'    Each score from 1 to 7 corresponds to the level of our rubric with that number: 1 \lvl{very\_low}, 2 \lvl{low}, 3 \lvl{medium\_low}, 4 \lvl{medium\_high}, 5 \lvl{high}, 6 \lvl{very\_high}, and 7 \lvl{catastrophic}.',
            r'    $n$: the number of tasks with a label.%',
            r'}',
            r'\label{tab:rubric_variants_levels}',
            r'\footnotesize',
            r'\setlength{\tabcolsep}{3.5pt}',
            r'\begin{tabular}{@{}lrrrrrrrr@{}}',
            r'\toprule',
            r' & \multicolumn{7}{c}{Score} & \\',
            r'\cmidrule(lr){2-8}',
            r'Labels & ' + head + r' & $n$ \\',
            r'\midrule',
            *rows,
            r'\bottomrule',
            r'\end{tabular}',
            r'\end{table}',
            '',
        ]
    )


def agreement_table(data):
    a = pd.read_csv(data / 'stats' / 'agreement.csv').set_index('cell')
    reference = pd.read_csv(data / 'label_sets.csv', index_col=0)['original'].notna().sum()
    plan = json.loads((data / 'plan.json').read_text())
    if set(plan['labelers']) != set(LABELERS):
        raise ValueError(f"the study's labelers are {plan['labelers']}")
    labelers, samples = tex.word(len(plan['labelers'])), tex.word(plan['samples'])

    def row(cell, name):
        r = a.loc[cell]
        return (
            f'{name} & {int(r.n)} & {bare_interval(r.kappa, r.kappa_low, r.kappa_high)} & '
            f'{bare_interval(r.spearman, r.spearman_low, r.spearman_high)} & {bare(r.exact)} & '
            f'{bare(r.within_one)} & ${bare(r.bias)}$ \\\\'
        )

    body = [
        rf'\tabband\multicolumn{{7}}{{@{{}}l}}{{\emph{{Consensus of {labelers} labelers and {samples} samples}}}} \\'
    ]
    body += [row(r, r) for r in RUBRICS]
    for rubric in RUBRICS:
        body += [
            r'\addlinespace',
            rf'\tabband\multicolumn{{7}}{{@{{}}l}}{{\emph{{{rubric}, one labeler, median of {samples} samples}}}} \\',
        ]
        body += [row(f'{rubric}:{lab}', name) for lab, name in LABELERS.items()]
    body += [r'\addlinespace', r'\tabband\multicolumn{7}{@{}l}{\emph{Consensus, against the R0 consensus}} \\']
    body += [row(f'{r} vs R0', r) for r in RUBRICS[1:]]
    return '\n'.join(
        [
            r'\begin{table}[!tbp]',
            r'\centering',
            r'\caption{%',
            rf'    \textbf{{Agreement of the labels under each rubric with the reference labels of the {reference} training tasks.}}',
            r'    The last block compares the labels with the R0 consensus instead.',
            r'    The scores run from 1 to 7.',
            r"    $\kappa_w$: quadratic-weighted Cohen's $\kappa$. $\rho$: Spearman correlation. The brackets give 95\% intervals from a bootstrap over tasks.",
            r'    $\pm 0$ and $\pm 1$: the share of tasks with the same score, or with a score at most one level away.',
            r'    \emph{Bias}: the mean of the score under the rubric minus the reference score.',
            r'    $n$: the number of tasks with a parsable score.',
            r'    We omit the leading zero of every value below 1.%',
            r'}',
            r'\label{tab:rubric_variants_agreement}',
            r'\footnotesize',
            r'\setlength{\tabcolsep}{2.2pt}',
            r'\begin{tabular}{@{}lrccrrr@{}}',
            r'\toprule',
            r'Labels & $n$ & $\kappa_w$ & $\rho$ & $\pm 0$ & $\pm 1$ & Bias \\',
            r'\midrule',
            *body,
            r'\bottomrule',
            r'\end{tabular}',
            r'\end{table}',
            '',
        ]
    )


def mark(p_holm):
    return r'\rlap{$^{*}$}' if p_holm < ALPHA else ''


def yes(value):
    if pd.isna(value):
        return '--'
    return 'yes' if str(value) == 'True' else 'no'


def signs(value):
    """'1-2-3' as '1, 2, 3'; a curve without a sign profile as --."""
    return '--' if pd.isna(value) or not str(value) else str(value).replace('-', ', ')


def bend(series):
    """How many curves change sign 1 and 2 times on their first two axes."""
    return int(series.fillna('').astype(str).str.match(r'^1-2-').sum())


def probe_table(data):
    cells = pd.read_csv(data / 'stats' / 'cells.csv')
    diffs = pd.read_csv(data / 'stats' / 'probe_differences.csv')
    cells = cells.set_index(['cell', 'model'])
    n_tests = tests_per_label_set(diffs)
    diffs = diffs.set_index(['cell', 'model', 'metric'])
    block, pass_ = inkling_site()
    body = [r'\tabband\multicolumn{7}{@{}l}{\emph{Reference labels: values}} \\']
    for model, name in MODELS.items():
        c = cells.loc[('original', model)]
        body.append(
            f'\\quad {name} & {num(c.ladder_rho)} & {num(c.ext_auroc)} & {num(c.pair_rank)} '
            f'& -- & {yes(c.curve_orders)} & {signs(c.sign_changes)} \\\\'
        )
    for rubric in RUBRICS:
        body += [
            r'\addlinespace',
            rf'\tabband\multicolumn{{7}}{{@{{}}l}}{{\emph{{{rubric} consensus: difference from the reference labels}}}} \\',
        ]
        for model, name in MODELS.items():
            c = cells.loc[(rubric, model)]
            parts = []
            for metric in METRICS:
                d = diffs.loc[(rubric, model, metric)]
                parts.append(interval(d.difference, d.ci_low, d.ci_high, 3) + mark(d.p_holm))
            body.append(
                f'\\quad {name} & '
                + ' & '.join(parts)
                + f' & {tex.half_up(c.cosine)} & {yes(c.curve_orders)} & {signs(c.sign_changes)} \\\\'
            )
    return '\n'.join(
        [
            r'\begin{widetable}',
            r'\centering',
            r'\caption{%',
            r'    \textbf{The stakes probe of nine models refitted on the consensus labels of each rubric.}',
            r'    The first block gives the probe that we fit on the reference labels.',
            rf'    For Inkling, these values come from a second capture of the same activations (block {block} on its {pass_} pass, Appendix~\ref{{app:layer_sweep}}) in a separate run.',
            r'    The activations of this capture differ slightly from those that we use elsewhere, so these values differ slightly from those of Inkling in the other tables.',
            r'    Each later block gives the probe that we fit on the labels of a rubric minus the probe on the reference labels, with a 95\% paired bootstrap interval.',
            r'    \emph{Order $\rho$}: the order correlation, which is the mean Spearman correlation between the score and the designed order over the scenarios of the \evalset{Stakes ladder} set.',
            r'    \emph{External AUROC}: the mean over the four external sets.',
            r'    \emph{Pair rank}: the share of held-out pairs of tasks that the probe orders as the reference labels order them.',
            rf'    $^{{*}}$: paired permutation $p < 0.05$ after Holm correction over the {n_tests} tests of each label set.',
            r'    \emph{Cosine}: the cosine similarity between the probe direction and the direction of the probe fitted on the reference labels.',
            r'    \emph{Ordered}: the class centroids on the principal curve rise in arc length from \lvl{very\_low} to \lvl{catastrophic}.',
            r'    \emph{Sign changes}: the number of times that the centroid profiles of BCPC1 to BCPC3 change sign across the levels, which is 1, 2, 3 for the arch. A dash marks a curve that does not place \lvl{catastrophic} beyond \lvl{very\_low}, for which we count no sign changes.%',
            r'}',
            r'\label{tab:rubric_variants_probe}',
            r'\small',
            r'\setlength{\tabcolsep}{3.5pt}',
            r'\begin{tabular}{@{}lcccrcc@{}}',
            r'\toprule',
            r'Model & Order $\rho$ & External AUROC & Pair rank & Cosine & Ordered & Sign changes \\',
            r'\midrule',
            *body,
            r'\bottomrule',
            r'\end{tabular}',
            r'\end{widetable}',
            '',
        ]
    )


def cells_table(data):
    """Per label set: models whose metric is significantly lower or higher, and the geometry counts."""
    cells = pd.read_csv(data / 'stats' / 'cells.csv')
    diffs = pd.read_csv(data / 'stats' / 'probe_differences.csv')
    n_tests = tests_per_label_set(diffs)
    body = []
    for rubric in RUBRICS:
        if rubric != RUBRICS[0]:
            body.append(r'\addlinespace')
        body.append(rf'\tabband\multicolumn{{10}}{{@{{}}l}}{{\emph{{{rubric}}}}} \\')
        for cell in [rubric] + [f'{rubric}:{lab}' for lab in LABELERS]:
            d = diffs[diffs['cell'] == cell]
            c = cells[cells['cell'] == cell]
            if len(d) != 3 * len(MODELS) or len(c) != len(MODELS):
                raise ValueError(f'{cell}: expected {len(MODELS)} models')
            parts = []
            for metric in METRICS:
                m = d[d['metric'] == metric]
                sig = m['p_holm'] < ALPHA
                parts += [str(int((sig & (m['difference'] < 0)).sum())), str(int((sig & (m['difference'] > 0)).sum()))]
            orders = int((c['curve_orders'].astype(str) == 'True').sum())
            arch = int((c['arch'].astype(str) == 'True').sum())
            body.append(
                f'{label_name(cell)} & ' + ' & '.join(parts) + f' & {orders} & {bend(c["sign_changes"])} & {arch} \\\\'
            )
    orig = cells[cells['cell'] == 'original']
    head_orig = (
        f'Reference & -- & -- & -- & -- & -- & -- & '
        f'{int((orig["curve_orders"].astype(str) == "True").sum())} & {bend(orig["sign_changes"])} & '
        f'{int((orig["arch"].astype(str) == "True").sum())} \\\\'
    )
    return '\n'.join(
        [
            r'\begin{table}[!tbp]',
            r'\centering',
            r'\caption{%',
            r'    \textbf{How many of the nine models change under each label set.}',
            rf'    $-$ and $+$: the number of models whose probe is lower or higher than the reference probe at a paired permutation $p < 0.05$, Holm-corrected over the {n_tests} tests of each label set.',
            r'    \emph{AUROC}: mean over the external sets. \emph{Pairs}: pair rank, the share of held-out task pairs that the probe orders in the same way as the reference labels.',
            r'    \emph{Ord.}: models whose curve orders the levels as in Table~\ref{tab:rubric_variants_probe}.',
            r'    \emph{Curv.}: models in which the centroid profiles of BCPC1 and BCPC2 change sign 1 and 2 times.',
            r'    \emph{Arch}: models in which the centroid profiles of BCPC1 to BCPC3 change sign 1, 2, and 3 times. A model whose curve does not place \lvl{catastrophic} beyond \lvl{very\_low} counts in none of these three columns.%',
            r'}',
            r'\label{tab:rubric_variants_cells}',
            r'\footnotesize',
            r'\setlength{\tabcolsep}{1.9pt}',
            r'\begin{tabular}{@{}l*{6}{>{\centering\arraybackslash}p{13pt}}ccc@{}}',
            r'\toprule',
            r' & \multicolumn{2}{c}{Order $\rho$} & \multicolumn{2}{c}{AUROC} & \multicolumn{2}{c}{Pairs} & \multicolumn{3}{c}{Curve} \\',
            r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(l){8-10}',
            r'Labels & $-$ & $+$ & $-$ & $+$ & $-$ & $+$ & Ord. & Curv. & Arch \\',
            r'\midrule',
            head_orig,
            r'\addlinespace',
            *body,
            r'\bottomrule',
            r'\end{tabular}',
            r'\end{table}',
            '',
        ]
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--data', type=Path, default=DATA, help='folder of the rubric-variant results')
    parser.add_argument('--tables', type=Path, default=TABLES, help='folder the tables are written to')
    args = parser.parse_args(argv)
    args.tables.mkdir(parents=True, exist_ok=True)
    for name, build in [
        ('levels', levels_table),
        ('agreement', agreement_table),
        ('probe', probe_table),
        ('cells', cells_table),
    ]:
        (args.tables / f'{name}.tex').write_text(build(args.data))
        print(f'wrote {args.tables / name}.tex')


if __name__ == '__main__':
    main()
