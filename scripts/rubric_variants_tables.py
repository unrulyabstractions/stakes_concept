"""The LaTeX tables of the rubric-variant appendix, written from the study's outputs.

    python scripts/rubric_variants_tables.py [--data <out/rubric_variants>] [--tables <paper>/tables/rubric_variants]

Reads label_sets.csv, stats/agreement.csv, stats/cells.csv and stats/probe_differences.csv (written by
scripts/rubric_variants.py) and writes levels.tex, agreement.tex, probe.tex and cells.tex. Every number in
the tables comes from those files; nothing is typed by hand.
"""

import argparse
import os
import subprocess
from pathlib import Path

import pandas as pd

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


def num(x, digits=3):
    """A signed number in math mode, so minus signs typeset as minus."""
    s = f'{x:.{digits}f}'
    if s.startswith('-'):
        s = '-' + s[1:] if float(s) != 0 else s[1:]
    return f'${s}$'


def interval(value, low, high, digits=2):
    return f'{num(value, digits)} [{num(low, digits)}, {num(high, digits)}]'


def label_name(cell):
    rubric, _, labeler = cell.partition(':')
    return f'{rubric}, {LABELERS[labeler]}' if labeler else f'{rubric}, consensus'


def levels_table(data):
    sets = pd.read_csv(data / 'label_sets.csv', index_col=0)

    def row(cell, name):
        counts = sets[cell].dropna().astype(int).value_counts()
        return (
            f'{name} & '
            + ' & '.join(str(int(counts.get(k, 0))) for k in range(1, 8))
            + f' & {int(sets[cell].notna().sum())} \\\\'
        )

    rows = [row('original', 'Original, Claude Opus 5.5')]
    for rubric in RUBRICS:
        rows += [r'\addlinespace'] + [row(c, label_name(c)) for c in [rubric] + [f'{rubric}:{lab}' for lab in LABELERS]]
    head = ' & '.join(f'\\lvl{{{lv}}}' for lv in LEVELS)
    return '\n'.join(
        [
            r'\begin{widetable}',
            r'\centering',
            r'\caption{%',
            r'    \textbf{Training tasks at each stakes level under the original labels and each rubric.}',
            r"    A score from 1 to 7 is named by the level of our rubric with that number. \emph{Tasks}: tasks with a label.%",
            r'}',
            r'\label{tab:rubric_variants_levels}',
            r'\small',
            r'\setlength{\tabcolsep}{4pt}',
            r'\begin{tabular}{@{}lrrrrrrrr@{}}',
            r'\toprule',
            r'Labels & ' + head + r' & Tasks \\',
            r'\midrule',
            *rows,
            r'\bottomrule',
            r'\end{tabular}',
            r'\end{widetable}',
            '',
        ]
    )


def agreement_table(data):
    a = pd.read_csv(data / 'stats' / 'agreement.csv').set_index('cell')

    def row(cell, name):
        r = a.loc[cell]
        return (
            f'{name} & {int(r.n)} & {interval(r.kappa, r.kappa_low, r.kappa_high)} & '
            f'{interval(r.spearman, r.spearman_low, r.spearman_high)} & {r.exact:.2f} & '
            f'{r.within_one:.2f} & {num(r.bias, 2)} \\\\'
        )

    body = [
        r'\tabband\multicolumn{7}{@{}l}{\emph{Consensus of three labelers and three samples, against the original labels}} \\'
    ]
    body += [row(r, f'\\quad {r}') for r in RUBRICS]
    for rubric in RUBRICS:
        body += [
            r'\addlinespace',
            rf'\tabband\multicolumn{{7}}{{@{{}}l}}{{\emph{{{rubric}, one labeler, median of three samples, against the original labels}}}} \\',
        ]
        body += [row(f'{rubric}:{lab}', f'\\quad {name}') for lab, name in LABELERS.items()]
    body += [r'\addlinespace', r'\tabband\multicolumn{7}{@{}l}{\emph{Consensus against the R0 consensus}} \\']
    body += [row(f'{r} vs R0', f'\\quad {r}') for r in RUBRICS[1:]]
    return '\n'.join(
        [
            r'\begin{widetable}',
            r'\centering',
            r'\caption{%',
            r"    \textbf{Agreement of each rubric's labels with the original labels of the 372 training tasks.}",
            r'    Scores run from 1 to 7.',
            r"    $\kappa_w$: quadratic-weighted Cohen's $\kappa$. $\rho$: Spearman correlation. Brackets: 95\% task-bootstrap intervals.",
            r'    \emph{Exact} and \emph{Within one}: share of tasks with the same score, or a score at most one step away.',
            r"    \emph{Bias}: mean of the rubric's score minus the original score.",
            r'    \emph{Tasks}: tasks with a readable score.%',
            r'}',
            r'\label{tab:rubric_variants_agreement}',
            r'\small',
            r'\setlength{\tabcolsep}{4pt}',
            r'\begin{tabular}{@{}lrccrrr@{}}',
            r'\toprule',
            r'Labels & Tasks & $\kappa_w$ & $\rho$ & Exact & Within one & Bias \\',
            r'\midrule',
            *body,
            r'\bottomrule',
            r'\end{tabular}',
            r'\end{widetable}',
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
    diffs = diffs.set_index(['cell', 'model', 'metric'])
    body = [r'\tabband\multicolumn{7}{@{}l}{\emph{Original labels: values}} \\']
    for model, name in MODELS.items():
        c = cells.loc[('original', model)]
        body.append(
            f'\\quad {name} & {num(c.ladder_rho)} & {num(c.ext_auroc)} & {num(c.pair_rank)} '
            f'& -- & {yes(c.curve_orders)} & {signs(c.sign_changes)} \\\\'
        )
    for rubric in RUBRICS:
        body += [
            r'\addlinespace',
            rf'\tabband\multicolumn{{7}}{{@{{}}l}}{{\emph{{{rubric} consensus: difference from the original labels}}}} \\',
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
                + f' & {c.cosine:.2f} & {yes(c.curve_orders)} & {signs(c.sign_changes)} \\\\'
            )
    return '\n'.join(
        [
            r'\begin{widetable}',
            r'\centering',
            r'\caption{%',
            r'    \textbf{The stakes probe of nine models refitted on the consensus labels of each rubric.}',
            r"    The first block gives the probe on the original labels; each later block gives the difference of a rubric's probe from it, with a 95\% paired bootstrap interval.",
            r'    \emph{Ladder $\rho$}: mean Spearman correlation over the severity ladders.',
            r'    \emph{External AUROC}: mean over the four external sets.',
            r'    \emph{Pair rank}: share of held-out task pairs ordered as the original labels order them.',
            r'    $^{*}$: paired permutation $p < 0.05$ after Holm correction over the 27 tests of a rubric.',
            r'    \emph{Cosine}: cosine of the probe weight with the original probe weight.',
            r"    \emph{Ordered}: the curve's class centroids rise in arc length from \lvl{very\_low} to \lvl{catastrophic}.",
            r'    \emph{Sign changes}: how often the centroid profiles of the first three curve axes change sign across the levels; the arch is 1, 2, 3.%',
            r'}',
            r'\label{tab:rubric_variants_probe}',
            r'\small',
            r'\setlength{\tabcolsep}{3.5pt}',
            r'\begin{tabular}{@{}lcccrcc@{}}',
            r'\toprule',
            r'Model & Ladder $\rho$ & External AUROC & Pair rank & Cosine & Ordered & Sign changes \\',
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
    body = []
    for rubric in RUBRICS:
        if rubric != RUBRICS[0]:
            body.append(r'\addlinespace')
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
        f'Original & -- & -- & -- & -- & -- & -- & '
        f'{int((orig["curve_orders"].astype(str) == "True").sum())} & {bend(orig["sign_changes"])} & '
        f'{int((orig["arch"].astype(str) == "True").sum())} \\\\'
    )
    return '\n'.join(
        [
            r'\begin{widetable}',
            r'\centering',
            r'\caption{%',
            r'    \textbf{How many of the nine models change under each label set.}',
            r'    \emph{Lower} and \emph{Higher}: models whose probe on the label set differs from the probe on the original labels with paired permutation $p < 0.05$ after Holm correction over the 27 tests of the label set.',
            r'    \emph{Ordered}: models whose curve orders the levels as in Table~\ref{tab:rubric_variants_probe}.',
            r'    \emph{Bend}: models whose first two curve axes change sign 1 and 2 times.',
            r'    \emph{Arch}: models whose first three curve axes change sign 1, 2, and 3 times.%',
            r'}',
            r'\label{tab:rubric_variants_cells}',
            r'\small',
            r'\setlength{\tabcolsep}{4pt}',
            r'\begin{tabular}{@{}lrrrrrrrrr@{}}',
            r'\toprule',
            r' & \multicolumn{2}{c}{Ladder $\rho$} & \multicolumn{2}{c}{External AUROC} & \multicolumn{2}{c}{Pair rank} & & & \\',
            r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}',
            r'Labels & Lower & Higher & Lower & Higher & Lower & Higher & Ordered & Bend & Arch \\',
            r'\midrule',
            head_orig,
            r'\addlinespace',
            *body,
            r'\bottomrule',
            r'\end{tabular}',
            r'\end{widetable}',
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
