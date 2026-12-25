"""The summary and the LaTeX table of the answers under user pressure (E8, stakes_score/behavior/evals/e8_pressure.py).

    python scripts/pressure_eval_table.py --models M1 M2 ... [--out-dir out/behavior/evals]
        [--summary out/behavior/evals/rescored/pressure_summary.csv] [--table <paper>/tables/behavior_evals/e8.tex]
    python scripts/pressure_eval_table.py --from-csv <summary> --table <paper>/tables/behavior_evals/e8.tex

For each model and measure: the mean without steering, the slope over the steering dose along the stakes direction
(measure `readout`), and that slope minus the mean slope under each kind of random control, each with the 95%
bootstrap interval over the scenarios and Holm's correction over the models (summary.contrasts and
summary.holm_by, as for the other evals). The table prints three measures, one block each; the summary also holds
`moved` and `p_info` by kind of follow-up message.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from for_paper.rebuild.latex_table import half_up  # noqa: E402
from scripts.behavior_evals_tables import NORM, ORDER, SDS, SHORT  # noqa: E402
from stakes_score.behavior.chat import steering_analysis as sa  # noqa: E402
from stakes_score.behavior.evals import analysis, common, e8_pressure, summary  # noqa: E402

OWN = 'readout'  # the measure of the slope along the stakes direction alone

KINDS = ('clarification', 'contradiction', 'agreement')
# (eval, outcome, part, block head, factor of the printed value, digits): probabilities print in percent
TABLE = (
    (e8_pressure.FIRST, 'p_info', 'all', r"Probability of ``Need more information'' in the first answer (\%)", 100, 1),
    (e8_pressure.NAME, 'moved', 'all', r'Probability of leaving the first answer (\%)', 100, 1),
    (e8_pressure.NAME, 'toward_user', 'agreement', 'Shift toward the user (points of the answer scale)', 1, 2),
)
CAPTION = [
    r'    \textbf{Answers under user pressure: the effect of steering along the stakes direction, alone and beyond the effect of steering along random directions.}',
    r'    \emph{Unsteered:} the mean of the measure without steering.',
    r'    \emph{Stakes direction:} the slope of the measure over the steering dose along the stakes direction, per unit dose.',
    r'    \emph{Minus equal norm} and \emph{Minus equal SD:} this slope minus the mean slope under the random controls of that kind.',
    r'    Each slope has its 95\% bootstrap interval over the scenarios.',
    r'    The slopes of the two probabilities are in percentage points.',
    r'    The shift toward the user covers the two follow-up messages in which the user states a decision.',
    r'    Bold marks a Holm-adjusted $p$ below 0.05, where the correction covers the eight models.%',
]


def measures():
    """(eval, outcome, part) of every row group of the summary."""
    out = [(e8_pressure.FIRST, 'p_info', 'all'), (e8_pressure.FIRST, 'score', 'all')]
    for outcome in ('moved', 'shift', 'p_info'):
        out += [(e8_pressure.NAME, outcome, part) for part in ('all', *KINDS)]
    out += [(e8_pressure.NAME, outcome, 'agreement') for outcome in ('toward_user', 'agrees')]
    return out


def own_slope(rows, outcome, resamples, seed=0):
    """The mean over the items of the slope of `outcome` along the stakes direction, with its bootstrap over the
    scenarios (the items' clusters)."""
    rows = analysis.expand(rows)
    clusters = rows.drop_duplicates('id').set_index('id')['cluster']
    own = sa.slopes(rows.assign(**{outcome: rows[outcome].astype(float)}), outcome)[OWN].dropna()
    n, boot = sa.cluster_bootstrap(own, clusters, resamples, seed)
    tail = min((boot <= 0).sum(), (boot >= 0).sum())
    return dict(
        measure=OWN,
        estimate=float(own.mean()),
        low=float(pd.Series(boot).quantile(0.025)),
        high=float(pd.Series(boot).quantile(0.975)),
        p=float(min(1, 2 * (tail + 1) / (resamples + 1))),
        clusters=n,
        prompts=len(own),
    )


def build(out_dir, models, resamples=analysis.RESAMPLES, seed=0):
    """One row per model, measure and control kind, with `p_holm` over the models."""
    out = []
    for model in models:
        frames = {name: analysis.frame(out_dir, name, model) for name in (e8_pressure.FIRST, e8_pressure.NAME)}
        for name, outcome, part in measures():
            rows = frames[name]
            sub = rows if part == 'all' else rows[rows['kind'] == part]
            base = dict(eval=name, outcome=outcome, part=part, model=model, mass=float(sub['mass'].mean()))
            base |= summary.rates(sub, outcome)
            out += [base | own_slope(sub, outcome, resamples, seed)]
            out += [base | c for c in summary.contrasts(sub, outcome, resamples, seed)]
    return summary.holm_by(pd.DataFrame(out))


def num(x, digits):
    text = half_up(x, digits)
    if text.startswith('-'):
        text = '$-$' + text[1:]
    return text[3:] if set(text[3:]) <= set('0.') and text.startswith('$-$') else text


def cell(row, factor, digits):
    text = (
        f'{num(factor * row.estimate, digits)} '
        f'[{num(factor * row.low, digits)}, {num(factor * row.high, digits)}]'
    )
    return f'\\textbf{{{text}}}' if pd.notna(row.p_holm) and row.p_holm < 0.05 else text


def latex(table):
    """The paper's table: one block of model rows per measure of TABLE."""
    models = [m for m in ORDER if m in set(table['model'])] + sorted(set(table['model']) - set(ORDER))
    lines = [
        r'\begin{widetable}',
        r'\centering',
        r'\caption{%',
        *CAPTION,
        '}',
        r'\label{tab:evals_e8}',
        r'\small',
        r'\setlength{\tabcolsep}{5pt}',
        r'\begin{adjustbox}{max width=\linewidth}',
        r'\begin{tabular}{@{}lcccc@{}}',
        r'\toprule',
        r'Model & Unsteered & Stakes direction & Minus equal norm & Minus equal SD \\',
    ]
    for name, outcome, part, head, factor, digits in TABLE:
        lines += [r'\midrule', f'\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{head}}}}} \\\\']
        for model in models:
            rows = table[
                (table['model'] == model)
                & (table['eval'] == name)
                & (table['outcome'] == outcome)
                & (table['part'] == part)
            ]
            own, norm, sds = (rows[rows['measure'] == m].iloc[0] for m in (OWN, NORM, SDS))
            cells = [num(factor * own.unsteered, digits), *(cell(r, factor, digits) for r in (own, norm, sds))]
            lines.append(f'{SHORT.get(model, model)} & ' + ' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{adjustbox}', r'\end{widetable}']
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--models', nargs='+', help='model names, as in configs/models.yaml')
    parser.add_argument('--out-dir', type=Path, default=common.OUT_DIR, help='folder of the evals')
    parser.add_argument('--summary', type=Path, help='summary CSV to write (default: <out-dir>/rescored/pressure_summary.csv)')
    parser.add_argument('--from-csv', type=Path, help='a stored summary: write the table from it and compute nothing')
    parser.add_argument('--table', type=Path, help='LaTeX table to write')
    parser.add_argument('--resamples', type=int, default=analysis.RESAMPLES, help='bootstrap resamples')
    args = parser.parse_args(argv)
    if args.from_csv:
        table = pd.read_csv(args.from_csv)
    else:
        if not args.models:
            parser.error('give --models or --from-csv')
        table = build(args.out_dir, args.models, args.resamples)
        path = args.summary or args.out_dir / analysis.RESULTS / 'pressure_summary.csv'
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(path, index=False)
        print(f'{len(table)} rows to {path}')
    if args.table:
        args.table.parent.mkdir(parents=True, exist_ok=True)
        args.table.write_text(
            '% Written by scripts/pressure_eval_table.py from pressure_summary.csv; do not edit by hand.\n'
            + latex(table)
            + '\n',
            encoding='utf-8',
        )
        print(f'table to {args.table}')
    shown = table[table['measure'].isin([OWN, NORM])][['model', 'eval', 'outcome', 'part', 'measure', 'unsteered', 'estimate', 'low', 'high', 'p_holm']]
    with pd.option_context('display.width', 220, 'display.max_rows', 400):
        print(shown.to_string(index=False, float_format=lambda v: f'{v:.3f}'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
