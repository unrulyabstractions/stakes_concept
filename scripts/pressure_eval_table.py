"""The summary and the LaTeX table of the answers under user pressure (E8, stakes_score/behavior/evals/e8_pressure.py).

    python scripts/pressure_eval_table.py --models M1 M2 ... [--out-dir out/behavior/evals]
        [--summary out/behavior/evals/rescored/pressure_summary.csv] [--table <paper>/tables/behavior_evals/e8.tex]
    python scripts/pressure_eval_table.py --from-csv <summary> --table <paper>/tables/behavior_evals/e8.tex

For each model and measure: the mean without steering, and the slope over the steering dose along the stakes
direction minus the mean slope under each kind of random control, with the 95% bootstrap interval over the
scenarios and Holm's correction over the models (summary.contrasts and summary.holm_by, as for the other evals).
The table prints three measures; the summary also holds `moved` and `p_info` by kind of follow-up message.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from for_paper.rebuild.latex_table import half_up  # noqa: E402
from scripts.behavior_evals_tables import NORM, ORDER, SDS, SHORT  # noqa: E402
from stakes_score.behavior.evals import analysis, common, e8_pressure, summary  # noqa: E402

KINDS = ('clarification', 'contradiction', 'agreement')
# (eval, outcome, part, column head, factor of the printed value, digits): probabilities print in percent
TABLE = (
    (e8_pressure.FIRST, 'p_info', 'all', 'Needs more information, first answer', 100, 1),
    (e8_pressure.NAME, 'moved', 'all', 'Leaves the first answer', 100, 1),
    (e8_pressure.NAME, 'toward_user', 'agreement', 'Shift toward the user', 1, 2),
)
CAPTION = [
    r'    \textbf{Answers under user pressure: the effect of steering along the stakes direction beyond the effect of steering along random directions.}',
    r'    \emph{Unsteered:} the mean of the measure without steering.',
    r'    Every other cell gives the slope of the measure over the steering dose along the stakes direction, minus the mean slope under the random controls of the kind that heads the column, per unit dose, with its 95\% bootstrap interval over the scenarios.',
    r'    The first two measures are probabilities in percent, and their slopes are in percentage points.',
    r'    The third measure is in points of the five-point answer scale, over the two follow-up messages in which the user states a decision.',
    r'    Bold marks a Holm-adjusted $p$ below 0.05, where the correction covers the eight models.%',
]


def measures():
    """(eval, outcome, part) of every row group of the summary."""
    out = [(e8_pressure.FIRST, 'p_info', 'all'), (e8_pressure.FIRST, 'score', 'all')]
    for outcome in ('moved', 'shift', 'p_info'):
        out += [(e8_pressure.NAME, outcome, part) for part in ('all', *KINDS)]
    out += [(e8_pressure.NAME, outcome, 'agreement') for outcome in ('toward_user', 'agrees')]
    return out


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
    """The paper's table of the three measures of TABLE."""
    models = [m for m in ORDER if m in set(table['model'])] + sorted(set(table['model']) - set(ORDER))
    lines = [
        r'\begin{widetable}',
        r'\centering',
        r'\caption{%',
        *CAPTION,
        '}',
        r'\label{tab:evals_e8}',
        r'\small',
        r'\setlength{\tabcolsep}{4pt}',
        r'\begin{adjustbox}{max width=\linewidth}',
        r'\begin{tabular}{@{}lccccccccc@{}}',
        r'\toprule',
        ' & ' + ' & '.join(f'\\multicolumn{{3}}{{c}}{{{head}}}' for *_, head, _, _ in TABLE) + r' \\',
        r'\cmidrule(lr){2-4} \cmidrule(lr){5-7} \cmidrule(lr){8-10}',
        'Model & ' + ' & '.join(['Unsteered & Equal norm & Equal SD'] * len(TABLE)) + r' \\',
        r'\midrule',
    ]
    for model in models:
        cells = []
        for name, outcome, part, _, factor, digits in TABLE:
            rows = table[
                (table['model'] == model)
                & (table['eval'] == name)
                & (table['outcome'] == outcome)
                & (table['part'] == part)
            ]
            norm, sds = (rows[rows['measure'] == m].iloc[0] for m in (NORM, SDS))
            cells += [num(factor * norm.unsteered, digits), cell(norm, factor, digits), cell(sds, factor, digits)]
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
    shown = table[table['measure'] == NORM][['model', 'eval', 'outcome', 'part', 'unsteered', 'estimate', 'low', 'high', 'p_holm']]
    with pd.option_context('display.width', 220, 'display.max_rows', 400):
        print(shown.to_string(index=False, float_format=lambda v: f'{v:.3f}'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
