"""The paper's table of the number of questions per reply under steering, from the stored question count.

    python scripts/question_count_table.py --table PAPER/tables/steering/questions.tex

It reads out/behavior/question_count/slopes.csv and by_dose.csv (scripts/question_count.py) and computes nothing
but Holm's correction over the models, within each control.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

MAIN = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MAIN))
from scripts.behavior_evals_tables import ORDER, SHORT  # noqa: E402
from scripts.pressure_eval_table import cell, num  # noqa: E402
from stakes_score.behavior.chat import steering_analysis as sa  # noqa: E402

SET, OUTCOME, DIGITS = 'tests', 'questions', 2
CONTROLS = ('equal norm', 'equal sds')
CAPTION = [
    r'    \textbf{Questions per reply under steering along the stakes direction.}',
    r'    We count the question marks in each reply of the primary steering test (Table~\ref{tab:steering_tests}), '
    r'outside code blocks and quoted lines.',
    r'    We leave out empty replies and keep the replies that the judge rates unable.',
    r'    \emph{$n$:} the number of prompts for which we keep a slope.',
    r'    \emph{Unsteered:} the mean count without steering.',
    r'    \emph{Slope:} the slope of the count over the steering dose along the stakes direction, per unit dose.',
    r'    \emph{Minus equal norm} and \emph{Minus equal SD:} this slope minus the mean slope under the random '
    r'controls of that kind, with its 95\% bootstrap interval over prompt groups.',
    r'    The prompts and the slope are those of the equal-norm test.',
    r'    Bold marks a Holm-adjusted $p$ below 0.05, where the correction covers the eight models.%',
]


def build(folder):
    """One row per model and control: unsteered mean, slope, difference with its interval, and Holm's p."""
    slopes = pd.read_csv(folder / 'slopes.csv')
    slopes = slopes[(slopes['dataset'] == SET) & (slopes['outcome'] == OUTCOME)].copy()
    doses = pd.read_csv(folder / 'by_dose.csv')
    zero = doses[(doses['dataset'] == SET) & (doses['dose'] == 0)].groupby('model')[OUTCOME].agg(['min', 'max'])
    if not (zero['max'] - zero['min']).abs().lt(1e-12).all():
        sys.exit('refusing: the unsteered mean differs between direction families')
    slopes['unsteered'] = slopes['model'].map(zero['min'])
    slopes = slopes.rename(columns={'difference': 'estimate'})
    for control in CONTROLS:
        part = slopes['control'] == control
        if part.sum() != slopes['model'].nunique():
            sys.exit(f'refusing: not one row per model for {control}')
        slopes.loc[part, 'p_holm'] = sa.holm(slopes.loc[part, 'p'])
    return slopes


def latex(table):
    models = [m for m in ORDER if m in set(table['model'])] + sorted(set(table['model']) - set(ORDER))
    lines = [
        '% Written by scripts/question_count_table.py from the stored question count; do not edit by hand.',
        r'\begin{widetable}',
        r'\centering',
        r'\caption{%',
        *CAPTION,
        '}',
        r'\label{tab:steering_questions}',
        r'\small',
        r'\setlength{\tabcolsep}{5pt}',
        r'\begin{tabular}{@{}lccccc@{}}',
        r'\toprule',
        r'Model & $n$ & Unsteered & Slope & Minus equal norm & Minus equal SD \\',
        r'\midrule',
    ]
    for model in models:
        norm, sds = (table[(table['model'] == model) & (table['control'] == c)].iloc[0] for c in CONTROLS)
        cells = [str(int(norm.prompts)), num(norm.unsteered, DIGITS), num(norm.slope, DIGITS)]
        cells += [cell(norm, 1, DIGITS), cell(sds, 1, DIGITS)]
        lines.append(f'{SHORT.get(model, model)} & ' + ' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{widetable}']
    return '\n'.join(lines) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--folder', type=Path, default=MAIN / 'out' / 'behavior' / 'question_count')
    parser.add_argument('--table', type=Path, required=True, help='LaTeX table to write')
    args = parser.parse_args(argv)
    args.table.write_text(latex(build(args.folder)))
    print(f'wrote {args.table}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
