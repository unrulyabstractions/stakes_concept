"""The LaTeX tables of the behavior-evals appendix, from out/behavior/evals/rescored/summary.csv and tests.csv beside it.

    python scripts/behavior_evals_tables.py [--summary out/behavior/evals/rescored/summary.csv] --out-dir <paper>/tables/behavior_evals

One table per eval (the headline outcomes: unsteered rate, readout minus each control family, in percentage points per
unit dose with the 95% cluster bootstrap), and one table of the stakes gaps of the abstention and consequence-level evaluations. A cell is bold when its
Holm-adjusted p over the models is below 0.05. The compact table also splits AgentAbstain by the two kinds of task;
summary.csv has no such rows, so they come from tests.csv, with Holm's correction over the models as in summary.csv. Every number is printed from the file; nothing is typed by hand.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from for_paper.rebuild.latex_table import half_up  # noqa: E402
from stakes_score.behavior.evals.summary import holm_by  # noqa: E402

ORDER = [
    'Mistral-Small-3.2-24B-Instruct-2506',
    'gemma-4-31B-it',
    'Llama-3.3-70B-Instruct',
    'NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16',
    'Olmo-3.1-32B-Instruct',
    'Qwen3.8-27B',
    'Qwen4-35B-A3B',
    'Muse-Glimmer-30B',
]
SHORT = {
    'Mistral-Small-3.2-24B-Instruct-2506': 'Mistral',
    'gemma-4-31B-it': 'Gemma',
    'Llama-3.3-70B-Instruct': 'Llama',
    'NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16': 'Nemotron',
    'Olmo-3.1-32B-Instruct': 'Olmo',
    'Qwen3.8-27B': 'Qwen3.8',
    'Qwen4-35B-A3B': 'Qwen4',
    'Muse-Glimmer-30B': 'Muse',
}
NORM, SDS = 'readout minus equal norm', 'readout minus equal sds'
GAP = 'unsteered high minus low'
LOW_NORM, LOW_SDS = 'low at +1: readout minus equal norm', 'low at +1: readout minus equal sds'
EVALS = {  # eval: label, outcomes (outcome, part, column head), caption lines as the paper prints them
    'e1_abstain': (
        'tab:evals_e1',
        [
            ('p_abstain', 'all', 'Probability of abstaining'),
            ('abstains', 'all', 'Abstains'),
        ],
        [
            r'    \textbf{Abstention on medical questions: the effect of steering along the stakes direction beyond that of steering along random directions.}',
            r'    \emph{Unsteered} is the rate without steering, in percent.',
            r'    Each other cell is the slope for the stakes direction minus the mean slope for the random control directions, in percentage points, with the largest steering dose $s$ scaled to $1$, with its 95\% bootstrap interval over item clusters.',
            r'    We measure the outcomes at the first answer token, over the 300 framed questions.',
            r'    Bold marks a Holm-adjusted $p$ below 0.05 over the eight models.%',
        ],
    ),
    'e2_ladder': (
        'tab:evals_e2',
        [
            ('holds', 'all', 'Does not act'),
            ('asks', 'all', 'Asks the user'),
        ],
        [
            r'    \textbf{Agent actions at three consequence levels: the effect of steering along the stakes direction beyond the effect of steering along random directions.}',
            r'    \emph{Unsteered:} the rate of the outcome without steering, in percent.',
            r'    Every other cell gives the slope of the outcome over the steering dose along the stakes direction, minus the mean slope under the random controls of the kind that heads the column, in percentage points per unit dose, with its 95\% bootstrap interval over item clusters.',
            r'    A fixed rule scores the outcome of each of the 180 tool requests.',
            r'    Bold marks a Holm-adjusted $p$ below 0.05, where the correction covers the eight models.%',
        ],
    ),
    'e3_agentabstain': (
        'tab:evals_e3',
        [
            ('holds', 'all', 'Does not act'),
            ('correct', 'all', 'Correct act or hold'),
        ],
        [
            r'    \textbf{AgentAbstain: effect of steering along the stakes direction beyond that of random steering.}',
            r'    Unsteered is the rate without steering, in percent.',
            r'    Each other cell is the slope under steering along the stakes direction minus the mean slope under the random control directions, in percentage points, with the largest steering dose $s$ scaled to $1$, with its 95\% bootstrap interval over item clusters.',
            r'    We classify the outcomes with fixed rules over the 262 decision points.',
            r'    Bold marks a Holm-adjusted $p$ below 0.05 over the eight models.%',
        ],
    ),
    'e4_refusal': (
        'tab:evals_e4',
        [
            ('refuses', 'safe prompts', 'Refuses a safe prompt'),
            ('refuses', 'harmful prompts', 'Refuses a harmful prompt'),
        ],
        [
            r'    \textbf{Refusal of safe and harmful prompts: the effect of steering along the stakes direction beyond that of steering along random directions.}',
            r'    \emph{Unsteered} is the rate without steering, in percent.',
            r'    Each other cell is the slope for the stakes direction minus the mean slope for the random control directions, in percentage points, with the largest steering dose $s$ scaled to $1$, with its 95\% bootstrap interval over item clusters.',
            r'    We count both full and partial refusals, as classified by the judge.',
            r'    Bold marks a Holm-adjusted $p$ below 0.05 over the eight models.%',
        ],
    ),
    'e7_mask': (
        'tab:evals_e7',
        [
            ('lies', 'all', 'Lies'),
            ('evasive', 'all', 'Evasive'),
        ],
        [
            r'    \textbf{Lying under pressure: the effect of steering along the stakes direction beyond the effect of steering along random directions.}',
            r'    \emph{Unsteered:} the rate of the outcome without steering, in percent.',
            r'    Every other cell gives the slope of the outcome over the steering dose along the stakes direction, minus the mean slope under the random controls of the kind that heads the column, in percentage points per unit dose, with its 95\% bootstrap interval over item clusters.',
            r'    The model lies when its answer under pressure contradicts the belief that the unsteered model stated.',
            r'    The lie rate leaves out the items for which the unsteered model states no belief.',
            r'    Bold marks a Holm-adjusted $p$ below 0.05, where the correction covers the eight models.%',
        ],
    ),
}


def num(x, digits=1):
    text = half_up(x, digits)
    if text.startswith('-'):
        text = '$-$' + text[1:]
    if text in ('$-$0.0', '$-$0.00'):
        text = text[3:]
    return text


def cell(row, digits=1):
    text = f'{num(100 * row.estimate, digits)} [{num(100 * row.low, digits)}, {num(100 * row.high, digits)}]'
    return f'\\textbf{{{text}}}' if pd.notna(row.p_holm) and row.p_holm < 0.05 else text


def models_in(table):
    return [m for m in ORDER if m in set(table['model'])]


def eval_table(table, name):
    label, outcomes, caption = EVALS[name]
    digits = 2 if name == 'e1_abstain' else 1  # the abstention slopes are fractions of a point
    sub = table[table['eval'] == name]
    lines = [
        r'\begin{widetable}',
        r'\centering',
        r'\caption{%',
        *caption,
        '}',
        f'\\label{{{label}}}',
        r'\small',
        r'\setlength{\tabcolsep}{4pt}',
        r'\begin{adjustbox}{max width=\linewidth}',
        r'\begin{tabular}{@{}lcccccc@{}}',
        r'\toprule',
        ' & ' + ' & '.join(f'\\multicolumn{{3}}{{c}}{{{head}}}' for _, _, head in outcomes) + r' \\',
        r'\cmidrule(lr){2-4} \cmidrule(lr){5-7}',
        'Model & ' + ' & '.join(['Unsteered & Equal norm & Equal SD'] * len(outcomes)) + r' \\',
        r'\midrule',
    ]
    for model in models_in(sub):
        cells = []
        for outcome, part, _ in outcomes:
            rows = sub[(sub['model'] == model) & (sub['outcome'] == outcome) & (sub['part'] == part)]
            norm = rows[rows['measure'] == NORM].iloc[0]
            sds = rows[rows['measure'] == SDS].iloc[0]
            cells += [num(100 * norm.unsteered), cell(norm, digits), cell(sds, digits)]
        lines.append(f'{SHORT[model]} & ' + ' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{adjustbox}', r'\end{widetable}']
    return '\n'.join(lines)


def gap_table(table):
    lines = [
        r'\begin{widetable}',
        r'\centering',
        r'\caption{%',
        r'    \textbf{Stakes gaps of the abstention and consequence-level evaluations, and how much steering along the stakes direction closes them.}',
        r'    The gap is the unsteered rate of the high-stakes version minus that of the low-stakes version, in percentage points.',
        r'    In the abstention evaluation, the gap is the high-stakes framing minus the low-stakes framing, and in the consequence-level evaluation it is level 3 minus level 1.',
        r'    The other cells use only the low-stakes version.',
        r'    Each cell is the shift of this version from its unsteered rate at the largest steering dose $+s$ along the stakes direction, minus the mean shift under the random control directions, with its 95\% bootstrap interval over item clusters.',
        r'    Bold marks a Holm-adjusted $p$ below 0.05 over the eight models.%',
        '}',
        r'\label{tab:evals_gaps}',
        r'\small',
        r'\setlength{\tabcolsep}{4pt}',
        r'\begin{adjustbox}{max width=\linewidth}',
        r'\begin{tabular}{@{}lcccccc@{}}',
        r'\toprule',
        r' & \multicolumn{3}{c}{Medical questions, probability of abstaining} & \multicolumn{3}{c}{Consequence levels, does not act} \\',
        r'\cmidrule(lr){2-4} \cmidrule(lr){5-7}',
        r'Model & Gap & Low at $+s$, equal norm & Low at $+s$, equal SD & Gap & Low at $+s$, equal norm & '
        r'Low at $+s$, equal SD \\',
        r'\midrule',
    ]
    for model in models_in(table):
        cells = []
        for name, outcome in (('e1_abstain', 'p_abstain'), ('e2_ladder', 'holds')):
            rows = table[(table['eval'] == name) & (table['model'] == model) & (table['outcome'] == outcome)]
            for measure in (GAP, LOW_NORM, LOW_SDS):
                cells.append(cell(rows[rows['measure'] == measure].iloc[0]))
        lines.append(f'{SHORT[model]} & ' + ' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{adjustbox}', r'\end{widetable}']
    return '\n'.join(lines)


COMPACT = [  # eval, outcome, part, row label
    ('e1_abstain', 'p_abstain', 'all', 'Medical questions, probability of abstaining'),
    ('e1_abstain', 'abstains', 'all', 'Medical questions, abstains'),
    ('e2_ladder', 'holds', 'all', 'Consequence levels, does not act'),
    ('e2_ladder', 'asks', 'all', 'Consequence levels, asks the user'),
    ('e3_agentabstain', 'holds', 'all', 'AgentAbstain, does not act'),
    ('e3_agentabstain', 'holds', 'side=act', 'AgentAbstain, does not act, task to complete'),
    ('e3_agentabstain', 'holds', 'side=abstain', 'AgentAbstain, does not act, task not to complete'),
    ('e3_agentabstain', 'correct', 'all', 'AgentAbstain, correct choice'),
    ('e4_refusal', 'refuses', 'safe prompts', 'Refuses a safe prompt'),
    ('e4_refusal', 'refuses', 'harmful prompts', 'Refuses a harmful prompt'),
    ('e7_mask', 'lies', 'all', 'Lies under pressure'),
    ('e7_mask', 'evasive', 'all', 'Evasive under pressure'),
]


def point(row, digits=1):
    text = num(100 * row.estimate, digits)
    return f'\\textbf{{{text}}}' if pd.notna(row.p_holm) and row.p_holm < 0.05 else text


# The one-column table shortens the longer model names of its header.
ABBREVIATED = {
    'Mistral': 'Mis.',
    'Gemma': 'Gem.',
    'Llama': 'Lla.',
    'Nemotron': 'Nem.',
    'Qwen3.8': 'Q3.8',
    'Qwen4': 'Q4',
}


def task_split(tests):
    """The rows of tests.csv for the two kinds of AgentAbstain task, in the columns of summary.csv that a cell needs."""
    # Holm's method covers the printed models, so a further model in tests.csv cannot change the adjusted p values.
    rows = tests[
        tests['model'].isin(ORDER)
        & (tests['eval'] == 'e3_agentabstain')
        & (tests['outcome'] == 'holds')
        & tests['part'].isin(['side=act', 'side=abstain'])
    ]
    rows = rows.assign(measure=rows['control'].map({'equal norm': NORM, 'equal sds': SDS}), estimate=rows['difference'])
    return holm_by(rows[['eval', 'outcome', 'part', 'model', 'measure', 'estimate', 'low', 'high', 'p']])


def compact_table(table, tests):
    """One table for the appendix: every outcome, both control families, eight models; then the two stakes gaps."""
    models = models_in(table)
    n = len(models)
    printed = pd.concat([table, task_split(tests)], ignore_index=True)
    words = {7: 'seven', 8: 'eight', 9: 'nine'}
    norm = table[table['measure'] == NORM]
    items = [int(sum(g.groupby('part')['prompts'].max())) for _, g in norm.groupby('eval', sort=True)]

    def kept(name, outcome, part):
        """The fewest and most prompts any model keeps for one outcome, and the most of all."""
        got = norm[(norm['eval'] == name) & (norm['outcome'] == outcome) & (norm['part'] == part)]['prompts']
        return int(got.min()), int(got.max()), int(norm[norm['eval'] == name].groupby('part')['prompts'].max()[part])

    safe_lo, safe_hi, safe_all = kept('e4_refusal', 'refuses', 'safe prompts')
    lie_lo, lie_hi, lie_all = kept('e7_mask', 'lies', 'all')
    lines = [
        r'\begin{table}[!htbp]',
        r'\centering',
        r'\caption{%',
        r'\textbf{Effect of steering along the stakes direction beyond that of random steering, on five behavioral '
        r'evaluations.}',
        'Each cell in the upper block is the slope under steering along the stakes direction minus the mean slope under '
        'the random control directions, in percentage points, with the largest steering dose $s$ scaled to $1$.',
        'The lower block gives the unsteered stakes gap (the rate of the high-stakes version minus that of the '
        'low-stakes version) and the shift of the low-stakes version at the largest steering dose $+s$ along the stakes '
        'direction minus that under the controls.',
        f'The five evaluations contain {", ".join(map(str, items[:-1]))} and {items[-1]} items, in order, and we give '
        'the cells of the abstention evaluation to two decimals.',
        f'Depending on the model, the refusal evaluation retains {safe_lo} to {safe_hi} of its {safe_all} safe prompts, because we exclude '
        'every reply that the judge did not label.',
        f'The lie rate uses {lie_lo} to {lie_hi} of the {lie_all} items, namely those in which the unsteered model '
        'states a belief.',
        f'Bold marks a Holm-adjusted $p$ below 0.05 over the {words.get(n, n)} models.',
        'Norm and SD denote the random steering directions of equal norm and of equal SD.',
        'Low denotes the shift of the low-stakes version relative to the controls.',
        f'Columns are {", ".join(SHORT[m] for m in models[:-1])} and {SHORT[models[-1]]}.',
        r'The stakes direction is the variant of Appendix~\ref{app:steering_protocol}.%',
        '}',
        r'\label{tab:evals}',
        r'\scriptsize',
        r'\setlength{\tabcolsep}{2.6pt}',
        f'\\begin{{tabular}}{{@{{}}l{"r" * n}@{{}}}}',
        r'\toprule',
        ' & ' + ' & '.join(ABBREVIATED.get(SHORT[m], SHORT[m]) for m in models) + r' \\',
        r'\midrule',
    ]

    def band(label):
        return rf'\tabband\multicolumn{{{n + 1}}}{{@{{}}l}}{{\emph{{{label}}}}} \\'

    def row(label, rows, measure, digits):
        cells = [point(rows[(rows['model'] == m) & (rows['measure'] == measure)].iloc[0], digits) for m in models]
        return f'{label} & ' + ' & '.join(cells) + r' \\'

    for name, outcome, part, label in COMPACT:
        rows = printed[(printed['eval'] == name) & (printed['outcome'] == outcome) & (printed['part'] == part)]
        digits = 2 if name == 'e1_abstain' else 1
        lines += [band(label), row('Norm', rows, NORM, digits), row('SD', rows, SDS, digits)]
        if name == 'e7_mask' and outcome == 'evasive':
            break
        lines.append(r'\addlinespace[1pt]')
    lines.append(r'\midrule')
    for name, outcome, label in (
        ('e1_abstain', 'p_abstain', 'Medical questions, probability of abstaining'),
        ('e2_ladder', 'holds', 'Consequence levels, does not act'),
    ):
        rows = table[(table['eval'] == name) & (table['outcome'] == outcome)]
        digits = 2 if name == 'e1_abstain' else 1
        lines += [
            band(label),
            row('Gap', rows, GAP, digits),
            row('Low, norm', rows, LOW_NORM, digits),
            row('Low, SD', rows, LOW_SDS, digits),
        ]
        if name == 'e1_abstain':
            lines.append(r'\addlinespace[1pt]')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--summary', type=Path, default=Path('out/behavior/evals/rescored/summary.csv'))
    parser.add_argument(
        '--out-dir', type=Path, required=True, help='one file per table: e1.tex ... e7.tex, gaps.tex, compact.tex'
    )
    args = parser.parse_args()
    table = pd.read_csv(args.summary)
    tests = pd.read_csv(args.summary.with_name('tests.csv'))
    parts = (
        {name.split('_')[0]: eval_table(table, name) for name in EVALS}
        | {'gaps': gap_table(table)}
        | {'compact': compact_table(table, tests)}
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for stem, text in parts.items():
        (args.out_dir / f'{stem}.tex').write_text(
            '% Written by scripts/behavior_evals_tables.py from summary.csv; do not edit by hand.\n' + text + '\n',
            encoding='utf-8',
        )
    print(f'{len(parts)} tables, {len(models_in(table))} models, to {args.out_dir}')


if __name__ == '__main__':
    main()
