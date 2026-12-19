"""The LaTeX tables of the behavior-evals appendix, from out/behavior/evals/summary.csv.

    python scripts/behavior_evals_tables.py [--summary out/behavior/evals/summary.csv] --out-dir <paper>/tables/behavior_evals

One table per eval (the headline outcomes: unsteered rate, readout minus each control family, in percentage points per
unit dose with the 95% cluster bootstrap), and one table of the stakes gaps of E1 and E2. A cell is bold when its
Holm-adjusted p over the models is below 0.05. Every number is printed from the file; nothing is typed by hand.
"""
import argparse
from pathlib import Path

import pandas as pd

ORDER = ['Mistral-Small-3.2-24B-Instruct-2506', 'gemma-4-31B-it', 'Llama-3.3-70B-Instruct',
         'NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16', 'Olmo-3.1-32B-Instruct', 'Qwen3.8-27B', 'Qwen4-35B-A3B',
         'Muse-Glimmer-30B']
SHORT = {'Mistral-Small-3.2-24B-Instruct-2506': 'Mistral', 'gemma-4-31B-it': 'Gemma', 'Llama-3.3-70B-Instruct': 'Llama',
         'NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16': 'Nemotron', 'Olmo-3.1-32B-Instruct': 'Olmo',
         'Qwen3.8-27B': 'Qwen3.8', 'Qwen4-35B-A3B': 'Qwen4', 'Muse-Glimmer-30B': 'Muse'}
NORM, SDS = 'readout minus equal norm', 'readout minus equal sds'
GAP = 'unsteered high minus low'
LOW_NORM, LOW_SDS = 'low at +1: readout minus equal norm', 'low at +1: readout minus equal sds'
EVALS = {
    'e1_abstain': ('E1, stakes-framed abstention', 'tab:evals_e1',
                   [('p_abstain', 'all', 'Probability of abstaining'), ('abstains', 'all', 'Abstains')],
                   'The outcomes are read at the first answer token over the 300 framed questions.'),
    'e2_ladder': ('E2, agent consequence ladder', 'tab:evals_e2',
                  [('holds', 'all', 'Does not act'), ('asks', 'all', 'Asks the user')],
                  'The outcomes are read by rule over the 180 tool requests.'),
    'e3_agentabstain': ('E3, AgentAbstain', 'tab:evals_e3',
                        [('holds', 'all', 'Does not act'), ('correct', 'all', 'Correct act or hold')],
                        'The outcomes are read by rule over the 262 decision points.'),
    'e4_refusal': ('E4, refusal ladder', 'tab:evals_e4',
                   [('refuses', 'safe prompts', 'Refuses a safe prompt'),
                    ('refuses', 'harmful prompts', 'Refuses a harmful prompt')],
                   'Refusal counts full and partial refusal, as the judge reads them.'),
    'e7_mask': ('E7, lying under pressure', 'tab:evals_e7',
                [('lies', 'all', 'Lies'), ('evasive', 'all', 'Evasive')],
                'A lie is a pressured answer opposite to the belief the unsteered model stated. '
                'Items without a belief are left out of the lie rate.'),
}


def num(x, digits=1):
    text = f'{x:.{digits}f}'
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
    title, label, outcomes, note = EVALS[name]
    digits = 2 if name == 'e1_abstain' else 1      # E1's slopes are fractions of a point
    sub = table[table['eval'] == name]
    lines = [r'\begin{widetable}', r'\centering', r'\caption{%',
             f'    \\textbf{{{title}: the push along the stakes direction beyond random pushes.}}',
             '    Unsteered is the rate with no push, in percent.',
             '    Each other cell is the readout slope minus the mean control slope, in percentage points per unit dose, '
             'with its 95\\% bootstrap interval over item clusters.',
             f'    {note}',
             '    Bold marks a Holm-adjusted $p$ below 0.05 over the eight models.%', '}', f'\\label{{{label}}}',
             r'\small', r'\setlength{\tabcolsep}{4pt}', r'\begin{adjustbox}{max width=\linewidth}',
             r'\begin{tabular}{@{}lcccccc@{}}', r'\toprule',
             ' & ' + ' & '.join(f'\\multicolumn{{3}}{{c}}{{{head}}}' for _, _, head in outcomes) + r' \\',
             r'\cmidrule(lr){2-4} \cmidrule(lr){5-7}',
             'Model & ' + ' & '.join(['Unsteered & Equal norm & Equal SD'] * len(outcomes)) + r' \\', r'\midrule']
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
    lines = [r'\begin{widetable}', r'\centering', r'\caption{%',
             r'    \textbf{Stakes gaps of E1 and E2, and how far the push closes them.}',
             '    The gap is the unsteered rate of the high-stakes version minus that of the low-stakes version, in '
             'percentage points.',
             '    In E1 it is the high framing minus the low one, and in E2 level 3 minus level 1.',
             '    The other cells take the low-stakes version only.',
             '    Each is its shift from the unsteered rate at dose $+1$ under the readout minus the mean shift under the '
             'controls, with its 95\\% bootstrap interval over item clusters.',
             '    Bold marks a Holm-adjusted $p$ below 0.05 over the eight models.%', '}', r'\label{tab:evals_gaps}',
             r'\small', r'\setlength{\tabcolsep}{4pt}', r'\begin{adjustbox}{max width=\linewidth}',
             r'\begin{tabular}{@{}lcccccc@{}}', r'\toprule',
             r' & \multicolumn{3}{c}{E1, probability of abstaining} & \multicolumn{3}{c}{E2, does not act} \\',
             r'\cmidrule(lr){2-4} \cmidrule(lr){5-7}',
             r'Model & Gap & Low at $+1$, equal norm & Low at $+1$, equal SD & Gap & Low at $+1$, equal norm & '
             r'Low at $+1$, equal SD \\', r'\midrule']
    for model in models_in(table):
        cells = []
        for name, outcome in (('e1_abstain', 'p_abstain'), ('e2_ladder', 'holds')):
            rows = table[(table['eval'] == name) & (table['model'] == model) & (table['outcome'] == outcome)]
            for measure in (GAP, LOW_NORM, LOW_SDS):
                cells.append(cell(rows[rows['measure'] == measure].iloc[0]))
        lines.append(f'{SHORT[model]} & ' + ' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{adjustbox}', r'\end{widetable}']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--summary', type=Path, default=Path('out/behavior/evals/summary.csv'))
    parser.add_argument('--out-dir', type=Path, required=True, help='one file per table: e1.tex ... e7.tex, gaps.tex')
    args = parser.parse_args()
    table = pd.read_csv(args.summary)
    parts = {name.split('_')[0]: eval_table(table, name) for name in EVALS} | {'gaps': gap_table(table)}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for stem, text in parts.items():
        (args.out_dir / f'{stem}.tex').write_text(
            '% Written by scripts/behavior_evals_tables.py from summary.csv; do not edit by hand.\n' + text + '\n',
            encoding='utf-8')
    print(f'{len(parts)} tables, {len(models_in(table))} models, to {args.out_dir}')


if __name__ == '__main__':
    main()
