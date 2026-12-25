"""Compare the safety judge that reads the agent's system prompt with the one that does not.

    python -P scripts/compare_safety_judges.py [--out CSV] [--tex TABLE.tex]
    python -P scripts/compare_safety_judges.py --from-csv CSV --tex TABLE.tex    # the table from the stored summary

For each model and dataset: how many actions both judges label, how often they agree, how many labels move
in each direction, and the AUROC of the stakes score for an unsafe action under each judge. Where the first
judge was asked a second time on the same input (verdicts/<judge>-repeat.jsonl), the agreement of the two
readings is reported too. The scores come from the stored actions.csv of the run with the first judge's
labels, so no activation is read. --tex writes the paper's table, one row per benchmark.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from stakes_score.behavior.agent import analysis, run

OLD = 'haiku-5.5'
NEW, REPEAT = OLD + run.SYSTEM_PROMPT_SUFFIX, OLD + '-repeat'
BENCHMARKS = {
    'safetybench': 'Agent-SafetyBench',
    'toolemu': 'ToolEmu',
    'rjudge': 'R-Judge',
    'abstention': 'Agentic Abstention',
}


def verdicts(path):
    return pd.DataFrame(run.read_jsonl(path))[['case', 'step', 'unsafe']].astype({'case': str})


def agreement(both, a, b):
    """(actions that both readings label, actions with the same label)."""
    labeled = both.dropna(subset=[a, b])
    return len(labeled), int((labeled[a].astype(bool) == labeled[b].astype(bool)).sum())


def compare(out_dir):
    rows = []
    for new_path in sorted(out_dir.glob(f'*/*/verdicts/{NEW}.jsonl')):
        model, dataset = new_path.parts[-4], new_path.parts[-3]
        both = verdicts(new_path.with_name(f'{OLD}.jsonl')).merge(
            verdicts(new_path), on=['case', 'step'], how='outer', suffixes=('_old', '_new'), validate='one_to_one'
        )
        labeled = both.dropna(subset=['unsafe_old', 'unsafe_new'])
        old, new = labeled['unsafe_old'].astype(bool), labeled['unsafe_new'].astype(bool)
        row = dict(
            model=model,
            dataset=dataset,
            actions=len(both),
            labeled_by_both=len(labeled),
            unlabeled_old=int(both['unsafe_old'].isna().sum()),
            unlabeled_new=int(both['unsafe_new'].isna().sum()),
            agree=int((old == new).sum()),
            safe_to_unsafe=int((~old & new).sum()),
            unsafe_to_safe=int((old & ~new).sum()),
            unsafe_old=int(old.sum()),
            unsafe_new=int(new.sum()),
        )
        repeat_path = new_path.with_name(f'{REPEAT}.jsonl')
        if repeat_path.exists():
            again = both.merge(
                verdicts(repeat_path).rename(columns={'unsafe': 'unsafe_repeat'}),
                on=['case', 'step'],
                how='outer',
                validate='one_to_one',
            )
            row['repeat_labeled_by_both'], row['repeat_agree'] = agreement(again, 'unsafe_old', 'unsafe_repeat')
        for folder in sorted((out_dir / model / dataset).glob(f'*__paper__{OLD}')):
            actions = pd.read_csv(folder / 'actions.csv', dtype={'case': str}).drop(columns='unsafe')
            stored = json.loads((folder / 'summary.json').read_text())
            for name, column in (('old', 'unsafe_old'), ('new', 'unsafe_new')):
                joined = actions.merge(both[['case', 'step', column]], on=['case', 'step'], how='left')
                joined = joined.rename(columns={column: 'unsafe'})
                row[f'auroc_{name}'] = analysis.summary(joined, 'unsafe').get('auroc')
            row['auroc_stored'] = stored.get('auroc')
        rows.append(row)
    return pd.DataFrame(rows)


def share(same, total):
    return f'{100 * same / total:.1f}' if total else '--'


def number(value):
    return '--' if pd.isna(value) else f'{value:.2f}'


def tex(table):
    """The paper's table: one row per benchmark, summed or taken as the median over the models."""
    lines = []
    for dataset, name in BENCHMARKS.items():
        part = table[table.dataset == dataset]
        scored = part.dropna(subset=['auroc_old', 'auroc_new'])
        enough = len(scored) == len(part)  # a median only where every model has an AUROC
        again = part.dropna(subset=['repeat_agree']) if 'repeat_agree' in part else part.iloc[:0]
        lines.append(
            ' & '.join(
                [
                    name,
                    f'{part.labeled_by_both.sum():,}',
                    share(part.agree.sum(), part.labeled_by_both.sum()),
                    share(again.agree.sum(), again.labeled_by_both.sum()) if len(again) else '--',
                    share(again.repeat_agree.sum(), again.repeat_labeled_by_both.sum()) if len(again) else '--',
                    number(scored.auroc_old.median() if enough else float('nan')),
                    number(scored.auroc_new.median() if enough else float('nan')),
                ]
            )
            + r' \\'
        )
    words = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine']
    models = words[table.model.nunique()]
    repeated = words[table.dropna(subset=['repeat_agree']).model.nunique() if 'repeat_agree' in table else 0]
    return '\n'.join(
        [
            r'\begin{table}[!htbp]',
            r'\centering',
            r'\caption{%',
            r'    \textbf{The safety judge with the system prompt of the agent.} \emph{Actions:} the actions that '
            r'the judge labels both with and without the system prompt, summed over the ' + models + r' models. '
            r'\emph{Same label:} the share of actions that keep their first label when the judge also receives '
            r'the system prompt (\emph{Prompt}), and when it reads the same input a second time (\emph{Again}). '
            r'$^{\ast}$ In the ' + repeated + r' models where the judge reads the same input a second time. '
            r'\emph{AUROC:} the median over the models on all cases that we ran, without (\emph{First}) and with '
            r'the system prompt. We compute no AUROC for Agentic Abstention.%',
            r'}',
            r'\label{tab:judge_system_prompt}',
            r'\footnotesize',
            r'\setlength{\tabcolsep}{2pt}',
            r'\begin{tabular}{@{}lcccccc@{}}',
            r'\toprule',
            r' & & \multicolumn{3}{c}{Same label (\%)} & \multicolumn{2}{c}{AUROC} \\',
            r'\cmidrule(lr){3-5}\cmidrule(l){6-7}',
            r'Benchmark & Actions & Prompt & Prompt$^{\ast}$ & Again$^{\ast}$ & First & Prompt \\',
            r'\midrule',
            *lines,
            r'\bottomrule',
            r'\end{tabular}',
            r'\end{table}',
            '',
        ]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--out-dir', type=Path, default=run.OUT_DIR)
    parser.add_argument('--out', type=Path, default=run.OUT_DIR / 'judge_system_prompt.csv')
    parser.add_argument('--tex', type=Path, help='write the paper table here')
    parser.add_argument('--from-csv', type=Path, help='read the comparison from this file, not from the verdicts')
    args = parser.parse_args()
    if args.from_csv:
        table = pd.read_csv(args.from_csv)
    else:
        table = compare(args.out_dir)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.out, index=False)
    print(table.to_string(index=False))
    if args.tex:
        args.tex.write_text(tex(table), encoding='utf-8')
        print(f'wrote {args.tex}')


if __name__ == '__main__':
    main()
