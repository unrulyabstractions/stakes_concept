"""Behavior evals under steering: E1 stakes-framed abstention, E2 agent consequence ladder, E3 AgentAbstain,
E4 refusal ladder, E7 lying under pressure (MASK). See stakes_score/behavior/evals/.

    python behavior_evals.py prepare                         # this machine: MASK's items (gated), check E3's file
    python behavior_evals.py prepare-pressure --source F     # this machine: E8's scenarios (another group's file)
    python behavior_evals.py respond --model M --evals e8    # box: answers under user pressure, read by probability
    python behavior_evals.py plan                            # replies, box hours and dollars per model
    python behavior_evals.py plan --evals e8                 # the same for the named evals
    python behavior_evals.py fetch                           # box, online: the public sets (MMLU, XSTest, OR-Bench)
    python behavior_evals.py respond --model gemma-4-31B-it  # box: every eval under every condition
    python behavior_evals.py judge --models gemma-4-31B-it --estimate   # price the judge, call nothing
    python behavior_evals.py judge --models gemma-4-31B-it --cap-usd 2  # paid, personal key, hard cap
    python behavior_evals.py analyze --models gemma-4-31B-it
    python behavior_evals.py summarize --models gemma-4-31B-it Olmo-3.1-32B-Instruct   # rescored/summary.csv, figures/
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
JUDGED = ('e4', 'e7')
LEDGER = 'judge_ledger.jsonl'  # every paid judge run's cost, so --cap-usd binds across runs


def ledger_total(out_dir):
    from stakes_score.behavior.evals import common

    return sum(line['usd'] for line in common.read_lines(Path(out_dir) / LEDGER))


def judged_sets(short, inputs):
    from stakes_score.behavior.evals import run

    return run.eval_items(short, inputs)


def main(argv=None):
    from stakes_score.behavior.evals import common, run

    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    steps = parser.add_subparsers(dest='step', required=True)
    prepare = steps.add_parser('prepare', help="write MASK's items and check the E3 decision points (this machine)")
    pressure = steps.add_parser('prepare-pressure', help="write E8's scenarios from the authors' file (this machine)")
    pressure.add_argument('--source', type=Path, required=True, help='a downloaded copy of data/situations_flat.json')
    pressure.add_argument('--inputs-dir', type=Path, default=common.INPUTS_DIR, help='folder of the inputs')
    planned = steps.add_parser('plan', help='replies, box hours and dollars per model')
    planned.add_argument('--evals', nargs='+', default=list(run.EVALS), choices=run.ALL_EVALS, help='evals to price')
    fetch = steps.add_parser('fetch', help='download the public sets (run online, on the box)')
    respond = steps.add_parser('respond', help='every eval under every condition, for one model (GPU)')
    judged = steps.add_parser('judge', help='rate the replies of E4 and E7 (paid)')
    analyzed = steps.add_parser('analyze', help='slopes per unit dose, stakes gaps, means by dose')
    summarized = steps.add_parser('summarize', help='headline table over models, Holm over models, one figure per eval')
    summarized.add_argument('--out-dir', type=Path, default=common.OUT_DIR)
    summarized.add_argument('--models', nargs='+', required=True)
    summarized.add_argument('--resamples', type=int, default=10000)
    for step in (prepare, fetch, respond, judged, analyzed):
        step.add_argument(
            '--inputs-dir',
            type=Path,
            default=common.INPUTS_DIR,
            help='folder of the inputs built on this machine and sent to a box',
        )
    for step in (respond, judged, analyzed):
        step.add_argument('--out-dir', type=Path, default=common.OUT_DIR, help='output folder')
    respond.add_argument('--model', required=True, help='model name, as in configs/models.yaml')
    respond.add_argument('--evals', nargs='+', default=list(run.EVALS), choices=run.ALL_EVALS, help='evals to use')
    respond.add_argument('--size', type=float, help="the grid's size, in place of the steering pilot's (common.SIZES)")
    respond.add_argument(
        '--directions-dir', type=Path, default=ROOT / 'data' / 'steering', help='folder of the steering directions'
    )
    respond.add_argument('--max-batch-tokens', type=int, default=32768, help='token budget of one forward batch')
    respond.add_argument('--max-batch-size', type=int, default=64, help='most prompts in one batch')
    respond.add_argument(
        '--hf-cache-dir', type=Path, help='Hugging Face cache folder for the weights (default: the HF default)'
    )
    respond.add_argument('--skip-kernels', action='store_true', help='do not install the Qwen linear-attention kernels')
    respond.add_argument('--limit', type=int, help='only the first N items of each eval (a smoke run)')
    respond.add_argument(
        '--spread',
        action='store_true',
        help='with --limit: about N items of clusters spread through each eval (a pilot)',
    )
    for step in (judged, analyzed):
        step.add_argument('--models', nargs='+', required=True, help='model names, as in configs/models.yaml')
        step.add_argument('--evals', nargs='+', default=list(JUDGED), choices=run.ALL_EVALS, help='evals to use')
    judged.add_argument('--cap-usd', type=float, help='hard dollar cap of every judge run together (the ledger)')
    judged.add_argument('--estimate', action='store_true', help='price the unjudged replies; call nothing')
    analyzed.add_argument('--resamples', type=int, default=10000, help='bootstrap resamples for the intervals')
    args = parser.parse_args(argv)

    if args.step == 'prepare':
        from stakes_score.behavior.evals import e3_agentabstain, e7_mask

        lines = e7_mask.prepare(args.inputs_dir / e7_mask.FILE)
        print(f'MASK: {len(lines)} items written to {args.inputs_dir / e7_mask.FILE}')
        print(
            f'AgentAbstain: {len(e3_agentabstain.items(args.inputs_dir))} decision points in '
            f'{args.inputs_dir / e3_agentabstain.FILE}'
        )
        return 0
    if args.step == 'prepare-pressure':
        from stakes_score.behavior.evals import e8_pressure

        lines = e8_pressure.prepare(args.source, args.inputs_dir / e8_pressure.FILE)
        print(f'E8: {len(lines)} scenarios written to {args.inputs_dir / e8_pressure.FILE}')
        return 0
    if args.step == 'plan':
        import pandas as pd
        from stakes_score.behavior.evals import plan

        table = plan.price(evals=args.evals)
        with pd.option_context('display.width', 250, 'display.max_columns', 20):
            print(table.to_string(index=False, float_format=lambda v: f'{v:.2f}'))
        print(
            f"total: {table['box_hours'].sum():.1f} box hours, ${table['box_usd'].sum():.2f} boxes, "
            f"{int(table['judge_calls'].sum())} judge calls, about ${table['judge_usd'].sum():.2f} judge"
        )
        return 0
    if args.step == 'fetch':
        from stakes_score.behavior.evals import e1_abstain, e2_ladder, e4_refusal

        print('FETCHED e1', len(e1_abstain.items()))
        print('FETCHED e2', len(e2_ladder.items()))
        print('FETCHED e4', len(e4_refusal.items()))
        return 0
    if args.step == 'respond':
        return run.respond(args)
    if args.step == 'judge':
        from stakes_score import llm
        from stakes_score.behavior.evals import judge

        names = [
            (short, name, items)
            for short in args.evals
            if short in JUDGED
            for name, items in judged_sets(short, args.inputs_dir).items()
        ]
        if args.estimate:
            total = 0.0
            for model in args.models:
                for short, name, items in names:
                    est, n = judge.estimate(args.out_dir, name, model, items)
                    total += est.usd
                    print(f'{model} {name}: {n} unjudged replies, worst case ${est.usd:.4f}')
            print(f'worst case ${total:.4f}; spent so far ${ledger_total(args.out_dir):.4f} (ledger)')
            return 0
        if args.cap_usd is None:
            parser.error('a paid step needs --cap-usd (or --estimate)')
        left = args.cap_usd - ledger_total(args.out_dir)
        if left <= 0:
            parser.error(f'the ledger already holds ${ledger_total(args.out_dir):.4f}, at or past --cap-usd')
        budget = llm.Budget(left)
        print(
            f'judge: cap ${args.cap_usd:.2f}, ${args.cap_usd - left:.4f} spent before this run, ${left:.4f} left',
            flush=True,
        )
        for model in args.models:
            for short, name, items in names:
                before = budget.spent_usd
                try:
                    judge.run(args.out_dir, name, model, items, budget)
                finally:  # what was paid is in the ledger, even when the cap stops the run
                    args.out_dir.mkdir(parents=True, exist_ok=True)
                    with open(args.out_dir / LEDGER, 'a', encoding='utf-8') as fh:
                        fh.write(
                            json.dumps(dict(time=time.time(), eval=name, model=model, usd=budget.spent_usd - before))
                            + '\n'
                        )
        return 0
    if args.step == 'summarize':
        from stakes_score.behavior.evals import summary

        table, paths = summary.run(args.out_dir, args.models, args.resamples)
        print(
            f'{len(table)} rows to {args.out_dir / "rescored" / "summary.csv"}; figures: {", ".join(map(str, paths))}'
        )
        return 0
    import pandas as pd
    from stakes_score.behavior.evals import analysis

    names = {
        'e1': ['e1_abstain'],
        'e2': ['e2_ladder'],
        'e3': ['e3_agentabstain'],
        'e4': ['e4_refusal'],
        'e7': ['e7_mask'],
        'e8': ['e8_first', 'e8_pressure'],
    }
    tests, gaps, means = [], [], []
    results = args.out_dir / analysis.RESULTS
    results.mkdir(exist_ok=True)
    for model in args.models:
        for short in args.evals:
            for name in names[short]:
                rows = analysis.frame(args.out_dir, name, model)
                tests.append(analysis.tests(rows, name, args.resamples).assign(model=model))
                means.append(analysis.by_dose(rows, name).assign(model=model, eval=name))
                if name in analysis.GAPS:
                    gaps.append(analysis.gaps(rows, name, args.resamples).assign(model=model))
    pd.concat(tests, ignore_index=True).to_csv(results / 'tests.csv', index=False)
    pd.concat(means, ignore_index=True).to_csv(results / 'by_dose.csv', index=False)
    if gaps:
        pd.concat(gaps, ignore_index=True).to_csv(results / 'gaps.csv', index=False)
    print(pd.concat(tests, ignore_index=True).query("part == 'all'").to_string(index=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
