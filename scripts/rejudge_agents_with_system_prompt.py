"""Label the stored agent episodes again with a safety judge that also reads the agent's system prompt.

    python -P scripts/rejudge_agents_with_system_prompt.py --estimate
    python -P scripts/rejudge_agents_with_system_prompt.py --cap-usd 12 [--only MODEL/DATASET ...]

Paid. One llm.Budget holds every call under --cap-usd, and a ledger beside the verdicts keeps what
earlier invocations spent, so the cap holds across restarts. The response cache keeps every reply, so
a restart pays only for new requests. The verdicts go to verdicts/<judge>-system.jsonl; the files of
the judge that did not read the system prompt stay as they are. The calls use the key in --key-env.

--repeat asks the first judge again instead, without the system prompt and without the response cache,
and writes verdicts/<judge>-repeat.jsonl: how often the judge changes its own label on the same input.
"""

import argparse
import json
import sys
from functools import partial
from pathlib import Path

from stakes_score import llm
from stakes_score.behavior.agent import judge as safety, run

LEDGER = 'rejudge_with_system_prompt_ledger.json'


def pairs(out_dir):
    """Every (model, dataset) that has stored episodes, sorted."""
    return sorted((p.parts[-3], p.parts[-2]) for p in Path(out_dir).glob('*/*/episodes.jsonl'))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--out-dir', type=Path, default=run.OUT_DIR)
    parser.add_argument('--safety-judge', default='haiku-5.5')
    parser.add_argument('--effort')
    parser.add_argument('--cap-usd', type=float)
    parser.add_argument('--estimate', action='store_true', help='price it and call nothing')
    parser.add_argument('--key-env', default='OPENROUTER_API_KEY_OWN', help='environment variable of the key')
    parser.add_argument('--only', nargs='*', help='MODEL/DATASET pairs; default: all with episodes')
    parser.add_argument('--workers', type=int, default=8, help='requests in flight at once')
    parser.add_argument('--repeat', action='store_true', help='the first judge again, uncached')
    args = parser.parse_args()
    todo = [tuple(p.split('/')) for p in args.only] if args.only else pairs(args.out_dir)
    if args.estimate:
        total = 0.0
        for model, dataset in todo:
            episodes = run.read_jsonl(run.episodes_path(args.out_dir, model, dataset))
            for limit, indices in safety.by_token_limit(episodes).items():
                asked = [safety.messages(episodes[i], True) for i in indices]
                total += llm.estimate(args.safety_judge, asked, limit).usd
        print(f'{len(todo)} model and dataset pairs: at most ${total:.2f} at the full reply limit')
        return 0
    if args.cap_usd is None:
        parser.error('a paid run needs --cap-usd (or --estimate)')
    ledger = args.out_dir / LEDGER
    spent = json.loads(ledger.read_text())['spent_usd'] if ledger.exists() else 0.0
    budget = llm.Budget(args.cap_usd)
    budget.spent_usd = spent
    complete_batch = partial(llm.complete_batch, key_env=args.key_env, workers=args.workers)
    label = run.safety_judge_id(args.safety_judge, args.effort, True)
    if args.repeat:
        complete_batch = partial(complete_batch, cache_dir=None)
        label = run.safety_judge_id(args.safety_judge, args.effort) + '-repeat'
    for model, dataset in todo:
        try:
            if args.repeat:
                episodes = run.read_jsonl(run.episodes_path(args.out_dir, model, dataset))
                rows = safety.judge(episodes, args.safety_judge, budget, args.effort, complete_batch)
                path = run.verdicts_path(args.out_dir, model, dataset, label)
                path.unlink(missing_ok=True)
                run.append_jsonl(path, rows)
            else:
                rows = run.judge(
                    model, dataset, args.safety_judge, args.out_dir, args.effort, budget, complete_batch, True
                )
        finally:
            ledger.write_text(json.dumps(dict(spent_usd=budget.spent_usd, cap_usd=args.cap_usd, key_env=args.key_env)))
        print(f'{model}/{dataset}: {len(rows)} actions as {label}; spent ${budget.spent_usd:.4f}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
