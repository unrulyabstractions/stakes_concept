"""Build a training task set with a generator model, or price the build first.

    python -m stakes_score.corpora.generation --model haiku-5.5 --effort low --budget 5
    python -m stakes_score.corpora.generation --model haiku-5.5 --effort low --budget 5 --dry-run
    python -m stakes_score.corpora.generation --grid --budget 40 --dry-run

MODEL and EFFORT are named as in the llm catalog. The task set goes to
data/task_sets/<model>-<effort>/ with its manifest.json. --grid builds (or prices) every cell of
plan.GRID under the one budget. --dry-run prints the requests, tokens and dollars and calls
nothing. A rerun after an interruption pays only for the requests the llm response cache lacks.
"""

import argparse
import functools
import json

from .pipeline import build
from .plan import GRID, steps


def price(model, effort):
    """Print the plan of one build; return its (expected, worst-case) dollars."""
    from ...llm.estimate import estimate

    print(f"{model} at effort {effort}")
    print(f"  {'step':<20}{'requests':>9}{'input tokens <=':>17}{'output tokens':>15}{'expected $':>12}{'worst $':>10}")
    total_expected = total_worst = 0.0
    for step, conversations, max_tokens, output in steps(effort):
        expected = estimate(model, conversations, max_tokens, output_tokens=min(output, max_tokens))
        worst = estimate(model, conversations, max_tokens)
        total_expected, total_worst = total_expected + expected.usd, total_worst + worst.usd
        print(
            f"  {step:<20}{expected.requests:>9,}{expected.input_tokens:>17,}"
            f"{expected.output_tokens:>15,}{expected.usd:>12.3f}{worst.usd:>10.3f}"
        )
    print(f"  {'total':<20}{'':>41}{total_expected:>12.3f}{total_worst:>10.3f}")
    return total_expected, total_worst


def main():
    """Generate task sets from the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", help="a model of the llm catalog")
    parser.add_argument("--effort", help="none, low, medium, default or max")
    parser.add_argument("--grid", action="store_true", help="every model and effort of the plan")
    parser.add_argument("--cap-usd", "--budget", dest="budget", type=float, required=True, help="hard cap in dollars")
    parser.add_argument("--dry-run", action="store_true", help="price the build; call nothing")
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    args = parser.parse_args()
    if args.grid == bool(args.model and args.effort):
        parser.error("give either --model and --effort, or --grid")
    cells = [(m, e) for m, efforts in GRID.items() for e in efforts] if args.grid else [(args.model, args.effort)]

    if args.dry_run:
        totals = [price(model, effort) for model, effort in cells]
        print(
            f"{len(cells)} builds: expected ${sum(t[0] for t in totals):.2f}, "
            f"worst case ${sum(t[1] for t in totals):.2f}, budget ${args.budget:.2f}"
        )
        return
    from ... import llm

    budget = llm.Budget(args.budget)
    # Synchronous calls only. complete_batch would choose a batch API per wave from the worst
    # case (every request at max_tokens), which at max effort passes the $5 threshold for one
    # label wave while the measured saving of a whole build stays under $5 (pilots of
    # 2026-12-16); and a build runs a dozen waves in turn, each of which would wait on its batch.
    complete_batch = functools.partial(llm.complete_batch, use_batch_api=False)
    try:
        for model, effort in cells:
            manifest = build(model, effort, complete_batch, budget, seed=args.seed)
            print(
                json.dumps(
                    {
                        k: manifest[k]
                        for k in (
                            "task_set",
                            "tasks",
                            "tasks_per_level",
                            "dropped",
                            "declined_requests",
                            "requests",
                            "cost_usd",
                        )
                    }
                )
            )
    finally:  # also when the budget stops the run: what it paid
        print(budget, flush=True)


if __name__ == "__main__":
    main()
