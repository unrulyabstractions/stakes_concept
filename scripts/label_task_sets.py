"""Label every task set with every judge, then write the agreement table.

Every judge labels every task set: the shipped one and each under data/task_sets/. A judge is a
model (as llm names it) at an effort level: 'min' (none, or low where none is not offered) and
'default'. Label sets go to data/labels/<task set>__<judge id>.csv (tasks a judge declined to
label go to <task set>__<judge id>.declined.csv); replies stay in the llm
response cache, so a rerun pays only for missing replies. The agreement with the shipped Opus
labels goes to out/labels/: agreement.csv (one row per task set and judge), agreement_kappa.csv
(judges by task sets) and confusion.csv.

--dry-run prices the labeling and calls nothing. It counts the sets of --task-sets, or without them every
set on disk and every task set of the generator's grid (generation.plan.GRID) as built, with the shipped set's tasks standing in for a set not
built yet. Expected output tokens are the reply plus the generator plan's assumed reasoning
tokens for the effort; the worst case charges every request its max_tokens.

    python scripts/label_task_sets.py --dry-run
    python scripts/label_task_sets.py --budget-usd 20
    python scripts/label_task_sets.py --models haiku-5.5 --efforts min --task-sets opus-5.5 ...
    python scripts/label_task_sets.py --agreement-only
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stakes_score.corpora.labeling import agreement, label_sets  # noqa: E402
from stakes_score.corpora.labeling.label import MAX_TOKENS, label, messages  # noqa: E402
from stakes_score.corpora.training.task_set import load_tasks, task_set_dir  # noqa: E402

JUDGES = ("haiku-5.5", "deepseek-v4.1-flash", "hy4-flash", "gpt-6-luna")
OUT = ROOT / "out" / "labels"


def price(models, efforts, task_sets=None):
    """Print the requests, tokens and dollars of labeling `task_sets` with every judge; without them, of every set
    on disk or in the generator's grid."""
    from stakes_score.corpora.generation.plan import GRID, LABEL_REPLY_TOKENS, REASONING_TOKENS
    from stakes_score.llm import estimate

    planned = [label_sets.judge_id(m, e) for m, levels in GRID.items() for e in levels]
    names = list(dict.fromkeys(task_sets or [*label_sets.task_set_names(), *planned]))
    shipped = load_tasks(task_set_dir(label_sets.SHIPPED) / "tasks.csv")
    conversations = []
    for name in names:
        folder = task_set_dir(name)
        tasks = load_tasks(folder / "tasks.csv") if folder.exists() else shipped
        conversations += [messages(task) for task in tasks]
    print(f"{len(names)} task sets, {len(conversations):,} tasks: {', '.join(names)}")
    total_expected = total_worst = 0.0
    for model in models:
        for effort in efforts:
            lowest = GRID[model][0] if model in GRID else "none"
            reasoning = REASONING_TOKENS[lowest if effort == "min" else effort]
            expected = estimate(model, conversations, MAX_TOKENS, output_tokens=LABEL_REPLY_TOKENS + reasoning)
            worst = estimate(model, conversations, MAX_TOKENS)
            total_expected, total_worst = total_expected + expected.usd, total_worst + worst.usd
            print(f"{label_sets.judge_id(model, effort):<28}{expected}  worst ${worst.usd:.2f}")
    print(f"total: expected ${total_expected:.2f}, worst case ${total_worst:.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", default=JUDGES, help="judge models that label the tasks")
    parser.add_argument("--efforts", nargs="+", default=("min", "default"), help="reasoning efforts to label with")
    parser.add_argument(
        "--task-sets", nargs="+", default=None, help="default: the shipped task set and every one under data/task_sets/"
    )
    parser.add_argument(
        "--cap-usd", "--budget-usd", dest="budget_usd", type=float, help="hard cap on the spend of this run"
    )
    parser.add_argument("--agreement-only", action="store_true", help="no labeling")
    parser.add_argument("--dry-run", action="store_true", help="price the labeling; call nothing")
    args = parser.parse_args()
    task_sets = args.task_sets or label_sets.task_set_names()
    if args.dry_run:
        return price(args.models, args.efforts, args.task_sets)

    if not args.agreement_only:
        if args.budget_usd is None:
            parser.error("--cap-usd is required to label")
        from stakes_score import llm

        budget = llm.Budget(args.budget_usd)
        for model in args.models:
            for effort in args.efforts:
                for task_set in task_sets:
                    label(task_set, model, effort, budget=budget)
        print(budget, flush=True)

    judges = sorted(
        {label_sets.REFERENCE_JUDGE}
        | {
            path.stem.split("__", 1)[1]
            for path in label_sets.LABELS.glob("*__*.csv")
            if not path.name.endswith(".declined.csv")
        }
    )
    rows, confusion = agreement.table(task_sets, judges)
    OUT.mkdir(parents=True, exist_ok=True)
    rows.to_csv(OUT / "agreement.csv", index=False)
    confusion.to_csv(OUT / "confusion.csv", index=False)
    kappa = rows.pivot(index="judge", columns="task_set", values="kappa")
    kappa.to_csv(OUT / "agreement_kappa.csv")
    print(kappa.round(3).to_string())


if __name__ == "__main__":
    main()
