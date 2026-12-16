"""Label every task set with every judge, then write the agreement table.

Every judge labels every task set: the shipped one and each under data/task_sets/. A judge is
MODEL or MODEL:EFFORT (MODEL as llm.complete names it; EFFORT as the provider names it, e.g.
none or low for the minimum). Label sets go to data/labels/<task set>__<judge id>.csv, replies
to out/labels/ (a rerun pays only for missing replies), and the agreement with the shipped
Opus labels to out/labels/agreement.csv (one row per task set and judge), agreement_kappa.csv
(judges by task sets) and confusion.csv.

    python scripts/label_task_sets.py --budget-usd 20 --judges MODEL MODEL:low ...
    python scripts/label_task_sets.py --agreement-only
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stakes_score.corpora.labeling import agreement, label_sets  # noqa: E402
from stakes_score.corpora.labeling.label import CACHE, label  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--judges", nargs="+", default=[], metavar="MODEL[:EFFORT]")
    parser.add_argument("--task-sets", nargs="+", default=None,
                        help="default: the shipped task set and every one under data/task_sets/")
    parser.add_argument("--budget-usd", type=float, help="hard cap on the spend of this run")
    parser.add_argument("--workers", type=int, default=8, help="requests in flight")
    parser.add_argument("--agreement-only", action="store_true", help="no labeling")
    args = parser.parse_args()
    task_sets = args.task_sets or label_sets.task_set_names()

    if not args.agreement_only and args.judges:
        if args.budget_usd is None:
            parser.error("--budget-usd is required to label")
        from stakes_score import llm
        budget = llm.Budget(args.budget_usd)
        for judge in args.judges:
            model, _, effort = judge.partition(":")
            for task_set in task_sets:
                label(task_set, model, effort or None, budget=budget, workers=args.workers)

    judges = sorted({label_sets.REFERENCE_JUDGE} | {
        path.stem.split("__", 1)[1] for path in label_sets.LABELS.glob("*__*.csv")})
    rows, confusion = agreement.table(task_sets, judges)
    CACHE.mkdir(parents=True, exist_ok=True)
    rows.to_csv(CACHE / "agreement.csv", index=False)
    confusion.to_csv(CACHE / "confusion.csv", index=False)
    kappa = rows.pivot(index="judge", columns="task_set", values="kappa")
    kappa.to_csv(CACHE / "agreement_kappa.csv")
    print(kappa.round(3).to_string())


if __name__ == "__main__":
    main()
