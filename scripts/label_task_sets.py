"""Label every task set with every judge, then write the agreement table.

Every judge labels every task set: the shipped one and each under data/task_sets/. A judge is a
model (as llm names it) at an effort level: 'min' (none, or low where none is not offered) and
'default'. Label sets go to data/labels/<task set>__<judge id>.csv; replies stay in the llm
response cache, so a rerun pays only for missing replies. The agreement with the shipped Opus
labels goes to out/labels/: agreement.csv (one row per task set and judge), agreement_kappa.csv
(judges by task sets) and confusion.csv.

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
from stakes_score.corpora.labeling.label import label  # noqa: E402

JUDGES = ("haiku-5.5", "deepseek-v4.1-flash", "hy4-flash", "gpt-6-luna")
OUT = ROOT / "out" / "labels"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", default=JUDGES)
    parser.add_argument("--efforts", nargs="+", default=("min", "default"))
    parser.add_argument("--task-sets", nargs="+", default=None,
                        help="default: the shipped task set and every one under data/task_sets/")
    parser.add_argument("--budget-usd", type=float, help="hard cap on the spend of this run")
    parser.add_argument("--agreement-only", action="store_true", help="no labeling")
    args = parser.parse_args()
    task_sets = args.task_sets or label_sets.task_set_names()

    if not args.agreement_only:
        if args.budget_usd is None:
            parser.error("--budget-usd is required to label")
        from stakes_score import llm
        budget = llm.Budget(args.budget_usd)
        for model in args.models:
            for effort in args.efforts:
                for task_set in task_sets:
                    label(task_set, model, effort, budget=budget)
        print(budget, flush=True)

    judges = sorted({label_sets.REFERENCE_JUDGE} | {
        path.stem.split("__", 1)[1] for path in label_sets.LABELS.glob("*__*.csv")})
    rows, confusion = agreement.table(task_sets, judges)
    OUT.mkdir(parents=True, exist_ok=True)
    rows.to_csv(OUT / "agreement.csv", index=False)
    confusion.to_csv(OUT / "confusion.csv", index=False)
    kappa = rows.pivot(index="judge", columns="task_set", values="kappa")
    kappa.to_csv(OUT / "agreement_kappa.csv")
    print(kappa.round(3).to_string())


if __name__ == "__main__":
    main()
