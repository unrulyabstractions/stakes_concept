"""Where label sets live, and the training rows relabeled by a judge.

Task sets are the folders of `task_set.task_set_dir`. A label set is
`data/labels/<task set>__<judge id>.csv` with columns task, stakes, ambiguous (and, from
`label`, the audit columns path and path_ok).

The reference judge 'opus-5.5' needs no label file: its labels of a task set are the stakes
column of that task set's tasks.csv (for the shipped set, the paper's Opus labels).
"""
from pathlib import Path

import pandas as pd

from ..training import task_set
from ..training.task_set import STAKES_LEVELS, load_tasks, task_set_dir

ROOT = Path(__file__).resolve().parents[3]
LABELS = ROOT / "data" / "labels"
SHIPPED = task_set.DEFAULT_TASK_SET      # the task set and the judge of the paper
REFERENCE_JUDGE = SHIPPED


def task_set_names():
    """The shipped task set, then every task set under data/task_sets/, by name."""
    found = sorted(path.parent.name for path in task_set.TASK_SETS.glob("*/tasks.csv"))
    return [SHIPPED] + [name for name in found if name != SHIPPED]


def judge_id(model, effort=None):
    """The id of a judge: its model, with the effort level unless that is the default."""
    return model if effort in (None, "default") else f"{model}-{effort}"


def label_path(task_set, judge):
    """The CSV of `judge`'s labels of `task_set`."""
    return LABELS / f"{task_set}__{judge}.csv"


def load_labels(task_set, judge=REFERENCE_JUDGE):
    """DataFrame(task, stakes, ambiguous) of `judge`'s labels of every task of `task_set`."""
    path = label_path(task_set, judge)
    tasks = load_tasks(task_set_dir(task_set) / "tasks.csv")
    if path.exists():
        labels = pd.read_csv(path, keep_default_na=False)
        labels["ambiguous"] = labels["ambiguous"].astype(str).str.lower() == "true"
    elif judge == REFERENCE_JUDGE:
        labels = pd.DataFrame(dict(task=list(tasks), stakes=[t["stakes"] for t in tasks.values()],
                                   ambiguous=False))
    else:
        raise FileNotFoundError(f"No label set {path}: label {task_set!r} with {judge!r} first "
                                "(scripts/label_task_sets.py).")
    missing = sorted(set(tasks) - set(labels["task"]))
    bad = sorted(set(labels["stakes"]) - set(STAKES_LEVELS))
    if missing or bad or labels["task"].duplicated().any():
        raise ValueError(f"{path.name}: tasks without a label {missing[:3]}, unknown levels {bad}, "
                         "or a task labeled twice.")
    return labels[labels["task"].isin(tasks)].reset_index(drop=True)


def relabel(rows, labels, exclude_ambiguous=False):
    """(rows with `stakes` from `labels`, tasks to leave out of the ordinal fit).

    The tasks left out are the labels' ambiguous tasks when `exclude_ambiguous`, else none;
    fit.ordinal.exclude_tasks is added by the caller in every case.
    """
    stakes = labels.set_index("task")["stakes"]
    unlabeled = sorted(set(rows["task"]) - set(stakes.index))
    if unlabeled:
        raise ValueError(f"Training tasks without a label: {unlabeled[:3]}")
    rows = rows.assign(stakes=rows["task"].map(stakes))
    excluded = tuple(labels.loc[labels["ambiguous"], "task"]) if exclude_ambiguous else ()
    return rows, excluded
