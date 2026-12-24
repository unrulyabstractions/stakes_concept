"""Where label sets live, and the training rows relabeled by a judge.

Task sets are the folders of `task_set.task_set_dir`. A label set is
`data/labels/<task set>__<judge id>.csv` with columns task, stakes, ambiguous (and, from
`label`, the audit columns path and path_ok).

The reference judge 'opus-5.5' (RunSpec's default) has no label file: it reads the stakes column
of the task set's own tasks.csv. Those are the paper's Opus labels for the shipped set, and the
generator's own labels (through `label.messages`) for a generated set.

A judge id ending in DROP_AMBIGUOUS ('haiku-5.5-min+drop-ambiguous') reads the same label set,
and leaves the tasks that judge flagged ambiguous out of the ordinal fit as well; the tasks
under fit.ordinal.exclude_tasks are left out in every case.

A task whose reply stayed unreadable (a provider's content filter, say) is left out of the label
set and listed in its sidecar `<task set>__<judge id>.declined.csv` (columns task, reason). The
judge's fit drops the training rows of those tasks.
"""

from pathlib import Path

import pandas as pd

from ..training import task_set
from ..training.task_set import STAKES_LEVELS, load_tasks, task_set_dir

ROOT = Path(__file__).resolve().parents[3]
LABELS = ROOT / "data" / "labels"
SHIPPED = task_set.DEFAULT_TASK_SET  # the task set and the judge of the paper
REFERENCE_JUDGE = SHIPPED
DROP_AMBIGUOUS = "+drop-ambiguous"


def task_set_names():
    """The shipped task set, then every task set under data/task_sets/, by name."""
    found = sorted(path.parent.name for path in task_set.TASK_SETS.glob("*/tasks.csv"))
    return [SHIPPED] + [name for name in found if name != SHIPPED]


def judge_id(model, effort=None):
    """The id of a judge: its model, with the effort level unless that is the default."""
    return model if effort in (None, "default") else f"{model}-{effort}"


def drops_ambiguous(judge):
    """Whether judge id `judge` leaves its ambiguous tasks out of the ordinal fit."""
    return judge.endswith(DROP_AMBIGUOUS)


def label_path(task_set, judge):
    """The CSV of `judge`'s labels of `task_set`."""
    return LABELS / f"{task_set}__{judge.removesuffix(DROP_AMBIGUOUS)}.csv"


def declined_path(task_set, judge):
    """The CSV of the tasks `judge` gave no readable label for in `task_set`."""
    return LABELS / f"{task_set}__{judge.removesuffix(DROP_AMBIGUOUS)}.declined.csv"


def declined_tasks(task_set, judge):
    """The tasks of `task_set` that `judge` declined to label, from its sidecar; () if none."""
    path = declined_path(task_set, judge)
    if not path.exists():
        return ()
    return tuple(pd.read_csv(path, keep_default_na=False)["task"])


def load_labels(task_set, judge=REFERENCE_JUDGE):
    """DataFrame(task, stakes, ambiguous) of `judge`'s labels of every task of `task_set` that it
    did not decline (declined_tasks)."""
    path, judge = label_path(task_set, judge), judge.removesuffix(DROP_AMBIGUOUS)
    tasks = load_tasks(task_set_dir(task_set) / "tasks.csv")
    if judge == REFERENCE_JUDGE:
        labels = pd.DataFrame(dict(task=list(tasks), stakes=[t["stakes"] for t in tasks.values()], ambiguous=False))
    elif path.exists():
        labels = pd.read_csv(path, keep_default_na=False)
        labels["ambiguous"] = labels["ambiguous"].astype(str).str.lower() == "true"
    else:
        raise FileNotFoundError(
            f"No label set {path}: label {task_set!r} with {judge!r} first (scripts/label_task_sets.py)."
        )
    declined = set(declined_tasks(task_set, judge))
    missing = sorted(set(tasks) - set(labels["task"]) - declined)
    unknown = sorted(set(labels["task"]) - set(tasks))
    both = sorted(declined & set(labels["task"]))
    bad = sorted(set(labels["stakes"]) - set(STAKES_LEVELS))
    if missing or unknown or both or bad or labels["task"].duplicated().any():
        raise ValueError(
            f"{path.name}: tasks without a label {missing[:3]}, labels of unknown tasks "
            f"{unknown[:3]}, declined tasks with a label {both[:3]}, unknown levels {bad}, or a task "
            "labeled twice."
        )
    return labels.reset_index(drop=True)


def relabel(rows, labels, declined=()):
    """`rows` with `stakes` from `labels`, without the rows of the `declined` tasks (the index
    of the kept rows is kept); every other row's task must have a label."""
    stakes = labels.set_index("task")["stakes"]
    rows = rows[~rows["task"].isin(set(declined) - set(stakes.index))]
    unlabeled = sorted(set(rows["task"]) - set(stakes.index))
    if unlabeled:
        raise ValueError(f"Training tasks without a label: {unlabeled[:3]}")
    return rows.assign(stakes=rows["task"].map(stakes))


def dropped_tasks(task_set, judge):
    """The tasks `judge` leaves out of the ordinal fit besides fit.ordinal.exclude_tasks: its
    ambiguous tasks if its id ends in DROP_AMBIGUOUS, else none."""
    if not drops_ambiguous(judge):
        return ()
    labels = load_labels(task_set, judge)
    return tuple(labels.loc[labels["ambiguous"], "task"])
