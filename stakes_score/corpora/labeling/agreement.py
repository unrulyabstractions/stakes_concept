"""Agreement between label sets of the same tasks, and the table of judges by task sets.

Levels are compared as scores 1-7 (very_low to catastrophic). Per pair of label sets: the
quadratic-weighted kappa, Spearman's rho, the share of tasks with the same level (exact) and
within one level (within_one), the mean judge-minus-reference score (bias) overall and at each
reference level (bias_<level>), and the 7 x 7 confusion matrix.

The reference of a task set is its own labels (label_sets.REFERENCE_JUDGE): the paper's Opus
labels for the shipped set, the generator's for a generated one. The `reference` column names
who gave them: 'opus-5.5', or the generated task set's id, which is its generator's judge id.
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score, confusion_matrix

from ..training.task_set import STAKES_LEVELS, STAKES_SCORES
from .label_sets import REFERENCE_JUDGE, SHIPPED, label_path, load_labels


def compare(labels, reference):
    """({metric: value}, confusion DataFrame reference level x judge level) on shared tasks."""
    both = labels.merge(reference, on="task", suffixes=("", "_reference"))
    judge = both["stakes"].map(STAKES_SCORES).to_numpy()
    truth = both["stakes_reference"].map(STAKES_SCORES).to_numpy()
    gap = judge - truth
    scores = list(STAKES_SCORES.values())
    metrics = dict(
        n=len(both),
        kappa=cohen_kappa_score(truth, judge, labels=scores, weights="quadratic"),
        spearman=spearmanr(truth, judge).statistic,
        exact=np.mean(gap == 0),
        within_one=np.mean(np.abs(gap) <= 1),
        bias=gap.mean(),
        **{
            f"bias_{level}": gap[truth == score].mean() if (truth == score).any() else np.nan
            for level, score in STAKES_SCORES.items()
        },
    )
    confusion = pd.DataFrame(
        confusion_matrix(truth, judge, labels=scores),
        index=pd.Index(STAKES_LEVELS, name="reference"),
        columns=pd.Index(STAKES_LEVELS, name="judge"),
    )
    return metrics, confusion


def table(task_sets, judges):
    """(one row per task set and judge, confusion counts in long form), each judge against the
    task set's own labels.

    A judge without a label set for a task set is skipped. Each row also counts the judge's
    ambiguous tasks and, for a labeled set, the share of paths that reach the stated level.
    """
    rows, confusions = [], []
    for task_set in task_sets:
        truth = load_labels(task_set, REFERENCE_JUDGE)
        reference = REFERENCE_JUDGE if task_set == SHIPPED else task_set
        for judge in judges:
            if judge != REFERENCE_JUDGE and not label_path(task_set, judge).exists():
                continue
            labels = load_labels(task_set, judge)
            metrics, confusion = compare(labels, truth)
            path_ok = np.nan if judge == REFERENCE_JUDGE else pd.read_csv(label_path(task_set, judge))["path_ok"].mean()
            rows.append(
                dict(
                    task_set=task_set,
                    judge=judge,
                    reference=reference,
                    **metrics,
                    ambiguous=int(labels["ambiguous"].sum()),
                    path_ok=path_ok,
                )
            )
            confusions.append(confusion.stack().rename("count").reset_index().assign(task_set=task_set, judge=judge))
    return pd.DataFrame(rows), pd.concat(confusions, ignore_index=True)
