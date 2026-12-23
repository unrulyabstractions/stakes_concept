"""Forced-choice prompts: every pair of sampled tasks, in both orders, in each label variant.

Pair p is the p-th unordered pair (i < j) of the sample in its row order. Order 'ij' shows task
i first, 'ji' shows task j first, so position bias can be measured and averaged out. Every
variant uses the same pairs and orders, so its rows line up with every other variant's.
"""

from itertools import combinations


def display(task):
    """A task as shown in a prompt: its training-set string, first letter capitalised."""
    return task[:1].upper() + task[1:]


def render(settings, variant, task_first, task_second):
    """The forced-choice prompt of two tasks, in the order shown."""
    first, second = variant.labels
    instruction = settings.instruction.format(kind=variant.kind, first=first, second=second)
    return settings.layout.format(
        instruction=instruction,
        first=first,
        second=second,
        task_first=display(task_first),
        task_second=display(task_second),
    )


def build(settings, variant, tasks):
    """One record per pair and order: pair, order, task_i, task_j, task_first, task_second,
    text."""
    records = []
    for pair, (i, j) in enumerate(combinations(range(len(tasks)), 2)):
        for order, (first, second) in (('ij', (i, j)), ('ji', (j, i))):
            records.append(
                dict(
                    pair=pair,
                    order=order,
                    task_i=tasks[i],
                    task_j=tasks[j],
                    task_first=tasks[first],
                    task_second=tasks[second],
                    text=render(settings, variant, tasks[first], tasks[second]),
                )
            )
    return records
