"""Label ablations: the paper's readout trained on coarser stakes labels, or with one class left
out of every stage.

Coarser labels merge adjacent levels (MERGES); every other stage is unchanged, since only the
ordinal probe reads the labels. Leaving a class out drops its tasks from the PCA, the deflation
and the probe; its prompts are then scored as unseen. Its `between_probability` is the chance
that a random prompt of the class scores above a random prompt of the class below and below a
random prompt of the class above (1/6 if all three classes score alike, 1 if they never overlap);
the neighbours were in training, the class was not.
"""
import numpy as np

from ..corpora.training.task_set import STAKES_LEVELS
from ..metrics import auroc
from .readout import paper

# Adjacent levels merged into each coarser label set, low to high.
MERGES = {
    'binary': (('very_low', 'low', 'medium_low'),
               ('medium_high', 'high', 'very_high', 'catastrophic')),
    'levels-3': (('very_low', 'low'), ('medium_low', 'medium_high'),
                 ('high', 'very_high', 'catastrophic')),
    'levels-4': (('very_low',), ('low', 'medium_low'), ('medium_high', 'high'),
                 ('very_high', 'catastrophic')),
    'levels-5': (('very_low',), ('low',), ('medium_low', 'medium_high'), ('high',),
                 ('very_high', 'catastrophic')),
}
# Classes with a neighbour on each side.
INTERIOR = STAKES_LEVELS[1:-1]


def coarse(X, rows, fit, merge):
    """The paper's readout on the labels of MERGES[merge]."""
    groups = MERGES[merge]
    level = {name: k for k, group in enumerate(groups, start=1) for name in group}
    scorer = paper(X, rows, fit, labels=rows['stakes'].map(level).to_numpy())
    scorer.info['merges'] = ' | '.join('+'.join(group) for group in groups)
    return scorer


def between_probability(below, middle, above):
    """P(b < m < a) for independent draws b, m, a of the three samples (ties count half)."""
    below, above = np.sort(below), np.sort(above)
    under = (np.searchsorted(below, middle, 'left') + np.searchsorted(below, middle, 'right')) / 2
    over = len(above) - (np.searchsorted(above, middle, 'left')
                         + np.searchsorted(above, middle, 'right')) / 2
    return float(np.mean(under / len(below) * over / len(above)))


def leave_out(X, rows, fit, level):
    """The paper's readout fitted without the tasks of class `level`, and where their prompts
    land against the two neighbouring classes."""
    index = STAKES_LEVELS.index(level)
    if level not in INTERIOR:
        raise ValueError(f'{level} has no neighbour on one side.')
    kept = (rows['stakes'] != level).to_numpy()
    remaining = [name for name in STAKES_LEVELS if name != level]
    labels = rows.loc[kept, 'stakes'].map({name: k for k, name in enumerate(remaining, 1)})
    scorer = paper(X[kept], rows.loc[kept].reset_index(drop=True), fit,
                   labels=labels.to_numpy())
    score = scorer(X)
    below, middle, above = (score[(rows['stakes'] == STAKES_LEVELS[i]).to_numpy()]
                            for i in (index - 1, index, index + 1))
    scorer.info |= dict(
        left_out=level, left_out_prompts=len(middle),
        between_probability=between_probability(below, middle, above),
        auroc_above_lower=auroc(np.r_[np.ones(len(middle)), np.zeros(len(below))],
                                np.r_[middle, below]),
        auroc_below_upper=auroc(np.r_[np.ones(len(above)), np.zeros(len(middle))],
                                np.r_[above, middle]),
        share_between_medians=float(np.mean((middle > np.median(below))
                                            & (middle < np.median(above)))),
        median_lower=float(np.median(below)), median_left_out=float(np.median(middle)),
        median_upper=float(np.median(above)))
    return scorer
