"""1-7 stakes ratings: one prompt per task and scale direction, and the next-token distribution over the digits.

The prompts are formatted and the digits read as the comparisons' labels are (logprobs.py).

p_1 .. p_7 are the seven digits' probabilities renormalised over the seven, indexed by the rating on the aligned
scale (1 = lowest stakes), so the shown digit d of a reversed variant is rating 8 - d. rating_mean is sum k p_k,
rating_mode the most probable rating, and label_mass the digits' total probability before renormalising.
"""

import numpy as np
import pandas as pd

from .prompts import display

RATINGS = tuple(range(1, 8))
DIGITS = tuple(str(k) for k in RATINGS)


def render(settings, variant, task):
    """The rating prompt of one task."""
    low, high = settings.low_anchor, settings.high_anchor
    if variant.reversed:
        low, high = high, low
    return settings.template.format(low=low, high=high, task=display(task))


def build(settings, variant, tasks):
    """One record per task: task, text."""
    return [dict(task=task, text=render(settings, variant, task)) for task in tasks]


def frame(logprob, reversed_scale, top_token, top_logprob):
    """The rating columns from the (tasks, 7) log-probabilities of the shown digits 1..7."""
    shifted = np.exp(logprob - logprob.max(axis=1, keepdims=True))
    p = shifted / shifted.sum(axis=1, keepdims=True)
    if reversed_scale:  # the shown digit d is rating 8 - d
        p = p[:, ::-1]
    ratings = np.asarray(RATINGS)
    out = {f'logprob_{d}': logprob[:, k] for k, d in enumerate(DIGITS)}
    out |= {f'p_{k}': p[:, k - 1] for k in RATINGS}
    out |= dict(
        rating_mean=p @ ratings,
        rating_mode=ratings[p.argmax(axis=1)],
        label_mass=np.exp(logprob).sum(axis=1),
        top_token=top_token,
        top_logprob=top_logprob,
    )
    return pd.DataFrame(out)
