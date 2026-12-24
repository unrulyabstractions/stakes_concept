"""Weighted agreement statistics, and a bootstrap that respects the sampling design.

Every statistic takes a weight per row. A row is one item, or one rating of an item when several
raters are pooled; then the raters of an item share its sampling weight.
"""

import numpy as np
import pandas as pd

MAX_UNDEFINED = 0.05  # more undefined resamples than this, and no interval is given


def _arrays(*values):
    return [np.asarray(v, dtype=float) for v in values]


def same(a, b, w):
    """Weighted share of rows on which a and b are equal."""
    a, b, w = _arrays(a, b, w)
    return float(w @ (a == b) / w.sum()) if w.sum() > 0 else np.nan


def within_one(a, b, w):
    """Weighted share of items where the two ratings differ by at most one level."""
    a, b, w = _arrays(a, b, w)
    return float(w @ (abs(a - b) <= 1) / w.sum()) if w.sum() > 0 else np.nan


def mean_gap(a, b, w):
    """Weighted mean of a - b."""
    a, b, w = _arrays(a, b, w)
    return float(w @ (a - b) / w.sum()) if w.sum() > 0 else np.nan


def kappa(a, b, w, quadratic=False):
    """Cohen's kappa of a and b, with quadratic weights if asked; nan if the expected
    disagreement is zero (both sides constant and equal)."""
    a, b, w = _arrays(a, b, w)
    if w.sum() <= 0:
        return np.nan
    w = w / w.sum()
    if quadratic:
        # Expected (x - y)^2 for independent x, y with the two margins.
        ma, mb = w @ a, w @ b
        expected = w @ (a - ma) ** 2 + w @ (b - mb) ** 2 + (ma - mb) ** 2
        observed = w @ (a - b) ** 2
    else:
        levels = np.union1d(a, b)
        expected = 1 - sum((w @ (a == v)) * (w @ (b == v)) for v in levels)
        observed = w @ (a != b)
    return float(1 - observed / expected) if expected > 1e-12 else np.nan


def alpha(table, w, level='nominal', share=None):
    """Krippendorff's alpha of `table` (items x raters, nan where missing), `level` 'nominal' or
    'ordinal'. Items with one rating are left out. Equal weights give the standard coefficient.
    `share` is each row's part of its item, when the ratings of one item fill several rows."""
    table, w = np.asarray(table, float), np.asarray(w, float)
    share = np.ones(len(w)) if share is None else np.asarray(share, float)
    rated = ~np.isnan(table)
    m = rated.sum(axis=1)
    use = (m >= 2) & (w > 0)
    if not use.any():
        return np.nan
    table, rated, m, w = table[use], rated[use], m[use], w[use]
    w = w * share[use].sum() / w.sum()  # so the number of values stays that of the items in use
    values = np.unique(table[rated])
    counts = np.stack([((table == v) & rated).sum(axis=1) for v in values], axis=1).astype(float)
    scaled = counts * (w / (m - 1))[:, None]
    coincidence = scaled.T @ counts - np.diag(scaled.sum(axis=0))
    margin = coincidence.sum(axis=0)
    n = margin.sum()
    if level == 'nominal':
        distance = 1.0 - np.eye(len(values))
    else:
        below = np.cumsum(margin) - margin / 2  # mid-rank of each value
        distance = (below[:, None] - below[None, :]) ** 2
    expected = (margin @ distance @ margin) / (n - 1)
    return float(1 - (coincidence * distance).sum() / expected) if expected > 1e-12 else np.nan


def ranks(x, w):
    """Weighted mid-ranks: the weight below each value plus half the weight at it."""
    values, inverse = np.unique(x, return_inverse=True)
    at = np.bincount(inverse, weights=w, minlength=len(values))
    return (np.cumsum(at) - at / 2)[inverse]


def spearman(x, y, w):
    """Weighted rank correlation; nan when either side is constant."""
    x, y, w = _arrays(x, y, w)
    keep = w > 0
    x, y, w = x[keep], y[keep], w[keep]
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    w = w / w.sum()
    a, b = ranks(x, w), ranks(y, w)
    a, b = a - w @ a, b - w @ b
    return float((w @ (a * b)) / np.sqrt((w @ a**2) * (w @ b**2)))


def auroc(positive, scores, w):
    """Weighted probability that a positive outscores a negative (ties count half)."""
    positive, (scores, w) = np.asarray(positive, float) > 0.5, _arrays(scores, w)
    up, down = w[positive].sum(), w[~positive].sum()
    if up <= 0 or down <= 0:
        return np.nan
    values, inverse = np.unique(scores, return_inverse=True)
    negative = np.bincount(inverse, weights=w * ~positive, minlength=len(values))
    below = (np.cumsum(negative) - negative / 2)[inverse]
    return float((w * positive) @ below / (up * down))


def replicate_factors(strata, replicates, seed=0):
    """(replicates, items) factors for the sampling weights: the rescaled bootstrap of Rao and Wu
    (1988). Each resample draws n_h - 1 of the n_h items of stratum h with replacement and scales
    them by n_h / (n_h - 1), so strata with two or three items do not understate the variance.
    Strata with one item are pooled with each other, or with the smallest other stratum. There is no
    finite-population correction, so a stratum that is rated in full still adds variance."""
    strata = pd.Series(np.asarray(strata)).astype(str)
    sizes = strata.value_counts()
    alone = sizes.index[sizes == 1]
    if len(alone) == 1 and len(sizes) > 1:
        strata = strata.replace(alone[0], sizes.drop(alone).index[-1])
    elif len(alone) > 1:
        strata = strata.where(~strata.isin(alone), 'pooled single items')
    rng = np.random.default_rng(seed)
    out = np.ones((replicates, len(strata)))
    for _, index in strata.groupby(strata).groups.items():
        n = len(index)
        if n > 1:
            draws = rng.multinomial(n - 1, np.full(n, 1 / n), size=replicates)
            out[:, np.asarray(index)] = draws * n / (n - 1)
    return out


def interval(values, level=0.95):
    """Percentile interval of bootstrap values; (nan, nan) if too many are undefined."""
    values = np.asarray(values, float)
    if not len(values) or np.isnan(values).mean() > MAX_UNDEFINED:
        return np.nan, np.nan
    return tuple(float(v) for v in np.nanquantile(values, [(1 - level) / 2, (1 + level) / 2]))
