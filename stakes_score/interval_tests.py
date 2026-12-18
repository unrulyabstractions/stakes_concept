"""Is a position on the curve an interval scale of log2(amount)? The estimators, on plain arrays.

Every function takes x (the amounts on log2, signed so they rise with the stakes), y (the positions) and
family (codes 0 .. F-1). One family is one template and has its own line y = a + b x.

The user's property is that within a level each doubling moves the prompt equally far. We test it as a
departure from each family's line whose sign depends on where in its level the prompt should be:

    y = a_f + b_f x + delta * W(t),    t = the position the family's line gives the prompt,

where W has slope -1 in the lower half of every level and +1 in its upper half and is zero at the level
boundaries. The distance per doubling is then b_f (1 - delta) in lower halves and b_f (1 + delta) in upper
ones, so their ratio, upper over lower, is (1 + delta) / (1 - delta). A second contrast, 'edge', has slope
+1 in the outer quarters of a level and -1 in its middle half: a staircase that rests at the classes
and jumps between them has nearly equal halves, and this contrast is the one that sees it.

Binning prompts by their own position is circular: a prompt that lands high by chance is put in a high
bin, which flattens the slope inside every bin. So t comes from the family's OTHER prompts: the
leave-one-out line, its slope shrunk towards the mean slope by its reliability (the conditional mean
of the true slope, which keeps noise in t from biasing delta by the usual errors-in-variables factor).
"""
from dataclasses import dataclass

import numpy as np
from scipy.stats import f as f_distribution

MARGIN = (0.8, 1.25)    # ratios of distance per doubling that count as equal, fixed in advance
CONTRASTS = ('half', 'edge')
TREND = 'trend'         # the change of the rate across levels, from one end centroid to the other
DEPARTURES = (*CONTRASTS, TREND)


def ratio(delta):
    """Upper over lower distance per doubling; 0 or inf where a rate would change sign."""
    delta = np.clip(np.asarray(delta, float), -1, 1)
    with np.errstate(divide='ignore'):
        return (1 + delta) / (1 - delta)


def delta_of(ratio_):
    """The contrast delta that gives an upper-to-lower distance ratio."""
    return (ratio_ - 1) / (ratio_ + 1)


# ---------------------------------------------------------------- family lines

@dataclass
class Lines:
    """Least-squares lines of every family, with their pooled noise and random-effects mean slope."""
    slope: np.ndarray       # (F,) least-squares slopes
    intercept: np.ndarray
    se: np.ndarray          # (F,) from the pooled residual variance
    noise: float            # pooled residual SD
    mean_slope: float       # random-effects mean
    spread: float           # between-family SD of the true slopes
    p_equal: float          # F test that every family has the same slope
    predicted: np.ndarray   # (N,) each prompt's position from the other prompts of its family


def _sums(x, y, family, F):
    return [np.bincount(family, v, F) for v in (np.ones(len(x)), x, y, x * x, x * y, y * y)]


def lines(x, y, family):
    """Fit one line y = a + b x per family."""
    F = family.max() + 1
    n, sx, sy, sxx, sxy, syy = _sums(x, y, family, F)
    Sxx, Sxy, Syy = sxx - sx ** 2 / n, sxy - sx * sy / n, syy - sy ** 2 / n
    slope = Sxy / Sxx
    noise2 = max((Syy - slope * Sxy).sum() / (n - 2).sum(), 1e-12)
    se2 = noise2 / Sxx
    # DerSimonian-Laird between-family variance
    w = 1 / se2
    fixed = (w @ slope) / w.sum()
    q = w @ (slope - fixed) ** 2
    spread2 = max((q - (F - 1)) / (w.sum() - w @ w / w.sum()), 0.0) if F > 1 else 0.0
    w = 1 / (se2 + spread2)
    mean_slope = (w @ slope) / w.sum()

    m = n[family] - 1
    ox, oy = sx[family] - x, sy[family] - y
    Oxx = sxx[family] - x * x - ox ** 2 / m
    Oxy = sxy[family] - x * y - ox * oy / m
    reliability = spread2 / (spread2 + noise2 / Oxx)
    b = mean_slope + reliability * (Oxy / Oxx - mean_slope)
    return Lines(slope, (sy - slope * sx) / n, np.sqrt(se2), np.sqrt(noise2), mean_slope,
                 np.sqrt(spread2), f_distribution.sf(q / max(F - 1, 1), max(F - 1, 1), (n - 2).sum()), oy / m + b * (x - ox / m))


# ---------------------------------------------------------------- levels

def level_edges(centroids):
    """(8,) boundaries of the 7 levels: midpoints of neighbouring centroids; each end level reaches as
    far past its centroid as its inner boundary lies before it."""
    centroids = np.asarray(centroids, float)
    if np.any(np.diff(centroids) <= 0):
        raise ValueError('The centroids do not rise along the curve.')
    inner = (centroids[1:] + centroids[:-1]) / 2
    return np.r_[2 * centroids[0] - inner[0], inner, 2 * centroids[-1] - inner[-1]]


def level_of(t, edges):
    """Index of the level each position t falls in, given the level edges."""
    return np.clip(np.searchsorted(edges, t, side='right') - 1, 0, len(edges) - 2)


def wave(t, edges, contrast, level=None):
    """W(t) of the module docstring, in every level or in one only. Zero outside the levels."""
    L = level_of(t, edges)
    width = np.diff(edges)[L]
    s = np.clip((t - edges[L]) / width, 0, 1)
    if contrast == 'half':
        w = -np.minimum(s, 1 - s)
    else:
        w = np.where(s < 0.25, s, np.where(s < 0.75, 0.5 - s, s - 1))
    return w * width * (1 if level is None else L == level)


def departure_basis(t, edges, name):
    """W(t) of a contrast, or (t - 1/2)^2 / 2 for the trend: the rate is then b_f (1 + c (t - 1/2)), so c is how
    much the rate, over its value halfway, changes between the two end centroids (positions 0 and 1)."""
    return (t - 0.5) ** 2 / 2 if name == TREND else wave(t, edges, name)


# ---------------------------------------------------------------- the departure from a line

def within_family(values, x, family):
    """`values` (N, k) less their least-squares line on x in every family."""
    values = np.asarray(values, float).reshape(len(x), -1)
    F = family.max() + 1
    n = np.bincount(family, minlength=F)
    xc = x - (np.bincount(family, x, F) / n)[family]
    Sxx = np.bincount(family, xc * xc, F)
    out = np.empty_like(values)
    for k, v in enumerate(values.T):
        vc = v - (np.bincount(family, v, F) / n)[family]
        out[:, k] = vc - (np.bincount(family, xc * vc, F) / Sxx)[family] * xc
    return out


def departure(basis, x, y, family, draws=None):
    """(coefficients (k,), resampled coefficients (R, k)) of `basis` (N, k) beside the family lines;
    `draws` (R, F) counts how often each resample holds each family."""
    F = family.max() + 1
    Z, r = within_family(basis, x, family), within_family(y, x, family)[:, 0]
    k = Z.shape[1]
    A, c = np.zeros((F, k, k)), np.zeros((F, k))
    np.add.at(A, family, Z[:, :, None] * Z[:, None, :])
    np.add.at(c, family, Z * r[:, None])

    def solve(weights):
        return np.einsum('rij,rj->ri', np.linalg.pinv(np.einsum('rf,fij->rij', weights, A), rcond=1e-10),
                         weights @ c)
    full = solve(np.ones((1, F)))[0]
    return full, None if draws is None else solve(np.asarray(draws, float))


def family_draws(F, resamples, seed=0):
    """Bootstrap weights over families: how often each family is drawn in each resample."""
    return np.random.default_rng(seed).multinomial(F, np.full(F, 1 / F), size=resamples)


def departures(x, y, family, edges, draws=None, predicted=None):
    """{departure: (coefficient, resampled coefficients)}, each fitted alone. `predicted` replaces the cross-fitted
    positions (the circular version passes y itself)."""
    t = lines(x, y, family).predicted if predicted is None else predicted
    out = {}
    for name in DEPARTURES:
        full, sampled = departure(departure_basis(t, edges, name), x, y, family, draws)
        out[name] = (full[0], None if sampled is None else sampled[:, 0])
    return out


def verdict(low, high, margin=MARGIN):
    """Of a ratio's interval: 'equal' inside the margin, 'unequal' off 1, else 'undecided'."""
    if not np.isfinite(low) or np.isnan(high):
        return 'undecided'
    if low >= margin[0] and high <= margin[1]:
        return 'equal'
    return 'unequal' if low > 1 or high < 1 else 'undecided'


# ---------------------------------------------------------------- shape of a family

def isotonic(y):
    """Least-squares nondecreasing fit of y (pool adjacent violators)."""
    blocks = []
    for value in np.asarray(y, float):
        blocks.append([value, 1])
        while len(blocks) > 1 and blocks[-2][0] >= blocks[-1][0]:
            v, n = blocks.pop()
            u, m = blocks.pop()
            blocks.append([(u * m + v * n) / (m + n), m + n])
    return np.concatenate([np.full(n, v) for v, n in blocks])


def shape(x, y):
    """Of one family: slope, the sums of squares that a rising line and a rising monotone fit explain,
    and `bend`, the slope at the top less the slope at the bottom of its quadratic fit."""
    order = np.argsort(x, kind='stable')
    x, y = x[order], y[order]
    slope = np.polyfit(x, y, 1)[0]
    total = ((y - y.mean()) ** 2).sum()
    line = max(slope, 0) ** 2 * ((x - x.mean()) ** 2).sum()
    monotone = total - ((y - isotonic(y)) ** 2).sum()
    quadratic = np.polyfit(x - x.mean(), y, 2)[0]
    return dict(slope=slope, total=total, line=line, monotone=monotone, bend=2 * quadratic * np.ptp(x))


# ---------------------------------------------------------------- which scale of the amount predicts

POWERS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0)   # 0 is log2
SCALES = ('flat', 'linear', 'power', 'log2', 'even ranks', 'ordinal')


def _left_out(u, y):
    """Leave-one-out errors of a line of y on u."""
    n = len(u)
    uc = u - u.mean()
    leverage = 1 / n + uc ** 2 / (uc @ uc)
    residual = y - y.mean() - (uc @ y) / (uc @ uc) * uc
    return residual / (1 - leverage)


def _ordinal_errors(y):
    """Each amount predicted from order alone: halfway between its neighbours in the monotone fit of the
    other amounts, and the nearest one at an end."""
    errors = np.empty(len(y))
    for i in range(len(y)):
        fit = isotonic(np.delete(y, i))
        errors[i] = y[i] - fit[[max(i - 1, 0), min(i, len(fit) - 1)]].mean()
    return errors


def scale_errors(amount, x, y, family):
    """{scale: (N,) leave-one-amount-out errors} inside every family, and the power chosen for each
    family on the other families. `x` orders the amounts."""
    F = family.max() + 1
    out = {scale: np.zeros(len(y)) for scale in SCALES}
    powers = np.zeros((len(POWERS), len(y)))
    for f in range(F):
        index = np.flatnonzero(family == f)
        index = index[np.argsort(x[index], kind='stable')]
        a, v = amount[index] / amount[index].max(), y[index]
        for p, power in enumerate(POWERS):
            powers[p, index] = _left_out(np.log2(a) if power == 0 else a ** power, v)
        out['flat'][index] = (v - v.mean()) * len(v) / (len(v) - 1)
        out['even ranks'][index] = _left_out(np.arange(len(v), dtype=float), v)
        out['ordinal'][index] = _ordinal_errors(v)
    out['log2'], out['linear'] = powers[0], powers[-1]
    per_family = np.stack([np.bincount(family, e ** 2, F) for e in powers])      # (powers, F)
    chosen = np.argmin(per_family.sum(1, keepdims=True) - per_family, axis=0)
    out['power'] = powers[chosen[family], np.arange(len(y))]
    return out, np.asarray(POWERS)[chosen], per_family
