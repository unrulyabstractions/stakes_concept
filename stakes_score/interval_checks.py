"""What could make the interval test (interval_scale.py) read something else than the stakes: jumps of the
closest point between distant parts of the curve, another capture than the fit's, the size of the number
itself, and one ladder that bends although the average of many does not.
"""

import numpy as np
import pandas as pd
from scipy.stats import t as student

from . import interval_tests as tests

BRANCH_DISTANCE = 0.1  # share of the curve: a closest point further away than this is another branch
JUMP_MARGIN = 1.1  # a second branch at under this multiple of the closest distance: the prompt may jump
GRID = 6001
NOISE_DRAWS = 5000


# ---------------------------------------------------------------- jumps along the curve


def rival_branch(geometry, scores):
    """(ratio, arc length) of each row's second-closest branch of the curve: the distance to the nearest other
    local minimum over the distance to the closest point, both under the readout's metric. (inf, nan): none.
    The projection is discontinuous where the ratio is 1."""
    curve, A = geometry.curve, geometry.transform.T
    u = np.linspace(*geometry.reach, GRID)
    nodes, arc = curve.points_at(u) @ A, curve.arc_length(u)
    span = np.ptp(curve.arc_length(curve.parameters(geometry.centroids[[0, -1]], geometry.transform, geometry.reach)))
    ratio, place = np.full(len(scores), np.inf), np.full(len(scores), np.nan)
    for i, row in enumerate(scores @ A):
        d = np.sqrt(((nodes - row) ** 2).sum(1))
        padded = np.r_[np.inf, d, np.inf]
        minima = np.flatnonzero((d < padded[:-2]) & (d <= padded[2:]))
        best = d.argmin()
        minima = minima[np.abs(arc[minima] - arc[best]) > BRANCH_DISTANCE * span]
        if len(minima):
            second = minima[d[minima].argmin()]
            ratio[i], place[i] = d[second] / d[best], arc[second]
    return ratio, place


# ---------------------------------------------------------------- drift between captures


def drift(position, reference, doubling):
    """How far the same prompts lie from their positions in a reference capture. Flagged when the mean shift or
    the SD exceeds the distance of one doubling, the size of what the ladders are to measure."""
    gap = np.asarray(position) - np.asarray(reference)
    return dict(
        prompts=len(gap),
        mean_shift=gap.mean(),
        sd=gap.std(),
        largest=np.abs(gap).max(),
        one_doubling=doubling,
        flagged=bool(max(abs(gap.mean()), gap.std()) > abs(doubling)),
    )


# ---------------------------------------------------------------- one distance per doubling for a whole level


def holm(p):
    """Holm-adjusted p values; NaN stays NaN."""
    p = np.asarray(p, float)
    out, known = np.full(len(p), np.nan), np.flatnonzero(np.isfinite(p))
    order = known[np.argsort(p[known])]
    out[order] = np.minimum(np.maximum.accumulate(p[order] * np.arange(len(order), 0, -1)), 1)
    return out


def equal_slopes(x, Y, family, member):
    """(F,) the F statistic, per column of Y (N, k), of one slope for all families in `member` (a mask over
    families), their own slopes and the noise of every family given."""
    n = np.bincount(family)
    centred = x - (np.bincount(family, x) / n)[family]
    Sxx = np.bincount(family, centred**2)
    sums = np.zeros((len(n), Y.shape[1]))
    np.add.at(sums, family, centred[:, None] * Y)
    means = np.zeros_like(sums)
    np.add.at(means, family, Y)
    slope = sums / Sxx[:, None]
    residual = Y - (means / n[:, None])[family] - slope[family] * centred[:, None]
    noise = (residual**2).sum(0) / (n - 2).sum()
    common = sums[member].sum(0) / Sxx[member].sum()
    return (Sxx[member, None] * (slope[member] - common) ** 2).sum(0) / (member.sum() - 1) / noise


def uneven_noise_p(x, y, family, member, draws=NOISE_DRAWS, seed=0):
    """p of equal_slopes against readouts in which the families of `member` share one slope and every family has
    normal noise of its own residual SD. The F test takes one SD for all families: a family that jumps then hides
    the differences among the others, and quiet families make it reject too often. In simulated readouts with equal
    slopes on the paper's ladders this p was below 0.05 in 0 to 19% of cases. Giving the residuals random signs
    instead was below it in up to 55%, since a ladder of four amounts often has tiny residuals by chance."""
    n = np.bincount(family)
    residual = tests.within_family(y, x, family)[:, 0]
    sd = np.sqrt(np.bincount(family, residual**2) / (n - 2))
    null = np.random.default_rng(seed).normal(size=(len(x), draws)) * sd[family][:, None]
    observed = equal_slopes(x, y[:, None], family, member)[0]
    return (1 + np.sum(equal_slopes(x, null, family, member) >= observed)) / (1 + draws)


# ---------------------------------------------------------------- the size of the number


def slope_given(covariate, x, y, family, draws=None):
    """[(value, resampled)] of the pooled slope on x and the coefficient of `covariate` beside it, with one
    intercept per family."""
    F = family.max() + 1
    n = np.bincount(family)

    def centre(v):
        return v - (np.bincount(family, v, F) / n)[family]

    Z, r = np.column_stack([centre(x), centre(covariate)]), centre(y)
    A, c = np.zeros((F, 2, 2)), np.zeros((F, 2))
    np.add.at(A, family, Z[:, :, None] * Z[:, None, :])
    np.add.at(c, family, Z * r[:, None])
    full = np.linalg.solve(A.sum(0), c.sum(0))
    sampled = (
        None if draws is None else np.linalg.solve(np.einsum('rf,fij->rij', draws, A), (draws @ c)[:, :, None])[:, :, 0]
    )
    return [(full[k], None if sampled is None else sampled[:, k]) for k in range(2)]


def net_of(rows, values, control):
    """(stakes rows, their values less the number's own effect): from each stakes prompt, the position of the
    `control` prompt of the same family and amount, centred in its family. None without such a control."""
    stakes, other = (rows[rows['kind'] == kind] for kind in ('stakes', control))
    key = ['family', 'amount']
    if other.empty or other.duplicated(key).any() or stakes.duplicated(key).any():
        return None
    place = pd.Series(other.index, index=pd.MultiIndex.from_frame(other[key]))
    stakes = stakes[pd.MultiIndex.from_frame(stakes[key]).isin(place.index)]
    matched = values[place.loc[pd.MultiIndex.from_frame(stakes[key])].to_numpy()]
    family = pd.factorize(stakes['family'])[0]
    means = np.stack([matched[family == f].mean(0) for f in range(family.max() + 1)])
    return stakes.reset_index(drop=True), values[stakes.index] - (matched - means[family])


# ---------------------------------------------------------------- one ladder in many paddings


def ladder_steps(rows, values, edges):
    """One row per step of a ladder that was shown in many paddings (`cell`: text/side/words). Positions are
    averaged over the cells. `change` is the step's distance per doubling less that of the step before, tested
    where both lie within one level. Its SE combines the saved refits and the groups of paddings that share text
    and side, with Welch's degrees of freedom. `p_holm` is adjusted over the tested changes of the ladder."""
    x = np.sort(rows['severity'].unique())
    cells = list(rows.groupby('cell', sort=False).indices.items())
    table = np.stack([values[index[np.argsort(rows['severity'].to_numpy()[index])]] for _, index in cells])
    group = pd.factorize(np.array([name.rsplit('/', 1)[0] for name, _ in cells]))[0]
    position = table.mean(0)  # (amounts, 1 + refits)
    level = tests.level_of(position[:, 0], edges[0])
    rate = np.diff(position, axis=0) / np.diff(x)[:, None]
    grouped = np.stack([np.diff(table[group == g, :, 0].mean(0)) / np.diff(x) for g in range(group.max() + 1)])
    names = rows.drop_duplicates('severity').sort_values('severity')['value'].to_numpy()
    refits = rate.shape[1] - 1
    out = []
    for k in range(len(rate)):
        row = dict(
            step=k + 1,
            start=names[k],
            stop=names[k + 1],
            start_level=level[k],
            stop_level=level[k + 1],
            start_position=position[k, 0],
            stop_position=position[k + 1, 0],
            rate=rate[k, 0],
            rate_se_fit=rate[k, 1:].std(ddof=1) if refits > 1 else np.nan,
            change=np.nan,
            z=np.nan,
            p=np.nan,
        )
        if k and level[k - 1] == level[k] == level[k + 1]:
            change, parts = rate[k] - rate[k - 1], grouped[:, k] - grouped[:, k - 1]
            variance = np.array([change[1:].var(ddof=1) if refits > 1 else 0.0, parts.var(ddof=1) / len(parts)])
            freedom = variance.sum() ** 2 / (variance**2 / [max(refits - 1, 1), len(parts) - 1]).sum()
            z = change[0] / np.sqrt(variance.sum())
            row |= dict(
                change=change[0],
                change_se_fit=np.sqrt(variance[0]),
                change_se_paddings=np.sqrt(variance[1]),
                z=z,
                p=2 * student.sf(abs(z), freedom),
            )
        out.append(row)
    for row, adjusted in zip(out, holm([row['p'] for row in out])):
        row['p_holm'] = adjusted
    return out
