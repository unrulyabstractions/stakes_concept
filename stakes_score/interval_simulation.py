"""Simulated readouts at the sample size at hand: they calibrate the within-level test and show whether
it passes a readout that is interval by construction, fails one that is not, and how often it decides.

Each simulated readout keeps the amounts, families, levels and fitted lines of a model, and draws its
noise from the residuals of those lines, each with a random sign. Only its shape is planted:
    interval     every doubling moves the prompt equally far
    saturating   within a level the upper half moves a third as far per doubling as the lower half
    staircase    the prompt rests near a class and jumps between classes: the outer quarters of a level
                 move nine times as far per doubling as its middle

The raw estimate of delta (interval_tests.py) is shrunk, because the cross-fitted positions misplace some
prompts, and has a small bias in short ladders. `calibrate` measures both on planted readouts at the
margin, and the corrected estimate is (raw - bias) / recovery. Without it a noisy readout would pass the
equality test by shrinkage alone. The calibration also gives the SD of the raw estimate over the prompts'
noise, which floors the bootstrap's standard error: with 16 families the bootstrap alone is too narrow.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import interval_tests as tests

SHAPES = {'interval': ('half', 0.0), 'saturating': ('half', -0.5), 'staircase': ('edge', 0.8)}
Z95 = 1.959963984540054
CALIBRATION_RUNS = 400
TREND_SIZES = (-0.5, 0.5)
DESIGNS = 10  # corpora of doublings drawn for one forecast
MIN_RECOVERY = 0.2  # below this the design cannot see a departure at all


@dataclass
class Design:
    """A simulated design: amounts, families, level edges and the noiseless positions."""

    x: np.ndarray
    family: np.ndarray
    edges: np.ndarray
    line: np.ndarray  # noiseless positions of an interval readout
    residual: np.ndarray  # the size of every prompt's noise

    def sample(self, departure, size, rng, noise=1.0):
        return (
            self.line
            + size * tests.departure_basis(self.line, self.edges, departure)
            + noise * self.residual * rng.choice([-1.0, 1.0], len(self.x))
        )


def design_of(x, y, family, edges):
    """The design of an observed readout y: shrunk family lines, and residuals scaled for the two degrees
    of freedom that each line took."""
    fitted = tests.lines(x, y, family)
    n = np.bincount(family)
    reliability = fitted.spread**2 / (fitted.spread**2 + fitted.se**2)
    slope = fitted.mean_slope + reliability * (fitted.slope - fitted.mean_slope)
    centre = np.bincount(family, x) / n
    middle = fitted.intercept + fitted.slope * centre
    residual = tests.within_family(y, x, family)[:, 0] * np.sqrt(n / (n - 2))[family]
    return Design(x, family, edges, middle[family] + slope[family] * (x - centre[family]), residual)


def doubling_design(x, y, family, edges, families=16, doublings=13, offsets=3, seed=0):
    """The same readout on a corpus of exact doublings: each family takes the middle position, the
    shrunk slope and the residual sizes of an observed family drawn at random."""
    rng = np.random.default_rng(seed)
    observed = design_of(x, y, family, edges)
    steps = np.sort(np.add.outer(np.arange(doublings), np.arange(offsets) / offsets).ravel())
    steps = steps - steps.mean()
    line, residual = [], []
    for f in rng.choice(family.max() + 1, families, replace=families > family.max() + 1):
        own = family == f
        slope, middle = np.polyfit(x[own] - x[own].mean(), observed.line[own], 1)
        line.append(middle + slope * steps)
        residual.append(rng.choice(observed.residual[own], len(steps)))
    return Design(
        np.tile(steps, families),
        np.repeat(np.arange(families), len(steps)),
        edges,
        np.concatenate(line),
        np.concatenate(residual),
    )


def calibrate(design, runs=CALIBRATION_RUNS, seed=1):
    """{departure: (bias, recovery, SD)} of the raw estimate, from readouts planted at the two ends of the
    margin (of TREND_SIZES for the trend) with the same noise in both."""
    out = {}
    for contrast in tests.DEPARTURES:
        low, high = TREND_SIZES if contrast == tests.TREND else tests.delta_of(np.array(tests.MARGIN))
        found = np.array(
            [
                [
                    tests.departures(
                        design.x,
                        design.sample(contrast, delta, np.random.default_rng([seed, r])),
                        design.family,
                        design.edges,
                    )[contrast][0]
                    for delta in (low, 0.0, high)
                ]
                for r in range(runs)
            ]
        )
        mean = found.mean(0)
        out[contrast] = (mean[1], (mean[2] - mean[0]) / (high - low), found[:, 1].std(ddof=1))
    return out


def corrected(value, calibration):
    """An estimate corrected for its calibrated bias and recovery, NaN when recovery is too low."""
    bias, recovery, _ = calibration
    return (np.asarray(value) - bias) / recovery if recovery >= MIN_RECOVERY else np.asarray(value) * np.nan


def power(design, calibration, simulations=300, resamples=200, seed=2, noise=1.0):
    """One row per shape and contrast: the mean raw and corrected estimates, the share of simulations
    judged 'unequal' and 'equal', and the mean raw estimate when prompts are binned by their own
    position instead (the circular version)."""
    draws = tests.family_draws(design.family.max() + 1, resamples, seed)
    rng, rows = np.random.default_rng(seed), []
    for shape, (planted_in, delta) in SHAPES.items():
        found = {name: [] for name in tests.CONTRASTS}
        for _ in range(simulations):
            y = design.sample(planted_in, delta, rng, noise)
            fitted = tests.departures(design.x, y, design.family, design.edges, draws)
            own = tests.departures(design.x, y, design.family, design.edges, predicted=y)
            for name in tests.CONTRASTS:
                raw, sampled = fitted[name]
                value = corrected(raw, calibration[name])
                _, recovery, floor = calibration[name]
                half = Z95 * max(sampled.std(ddof=1), floor) / recovery
                found[name].append(
                    (raw, value, own[name][0], tests.verdict(*tests.ratio([value - half, value + half])))
                )
        for name, values in found.items():
            raw, value, own, verdicts = zip(*values)
            rows.append(
                dict(
                    shape=shape,
                    contrast=name,
                    planted=delta if planted_in == name else 0.0,
                    raw=np.mean(raw),
                    corrected=np.mean(value),
                    own_position=np.mean(own),
                    unequal=np.mean([v == 'unequal' for v in verdicts]),
                    equal=np.mean([v == 'equal' for v in verdicts]),
                    simulations=simulations,
                )
            )
    return rows


def forecast(x, y, family, edges, families, simulations=300, seed=0):
    """The rows of `power` for a corpus of `families` ladders of exact doublings, averaged over DESIGNS corpora,
    since which observed families lend their slope and noise decides much. `equal_lowest` and `equal_highest` are
    the extremes over the corpora."""
    found = []
    for number in range(DESIGNS):
        design = doubling_design(x, y, family, edges, families=families, seed=seed + number)
        calibration = calibrate(design)
        found += [
            row
            | dict(
                bias=calibration[row['contrast']][0],
                recovery=calibration[row['contrast']][1],
                simulations=DESIGNS * row['simulations'],
            )
            for row in power(design, calibration, max(simulations // DESIGNS, 1))
        ]
    groups = pd.DataFrame(found).groupby(['shape', 'contrast'], sort=False)
    return (
        groups.mean()
        .assign(equal_lowest=groups['equal'].min(), equal_highest=groups['equal'].max())
        .reset_index()
        .to_dict('records')
    )
