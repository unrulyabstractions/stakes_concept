"""The curve's orientation: arc length starts at the end nearer the zero point along the curve."""

import numpy as np

from stakes_score.fitting.curve import Curve, Polynomial

# (t^2, t^3 - t) crosses itself at t = -1 and t = 1: a horseshoe whose far end returns to t = -1.
HORSESHOE = np.array([[0.0, 0.0], [0.0, -1.0], [1.0, 0.0], [0.0, 1.0]])


def test_horseshoe_starts_at_the_end_nearer_along_the_curve():
    polynomial = Polynomial(HORSESHOE, (-1.3, 0.9))
    zero = polynomial(-1.0)
    straight = np.linalg.norm(polynomial(np.array(polynomial.domain)) - zero, axis=1)
    assert straight[1] < straight[0]  # the straight-line rule starts at the far end
    curve = Curve(polynomial, zero)
    assert not curve.reverse
    ends = curve.arc_length([-1.3, -1.0, 0.9])
    assert np.isclose(ends[0], 0.0) and np.isclose(ends[2], curve.total_length)
    assert ends[1] < curve.total_length / 2


def test_horseshoe_with_the_parameter_reversed_is_reversed():
    flipped = Polynomial(HORSESHOE * [[1], [-1], [1], [-1]], (-0.9, 1.3))
    curve = Curve(flipped, flipped(1.0))
    assert curve.reverse
    assert np.isclose(curve.arc_length([1.3])[0], 0.0)
    same = Curve(Polynomial(HORSESHOE, (-1.3, 0.9)), flipped(1.0))
    assert np.isclose(curve.arc_length([1.0])[0], same.arc_length([-1.0])[0])


def test_open_curve_keeps_the_straight_line_choice():
    line = Polynomial([[0.0, 0.0], [1.0, 0.2]], (0.0, 1.0))
    assert not Curve(line, np.array([0.1, 0.0])).reverse
    assert Curve(line, np.array([0.9, 0.1])).reverse


def test_a_zero_point_past_the_end_starts_there():
    line = Polynomial([[0.0, 0.0], [1.0, 0.0]], (0.0, 1.0))
    assert not Curve(line, np.array([-3.0, 1.0])).reverse
    assert Curve(line, np.array([4.0, 1.0])).reverse
