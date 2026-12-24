"""The rounding that the appendix tables share: a tie goes away from zero, whatever the binary value."""

import pytest

from for_paper.rebuild.latex_table import half_up


@pytest.mark.parametrize(
    'value, printed', [(0.185, '0.19'), (0.425, '0.43'), (0.92499999999999, '0.93'), (0.4249, '0.42'), (-0.125, '-0.13')]
)
def test_ties_round_away_from_zero(value, printed):
    assert half_up(value) == printed
