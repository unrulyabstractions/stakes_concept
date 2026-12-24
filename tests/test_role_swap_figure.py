"""The gaps of the role-swap figure carry the sign that the axis and the row labels state."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'for_paper' / 'rebuild'))


def test_a_control_gap_is_the_printed_order_minus_the_swapped_one():
    pytest.importorskip('plotly')
    from controlled_figs.paper_figs import controlled

    prefix, score = controlled.M, controlled.SCORE
    rows = [
        ('car_daughter', False, 'higher', 0.9),
        ('car_daughter', False, 'lower', 0.6),
        ('roof_boiler', True, 'first', 0.50),
        ('roof_boiler', True, 'second', 0.52),
    ]
    frame = pd.DataFrame(rows, columns=['template_id', prefix + 'is_control', prefix + 'variant', score])
    gaps = controlled.role_swap_gaps(frame)
    assert gaps['car_daughter'] == pytest.approx(0.3) and gaps['roof_boiler'] == pytest.approx(-0.02)
