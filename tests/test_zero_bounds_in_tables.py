"""The paper's tables print no negative zero, and a caption gives the sign of an interval bound shown as zero."""

import json

import pandas as pd
import pytest

from for_paper.rebuild import latex_table
from for_paper.rebuild.steering_sites import make as sites


@pytest.mark.parametrize('value, digits, printed', [(-5.5e-05, 3, '0.000'), (-0.0047, 2, '0.00'), (0.0, 2, '0.00')])
def test_a_value_that_rounds_to_zero_has_no_minus_sign(value, digits, printed):
    assert latex_table.number(value, digits) == printed


def test_a_value_that_does_not_round_to_zero_keeps_its_sign():
    assert latex_table.interval(-0.0051, 0.0049) == '[$-$0.01, 0.00]'


def sites_table(low):
    return pd.DataFrame(
        dict(model=model, site=site, control=control, slope=0.04, difference=0.02, low=low, high=0.05,
             control_slopes=json.dumps([0.0] * 5))
        for model in sites.MODELS.values()
        for site in sites.SITES
        for control in sites.CONTROLS
    )


def test_a_lower_bound_just_below_zero_prints_as_zero():
    rows = sites.rows(sites_table(-0.0014))
    assert '[0.00, 0.05]' in rows
    assert '$-$0.00' not in rows


def test_a_lower_bound_just_above_zero_would_make_the_caption_wrong():
    with pytest.raises(ValueError, match='shown as 0.00'):
        sites.rows(sites_table(0.0014))
