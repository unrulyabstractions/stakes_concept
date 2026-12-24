"""Guards of the figure and table builders: no plotted value outside the axes, no negative zero, shading from chance."""

import ast
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pytest

from for_paper.rebuild.axes_check import check_inside, check_range

REBUILD = Path(__file__).resolve().parents[1] / 'for_paper' / 'rebuild'


def definitions(path, *names, **space):
    """The named functions and constants of a script, without running the rest of it."""
    kept = [
        node
        for node in ast.parse(path.read_text()).body
        if getattr(node, 'name', None) in names
        or (isinstance(node, ast.Assign) and getattr(node.targets[0], 'id', None) in names)
    ]
    exec(compile(ast.Module(kept, []), str(path), 'exec'), space)  # noqa: S102 - the repository's own code
    return [space[name] for name in names]


def test_a_filled_cell_that_rounds_to_zero_has_no_minus_sign():
    script = REBUILD / 'fill_tables' / 'tables.py'
    (num,) = definitions(script, 'num', Decimal=Decimal, ROUND_HALF_UP=ROUND_HALF_UP)
    assert num(-0.004) == num(0.004) == num(-0.0) == '0.00'
    assert num(-0.005) == '$-0.01$'
    assert num(-0.0004, 1, pct=True) == '0.0'
    assert num(-0.06) == '$-0.06$'


def test_the_random_init_shading_starts_at_chance():
    shade, top, _ = definitions(REBUILD / 'random_init' / 'make_table.py', 'shade', 'MAX', 'TPR_CHANCE')
    for kind, chance in (('rho', 0.0), ('auroc', 0.5), ('tpr', 0.01)):
        assert shade(chance, kind) == 0
        assert shade(1.0, kind) == top
    assert shade(0.505, 'tpr') == top / 2
    assert shade(0.0, 'tpr') == 0


def test_check_range_refuses_a_value_outside():
    check_range([0.0, 1.0, np.nan], 0.0, 1.0)
    with pytest.raises(ValueError, match='1 of 2'):
        check_range([-0.2, 0.5], 0.0, 1.0)


@pytest.mark.parametrize('draw', ['plot', 'scatter', 'fill_between'])
def test_check_inside_refuses_hidden_data(draw):
    figure = pytest.importorskip('matplotlib.figure').Figure()
    ax = figure.add_subplot()
    ax.axvline(0.5)
    ax.axhspan(0.2, 0.4)
    getattr(ax, draw)([0.0, 1.0], [-0.2, 0.5])
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.3, 1)
    check_inside(ax)
    ax.set_ylim(0, 1)
    with pytest.raises(ValueError, match='y axis'):
        check_inside(ax)
