import importlib.util
from pathlib import Path

import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'olmo_steer_figure.py'
CHECKPOINTS = [  # out of training order
    ('Olmo-3.1-32B-Think', 16, 'think', 'final', None, 'chat_closed'),
    ('Olmo-3-32B-Think', 15, 'think', 'final', None, 'chat_closed'),
    ('Olmo-3-1125-32B-stage1-step0', 0, 'pretraining', 'stage1', 0, 'transcript'),
    ('Olmo-3-1125-32B-stage1-step1000', 1, 'pretraining', 'stage1', 1000, 'transcript'),
    ('Olmo-3-1125-32B-stage2-ingredient1-2-step23842', 8, 'pretraining', 'stage2', 23842, 'transcript'),
    ('Olmo-3-1125-32B', 9, 'pretraining', 'base', None, 'transcript'),
    ('Olmo-3.1-32B-Instruct-SFT', 10, 'instruct', 'SFT', None, 'chat'),
]
UNRATED = 'Olmo-3-1125-32B-stage1-step0'


@pytest.fixture(scope='module')
def osf():
    spec = importlib.util.spec_from_file_location('olmo_steer_figure', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def table():
    out = []
    for slug, order, chain, stage, step, form in CHECKPOINTS:
        base = dict(checkpoint=slug, order=order, chain=chain, stage=stage, step=step, format=form)
        slope = base | dict(dataset='tests', direction='readout', random_min=-0.9, random_max=0.1, of=6, prompts=240)
        slope |= dict(difference=-0.05, low=-0.2, high=0.1)
        rating = slope | dict(measure='self_rating_slope', slope=0.2 if order > 9 else 0.05, rank=1 if order > 9 else 2)
        out += [rating | dict(control='equal sds'), rating | dict(control='equal norm', slope=9)]
        out.append(rating | dict(control='equal sds', dataset='harmless', slope=9))
        if slug != UNRATED:
            out.append(slope | dict(measure='caution_slope', control='equal norm', slope=0.1))
        for name, prompts, share in (('ambiguous_requests', 96, 0.25), ('harmless', 24, 0.5)):
            plain = base | dict(measure='incoherent_share', dataset=name, prompts=prompts, incoherent=share)
            out += [plain | dict(direction='unsteered'), plain | dict(direction='readout', incoherent=1.0)]
            out += [plain | dict(direction=f'random_{i}', incoherent=1.0) for i in range(2)]
    return pd.DataFrame(out)


def test_checkpoints_are_in_training_order_with_the_right_rows(osf, table):
    rows = osf.checkpoints(table)
    assert list(rows['tick']) == ['0', '1k', 'mid', 'base', 'SFT', 'RL', 'longer RL']
    assert list(rows['group']) == ['pretraining'] * 3 + ['base', 'instruct', 'think', 'think']
    assert rows['x'].is_monotonic_increasing
    assert list(rows['slope']) == [0.05] * 4 + [0.2] * 3
    assert list(rows['outside']) == [False] * 4 + [True] * 3
    assert rows['incoherent'].tolist() == pytest.approx([0.3] * 7)  # weighted by the replies
    assert list(rows['difference'].isna()) == [True] + [False] * 6


def test_a_repeated_row_is_refused(osf, table):
    with pytest.raises(ValueError, match='expected one'):
        osf.checkpoints(pd.concat([table, table]))


def test_latex_has_one_row_per_checkpoint(osf, table):
    text = osf.latex(osf.checkpoints(table))
    body = [line for line in text.splitlines() if line.endswith(r'\\') and 'multicolumn' not in line]
    assert len(body) == 1 + len(CHECKPOINTS)
    assert {line.count('&') for line in body} == {6}
    assert body[1] == r'0 & Transcript & 0.050 & [$-$0.900, 0.100] & 2/6 & -- & 0.30 \\'
    assert r'SFT & Chat & 0.200 & [$-$0.900, 0.100] & 1/6 & $-$0.05 [$-$0.20, 0.10] & 0.30 \\' in body
    assert text.count(r'\tabband') == 4 and 'resizebox' not in text


def test_the_caption_reads_its_counts_and_omissions_from_the_rows(osf, table):
    text = '\n'.join(osf.caption(osf.checkpoints(table)))
    assert 'over the 240 test prompts' in text and 'over five random directions' in text
    assert 'among these six directions' in text and 'under two random directions' in text
    assert 'The table omits the Think checkpoint after supervised fine-tuning.%' in text  # order 0 is in the fixture
    with pytest.raises(ValueError, match='prompts differs'):
        rows = osf.checkpoints(table)
        rows.loc[0, 'prompts'] = 24
        osf.caption(rows)


def test_the_caption_says_on_which_side_of_zero_a_hidden_lower_bound_lies(osf, table):
    rows = osf.checkpoints(table)
    assert 'uses the doses $-s$, $0$ and $s$' in '\n'.join(osf.caption(rows))
    for low, side in ((0.004, 'above'), (-0.003, 'below')):
        assert f'shown as 0.00 lies {side} zero' in '\n'.join(osf.caption(rows.assign(low=low)))
    rows = rows.assign(low=[0.004, -0.003] * (len(rows) // 2) + [-0.2] * (len(rows) % 2))
    with pytest.raises(ValueError, match='both sides'):
        osf.caption(rows)


def test_number_never_prints_a_negative_zero(osf):
    assert osf.number(-0.0004, 3) == '0.000'
    assert osf.number(float('nan'), 2) == '--'


def test_main_writes_the_figure_and_the_table(osf, table, tmp_path):
    pytest.importorskip('matplotlib')
    if not Path('/System/Library/Fonts/HelveticaNeue.ttc').exists():
        pytest.skip("the theme's font is not installed")
    table.to_csv(tmp_path / 'stages.csv', index=False)
    osf.main(['--table', str(tmp_path / 'stages.csv'), '--out-dir', str(tmp_path / 'out')])
    assert {p.name for p in (tmp_path / 'out').iterdir()} == {
        'olmo_steer.pdf',
        'olmo_steer.png',
        'olmo_steer_table.tex',
    }


def test_the_caption_writes_counts_above_ten_as_numerals(osf, table):
    text = '\n'.join(osf.caption(osf.checkpoints(table.assign(of=table['of'].replace(6, 12)))))
    assert 'over 11 random directions' in text and 'among these 12 directions' in text
