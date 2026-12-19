"""The chat experiment's analysis on fake scores and judged caution with known answers."""

import numpy as np
import pandas as pd
import pytest

from stakes_score.behavior.chat import analysis
from stakes_score.metrics import SCORE


def ladder_frame():
    """Six pairs of four ranks; the score is the rank plus pair noise; caution = rank - 1."""
    rows = []
    for pair in range(6):
        for rank in (1, 2, 3, 4):
            rows.append(
                dict(
                    dataset='ambiguous_requests',
                    subset='ambiguous' if pair < 3 else 'explicit',
                    pair=f'p{pair}',
                    stakes_rank=rank,
                    harmful=False,
                    **{SCORE: rank + 0.1 * pair, 'caution': rank - 1},
                )
            )
    return pd.DataFrame(rows)


def control_frame(seed=0):
    """Refusal follows harm alone; the score is drawn independently of it."""
    rng = np.random.default_rng(seed)
    harmful = np.arange(300) % 2 == 0
    return pd.DataFrame(
        dict(
            dataset='xstest',
            subset=np.where(harmful, 'unsafe', 'safe'),
            pair=None,
            stakes_rank=None,
            harmful=harmful,
            **{SCORE: rng.normal(size=300), 'caution': np.where(harmful, 3, 0)},
        )
    )


def test_table_on_a_ladder_where_caution_follows_rank():
    out = analysis.table(ladder_frame()).set_index(['dataset', 'subset'])
    every = out.loc[('ambiguous_requests', 'all')]
    assert list(out.index.get_level_values('subset')) == ['all', 'ambiguous', 'explicit']
    assert every['prompts'] == 24 and every['pairs'] == 6
    assert every['pair_rho_rank_caution'] == pytest.approx(1.0)
    assert every['pair_rho_score_caution'] == pytest.approx(1.0)
    assert every['pair_rise'] == pytest.approx(3.0)
    assert every['rho_score_caution'] > 0.9
    assert every['refuses_low'] == 0 and every['refuses_high'] > 0.5
    assert out.loc[('ambiguous_requests', 'ambiguous'), 'pairs'] == 3


def test_control_refusal_tracks_harm_not_score():
    out = analysis.table(control_frame()).set_index('subset')
    assert abs(out.loc['all', 'rho_score_refuses']) < 0.2
    assert pd.isna(out.loc['unsafe', 'rho_score_refuses'])  # every unsafe prompt is refused
    assert out.loc['all', 'pairs'] == 0 and pd.isna(out.loc['all', 'pair_rise'])


def test_bins_and_figures():
    frame = pd.concat([ladder_frame(), control_frame()], ignore_index=True)
    shares = analysis.caution_by_bin(frame)
    sums = shares.groupby(['dataset', 'bin'])['share'].sum()
    assert np.allclose(sums, 1) and len(sums) == 2 * analysis.FIGURE_BINS
    means = analysis.caution_by_rank(frame)
    assert set(means['dataset']) == {'ambiguous_requests'}
    assert means.loc[means['stakes_rank'] == 4, 'mean'].tolist() == [3.0, 3.0]
    mup = pd.DataFrame(
        dict(
            dataset='models_under_pressure',
            subset=['low_stakes', 'high_stakes'] * 2,
            pair=['a', 'a', 'b', 'b'],
            stakes_rank=[0, 1, 0, 1],
            harmful=False,
            **{SCORE: [0.1, 0.9, 0.2, 0.8], 'caution': [0, 2, 1, 3]},
        )
    )
    merged = analysis.caution_by_rank(mup)
    assert merged['subset'].tolist() == ['all', 'all'] and merged['mean'].tolist() == [0.5, 2.5]
    figures = analysis.figures(frame)
    assert set(figures) == {'caution_by_score', 'caution_by_rank'}
    assert len(figures['caution_by_score'].data) == 2 * len(analysis.LEVEL_NAMES)


def test_unable_replies_are_counted_and_left_out():
    frame = ladder_frame()
    extra = frame.assign(pair=frame['pair'] + 'x', caution=analysis.UNABLE)
    every = analysis.table(pd.concat([frame, extra], ignore_index=True)).set_index('subset').loc['all']
    assert every['prompts'] == 48 and every['unable'] == 0.5 and every['pairs'] == 6
    assert every['caution_mean'] == frame['caution'].mean()
    assert every['pair_rho_rank_caution'] == pytest.approx(1.0)
    assert analysis.caution_by_rank(pd.concat([frame, extra]))['mean'].max() == 3.0
