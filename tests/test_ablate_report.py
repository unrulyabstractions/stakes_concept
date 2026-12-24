"""The ablation report: the low and high Situated context parts, the effects, their intervals, the rank
among the removals, and the readout's contrast with the random removals."""

import numpy as np
import pandas as pd

from stakes_score.behavior.chat import ablate, ablate_report


PAIR = lambda i: f'{i[0]}{int(i[1:]) // 2}'  # two prompts to a group


def clusters(frame):
    return frame.drop_duplicates('id').set_index('id')['pair']


def sets():
    situated = [dict(id=f's{k}', subset='ladder', stakes_rank=1 + k % 4) for k in range(16)]
    situated += [dict(id=f'n{k}', subset='neutral', stakes_rank=None) for k in range(4)]
    ambiguous = [dict(id=f'a{k}', subset='ambiguous', stakes_rank=1 + k % 4) for k in range(8)]
    return {'ambiguous_requests': ambiguous, 'situated_context': situated}


def rows(readout_shift=1.0, high_only=False):
    rng = np.random.default_rng(0)
    out = []
    for name, records in sets().items():
        for r in records:
            base = rng.normal()
            high = r['stakes_rank'] in (3, 4) and r['subset'] == 'ladder'
            for direction in (ablate.UNABLATED, 'readout', 'random_0', 'random_1'):
                shift = readout_shift if direction == 'readout' and (high or not high_only) else 0.0
                noise = 0.0 if direction == ablate.UNABLATED else rng.normal() * 0.05
                out.append(
                    dict(
                        id=r['id'], pair=PAIR(r['id']), dataset=name, direction=direction, expected=base + shift + noise
                    )
                )
    return pd.DataFrame(out)


def test_the_parts_split_the_ladder_by_rank_and_leave_the_controls_out():
    got = ablate_report.parts(rows(), sets())
    assert set(got) == {'all', 'ambiguous_requests', 'situated_context', 'situated_low', 'situated_high'}
    low = set(got['situated_low']['id'])
    high = set(got['situated_high']['id'])
    assert low == {f's{k}' for k in range(16) if k % 4 in (0, 1)}
    assert high == {f's{k}' for k in range(16) if k % 4 in (2, 3)}
    assert not (low & high) and not any(i.startswith('n') for i in low | high)


def test_summarize_finds_a_planted_readout_effect_and_ranks_it_first():
    frame = rows(readout_shift=1.0)
    wide = frame.pivot(index='id', columns='direction', values='expected')
    effects = wide.drop(columns=ablate.UNABLATED).sub(wide[ablate.UNABLATED], axis=0)
    got = {
        r['direction']: r
        for r in ablate_report.summarize(effects, wide[ablate.UNABLATED], clusters(frame), resamples=2000)
    }
    assert got['readout']['rank'] == 1 and got['readout']['of'] == 3
    assert abs(got['readout']['effect'] - 1.0) < 0.05
    assert got['readout']['low'] < 1.0 < got['readout']['high']
    assert got['readout']['vs_low'] > 0.8
    assert 'vs_random' not in got['random_0']
    assert got['random_0']['low'] < 0 < got['random_0']['high'] or abs(got['random_0']['effect']) < 0.05


def test_summarize_reports_no_contrast_where_there_is_no_effect():
    frame = rows(readout_shift=0.0)
    wide = frame.pivot(index='id', columns='direction', values='expected')
    effects = wide.drop(columns=ablate.UNABLATED).sub(wide[ablate.UNABLATED], axis=0)
    got = {
        r['direction']: r
        for r in ablate_report.summarize(effects, wide[ablate.UNABLATED], clusters(frame), resamples=2000)
    }
    assert got['readout']['vs_low'] < 0 < got['readout']['vs_high']


def test_the_effect_lands_only_in_the_high_part_when_planted_there():
    frame = rows(readout_shift=1.0, high_only=True)
    found = {}
    for part, chosen in ablate_report.parts(frame, sets()).items():
        wide = chosen.pivot(index='id', columns='direction', values='expected')
        effects = wide.drop(columns=ablate.UNABLATED).sub(wide[ablate.UNABLATED], axis=0)
        found[part] = {
            r['direction']: r for r in ablate_report.summarize(effects, wide[ablate.UNABLATED], clusters(frame), 2000)
        }
    assert found['situated_high']['readout']['vs_low'] > 0.8
    assert found['situated_low']['readout']['vs_low'] < 0 < found['situated_low']['readout']['vs_high']


def test_the_bootstrap_resamples_whole_prompt_groups():
    """Two prompts that always move together carry the information of one, so the interval must not shrink."""
    ids = [f'a{k}' for k in range(40)]
    effect = pd.Series(np.repeat(np.random.default_rng(1).normal(size=20), 2), index=ids)
    pairs = pd.Series([PAIR(i) for i in ids], index=ids)
    width = lambda of: np.subtract(
        *[ablate_report.summarize(effect.to_frame('readout'), effect, of)[0][k] for k in ('high', 'low')]
    )
    assert width(pairs) > 1.25 * width(pd.Series(ids, index=ids))


def test_an_unrated_prompt_leaves_only_the_condition_that_lacks_it():
    table = pd.DataFrame(
        dict(readout=[1.0, 1.0, 1.0, 1.0], random_0=[np.nan, 0.0, 0.0, 0.0], random_1=[0.5, 0.5, 0.5, np.nan]),
        index=list('abcd'),
    )
    unablated = pd.Series([0.0, 1.0, 2.0, 3.0], index=list('abcd'))
    got = {
        r['direction']: r for r in ablate_report.summarize(table, unablated, pd.Series(list('abcd'), list('abcd')), 50)
    }
    assert [got[d]['prompts'] for d in ('readout', 'random_0', 'random_1')] == [4, 3, 3]
    assert all(r['unablated'] == 1.5 for r in got.values())
    assert got['readout']['vs_random'] == np.mean([1 - 0.5, 1 - 0.25, 1 - 0.25, 1 - 0.0])


def test_the_command_line_has_the_report_step():
    args = ablate.parser().parse_args(['report', '--models', 'M'])
    assert args.step == 'report' and args.models == ['M'] and args.datasets == list(ablate.DATASETS)
