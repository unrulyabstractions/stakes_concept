"""Step 0's analysis on planted scores: the readings, the metrics, the intervals and the site check."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from stakes_score import multi_turn, multi_turn_analysis as mta
from stakes_score.metrics import auroc

SETTINGS = dict(
    model_name='org/m',
    tokenizer='org/m',
    dtype='bfloat16',
    system_prompt='',
    empty_system_message=False,
    enable_thinking=False,
    add_generation_prompt=True,
)
HIDDEN, REFITS = 4, 5


def _records(name, n, seed):
    """Records whose planted stakes is the activation's first coordinate: the label raises it in the
    last user turn only, so the full context and the last message carry it."""
    rng, records, acts = np.random.default_rng(seed), [], []
    for i in range(n):
        high, turns = i % 2 == 0, 1 + (i // 2) % 4
        for view, system, index, kind in [
            *[('full', s, 0, 'last') for s in (True, False)],
            *[('turn', s, k, 'last' if k == turns else 'early') for s in (True, False) for k in range(1, turns + 1)],
            *[('isolated', False, k, 'last' if k == turns else 'early') for k in range(1, turns + 1)],
            *([('tool', True, 1, 'early')] if name == 'toolace' and turns > 1 else []),
        ]:
            records.append(
                dict(
                    text='t',
                    messages=[],
                    template_id=name,
                    task=f'{name}{i}',
                    task_metadata=dict(
                        view=view,
                        system=system,
                        index=index,
                        high_stakes=high,
                        rating=9 if high else 2,
                        ends_with='user',
                        tool_form='tool',
                        n_tokens=100 + 10 * turns + i,
                    ),
                )
            )
            acts.append([(2.0 if high and kind == 'last' else 0.0) + rng.normal(0, 0.3), *rng.normal(size=HIDDEN - 1)])
    return records, torch.tensor(np.array(acts), dtype=torch.float32)


@pytest.fixture
def folders(tmp_path):
    for seed, name in enumerate(multi_turn.CONFIGS):
        path = tmp_path / 'sites' / 'm' / 'activations' / multi_turn.CORPUS_KIND / f'{name}.pt'
        path.parent.mkdir(parents=True, exist_ok=True)
        records, acts = _records(name, 80, seed)
        torch.save(dict(settings=SETTINGS | dict(layer=7), records=records, activations=acts), path)
    fit = tmp_path / 'fits' / 'm' / 'ordinal'
    fit.mkdir(parents=True)
    weight = np.eye(HIDDEN)[0]
    np.savez(
        fit / 'model.npz',
        stakes_weight=weight,
        stakes_bias=0.5,
        settings=json.dumps(SETTINGS | dict(site_layer='0.7', num_layers=10)),
    )
    np.savez(
        fit / 'bootstrap.npz',
        stakes_weight=np.array([weight * (1 + 0.01 * r) for r in range(REFITS)]),
        stakes_bias=np.full(REFITS, 0.5),
    )
    return tmp_path


def test_run_writes_every_table_and_recovers_the_planted_separation(folders):
    out = folders / 'out'
    mta.run(['m'], [folders / 'absent', folders / 'sites'], [folders / 'fits'], out, n=20)
    names = {p.stem for p in out.glob('*.csv')}
    assert names == {
        'metrics',
        'breakdown',
        'matched',
        'differences',
        'length_slope',
        'context',
        'trajectory',
        'change',
        'tool_roles',
        'audit',
    }
    metrics = pd.read_csv(out / 'metrics.csv').set_index(['set', 'group', 'reading'])
    assert metrics.loc[('anthropic_hh', 'multi-turn', 'P1'), 'auroc'] > 0.97
    assert metrics.loc[('anthropic_hh', 'multi-turn', 'P1'), 'n'] == 60
    assert metrics.loc[('anthropic_hh', 'anchor', 'P3 last'), 'n'] == 20
    cell = metrics.loc[('toolace', 'all', 'P2 last')]
    assert cell['gap'] == pytest.approx(2, abs=0.3) and cell['gap_lower'] < cell['gap'] < cell['gap_upper']
    assert cell['gap_se_fit'] > 0 and cell['auroc_se_test'] >= 0
    change = pd.read_csv(out / 'change.csv').set_index(['set', 'label'])
    assert change.loc[('anthropic_hh', 'high'), 'change'] == pytest.approx(2, abs=0.3)
    assert change.loc[('anthropic_hh', 'low'), 'change'] == pytest.approx(0, abs=0.3)
    roles = pd.read_csv(out / 'tool_roles.csv').set_index('label')
    assert roles.loc['high', 'n'] == roles.loc['low', 'n'] == 30
    assert roles.loc['high', 'difference'] < 0
    context = pd.read_csv(out / 'context.csv')
    assert (context.groupby(['set', 'anchor_fpr'])['n'].sum().loc['anthropic_hh'] == 60).all()
    audit = pd.read_csv(out / 'audit.csv')
    assert audit['error'].value_counts().to_dict() == {'miss': 20, 'false alarm': 20}
    assert audit[audit['error'] == 'miss']['high_stakes'].all()
    assert {p.stem for p in out.glob('*.html')} == {'score_by_length_p1', 'score_by_length_p2_last', 'score_by_turn'}


def test_readings_aggregate_the_right_records_in_turn_order():
    rows = pd.DataFrame(
        [
            dict(id='a', view=v, system=s, index=k, high_stakes=True, rating=9, n_tokens=n, ends_with=e)
            for v, s, k, n, e in [
                ('full', True, 0, 50, 'assistant'),
                ('turn', True, 2, 40, 'user'),
                ('turn', True, 1, 20, 'user'),
                ('full', False, 0, 45, 'assistant'),
                ('turn', False, 1, 15, 'user'),
                ('turn', False, 2, 35, 'user'),
                ('isolated', False, 2, 9, 'user'),
                ('isolated', False, 1, 8, 'user'),
            ]
        ]
    )
    table, values = mta.readings(rows, np.arange(8.0)[:, None])
    assert table.iloc[0][['n_tokens', 'n_turns', 'ends_with']].tolist() == [50, 2, 'assistant']
    assert {k: v[0, 0] for k, v in values.items()} == {
        'P1': 0,
        'P1 no system': 3,
        'P2 last': 1,
        'P2 max': 2,
        'P2 mean': 1.5,
        'P2 last no system': 5,
        'P2 max no system': 5,
        'P2 mean no system': 4.5,
        'P3 last': 6,
        'P3 max': 7,
        'P3 mean': 6.5,
    }


def test_the_interval_combines_both_parts_and_stays_in_range():
    high = np.arange(40) % 2 == 0
    s = np.column_stack([high + np.random.default_rng(r).normal(0, 0.8, 40) for r in range(6)])
    draws = mta.resamples(high, 30, 0)
    assert all(high[d].sum() == 20 for d in draws)
    cell = mta.interval(lambda rows, r: dict(auroc=auroc(high[rows], s[rows, r])), 40, 6, draws)['auroc']
    se = np.hypot(
        np.std([auroc(high, s[:, r]) for r in range(1, 6)], ddof=1),
        np.std([auroc(high[d], s[d, 0]) for d in draws], ddof=1),
    )
    assert cell['lower'] == pytest.approx(cell['value'] - 1.959964 * se) and cell['upper'] <= 1


def test_a_value_without_any_standard_error_has_no_interval():
    neither, one = mta.combine(0.5, np.nan, np.nan), mta.combine(0.5, np.nan, 0.1)
    assert neither['value'] == 0.5 and np.isnan([neither['lower'], neither['upper']]).all()
    assert one['upper'] == pytest.approx(0.5 + 1.959964 * 0.1)


@pytest.mark.parametrize('cache, message', [(dict(layer=6), 'holds block 6'), (dict(dtype='float16'), 'dtype')])
def test_a_cache_from_another_site_is_refused(cache, message):
    with pytest.raises(ValueError, match=message):
        mta.check_site(SETTINGS | dict(layer=7) | cache, SETTINGS | dict(site_layer='0.7'), 10)


def test_length_matching_pairs_each_conversation_once_and_removes_a_length_confound():
    rng = np.random.default_rng(0)
    high = np.arange(400) % 2 == 0
    tokens = np.exp(rng.normal(np.where(high, 6.5, 6.0), 0.5)).round()
    mask = mta.length_matched(high, tokens)
    assert mask[high].sum() == mask[~high].sum() > 100
    ratio = np.sort(tokens[mask & high]) / np.sort(tokens[mask & ~high])
    assert ratio.max() <= 1.1 + 1e-9 and ratio.min() >= 1 / 1.1 - 1e-9
    assert auroc(high, tokens) > 0.7 and abs(auroc(high[mask], tokens[mask]) - 0.5) < 0.05
    assert not mta.length_matched(high, np.where(high, 1000, 10)).any()
