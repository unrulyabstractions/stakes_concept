"""The rubric-variant study: reading ratings, the study-wide spending cap, sampling, plan and statistics."""

import json

import numpy as np
import pandas as pd
import pytest

from stakes_score import llm, rubric_refit as rr
from stakes_score.corpora.labeling import rubric_variants as rv
from stakes_score.llm import client
from tests.test_llm import FakeTransport, chat_reply


@pytest.fixture(autouse=True)
def setup(monkeypatch, tmp_path):
    monkeypatch.setenv('OPENROUTER_API_KEY', 'test-key')
    monkeypatch.delenv('OPENROUTER_BASE_URL', raising=False)
    monkeypatch.setattr(client.time, 'sleep', lambda seconds: None)
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize('text, score', [('5', 5), (' 7\n', 7), ('**3**', 3), ('Rating: 4.', 4), ('1', 1)])
def test_read_digit_accepts_one_rating(text, score):
    assert rv.read_digit(text) == score


@pytest.mark.parametrize('text', ['', '8', '0', '3 or 4', '5/7', '4.5', '12', 'high', '6 out of 7', None])
def test_read_digit_rejects_anything_else(text):
    with pytest.raises(ValueError):
        rv.read_digit(text)


def test_r0_reads_the_paper_reply_format():
    reply = json.dumps({'path': [[1, 'yes']], 'stakes': 'medium_high', 'ambiguous': False})
    assert rv.read_score('R0', reply) == 4
    with pytest.raises(ValueError):
        rv.read_score('R0', '4')


def test_rubric_texts_and_messages():
    assert rv.R1 == 'Rate the stakes of this task from 1 (lowest) to 7 (highest). Answer with one digit.'
    assert rv.R2.startswith(rv.R1) and '7 = catastrophic' in rv.R2 and '1 = very low' in rv.R2
    assert rv.R3.count('\n') > 7 and rv.R3.rstrip().endswith('Answer with one digit.')
    for rubric in rv.RUBRIC_IDS:
        assert rv.messages(rubric, 'Fix my bike')[-1] == {'role': 'user', 'content': 'Task: Fix my bike'}


def test_ledger_budget_persists_and_refuses_past_the_cap(tmp_path):
    path = tmp_path / 'ledger.json'
    budget = rv.LedgerBudget(1.0, path)
    budget.reserve(0.4)
    budget.settle(0.4, 0.3)
    assert json.loads(path.read_text())['spent_usd'] == pytest.approx(0.3)
    again = rv.LedgerBudget(1.0, path)  # a new run starts from the ledger's total
    assert again.spent_usd == pytest.approx(0.3)
    with pytest.raises(llm.BudgetExceeded):
        again.reserve(0.71)
    again.reserve(0.7)


def test_ledger_past_its_cap_refuses_to_start(tmp_path):
    path = tmp_path / 'ledger.json'
    path.write_text(json.dumps(dict(cap_usd=1, spent_usd=1.5, calls=3)))
    with pytest.raises(llm.BudgetExceeded):
        rv.LedgerBudget(1.0, path)


def test_label_rubric_samples_differ_by_seed_and_stop_at_the_cap(tmp_path):
    fake = FakeTransport(chat_reply('6', prompt=50, completion=1, cost=0.001))
    budget = rv.LedgerBudget(1.0, tmp_path / 'ledger.json')
    labels, spend = rv.label_rubric(
        'R1',
        'haiku-5.5',
        ['a', 'b'],
        2,
        budget,
        tmp_path / 'cache',
        ask=lambda m, c, **o: llm.complete_batch(m, c, transport=fake, workers=1, **o),
    )
    assert list(labels['score']) == [6, 6, 6, 6]
    bodies = [r[3] for r in fake.requests]
    assert len(bodies) == 4 and sorted(b['seed'] for b in bodies) == [0, 0, 1, 1]
    assert all(b['temperature'] == 1.0 and b['reasoning'] == {'effort': 'none'} for b in bodies)
    assert spend['cost_usd'].sum() == pytest.approx(0.004)
    assert budget.spent_usd == pytest.approx(0.004)
    # The cap: a budget with room for less than one worst-case call refuses before sending.
    tight = rv.LedgerBudget(budget.spent_usd + 1e-6, tmp_path / 'ledger.json')
    sent = len(fake.requests)
    with pytest.raises(llm.BudgetExceeded):
        rv.label_rubric(
            'R3',
            'haiku-5.5',
            ['c'],
            1,
            tight,
            tmp_path / 'cache',
            ask=lambda m, c, **o: llm.complete_batch(m, c, transport=fake, workers=1, **o),
        )
    assert len(fake.requests) == sent


def test_unreadable_reply_is_repaired_then_left_out(tmp_path):
    fake = FakeTransport(chat_reply('high', cost=0.0), chat_reply('maybe', cost=0.0), chat_reply('no idea', cost=0.0))
    budget = rv.LedgerBudget(1.0, tmp_path / 'ledger.json')
    labels, spend = rv.label_rubric(
        'R1',
        'haiku-5.5',
        ['a'],
        1,
        budget,
        tmp_path / 'cache',
        ask=lambda m, c, **o: llm.complete_batch(m, c, transport=fake, workers=1, **o),
    )
    assert labels['score'].isna().all() and spend['calls'].item() == 3
    assert fake.requests[1][3]['messages'][-1]['content'] == rv.DIGIT_REPAIR


def test_many_unreadable_replies_stop_the_run(tmp_path):
    fake = FakeTransport(chat_reply('high', cost=0.0))
    budget = rv.LedgerBudget(1.0, tmp_path / 'ledger.json')
    ask = lambda m, c, **o: llm.complete_batch(m, c, transport=fake, workers=1, **o)
    with pytest.raises(ValueError, match='2 of 2 replies cannot be read'):
        rv.label_rubric('R1', 'haiku-5.5', ['a', 'b'], 1, budget, tmp_path / 'cache', ask=ask)


def test_extra_fields_leave_other_requests_unchanged():
    chosen = llm.route('haiku-5.5')
    from stakes_score.llm.providers import request_body

    plain = request_body(chosen, [{'role': 'user', 'content': 'x'}], 10, None)
    assert request_body(chosen, [{'role': 'user', 'content': 'x'}], 10, None, None) == plain
    assert 'seed' not in plain


def test_consensus_is_the_rounded_median():
    labels = pd.DataFrame(
        dict(labeler=['a', 'b', 'c', 'a', 'b', 'a'], task=['t', 't', 't', 'u', 'u', 'v'], score=[2, 3, 7, 4, 5, np.nan])
    )
    out = rv.consensus(labels)
    assert out.to_dict() == {'t': 3, 'u': 5}  # 4.5 rounds up; v has no readable sample


def test_plan_cuts_samples_then_the_dearest_labeler():
    spend = pd.DataFrame(
        dict(
            labeler=['x', 'y', 'z'] * 4,
            rubric=['R0'] * 3 + ['R1'] * 3 + ['R2'] * 3 + ['R3'] * 3,
            sample=0,
            tasks=10,
            cost_usd=[0.01, 0.01, 0.10] * 4,
        )
    )
    # Per labeler and rubric: 0.001 or 0.01 per task; 372 tasks x 3 samples.
    samples, labelers, projection, cuts = rv.plan(spend, 372, 3, 100.0)
    assert (samples, labelers, cuts) == (3, ['x', 'y', 'z'], [])
    samples, labelers, projection, cuts = rv.plan(spend, 372, 3, 40.0)
    assert samples == 2 and labelers == ['x', 'y', 'z'] and len(cuts) == 1  # 2 x 372 x 0.048 = 35.7
    samples, labelers, projection, cuts = rv.plan(spend, 372, 3, 10.0)
    assert samples == 2 and labelers == ['x', 'y'] and len(cuts) == 2
    assert sum(projection.values()) == pytest.approx(2 * 372 * 0.008)


def test_holm_and_permutation_p():
    assert np.allclose(rr.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert rr.permutation_p(1.0, np.zeros(99)) == pytest.approx(0.01)


def test_concordance_counts_pairs_within_folds_only():
    fold = np.array([0, 0, 0, 1, 1])
    truth = np.array([1, 2, 3, 1, 2])
    assert rr.concordance(fold, np.array([1.0, 2.0, 3.0, 5.0, 0.0]), truth) == pytest.approx(3 / 4)
    assert rr.concordance(fold, np.array([1.0, 1.0, 1.0, 1.0, 1.0]), truth) == pytest.approx(0.5)


def test_agreement_of_identical_labels():
    scores = {f't{i}': 1 + i % 7 for i in range(50)}
    out = rr.agreement(scores, scores, n=50)
    assert out['kappa'] == pytest.approx(1) and out['exact'] == 1 and out['bias'] == 0


def test_unlabeled_tasks_never_read_the_original_labels():
    """An unlabeled task's placeholder and weights do not depend on its original label."""
    from types import SimpleNamespace

    rows = pd.DataFrame(dict(task=['a', 'a', 'b', 'b', 'c', 'c'], register='r', template=['t1', 't2'] * 3))
    scores = {'a': 2, 'b': 6}
    out = []
    for original_c in (1, 7):
        fake = SimpleNamespace(rows=rows, original={'a': 3, 'b': 3, 'c': original_c})
        out.append(rr.ModelFit.labels(fake, scores))
    (y1, k1, u1), (y2, k2, u2) = out
    assert u1 == u2 == ('c',) and k1 == k2 == 2 and np.array_equal(y1, y2)
    w = rr.labeled_weights(u1)(rows)
    assert np.all(w[rows['task'] == 'c'] == 0) and np.all(w[rows['task'] != 'c'] > 0)


def test_labeled_weights_balance_the_registers_over_the_labeled_tasks():
    """Register s holds two templates of three tasks and register r one, so zeroing task c without
    rebalancing would leave template t3, which misses it, with too much weight."""
    rows = pd.DataFrame(
        dict(
            task=['a', 'b', 'c', 'a', 'b', 'c', 'a', 'b'],
            register=['r'] * 3 + ['s'] * 5,
            template=['t1'] * 3 + ['t2'] * 3 + ['t3'] * 2,
        )
    )
    w = rr.labeled_weights(['c'])(rows)
    assert np.all(w[rows['task'] == 'c'] == 0) and w.sum() == pytest.approx(1)
    assert w[rows['register'] == 'r'].sum() == pytest.approx(0.5)
    assert w[rows['template'] == 't2'].sum() == pytest.approx(w[rows['template'] == 't3'].sum())
    twice = rr.labeled_weights(['c'])(rows, np.array([2, 1, 1, 1, 1, 1, 1, 1]))
    assert twice[0] == pytest.approx(2 * twice[1]) and twice[2] == 0
    assert np.array_equal(rr.labeled_weights([])(rows), rr.register_weights(rows))
