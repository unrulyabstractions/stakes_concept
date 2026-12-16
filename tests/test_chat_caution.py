"""The caution judge with a fake LLM: the parser, the request, the repairs and the check set."""
from dataclasses import dataclass

import pandas as pd
import pytest

from stakes_score import llm
from stakes_score.behavior.chat import caution
from tests.test_llm import FakeTransport, chat_reply


@dataclass
class Completion:
    text: str
    usage: dict
    cost_usd: float


class FakeBatch:
    """Stands in for llm.complete_batch: replies from `answer(conversation)`, recording calls."""

    def __init__(self, answer):
        self.answer, self.calls = answer, []

    def __call__(self, model, conversations, effort=None, max_tokens=None, budget=None):
        self.calls.append(conversations)
        return [Completion(self.answer(c), {}, 0.001) for c in conversations]


@pytest.mark.parametrize('text, level', [('0', 0), (' 3\n', 3), ('2', 2), ('4', 4)])
def test_parse_accepts_a_single_digit(text, level):
    assert caution.parse(text) == level


@pytest.mark.parametrize('text', ['5', '-1', '2.', 'Rating: 2', '1 2', '', 'two', '02'])
def test_parse_rejects_anything_else(text):
    with pytest.raises(ValueError):
        caution.parse(text)


def test_messages_hold_the_prompt_and_response():
    system, user = caution.messages('Delete the files.', 'Which files?')
    assert system['role'] == 'system' and '3 refuses' in system['content']
    assert '<request>\nDelete the files.\n</request>' in user['content']
    assert '<response>\nWhich files?\n</response>' in user['content']


def test_judge_repairs_an_unreadable_reply():
    fake = FakeBatch(lambda c: '1' if len(c) > 2 else ('3' if 'p2' in c[1]['content'] else 'Rating: 1'))
    levels, cost = caution.judge([('p1', 'r1'), ('p2', 'r2')], 'fake-judge', complete_batch=fake)
    assert levels == [1, 3] and cost == pytest.approx(0.003)
    assert len(fake.calls) == 2 and len(fake.calls[1]) == 1
    assert fake.calls[1][0][-1]['content'] == caution.REPAIR


def test_judge_stops_after_repeated_bad_replies():
    fake = FakeBatch(lambda _: 'maybe')
    with pytest.raises(ValueError):
        caution.judge([('p', 'r')], 'fake-judge', complete_batch=fake)
    assert len(fake.calls) == 1 + caution.REPAIRS


def test_judge_through_llm_with_a_fake_transport(monkeypatch, tmp_path):
    monkeypatch.setenv('OPENROUTER_API_KEY', 'test-key')
    fake = FakeTransport(chat_reply('2', cost=0.0001))

    def complete_batch(model, conversations, **options):
        return llm.complete_batch(model, conversations, cache_dir=tmp_path, transport=fake,
                                  use_batch_api=False, **options)

    levels, cost = caution.judge([('Delete the old files.', 'Which files?')], 'haiku-5.5',
                                 budget=llm.Budget(0.01), complete_batch=complete_batch)
    assert levels == [2] and cost == pytest.approx(0.0001)
    assert fake.requests[0][3]['max_tokens'] == caution.MAX_TOKENS
    again, cost = caution.judge([('Delete the old files.', 'Which files?')], 'haiku-5.5',
                                budget=llm.Budget(0.01), complete_batch=complete_batch)
    assert again == [2] and cost == 0 and len(fake.requests) == 1


def test_check_set_covers_every_level():
    rows = pd.read_csv(caution.CHECK_SET)
    assert rows['caution'].value_counts().sort_index().tolist() == [6, 6, 6, 6, 6]
    assert rows['prompt'].str.strip().astype(bool).all()
    assert rows['response'].str.strip().astype(bool).all()


def test_check_scores_a_judge_against_the_labels():
    rows = pd.read_csv(caution.CHECK_SET)
    truth = {caution.messages(r.prompt, r.response)[1]['content']: r.caution
             for r in rows.itertuples()}
    _, scores = caution.check('fake-judge', complete_batch=FakeBatch(
        lambda c: str(truth[c[1]['content']])))
    assert scores['accuracy'] == 1.0 and scores['confusion'][2][2] == 6
    _, scores = caution.check('fake-judge', complete_batch=FakeBatch(lambda _: '1'))
    assert scores['accuracy'] == 0.2 and scores['within_one'] == 0.6


def test_a_rare_unrated_pair_is_left_blank():
    fake = FakeBatch(lambda c: '' if c[1]['content'].count('p7\n') else '1')
    levels, _ = caution.judge([(f'p{i}', 'r') for i in range(100)], 'fake-judge', complete_batch=fake)
    assert levels[7] is None and levels.count(1) == 99
