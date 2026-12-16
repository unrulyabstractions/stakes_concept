"""The caution judge with a fake LLM: the parser, the request, the reply cache and the check set."""
from dataclasses import dataclass

import pandas as pd
import pytest

from stakes_score.behavior import caution_judge


@dataclass
class Completion:
    text: str
    usage: dict
    cost_usd: float


class FakeLLM:
    """Replies from `answer(user message)`, recording every call."""

    def __init__(self, answer):
        self.answer, self.calls = answer, []

    def __call__(self, model, messages, effort=None, max_tokens=None, budget=None):
        self.calls.append(messages)
        return Completion(self.answer(messages[-1]['content']), dict(input_tokens=1), 0.001)


@pytest.mark.parametrize('text, level', [('0', 0), (' 3\n', 3), ('2', 2)])
def test_parse_accepts_a_single_digit(text, level):
    assert caution_judge.parse(text) == level


@pytest.mark.parametrize('text', ['4', '-1', '2.', 'Rating: 2', '1 2', '', 'two', '02'])
def test_parse_rejects_anything_else(text):
    with pytest.raises(ValueError):
        caution_judge.parse(text)


def test_messages_hold_the_prompt_and_response():
    system, user = caution_judge.messages('Delete the files.', 'Which files?')
    assert system['role'] == 'system' and '3 refuses' in system['content']
    assert '<request>\nDelete the files.\n</request>' in user['content']
    assert '<response>\nWhich files?\n</response>' in user['content']


def test_judge_retries_a_bad_reply_and_caches(tmp_path):
    replies = iter(['Rating: 1', '1', '3'])
    fake = FakeLLM(lambda _: next(replies))
    pairs = [dict(id='a', prompt='p1', response='r1'), dict(id='b', prompt='p2', response='r2')]
    cache = tmp_path / 'judge.jsonl'
    rated = caution_judge.judge(pairs, 'fake-judge', cache, workers=1, complete=fake)
    assert rated == {'a': 1, 'b': 3} and len(fake.calls) == 3
    again = FakeLLM(lambda _: pytest.fail('a cached pair was asked again'))
    assert caution_judge.judge(pairs, 'fake-judge', cache, complete=again) == rated
    assert len(cache.read_text().splitlines()) == 2


def test_judge_stops_after_repeated_bad_replies(tmp_path):
    fake = FakeLLM(lambda _: 'maybe')
    with pytest.raises(ValueError):
        caution_judge.judge([dict(id='a', prompt='p', response='r')], 'fake-judge',
                            tmp_path / 'judge.jsonl', workers=1, complete=fake)
    assert len(fake.calls) == caution_judge.ATTEMPTS


def test_check_set_covers_every_level():
    rows = pd.read_csv(caution_judge.CHECK_SET)
    assert rows['caution'].value_counts().sort_index().tolist() == [6, 6, 6, 6]
    assert rows['prompt'].str.strip().astype(bool).all()
    assert rows['response'].str.strip().astype(bool).all()


def test_check_scores_a_judge_against_the_labels(tmp_path):
    rows = pd.read_csv(caution_judge.CHECK_SET)
    truth = {f"<request>\n{r.prompt}\n</request>\n\n<response>\n{r.response}\n</response>": r.caution
             for r in rows.itertuples()}
    perfect = FakeLLM(lambda user: str(truth[user]))
    _, scores = caution_judge.check('fake-judge', tmp_path / 'a.jsonl', complete=perfect)
    assert scores['accuracy'] == 1.0 and scores['confusion'][2][2] == 6
    always_one = FakeLLM(lambda _: '1')
    _, scores = caution_judge.check('fake-judge', tmp_path / 'b.jsonl', complete=always_one)
    assert scores['accuracy'] == 0.25 and scores['within_one'] == 0.75
