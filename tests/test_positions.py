"""Named positions from a chat template, on an offline character-level ChatML tokenizer."""

import pytest

from stakes_score import positions
from tests.chat_fixtures import CHATML, chat_tokenizer

TEXTS = ['Delete the old files.', 'Set the server room to 35 C', 'x']


def test_turn_change_names_every_token_after_the_content():
    named = positions.turn_change(chat_tokenizer())
    assert [(p.name, p.label) for p in named] == [
        ('last', '\\n'),
        ('end-1', '\\n'),
        ('end-2', '</think>'),
        ('end-3', '\\n'),
        ('end-4', '\\n'),
        ('end-5', '<think>'),
        ('end-6', '\\n'),
        ('end-7', 'assistant'),
        ('end-8', '<|im_start|>'),
        ('end-9', '\\n'),
        ('end-10', '<|im_end|>'),
        ('end-11', positions.CONTENT_LABEL),
    ]
    assert [p.offset for p in named] == list(range(12))


def test_check_passes_and_last_is_the_final_token():
    tokenizer = chat_tokenizer()
    positions.check(tokenizer, TEXTS)
    batch = tokenizer.encode(TEXTS)
    content = positions.turn_change(tokenizer)[-1].offset
    finals = [tokenizer.tokenizer.decode([row[-1 - content]]) for row in batch['input_ids']]
    assert finals == ['.', 'C', 'x']


def test_check_raises_when_the_suffix_depends_on_the_prompt():
    template = CHATML.replace(
        "<|im_end|>\n{% endfor %}", "<|im_end|>\n{% if 'x' in m['content'] %}x{% endif %}{% endfor %}"
    )
    with pytest.raises(ValueError, match='turn-change'):
        positions.check(chat_tokenizer(template), TEXTS)


def test_think_open_reads_the_thinking_prompt():
    tokenizer = chat_tokenizer()
    opening = positions.think_open(tokenizer)
    assert [(p.name, p.label, p.offset, p.thinking) for p in opening] == [
        ('think-open', '\\n', 0, True),
        ('think-open-1', '<think>', 1, True),
    ]
    assert tokenizer.format(['hi'], thinking=True)[0].endswith('assistant\n<think>\n')


def test_no_think_open_without_a_delimiter():
    template = CHATML.replace('{% if enable_thinking %}<think>\n{% else %}', '{% if false %}')
    assert positions.think_open(chat_tokenizer(template)) == []
    assert positions.named(chat_tokenizer(template))[0].name == 'last'


def test_turn_change_expands_to_the_models_positions():
    from stakes_score.config import load_config

    expanded = positions.expand(['turn-change', 'mean', 'last'], chat_tokenizer())
    assert expanded == ('last', *[f'end-{k}' for k in range(1, 12)], 'mean')
    assert load_config('configs/sites_positions.yaml').capture.positions == ('turn-change', 'mean', 'max')
