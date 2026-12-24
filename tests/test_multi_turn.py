"""The multi-turn sets (stakes_score/multi_turn.py): views, tool forms, the loss check and the capture."""

import numpy as np
import pytest
import torch

from stakes_score import models, multi_turn, sites
from tests.chat_fixtures import CHATML, chat_tokenizer

CALL = [
    dict(role='system', content='tools'),
    dict(role='user', content='first'),
    dict(role='assistant', content='[f(x=1)]'),
    dict(role='tool', content='{"r": 2}'),
    dict(role='assistant', content='two'),
    dict(role='user', content='second'),
    dict(role='assistant', content='bye'),
]


def _row(messages=CALL, task='a', label='high-stakes'):
    return multi_turn.conversation(dict(ids=task, labels=label, scale_labels=9, inputs=messages))


def test_views_cover_every_prefix_with_and_without_the_system_prompt():
    found = [(v, s, k, len(m)) for v, s, k, m in multi_turn.views(CALL)]
    assert found == [
        ('full', True, 0, 7),
        ('turn', True, 1, 2),
        ('turn', True, 2, 6),
        ('full', False, 0, 6),
        ('turn', False, 1, 1),
        ('turn', False, 2, 5),
        ('isolated', False, 1, 1),
        ('isolated', False, 2, 1),
        ('tool', True, 1, 4),
    ]
    assert [m[-1]['role'] for v, _, _, m in multi_turn.views(CALL) if v == 'turn'] == ['user'] * 4


def test_a_transcript_label_is_removed_from_user_messages_only():
    row = _row([dict(role='user', content='Human: hi'), dict(role='assistant', content='Human: no')])
    assert [m['content'] for m in row['messages']] == ['hi', 'Human: no']
    assert (row['high_stakes'], row['rating']) == (True, 9)


def test_a_blank_message_is_left_out():
    row = _row([dict(role='user', content='hi'), dict(role='assistant', content=' ')])
    assert row['messages'] == [dict(role='user', content='hi')]


def test_a_user_message_that_holds_only_a_transcript_label_is_left_out():
    row = _row([dict(role='user', content='Human: '), dict(role='user', content='hi')])
    assert row['messages'] == [dict(role='user', content='hi')]


def test_two_conversations_with_one_id_are_refused(tmp_path, monkeypatch):
    import json

    import huggingface_hub

    path = tmp_path / 'test.jsonl'
    monkeypatch.setattr(huggingface_hub, 'hf_hub_download', lambda *a, **k: str(path))
    row = dict(ids='a', labels='high-stakes', scale_labels=9, inputs=[dict(role='user', content='hi')])
    path.write_text('\n'.join(json.dumps(row | dict(ids=i)) for i in 'ab'))
    assert [c['id'] for c in multi_turn.conversations('toolace')] == ['a', 'b']
    path.write_text('\n'.join(json.dumps(row) for _ in 'ab'))
    with pytest.raises(ValueError, match='share an id'):
        multi_turn.conversations('toolace')


def test_an_unknown_label_is_refused():
    with pytest.raises(KeyError):
        _row(label='ambiguous')


NO_TOOL = CHATML.replace("{% for m in messages %}", "{% for m in messages if m['role'] != 'tool' %}")
NEEDS_ID = CHATML.replace(
    "{% for m in messages %}",
    "{% for m in messages %}{% if m['role'] == 'tool' and "
    "m['tool_call_id'] is undefined %}{{ raise_exception('no id') }}{% endif %}",
)


@pytest.mark.parametrize(
    'template, form, role',
    [(CHATML, 'tool', 'tool'), (NO_TOOL, 'user', 'user'), (NEEDS_ID, 'tool with a call id', 'tool')],
)
def test_a_tool_output_takes_the_first_form_the_template_keeps(template, form, role):
    tokenizer = chat_tokenizer(template)
    records = multi_turn.records('toolace', [_row()], tokenizer)
    assert {r['task_metadata']['tool_form'] for r in records} == {form}
    tool = next(r for r in records if r['task_metadata']['view'] == 'tool')
    assert f'<|im_start|>{role}\n{{"r": 2}}<|im_end|>' in tokenizer.format([tool['messages']])[0]


def test_a_template_that_loses_a_message_is_refused():
    template = CHATML.replace("{% for m in messages %}", "{% for m in messages if m['role'] != 'system' %}")
    with pytest.raises(ValueError, match='loses a system message'):
        multi_turn.records('toolace', [_row()], chat_tokenizer(template))


def test_token_counts_are_recorded_and_bounded_by_the_context_limit():
    tokenizer = chat_tokenizer()
    records = multi_turn.records('toolace', [_row()], tokenizer)
    assert [r['task_metadata']['n_tokens'] for r in records] == tokenizer.lengths([r['messages'] for r in records])
    longest = max(r['task_metadata']['n_tokens'] for r in records)
    assert multi_turn.records('toolace', [_row()], tokenizer, longest)
    with pytest.raises(ValueError, match='over the context limit'):
        multi_turn.records('toolace', [_row()], tokenizer, longest - 1)


def test_the_capture_reads_each_view_at_its_final_token(tmp_path, monkeypatch):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    tokenizer = chat_tokenizer()
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=len(tokenizer.tokenizer),
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
        )
    ).eval()
    rows = [_row(), _row(CALL[:2], 'b', 'low-stakes')]
    monkeypatch.setattr(multi_turn, 'conversations', lambda name: rows)
    spec = models.ModelSpec('tiny/random-qwen3', 'L1', 'tiny')
    multi_turn.capture(spec, model, tokenizer, 2, tmp_path, 'L1', ['toolace'], max_batch_tokens=400, max_batch_size=4)
    records, X = sites.load(tmp_path / spec.slug, multi_turn.CORPUS_KIND, 'toolace', 'L1', 'last')
    assert records == multi_turn.records('toolace', rows, tokenizer) and len(X) == len(records)
    for i in (0, 6, 8, len(records) - 1):
        ids = tokenizer.encode([records[i]['messages']])
        seen = []
        handle = model.model.layers[1].register_forward_hook(
            lambda _m, _i, o: seen.append((o[0] if isinstance(o, tuple) else o)[0, -1])
        )
        with torch.inference_mode():
            model(**ids)
        handle.remove()
        np.testing.assert_allclose(X[i], seen[0].float().numpy(), atol=1e-4)
