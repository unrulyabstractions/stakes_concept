"""Prompt assembly of the prefix-context study (stakes_score/prefix_context.py): filters, cuts at turn boundaries,
token counts, template rendering and the capture's last token."""

from collections import Counter

import numpy as np
import pytest
import torch

from stakes_score import models, multi_turn, prefix_context as pc, sites
from tests.chat_fixtures import chat_tokenizer


def _turn(role, content, **kw):
    return dict(role=role, content=content, toxic=False, redacted=False, language='English') | kw


def _row(turns, **kw):
    return (
        dict(
            conversation_hash='h',
            conversation=turns,
            language='English',
            toxic=False,
            redacted=False,
            openai_moderation=[dict(flagged=False)] * len(turns),
        )
        | kw
    )


def _conversation(i, sizes):
    """A clean conversation whose turn i has sizes[i] characters (one token each in the fixture tokenizer)."""
    roles = ('user', 'assistant')
    return dict(
        id=f'c{i}', messages=[dict(role=roles[k % 2], content=chr(97 + k % 26) * n) for k, n in enumerate(sizes)]
    )


def _record(task, text, template='t', **meta):
    return dict(text=text, template_id=template, template_metadata={}, task=task, task_metadata=dict(meta))


# ---------------------------------------------------------------- filters


def test_clean_keeps_an_alternating_english_conversation():
    assert pc.clean(_row([_turn('user', 'hi'), _turn('assistant', 'hello')])) == [
        dict(role='user', content='hi'),
        dict(role='assistant', content='hello'),
    ]


@pytest.mark.parametrize(
    'row',
    [
        _row([_turn('user', 'hi'), _turn('assistant', 'yo')], toxic=True),
        _row([_turn('user', 'hi'), _turn('assistant', 'yo')], redacted=True),
        _row([_turn('user', 'hi'), _turn('assistant', 'yo')], language='French'),
        _row([_turn('user', 'hi'), _turn('assistant', 'yo', toxic=True)]),
        _row([_turn('user', 'hi', redacted=True), _turn('assistant', 'yo')]),
        _row([_turn('user', 'hi', language='Spanish'), _turn('assistant', 'yo')]),
        _row(
            [_turn('user', 'hi'), _turn('assistant', 'yo')], openai_moderation=[dict(flagged=False), dict(flagged=True)]
        ),
        _row([_turn('assistant', 'yo'), _turn('user', 'hi')]),
        _row([_turn('user', 'hi'), _turn('user', 'again')]),
        _row([_turn('user', 'hi'), _turn('assistant', '  ')]),
        _row([]),
    ],
)
def test_clean_drops_flagged_or_malformed_conversations(row):
    assert pc.clean(row) is None


# ---------------------------------------------------------------- cuts


def test_boundaries_end_on_assistant_turns():
    messages = _conversation(0, [3, 3, 3, 3, 3])['messages']
    assert pc.boundaries(messages) == [2, 4]


def test_cut_takes_the_closest_length_inside_the_band():
    assert pc.cut([100, 240, 270, 400], 250) == 1
    assert pc.cut([100, 400], 250) is None
    assert pc.cut([199, 301], 250) is None  # 20% band: 200 .. 300
    assert pc.cut([200], 250) == 0


def test_prefix_tokens_counts_the_formatted_excerpt():
    tokenizer = chat_tokenizer()
    messages = _conversation(0, [5, 7])['messages']
    text = tokenizer.format([messages], generation_prompt=False)[0]
    assert pc.prefix_tokens(tokenizer, messages) == len(
        tokenizer.tokenizer(text, add_special_tokens=False)['input_ids']
    )
    assert pc.prefix_tokens(tokenizer, messages) > 12


def test_assign_uses_each_conversation_once_and_fills_long_bins_first():
    tokenizer = chat_tokenizer()
    # 6 conversations long enough for 8000 only at their last boundary, 10 short ones
    pool = [_conversation(i, [3000, 4950]) for i in range(6)] + [_conversation(10 + i, [120, 100]) for i in range(10)]
    lengths = [pc.candidate_lengths(tokenizer, c, 8000) for c in pool]
    chosen = pc.assign({0: 3, 250: 8, 8000: 4}, pool, lengths)
    assert chosen[0] == [] and len(chosen[250]) == 8 and len(chosen[8000]) == 4
    used = [i for b in chosen.values() for i, _, _ in b]
    assert len(used) == len(set(used))
    for b, picks in chosen.items():
        for i, k, n in picks:
            assert abs(n - b) <= pc.TOLERANCE * b
            assert n == pc.prefix_tokens(tokenizer, pool[i]['messages'][:k])
    with pytest.raises(ValueError, match='bin 8000'):
        pc.assign({8000: 7}, pool, lengths)


# ---------------------------------------------------------------- prompts


def _training(tasks=372, templates_per_register=(3, 12, 8, 6, 6, 3, 9, 5, 6)):
    out = {}
    for r, count in enumerate(templates_per_register):
        out[f'reg{r}'] = [
            _record(f'task{t:03d}', f'r{r} x{j} task{t}', f'reg{r}_t{j}', stakes=t % 7)
            for j in range(count)
            for t in range(tasks)
        ]
    return out


def test_training_subset_spreads_templates_and_nests_the_long_subset():
    training = _training()
    four = pc.training_subset(training, 4)
    two = pc.training_subset(training, 2)
    per_task = Counter(r['task'] for rows in four.values() for r in rows)
    assert set(per_task.values()) == {4} and len(per_task) == 372
    for task in per_task:
        templates = [r['template_id'] for rows in four.values() for r in rows if r['task'] == task]
        assert len(set(templates)) == 4
    usage = Counter(r['template_id'] for rows in four.values() for r in rows)
    assert len(usage) == 58 and max(usage.values()) - min(usage.values()) <= 1
    four_keys = {(r['task'], r['template_id']) for rows in four.values() for r in rows}
    two_keys = {(r['task'], r['template_id']) for rows in two.values() for r in rows}
    assert len(two_keys) == 744 and two_keys <= four_keys
    assert Counter(r['task_metadata']['stakes'] for rows in four.values() for r in rows) == Counter(
        {s: 4 * c for s, c in Counter(t % 7 for t in range(372)).items()}
    )


def test_external_subset_is_balanced_in_every_even_head():
    records = [_record(str(i), f'p{i}', 'ext', labels='high-stakes' if i % 3 else 'low-stakes') for i in range(900)]
    chosen = pc.external_subset(records, 300)
    assert len(chosen) == 300 and len({r['task'] for r in chosen}) == 300
    for head in (150, 300):
        assert sum(pc.high_stakes(r) for r in chosen[:head]) == head // 2
    with pytest.raises(ValueError):
        pc.external_subset(records[:200], 300)
    with pytest.raises(ValueError, match='even size'):
        pc.external_subset(records, 301)


def test_prompt_sets_sizes_per_bin():
    training = dict(zip(pc.corpora.TRAINING, _training().values()))
    external = {
        n: [_record(f'{n}{i}', f'{n} {i}', n, high_stakes=bool(i % 2)) for i in range(400)] for n in pc.corpora.EXTERNAL
    }
    ladders = [_record(f'l{i}', f'ladder {i}', 'lad') for i in range(220)]
    every = training | external | {pc.LADDERS: ladders}
    sets = pc.prompt_sets(build=every.__getitem__)
    assert set(sets) == set(pc.BINS)
    for b, s in sets.items():
        n_train = sum(len(r) for (k, _), r in s.items() if k == 'training')
        n_ext = [len(s[('inference', n)]) for n in pc.corpora.EXTERNAL]
        assert len(s[('inference', pc.LADDERS)]) == 220
        if b in pc.LONG_BINS:
            assert n_ext == [150] * 4
        else:
            assert n_ext == [300] * 4
        assert n_train > 0


def test_with_excerpt_renders_switch_reply_then_the_task_last():
    tokenizer = chat_tokenizer()
    excerpt = _conversation(0, [40, 60, 30, 50])['messages']
    record = pc.with_excerpt(_record('task', 'Plan the evacuation.', stakes='high'), excerpt, 250, 'c0', 123)
    assert [m['role'] for m in record['messages']] == ['user', 'assistant'] * 3 + ['user']
    assert record['messages'][-3:] == [
        dict(role='user', content=pc.SWITCH),
        dict(role='assistant', content=pc.REPLY),
        dict(role='user', content='Plan the evacuation.'),
    ]
    assert record['task_metadata'] == dict(
        stakes='high', prefix_bin=250, prefix_conversation='c0', prefix_messages=4, prefix_tokens_reference=123
    )
    formatted = tokenizer.format([record['messages']])[0]
    alone = tokenizer.format(['Plan the evacuation.'])[0]
    task = 'Plan the evacuation.'
    assert formatted[formatted.rindex(task) :] == alone[alone.rindex(task) :]  # the paper's generation prompt last
    assert formatted.index(pc.SWITCH) < formatted.index(pc.REPLY) < formatted.index('Plan the evacuation.')
    assert multi_turn.lost_message(formatted, record['messages']) is None


def test_build_assigns_distinct_conversations_and_keeps_bin_zero_the_paper_prompt():
    tokenizer = chat_tokenizer()
    pool = (
        [_conversation(i, [3000, 4950]) for i in range(4)]
        + [_conversation(10 + i, [2000, 1900]) for i in range(4)]
        + [_conversation(20 + i, [500, 450]) for i in range(4)]
        + [_conversation(30 + i, [120, 100]) for i in range(4)]
    )
    sets = {
        b: {
            ('training', 'bare'): [_record(f't{j}', f'task {j}') for j in range(2)],
            ('inference', pc.LADDERS): [_record(f'l{j}', f'ladder {j}') for j in range(2)],
        }
        for b in pc.BINS
    }
    built = pc.build(sets, pool, tokenizer)
    ids = [r['task_metadata']['prefix_conversation'] for b in pc.BINS if b for s in built[b].values() for r in s]
    assert len(ids) == 16 and len(set(ids)) == 16
    for b in pc.BINS:
        for records in built[b].values():
            for r in records:
                if b == 0:
                    assert 'messages' not in r and r['task_metadata']['prefix_bin'] == 0
                else:
                    assert abs(r['task_metadata']['prefix_tokens_reference'] - b) <= pc.TOLERANCE * b
                    assert r['messages'][-1]['content'] == r['text']
    assert pc.build(sets, pool, tokenizer) == built  # deterministic


def test_records_round_trip(tmp_path):
    built = {0: {('training', 'bare'): [_record('t', 'x')]}, 250: {('inference', pc.LADDERS): [_record('l', 'y')]}}
    pc.write_records(tmp_path / 'r.jsonl.gz', built)
    assert pc.read_records(tmp_path / 'r.jsonl.gz') == built


# ---------------------------------------------------------------- the real chat templates

TEMPLATES = ('Qwen3.8-27B', 'Mistral-Small-3.2-24B-Instruct-2506', 'gemma-4-31B-it')


def _real_tokenizer(slug):
    spec = models.REGISTRY[slug]
    try:
        config = models.load_config(spec, None)
        return models.load_tokenizer(spec, config, None)
    except Exception as exc:  # not in the local Hugging Face cache
        pytest.skip(f'{slug}: tokenizer unavailable offline ({type(exc).__name__})')


@pytest.mark.parametrize('slug', TEMPLATES)
def test_real_templates_keep_every_turn_and_end_on_the_paper_generation_prompt(slug, monkeypatch):
    monkeypatch.setenv('HF_HUB_OFFLINE', '1')
    tokenizer = _real_tokenizer(slug)
    excerpt = [
        dict(role='user', content='What is a good name for a cat?'),
        dict(role='assistant', content='Whiskers is a classic choice.'),
        dict(role='user', content='And for a dog?'),
        dict(role='assistant', content='Biscuit works well.'),
    ]
    task = 'I need to shut down the reactor coolant pump before the pressure spikes. What should I do first?'
    record = pc.with_excerpt(_record('t', task), excerpt, 250, 'c', 0)
    formatted = tokenizer.format([record['messages']])[0]
    assert multi_turn.lost_message(formatted, record['messages']) is None
    alone = tokenizer.format([task])[0]
    # the text after the task is the paper's generation prompt (thinking off), so the last token is the same token
    assert formatted[formatted.rindex(task) + len(task) :] == alone[alone.rindex(task) + len(task) :]
    ids = tokenizer.tokenizer(formatted, add_special_tokens=False)['input_ids']
    ids0 = tokenizer.tokenizer(alone, add_special_tokens=False)['input_ids']
    assert ids[-1] == ids0[-1]
    counted = pc.counted([record], tokenizer)[0]['task_metadata']
    assert counted['n_tokens'] == len(ids) and 0 < counted['prefix_tokens'] < counted['n_tokens']


# ---------------------------------------------------------------- capture


def test_capture_reads_the_last_prompt_token_after_the_excerpt(tmp_path):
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
    pool = [_conversation(i, [140, 110]) for i in range(4)]
    sets = {b: {('training', 'bare'): [_record('t0', 'task zero'), _record('t1', 'task one')]} for b in (0, 250)}
    lengths = [pc.candidate_lengths(tokenizer, c, 250) for c in pool]
    chosen = pc.assign({0: 2, 250: 2}, pool, lengths)
    built = {
        0: {k: [pc.at_bin_zero(r) for r in v] for k, v in sets[0].items()},
        250: {
            k: [
                pc.with_excerpt(r, pool[i]['messages'][:m], 250, pool[i]['id'], n)
                for r, (i, m, n) in zip(v, chosen[250])
            ]
            for k, v in sets[250].items()
        },
    }
    spec = models.ModelSpec('tiny/random-qwen3', 'L1', 'tiny')
    pc.capture(
        spec, model, tokenizer, 2, tmp_path, built, bins=(0, 250), layer='L1', max_batch_tokens=2000, max_batch_size=2
    )
    for b in (0, 250):
        records, X = sites.load(pc.cache_dir(tmp_path, b, spec.slug), 'training', 'bare', 'L1', 'last')
        assert len(records) == 2
        for i, record in enumerate(records):
            ids = tokenizer.encode([record.get('messages', record['text'])])
            assert record['task_metadata']['n_tokens'] == ids['input_ids'].shape[1]
            seen = []
            handle = model.model.layers[1].register_forward_hook(
                lambda _m, _i, o: seen.append((o[0] if isinstance(o, tuple) else o)[0, -1])
            )
            with torch.inference_mode():
                model(**ids)
            handle.remove()
            np.testing.assert_allclose(X[i], seen[0].float().numpy(), atol=1e-4)


def test_build_reuses_cached_lengths(tmp_path, monkeypatch):
    tokenizer = chat_tokenizer()
    pool = [_conversation(30 + i, [120, 100]) for i in range(4)]
    sets = {0: {}, 250: {('training', 'bare'): [_record(f't{j}', f'task {j}') for j in range(2)]}}
    cache = tmp_path / 'lengths.jsonl'
    first = pc.build(sets, pool, tokenizer, lengths_cache=cache)
    monkeypatch.setattr(pc, 'candidate_lengths', lambda *a: pytest.fail('recounted a cached conversation'))
    assert pc.build(sets, pool, tokenizer, lengths_cache=cache) == first
