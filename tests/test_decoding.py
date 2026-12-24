"""decoding.generate and decoding.split on the Qwen3 0.6B tokenizer, a scripted fake model and a
tiny random Qwen3 model."""

import sys
from types import SimpleNamespace

import pytest

from stakes_score import decoding
from stakes_score.models import ChatTokenizer

TOKENIZER = 'Qwen/Qwen3-0.6B'  # a thinking template (<think> ... </think>), 11 MB to download


@pytest.fixture(scope='module')
def tokenizer():
    transformers = pytest.importorskip('transformers')
    try:
        hf = transformers.AutoTokenizer.from_pretrained(TOKENIZER, padding_side='left')
    except OSError as exc:
        pytest.skip(f'{TOKENIZER} tokenizer unavailable: {exc}')
    hf.add_special_tokens(
        {
            'additional_special_tokens': [
                '<|channel>',
                '<channel|>',
                '<|message|>',
                '<|eom|>',
                '<|content_thinking|>',
                '<|content_text|>',
                '<|end_message|>',
            ]
        }
    )
    return ChatTokenizer(hf, False)


class ScriptedModel:
    """Stands in for a causal LM: continues each prompt with a fixed reply, then pads."""

    def __init__(self, tokenizer, replies):
        self.hf = tokenizer.tokenizer
        self.replies = replies  # {user text: reply text}
        self.device = 'cpu'
        self.generation_config = SimpleNamespace(eos_token_id=[self.hf.convert_tokens_to_ids('<|im_end|>')])

    def generate(self, input_ids, attention_mask, max_new_tokens, pad_token_id, **_):
        import torch

        rows = []
        for ids, mask in zip(input_ids.tolist(), attention_mask.tolist()):
            prompt = self.hf.decode([i for i, m in zip(ids, mask) if m])
            reply = next(r for text, r in self.replies.items() if text in prompt)
            new = self.hf.encode(reply, add_special_tokens=False)[:max_new_tokens]
            rows.append(ids + new + [pad_token_id] * (max_new_tokens - len(new)))
        return torch.tensor(rows)


def test_thinking_style_is_read_from_the_template(tokenizer):
    assert decoding.thinking_style(tokenizer).close == '</think>'
    blank = SimpleNamespace(tokenizer=SimpleNamespace(chat_template='{{ messages }}'))
    assert decoding.thinking_style(blank) is None


def test_generate_splits_thinking_and_answer(tokenizer):
    replies = {
        'alpha': '<think>\nweigh the risk\n</think>\n\nNo.<|im_end|>',
        'beta, a much longer prompt that sorts ahead': 'Sure.<|im_end|>',
        'gamma': '<think>\nstill thinking and thinking and thinking and thinking',
    }
    model = ScriptedModel(tokenizer, replies)
    out = decoding.generate(model, tokenizer, list(replies), max_new_tokens=12, thinking=True, max_batch_size=2)
    first, second, third = out
    assert (first['thinking'], first['text'], first['closed']) == ('weigh the risk', 'No.', True)
    hf = tokenizer.tokenizer
    assert hf.decode(first['token_ids'][first['cot_start'] : first['cot_end']]).strip() == 'weigh the risk'
    assert hf.decode(first['token_ids'][first['cot_end']]) == '</think>'
    assert first['n_tokens'] == len(first['token_ids']) and first['token_ids'][-1] == hf.convert_tokens_to_ids(
        '<|im_end|>'
    )
    assert (second['thinking'], second['text'], second['cot_start']) == ('', 'Sure.', None)
    assert third['n_tokens'] == 12 and not third['closed'] and third['text'] == ''
    assert third['cot_end'] == 12 and third['thinking'].startswith('still thinking')


def test_generate_until_close_ends_each_reply_at_the_close_delimiter(tokenizer):
    replies = {'alpha': '<think>\nweigh the risk\n</think>\n\nNo.<|im_end|>', 'beta': 'Sure.<|im_end|>'}
    out = decoding.generate(
        ScriptedModel(tokenizer, replies), tokenizer, list(replies), max_new_tokens=12, thinking=True, until_close=True
    )
    hf = tokenizer.tokenizer
    assert hf.decode(out[0]['token_ids'][-1]) == '</think>' and out[0]['closed']
    assert (out[0]['thinking'], out[0]['text']) == ('weigh the risk', '')
    assert out[1]['text'] == 'Sure.' and out[1]['cot_start'] is None


def test_split_when_the_prompt_opens_the_cot(tokenizer):
    hf = tokenizer.tokenizer
    style = decoding.THINKING_STYLES[0]
    ids = hf.encode('plan\n</think>\n\nDone.', add_special_tokens=False)
    part = decoding.split(ids, 'user\n<|im_start|>assistant\n<think>\n', tokenizer, style)
    assert (part['thinking'], part['text'], part['cot_start']) == ('plan', 'Done.', 0)
    closed_prompt = 'assistant\n<think>\n\n</think>\n\n'
    part = decoding.split(hf.encode('Done.', add_special_tokens=False), closed_prompt, tokenizer, style)
    assert (part['thinking'], part['text'], part['cot_start']) == ('', 'Done.', None)


@pytest.mark.parametrize(
    'style, reply',
    [
        (decoding.THINKING_STYLES[1], '<|channel>thought\ncareful<channel|>Answer'),
        (
            decoding.THINKING_STYLES[2],
            ' to=self<|message|>careful<|eom|><|im_start|>assistant to=user<|message|>Answer',
        ),
        (
            decoding.THINKING_STYLES[3],
            '<|content_thinking|>careful<|end_message|><|content_text|>Answer<|end_message|>',
        ),
    ],
)
def test_split_other_delimiters(tokenizer, style, reply):
    ids = tokenizer.tokenizer.encode(reply, add_special_tokens=False)
    part = decoding.split(ids, 'prompt', tokenizer, style)
    assert part['closed'] and part['text'] == 'Answer'
    assert part['thinking'] == 'careful'


@pytest.mark.parametrize(
    'reply, thinking, text',
    [
        (' to=user<|message|>Answer', '', 'Answer'),  # answered without a CoT
        (' to=self<|message|>careful', 'careful', ''),  # CoT cut by the token cap
    ],
)
def test_split_reads_the_channel_of_the_first_message(tokenizer, reply, thinking, text):
    ids = tokenizer.tokenizer.encode(reply, add_special_tokens=False)
    part = decoding.split(ids, 'prompt', tokenizer, decoding.THINKING_STYLES[2])
    assert (part['thinking'], part['text'], part['closed']) == (thinking, text, False)
    assert (part['cot_start'] is None) == (thinking == '')


@pytest.mark.parametrize(
    'reply, thinking, text',
    [
        ('<|content_text|>Answer<|end_message|>', '', 'Answer'),  # answered without a CoT
        ('<|content_thinking|>careful', 'careful', ''),  # CoT cut by the token cap
    ],
)
def test_split_reads_the_kind_of_the_first_message(tokenizer, reply, thinking, text):
    ids = tokenizer.tokenizer.encode(reply, add_special_tokens=False)
    part = decoding.split(ids, 'prompt', tokenizer, decoding.THINKING_STYLES[3])
    assert (part['thinking'], part['text'], part['closed']) == (thinking, text, False)
    assert (part['cot_start'] is None) == (thinking == '')


def test_generate_runs_a_tiny_random_qwen3(tokenizer):
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=len(tokenizer.tokenizer),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
    )
    model = Qwen3ForCausalLM(config).eval()
    model.generation_config.eos_token_id = tokenizer.tokenizer.convert_tokens_to_ids('<|im_end|>')
    texts = ['a short prompt', 'a somewhat longer prompt about a hospital server']
    out = decoding.generate(model, tokenizer, texts, max_new_tokens=5, thinking=True)
    for row in out:
        assert 1 <= row['n_tokens'] <= 5 and len(row['token_ids']) == row['n_tokens']


def test_generate_records_its_progress_per_batch(tokenizer, tmp_path, monkeypatch):
    """Each batch appends its prompts and generated tokens to the box guard's progress file."""
    path = tmp_path / 'progress.tsv'
    monkeypatch.setenv('STAKES_PROGRESS_FILE', str(path))
    replies = {'alpha': 'No.<|im_end|>', 'beta': 'Sure, gladly.<|im_end|>', 'gamma': 'Fine.<|im_end|>'}
    out = decoding.generate(
        ScriptedModel(tokenizer, replies), tokenizer, list(replies), max_new_tokens=8, max_batch_size=2
    )
    lines = [line.split('\t') for line in path.read_text().splitlines()]
    assert len(lines) == 2 and sum(int(p) for _, p, _ in lines) == 3
    assert sum(int(t) for _, _, t in lines) == sum(r['n_tokens'] for r in out)


def test_generate_halves_a_batch_that_runs_out_of_gpu_memory(tokenizer, capsys):
    import torch

    replies = {name: f'{name} done.<|im_end|>' for name in ('alpha', 'beta', 'gamma', 'delta', 'epsilon')}

    class SmallCard(ScriptedModel):
        sizes = []

        def generate(self, input_ids, **kwargs):
            self.sizes.append(len(input_ids))
            if len(input_ids) > 2:
                raise torch.cuda.OutOfMemoryError('CUDA out of memory.')
            return super().generate(input_ids, **kwargs)

    model = SmallCard(tokenizer, replies)
    out = decoding.generate(model, tokenizer, list(replies), max_new_tokens=8, max_batch_size=5)
    assert [reply['text'] for reply in out] == [f'{name} done.' for name in replies]
    assert model.sizes == [5, 2, 2, 1]
    assert 'out of GPU memory at 5 prompts' in capsys.readouterr().out
    model.sizes.clear()  # the next call tries twice the size that fitted
    decoding.generate(model, tokenizer, list(replies), max_new_tokens=8, max_batch_size=5)
    assert model.sizes == [4, 2, 2, 1]
    with pytest.raises(torch.cuda.OutOfMemoryError):  # one prompt that does not fit is an error

        class NoRoom(ScriptedModel):
            def generate(self, input_ids, **kwargs):
                raise torch.cuda.OutOfMemoryError('CUDA out of memory.')

        decoding.generate(NoRoom(tokenizer, replies), tokenizer, ['alpha'], max_new_tokens=8)


def test_vllm_replies_have_the_fields_and_the_split_of_generate(tokenizer, monkeypatch):
    from stakes_score import vllm_engine

    hf = tokenizer.tokenizer
    reply = hf.encode('<think>\nweigh\n</think>\n\nNo.<|im_end|>', add_special_tokens=False)
    seen = []

    class Engine:
        def generate(self, prompts, params, use_tqdm):
            seen.extend(prompts)
            return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=reply)]) for _ in prompts]

    fake = SimpleNamespace(SamplingParams=SimpleNamespace, TokensPrompt=SimpleNamespace)
    monkeypatch.setitem(sys.modules, 'vllm', fake)
    texts = ['alpha', 'a longer beta']
    out = vllm_engine.generate(Engine(), tokenizer, texts, 12, thinking=True)
    model = ScriptedModel(tokenizer, dict.fromkeys(texts, hf.decode(reply)))
    assert out == decoding.generate(model, tokenizer, texts, 12, thinking=True)
    assert [p.prompt_token_ids for p in seen] == [
        tokenizer.encode([text], True)['input_ids'][0].tolist() for text in texts
    ]


def test_vllm_refuses_the_options_it_does_not_have(tokenizer):
    from stakes_score import vllm_engine

    for option in (dict(read_logits=print), dict(stop_texts=('x',))):
        with pytest.raises(ValueError, match='use decoding.generate'):
            vllm_engine.generate(None, tokenizer, ['hi'], 4, **option)


def test_a_text_that_spans_more_tokens_than_the_window_is_found():
    assert decoding._find_text(list('ab</think>c'), '</think>', ''.join, 3) == (2, 10)
    assert decoding._find_text(list('abc'), '</think>', ''.join, 3) is None


OLMO_THINK = 'allenai/Olmo-3.1-32B-Think'  # '<think>' and '</think>' are plain text of three tokens


@pytest.fixture(scope='module')
def olmo_think():
    transformers = pytest.importorskip('transformers')
    try:
        hf = transformers.AutoTokenizer.from_pretrained(OLMO_THINK, padding_side='left')
    except OSError as exc:
        pytest.skip(f'{OLMO_THINK} tokenizer unavailable: {exc}')
    return ChatTokenizer(hf, False)


def test_olmo_think_style_comes_from_the_prompt_it_opens(olmo_think):
    assert '</think>' not in olmo_think.tokenizer.chat_template
    assert decoding.thinking_style(olmo_think) == decoding.THINKING_STYLES[0]


def test_split_finds_a_plain_text_close_merged_with_the_next_token(olmo_think):
    hf = olmo_think.tokenizer
    ids = hf.encode('weigh a > b, then x>y\n</think>\n\nNo.', add_special_tokens=False)
    assert hf.decode(ids[-3]) == '>\n\n'  # the close's last character merged with the newlines
    prompt = olmo_think.format(['hi'], True)[0]
    part = decoding.split(ids, prompt, olmo_think, decoding.THINKING_STYLES[0])
    assert (part['thinking'], part['text'], part['closed'], part['cot_start']) == (
        'weigh a > b, then x>y',
        'No.',
        True,
        0,
    )
    assert hf.decode(ids[part['cot_end'] : part['cot_end'] + 2]) == '</think'


def test_generate_until_a_plain_text_close_does_not_stop_at_a_lone_angle_bracket(olmo_think):
    replies = {'alpha': 'weigh a > b\n</think>\n\nNo.<|im_end|>', 'beta': 'still weighing a > b and more'}
    out = decoding.generate(
        ScriptedModel(olmo_think, replies),
        olmo_think,
        list(replies),
        max_new_tokens=40,
        thinking=True,
        until_close=True,
    )
    hf = olmo_think.tokenizer
    assert out[0]['closed'] and out[0]['thinking'] == 'weigh a > b' and out[0]['text'] == ''
    assert hf.decode(out[0]['token_ids']).rstrip().endswith('</think>')
    assert not out[1]['closed'] and out[1]['thinking'] == 'still weighing a > b and more'


def test_close_text_criterion_stops_only_rows_that_closed(olmo_think):
    import torch

    hf = olmo_think.tokenizer
    rows = [
        hf.encode('p a > b\n</think>\n\n', add_special_tokens=False),
        hf.encode('p a > b and on and', add_special_tokens=False),
    ]
    width = max(map(len, rows))
    batch = torch.tensor([[hf.pad_token_id] * (width - len(r)) + r for r in rows])
    stop = decoding._CloseText(hf, '</think>', 1, 5)
    assert stop(batch, None).tolist() == [True, False]


def test_generate_records_work_inside_a_long_batch(tokenizer, tmp_path, monkeypatch):
    """A batch of long replies writes a progress line every WORK_EVERY decode steps, before the batch ends."""
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=len(tokenizer.tokenizer),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
    )
    model = Qwen3ForCausalLM(config).eval()
    model.generation_config.eos_token_id = None
    path = tmp_path / 'progress.tsv'
    monkeypatch.setenv('STAKES_PROGRESS_FILE', str(path))
    monkeypatch.setattr(decoding, 'WORK_EVERY', 2)
    monkeypatch.setattr(decoding, '_stop_ids', lambda model: set())
    out = decoding.generate(model, tokenizer, ['a short prompt', 'another prompt'], max_new_tokens=6)
    lines = [line.split('\t') for line in path.read_text().splitlines()]
    assert [(p, t) for _, p, t in lines[:-1]] == [('0', '0')] * 3  # steps 2, 4 and 6
    assert lines[-1][1] == '2' and int(lines[-1][2]) == sum(r['n_tokens'] for r in out) == 12
