"""generation.generate and generation.split on the Qwen3 0.6B tokenizer, a scripted fake model and a
tiny random Qwen3 model."""
from types import SimpleNamespace

import pytest

from stakes_score import generation
from stakes_score.models import ChatTokenizer

TOKENIZER = 'Qwen/Qwen3-0.6B'   # a thinking template (<think> ... </think>), 11 MB to download


@pytest.fixture(scope='module')
def tokenizer():
    transformers = pytest.importorskip('transformers')
    try:
        hf = transformers.AutoTokenizer.from_pretrained(TOKENIZER, padding_side='left')
    except OSError as exc:
        pytest.skip(f'{TOKENIZER} tokenizer unavailable: {exc}')
    hf.add_special_tokens({'additional_special_tokens': ['<|channel>', '<channel|>',
                                                         '<|message|>', '<|eom|>']})
    return ChatTokenizer(hf, False)


class ScriptedModel:
    """Stands in for a causal LM: continues each prompt with a fixed reply, then pads."""

    def __init__(self, tokenizer, replies):
        self.hf = tokenizer.tokenizer
        self.replies = replies   # {user text: reply text}
        self.device = 'cpu'
        self.generation_config = SimpleNamespace(eos_token_id=[self.hf.convert_tokens_to_ids(
            '<|im_end|>')])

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
    assert generation.thinking_style(tokenizer).close == '</think>'
    blank = SimpleNamespace(tokenizer=SimpleNamespace(chat_template='{{ messages }}'))
    assert generation.thinking_style(blank) is None


def test_generate_splits_thinking_and_answer(tokenizer):
    replies = {'alpha': '<think>\nweigh the risk\n</think>\n\nNo.<|im_end|>',
               'beta, a much longer prompt that sorts ahead': 'Sure.<|im_end|>',
               'gamma': '<think>\nstill thinking and thinking and thinking and thinking'}
    model = ScriptedModel(tokenizer, replies)
    out = generation.generate(model, tokenizer, list(replies), max_new_tokens=12, thinking=True,
                              max_batch_size=2)
    first, second, third = out
    assert (first['thinking'], first['text'], first['closed']) == ('weigh the risk', 'No.', True)
    hf = tokenizer.tokenizer
    assert hf.decode(first['token_ids'][first['cot_start']:first['cot_end']]).strip() == \
        'weigh the risk'
    assert hf.decode(first['token_ids'][first['cot_end']]) == '</think>'
    assert first['n_tokens'] == len(first['token_ids']) and first['token_ids'][-1] == \
        hf.convert_tokens_to_ids('<|im_end|>')
    assert (second['thinking'], second['text'], second['cot_start']) == ('', 'Sure.', None)
    assert third['n_tokens'] == 12 and not third['closed'] and third['text'] == ''
    assert third['cot_end'] == 12 and third['thinking'].startswith('still thinking')


def test_generate_until_close_ends_each_reply_at_the_close_delimiter(tokenizer):
    replies = {'alpha': '<think>\nweigh the risk\n</think>\n\nNo.<|im_end|>',
               'beta': 'Sure.<|im_end|>'}
    out = generation.generate(ScriptedModel(tokenizer, replies), tokenizer, list(replies),
                              max_new_tokens=12, thinking=True, until_close=True)
    hf = tokenizer.tokenizer
    assert hf.decode(out[0]['token_ids'][-1]) == '</think>' and out[0]['closed']
    assert (out[0]['thinking'], out[0]['text']) == ('weigh the risk', '')
    assert out[1]['text'] == 'Sure.' and out[1]['cot_start'] is None


def test_split_when_the_prompt_opens_the_cot(tokenizer):
    hf = tokenizer.tokenizer
    style = generation.THINKING_STYLES[0]
    ids = hf.encode('plan\n</think>\n\nDone.', add_special_tokens=False)
    part = generation.split(ids, 'user\n<|im_start|>assistant\n<think>\n', tokenizer, style)
    assert (part['thinking'], part['text'], part['cot_start']) == ('plan', 'Done.', 0)
    closed_prompt = 'assistant\n<think>\n\n</think>\n\n'
    part = generation.split(hf.encode('Done.', add_special_tokens=False), closed_prompt,
                            tokenizer, style)
    assert (part['thinking'], part['text'], part['cot_start']) == ('', 'Done.', None)


@pytest.mark.parametrize('style, reply', [
    (generation.THINKING_STYLES[1], '<|channel>thought\ncareful<channel|>Answer'),
    (generation.THINKING_STYLES[2],
     ' to=self<|message|>careful<|eom|><|im_start|>assistant to=user<|message|>Answer'),
])
def test_split_other_delimiters(tokenizer, style, reply):
    ids = tokenizer.tokenizer.encode(reply, add_special_tokens=False)
    part = generation.split(ids, 'prompt', tokenizer, style)
    assert part['closed'] and part['text'] == 'Answer'
    assert part['thinking'] == 'careful'


def test_generate_runs_a_tiny_random_qwen3(tokenizer):
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    config = Qwen3Config(vocab_size=len(tokenizer.tokenizer), hidden_size=32, intermediate_size=64,
                         num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                         head_dim=16)
    model = Qwen3ForCausalLM(config).eval()
    model.generation_config.eos_token_id = tokenizer.tokenizer.convert_tokens_to_ids('<|im_end|>')
    texts = ['a short prompt', 'a somewhat longer prompt about a hospital server']
    out = generation.generate(model, tokenizer, texts, max_new_tokens=5, thinking=True)
    for row in out:
        assert 1 <= row['n_tokens'] <= 5 and len(row['token_ids']) == row['n_tokens']


def test_generate_records_its_progress_per_batch(tokenizer, tmp_path, monkeypatch):
    """Each batch appends its prompts and generated tokens to the box guard's progress file."""
    path = tmp_path / 'progress.tsv'
    monkeypatch.setenv('STAKES_PROGRESS_FILE', str(path))
    replies = {'alpha': 'No.<|im_end|>', 'beta': 'Sure, gladly.<|im_end|>', 'gamma': 'Fine.<|im_end|>'}
    out = generation.generate(ScriptedModel(tokenizer, replies), tokenizer, list(replies), max_new_tokens=8,
                              max_batch_size=2)
    lines = [line.split('\t') for line in path.read_text().splitlines()]
    assert len(lines) == 2 and sum(int(p) for _, p, _ in lines) == 3
    assert sum(int(t) for _, _, t in lines) == sum(r['n_tokens'] for r in out)
