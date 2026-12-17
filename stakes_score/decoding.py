"""Greedy text generation from a target model, with thinking on or off through the chat template.

A thinking model writes its chain of thought (CoT) between an open and a close delimiter, then
its answer. The delimiters depend on the chat template (THINKING_STYLES):
    <think> ... </think>             Qwen3.8 27B, Qwen4 35B-A3B, Nemotron 3.5 Lightning 30B-A3B
                                     (the generation prompt may already end with the open one)
    <|channel>thought ... <channel|> Gemma 4 31B (thinking is switched on by <|think|> in the
                                     system turn)
    <|message|> ... <|eom|>          Muse Glimmer 30B (reasoning channel 'to=self'; always on: its
                                     template has no off switch, so thinking=False is ignored; a
                                     reply that starts on the channel 'to=user' has no CoT)
    <|content_thinking|> ... <|end_message|>
                                     Inkling 2 Mini (always on at its template's default effort,
                                     so thinking=False is ignored; a reply whose first message is
                                     <|content_text|> has no CoT)
Mistral Small 3.2, Olmo 3.1 32B Instruct and Llama 3.3 70B have no thinking template.
"""
from dataclasses import dataclass

from . import progress
from .activations import token_batches


@dataclass(frozen=True)
class ThinkingStyle:
    open: str                       # delimiter before the CoT
    close: str                      # delimiter after the CoT
    answer_open: str | None = None  # delimiter before the answer, after the close, if any
    channel: str | None = None      # text before the open delimiter that marks a CoT, if any


THINKING_STYLES = (
    ThinkingStyle('<think>', '</think>'),
    ThinkingStyle('<|channel>thought', '<channel|>'),
    ThinkingStyle('<|message|>', '<|eom|>', answer_open='<|message|>', channel='to=self'),
    ThinkingStyle('<|content_thinking|>', '<|end_message|>', answer_open='<|content_text|>'),
)


def thinking_style(tokenizer):
    """The ThinkingStyle whose close delimiter the chat template writes, or None.

    `tokenizer` is a models.ChatTokenizer."""
    template = tokenizer.tokenizer.chat_template or ''
    return next((style for style in THINKING_STYLES if style.close in template), None)


def _find(ids, pattern, start=0):
    """Index of the first occurrence of `pattern` in `ids` at or after `start`, or -1."""
    for i in range(start, len(ids) - len(pattern) + 1):
        if ids[i:i + len(pattern)] == pattern:
            return i
    return -1


def split(token_ids, prompt, tokenizer, style):
    """Locate the CoT in the generated `token_ids` of `prompt` (a formatted prompt).

    Returns dict(thinking, text, cot_start, cot_end, closed): the CoT and answer text, the CoT's
    token span [cot_start, cot_end) in `token_ids` (both None if there is no CoT) and whether the
    close delimiter was generated. A CoT without its close delimiter (cut by the token cap) runs to
    the end, with an empty answer. The delimiters themselves are not part of the span.
    """
    hf = tokenizer.tokenizer

    def decode(ids):
        return hf.decode(ids, skip_special_tokens=True).strip()

    if style is None:
        return dict(thinking='', text=decode(token_ids), cot_start=None, cot_end=None,
                    closed=False)
    ids = list(token_ids)
    open_ids, close_ids, answer_ids = (hf.encode(d, add_special_tokens=False) if d else None
                                       for d in (style.open, style.close, style.answer_open))
    close = _find(ids, close_ids)
    opened = _find(ids, open_ids)
    if style.channel and opened != -1 and style.channel not in hf.decode(ids[:opened]):
        return dict(thinking='', text=decode(ids[opened + len(open_ids):]), cot_start=None,
                    cot_end=None, closed=False)
    if answer_ids and answer_ids != open_ids:
        answered = _find(ids, answer_ids)
        if answered != -1 and (opened == -1 or answered < opened):   # it answers without a CoT
            return dict(thinking='', text=decode(ids[answered + len(answer_ids):]), cot_start=None,
                        cot_end=None, closed=False)
    if opened != -1 and (close == -1 or opened < close):
        start = opened + len(open_ids)
    elif prompt.rstrip().endswith(style.open):
        start = 0
    else:
        start = None   # no CoT in this generation (thinking off)
    if close == -1:
        if start is None:
            return dict(thinking='', text=decode(ids), cot_start=None, cot_end=None, closed=False)
        return dict(thinking=decode(ids[start:]), text='', cot_start=start, cot_end=len(ids),
                    closed=False)
    start = 0 if start is None else start
    answer = close + len(close_ids)
    if answer_ids is not None:
        marker = _find(ids, answer_ids, answer)
        if marker != -1:
            answer = marker + len(answer_ids)
    return dict(thinking=decode(ids[start:close]), text=decode(ids[answer:]), cot_start=start,
                cot_end=close, closed=True)


def _stop_ids(model):
    eos = model.generation_config.eos_token_id
    return set() if eos is None else set(eos if isinstance(eos, (list, tuple)) else [eos])


_FITTING_BATCH = {}   # id(model) -> the batch size that follows its last out-of-memory error


def generate(model, tokenizer, texts, max_new_tokens, thinking=False, *, until_close=False,
             max_batch_tokens=32768, max_batch_size=64, read_logits=None):
    """Greedy continuation of each prompt in `texts`, one dict per input, in order.

    Each prompt is formatted as one user turn by `tokenizer` (a models.ChatTokenizer) with
    enable_thinking=`thinking`, and decoded for at most `max_new_tokens` tokens. A dict holds
    text (the answer), thinking (the CoT, '' if none), n_tokens (tokens generated, the end-of-turn
    token included), token_ids (those tokens), and cot_start, cot_end, closed from `split`. With
    `until_close`, a reply stops at the CoT's close delimiter, which it then ends with (no answer).
    Batches are sized like the activation passes: at most `max_batch_size` prompts and
    `max_batch_tokens` padded tokens, counting the new tokens. A batch that runs out of GPU memory
    is decoded again in batches of half its size, and later calls with the same model keep that
    size. `read_logits(token_ids, logits)`, if given, is called on each reply with the raw logits of
    its steps (a list of vocabulary-sized tensors), and what it returns is kept under `read`.
    """
    import torch

    prompts = tokenizer.format(texts, thinking)
    style = thinking_style(tokenizer)
    stop = _stop_ids(model)
    if until_close:
        if style is None:
            raise ValueError('until_close needs a thinking chat template.')
        stop |= set(tokenizer.tokenizer.encode(style.close, add_special_tokens=False)[-1:])
    lengths = [n + max_new_tokens for n in tokenizer.lengths(texts, thinking)]
    results = [None] * len(texts)
    # An earlier call's limit came from its own prompts: try twice as many, and halve again if needed.
    cap = min(max_batch_size, 2 * _FITTING_BATCH.get(id(model), max_batch_size))
    pending = token_batches(lengths, max_batch_tokens, cap)
    while pending:
        indices = pending.pop(0)
        inputs = {key: value.to(model.device)
                  for key, value in tokenizer.encode([texts[i] for i in indices], thinking).items()}
        try:
            with torch.inference_mode():
                output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                        temperature=None, top_p=None, top_k=None,
                                        eos_token_id=sorted(stop) or None,
                                        **(dict(return_dict_in_generate=True, output_logits=True)
                                           if read_logits else {}),
                                        pad_token_id=tokenizer.tokenizer.pad_token_id)
        except torch.cuda.OutOfMemoryError:
            if len(indices) == 1:
                raise
            del inputs
            torch.cuda.empty_cache()
            cap = _FITTING_BATCH[id(model)] = len(indices) // 2
            print(f'generate: out of GPU memory at {len(indices)} prompts a batch; '
                  f'batches now hold at most {cap}', flush=True)
            left = indices + [i for batch in pending for i in batch]
            pending = [[left[j] for j in batch] for batch in
                       token_batches([lengths[i] for i in left], max_batch_tokens, cap)]
            continue
        sequences = output.sequences if read_logits else output
        for row, i in enumerate(indices):
            ids = sequences[row, inputs['input_ids'].shape[1]:].tolist()
            end = next((k + 1 for k, token in enumerate(ids) if token in stop), len(ids))
            ids = ids[:end]
            results[i] = dict(n_tokens=len(ids), token_ids=ids,
                              **split(ids, prompts[i], tokenizer, style))
            if read_logits:
                results[i]['read'] = read_logits(ids, [step[row] for step in output.logits])
        progress.record(len(indices), sum(results[i]['n_tokens'] for i in indices))
    return results
