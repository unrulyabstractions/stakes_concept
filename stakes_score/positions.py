"""Named token positions of a formatted prompt, derived from the model's chat template.

The paper reads the final token of the formatted prompt: 'last'. The chat template puts the same
tokens after the user content of every prompt (for ChatML: <|im_end|> \\n <|im_start|> assistant
\\n). Each of these turn-change tokens, and the last user-content token before them, is named
'end-<k>': k tokens before the final one. A template whose prompt, with thinking switched on,
ends in a CoT open delimiter (<think> and the newline after it) also gets 'think-open' (that
newline) and 'think-open-1' (the delimiter): read from that thinking prompt, not the paper's.
These two only name tokens for chain_of_thought.py; sites.py has no reader for them.
A capture config may list 'turn-change', which expands to the model's own turn-change positions.
It may also list 'turn-end' and 'turn-mean', the sites of probes that read the prompt without its
generation prompt: they expand to 'end-<k>' and 'mean-end-<k>', k the generation prompt's tokens.
With '-normed' after any of these, every position it expands to gets it (see sites.py).

    python -m stakes_score.positions [model ...]   # positions, checked on every corpus prompt
"""

from dataclasses import dataclass

from .sites import NORMED, split_normed

SENTINEL = 'Is this the user content?'
TURN_CHANGE = 'turn-change'  # capture config: every turn-change position of the model
TURN_END, TURN_MEAN = 'turn-end', 'turn-mean'  # capture config: see above
MODEL_NAMES = (TURN_CHANGE, TURN_END, TURN_MEAN)
CONTENT_LABEL = 'prompt last'  # the last token of the user content
OPEN_DELIMITERS = ('<think>',)


@dataclass(frozen=True)
class Position:
    """A token position the readout is taken at."""

    name: str  # 'last', 'end-<k>', 'think-open', 'think-open-<k>'
    label: str  # the token as readable text
    offset: int  # tokens before the final token of its prompt
    thinking: bool = False  # read from the prompt formatted with thinking switched on


def end_name(offset):
    """'last' for the final token, 'end-<k>' for k tokens before it."""
    return 'last' if offset == 0 else f'end-{offset}'


def _label(tokenizer, token_id):
    return tokenizer.decode([token_id]).replace('\n', '\\n') or repr(token_id)


def _split(tokenizer, formatted, text):
    """(token ids, index of the first token after the user content) of one formatted prompt.

    Raises if a token straddles the end of the user content.
    """
    content = text if text in formatted else text.strip()
    end = formatted.rindex(content) + len(content)
    encoded = tokenizer(formatted, add_special_tokens=False, return_offsets_mapping=True)
    ids, spans = encoded['input_ids'], encoded['offset_mapping']
    first = next(i for i, (start, stop) in enumerate(spans) if stop > end)
    if spans[first][0] < end or first == 0:
        raise ValueError(f'A token straddles the end of the user content: {formatted!r}')
    return ids, first


def suffix(chat_tokenizer):
    """Token ids the chat template puts after the user content."""
    formatted = chat_tokenizer.format([SENTINEL])[0]
    ids, first = _split(chat_tokenizer.tokenizer, formatted, SENTINEL)
    return ids[first:]


def turn_change(chat_tokenizer):
    """'last', then one 'end-<k>' per earlier turn-change token, then the last content token."""
    tokenizer, ids = chat_tokenizer.tokenizer, suffix(chat_tokenizer)
    out = [Position(end_name(k), _label(tokenizer, token), k) for k, token in enumerate(ids[::-1])]
    return out + [Position(end_name(len(ids)), CONTENT_LABEL, len(ids))]


def generation_length(chat_tokenizer):
    """The number of tokens the chat template adds as the generation prompt (0 for some)."""
    with_prompt, without = (
        chat_tokenizer.tokenizer(
            chat_tokenizer.format([SENTINEL], generation_prompt=flag)[0], add_special_tokens=False
        )['input_ids']
        for flag in (True, False)
    )
    if with_prompt[: len(without)] != without:
        raise ValueError('The generation prompt changes the tokens before it.')
    return len(with_prompt) - len(without)


def expand(names, chat_tokenizer):
    """Position names with TURN_CHANGE replaced by the model's turn-change positions ('last',
    'end-1', ..., down to the last content token), TURN_END and TURN_MEAN with the positions that
    leave the generation prompt out, in order and without repeats."""
    out = []
    for full_name in names:
        name, normed = split_normed(full_name)
        if name == TURN_CHANGE:
            expanded = [p.name for p in turn_change(chat_tokenizer)]
        elif name == TURN_END:
            expanded = [end_name(generation_length(chat_tokenizer))]
        elif name == TURN_MEAN:
            expanded = [f'mean-end-{generation_length(chat_tokenizer)}']
        else:
            expanded = [name]
        out += [p + NORMED if normed else p for p in expanded]
    return tuple(dict.fromkeys(out))


def open_delimiter(chat_tokenizer):
    """Token ids of the CoT open delimiter that ends the thinking prompt, up to and including the
    newline after it; [] if the thinking prompt does not end with one."""
    tokenizer = chat_tokenizer.tokenizer
    formatted = chat_tokenizer.format([SENTINEL], thinking=True)[0]
    tail = formatted.rstrip()
    delimiter = next((d for d in OPEN_DELIMITERS if tail.endswith(d)), None)
    if delimiter is None:
        return []
    ids = tokenizer(formatted, add_special_tokens=False)['input_ids']
    before = tokenizer(formatted[: len(tail) - len(delimiter)], add_special_tokens=False)['input_ids']
    if ids[: len(before)] != before:
        raise ValueError(f'The open delimiter merges with the token before it: {formatted!r}')
    return ids[len(before) :]


def think_open(chat_tokenizer):
    """'think-open' (the final token of the thinking prompt), then 'think-open-<k>' back to the
    start of the CoT open delimiter; none if the template has no such delimiter."""
    tokenizer, ids = chat_tokenizer.tokenizer, open_delimiter(chat_tokenizer)
    return [
        Position('think-open' if k == 0 else f'think-open-{k}', _label(tokenizer, token), k, thinking=True)
        for k, token in enumerate(ids[::-1])
    ]


def named(chat_tokenizer):
    """Every named position of the model: turn change, then the CoT open delimiter."""
    return turn_change(chat_tokenizer) + think_open(chat_tokenizer)


def check(chat_tokenizer, texts):
    """Raise unless every prompt of `texts` ends with the same turn-change tokens after a whole
    last user-content token (and, if the template has one, its thinking prompt with the same CoT
    open delimiter), and a padded batch puts the final token in its last column: 'last' is then
    the paper's position."""
    tokenizer = chat_tokenizer.tokenizer
    if tokenizer.padding_side != 'left':
        raise ValueError('The paper reads position -1 of a left-padded batch.')
    expected, opening = suffix(chat_tokenizer), open_delimiter(chat_tokenizer)
    for text, formatted in zip(texts, chat_tokenizer.format(texts)):
        ids, first = _split(tokenizer, formatted, text)
        if ids[first:] != expected:
            raise ValueError(f'Different turn-change tokens in {formatted!r}')
    if opening:
        for text, formatted in zip(texts, chat_tokenizer.format(texts, thinking=True)):
            ids, first = _split(tokenizer, formatted, text)
            if ids[len(ids) - len(opening) :] != opening:
                raise ValueError(f'Different CoT open delimiter in {formatted!r}')
    for start in range(0, len(texts), 64):
        batch = chat_tokenizer.encode(texts[start : start + 64])
        if not ((batch['input_ids'][:, -1] == expected[-1]).all() and batch['attention_mask'][:, -1].all()):
            raise ValueError('The last column of a padded batch is not the final prompt token.')


def main(names):
    """Print the named positions of the models `names` (default: models.MODELS) after checking
    them on every corpus prompt."""
    from . import corpora, models

    texts = [record['text'] for records in corpora.build_all().values() for record in records]
    for spec in models.select(names):
        config = models.load_config(spec, None)
        chat_tokenizer = models.load_tokenizer(spec, config, None)
        check(chat_tokenizer, texts)
        print(f'\n{spec.name}: checked on {len(texts):,} prompts')
        for position in named(chat_tokenizer):
            print(f'  {position.name:<14} {position.label}' + ('  (thinking prompt)' if position.thinking else ''))


if __name__ == '__main__':
    import sys

    if {'-h', '--help'} & set(sys.argv[1:]):
        print(__doc__)
    else:
        main(sys.argv[1:])
