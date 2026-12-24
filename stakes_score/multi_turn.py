"""The multi-turn and tool-use evaluation sets of Models Under Pressure that the paper left out, and
the conversation prefixes whose final token the unchanged readout scores (appendix app:multi_turn_extra).

Sets (Arrrlex/models-under-pressure, balanced configs, test split, labels per conversation):
    anthropic_hh   every conversation; the paper uses its single-turn ones, kept here as the anchor
    toolace        function calling: the functions are in the system prompt, calls are assistant text
    mt_samples     medical transcriptions, one long user message
    mts_dialog     doctor and patient dialogues; the conversation without a user turn is left out

Views of a conversation, one cache record each, all read at the final token after the generation
prompt:
    full       the whole conversation (P1)
    turn       the conversation up to user turn k (P2)
    isolated   user message k alone, as a single-turn prompt without a system prompt (P3)
    tool       the conversation up to tool output j
`full` and `turn` are read with and without the conversation's system prompt. A conversation that
ends on an assistant reply is followed by a second generation prompt in `full`; some templates write
none there (Mistral, Inkling), so `full` is then read at the end of that reply. The last `turn` view
is read at the same site in every model.

A transcript label ("Human:") that opens a user message is removed, as the paper does, and a blank
message is left out (one in Anthropic HH, which Mistral's template refuses). Nothing is truncated. A template that loses or refuses a tool output gets it in another form (`tool_form`).
"""

import json
from dataclasses import asdict

from . import activations, loop, models, sites
from .corpora.inference.models_under_pressure_eval_prompts import HF_DATASET, ROLE_PREFIX

CORPUS_KIND = 'multi_turn'
REVISION = '940d830f639617752f54fdf2bca0da7e0d856a9e'
CONFIGS = {
    'anthropic_hh': 'anthropic_hh_balanced',
    'toolace': 'toolace_balanced',
    'mt_samples': 'mt_balanced',
    'mts_dialog': 'mts_balanced',
}
LABELS = {'high-stakes': True, 'low-stakes': False}
TOOL_PROBE = 'probe of a tool output'


def conversations(name):
    """[{id, high_stakes, rating, messages}] of one set, in dataset order. The files are read
    directly: the dataset library cannot parse the MTS Dialog config."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(HF_DATASET, f'{CONFIGS[name]}/test.jsonl', repo_type='dataset', revision=REVISION)
    with open(path, encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream]
    if len({str(row['ids']) for row in rows}) < len(rows):
        raise ValueError(f'{name}: two conversations share an id, and the analysis groups by id.')
    return [c for c in map(conversation, rows) if any(m['role'] == 'user' for m in c['messages'])]


def conversation(row):
    """One dataset row as {id, high_stakes, rating, messages}."""
    messages = row['inputs']
    messages = json.loads(messages) if isinstance(messages, str) else messages
    cleaned = [
        dict(
            role=m['role'], content=ROLE_PREFIX.sub('', m['content'], count=1) if m['role'] == 'user' else m['content']
        )
        for m in messages
    ]
    cleaned = [m for m in cleaned if m['content'].strip()]
    return dict(
        id=str(row['ids']), high_stakes=LABELS[row['labels']], rating=int(row['scale_labels']), messages=cleaned
    )


def views(messages):
    """[(view, system prompt kept, index, messages)] of one conversation; the index counts user
    turns, or tool outputs for `tool`, from 1, and is 0 for `full`."""
    out = []
    for system in (True, False):
        kept = messages if system else [m for m in messages if m['role'] != 'system']
        out.append(('full', system, 0, kept))
        users = [i for i, m in enumerate(kept) if m['role'] == 'user']
        out += [('turn', system, k, kept[: i + 1]) for k, i in enumerate(users, 1)]
    out += [('isolated', False, k, [m]) for k, m in enumerate((m for m in messages if m['role'] == 'user'), 1)]
    tools = [i for i, m in enumerate(messages) if m['role'] == 'tool']
    return out + [('tool', True, j, messages[: i + 1]) for j, i in enumerate(tools, 1)]


# The forms of a tool output, tried in order: the template's own tool role, the same with the call
# id some templates require, and the nearest role every template has.
TOOL_FORMS = {
    'tool': lambda m: m,
    'tool with a call id': lambda m: m | dict(tool_call_id='call00000'),
    'user': lambda m: dict(role='user', content=m['content']),
}


def tool_form(tokenizer):
    """The first of TOOL_FORMS whose formatted conversation keeps the tool output."""
    probe = [
        dict(role='user', content='a'),
        dict(role='assistant', content='b'),
        dict(role='tool', content=TOOL_PROBE),
        dict(role='assistant', content='c'),
        dict(role='user', content='d'),
    ]
    for name in TOOL_FORMS:
        try:
            if TOOL_PROBE in tokenizer.format([with_tools(probe, name)])[0]:
                return name
        except Exception:  # a template raises its own error types on a message it refuses
            continue
    raise ValueError('The chat template keeps a tool output in none of the known forms.')


def with_tools(messages, form):
    """Messages with each tool turn rewritten in the given form."""
    return [TOOL_FORMS[form](m) if m['role'] == 'tool' else m for m in messages]


def lost_message(formatted, messages):
    """The role of the first message the formatted prompt does not hold in order, or None. A
    template may trim a message, or write a tool output as a JSON string."""
    at = 0
    for message in messages:
        text = message['content'].strip()
        for form in (
            text,
            json.dumps(message['content'])[1:-1],
            json.dumps(message['content'], ensure_ascii=False)[1:-1],
        ):
            found = formatted.find(form, at)
            if found >= 0:
                at = found + len(form)
                break
        else:
            return message['role']
    return None


def records(name, rows, tokenizer, max_tokens=None):
    """One cache record per view of every conversation in `rows`, with its token count. Raises if
    the template loses a message or a prompt is longer than `max_tokens`. `ends_with` is the role the
    model was shown, so a tool output that `tool_form` rewrites as a user turn counts as 'user'."""
    form = tool_form(tokenizer)
    out = []
    for row in rows:
        for view, system, index, messages in views(row['messages']):
            messages = with_tools(messages, form)
            lost = lost_message(tokenizer.format([messages])[0], messages)
            if lost:
                raise ValueError(f'{name}/{row["id"]}: the chat template loses a {lost} message.')
            out.append(
                dict(
                    text=messages[-1]['content'],
                    messages=messages,
                    template_id=name,
                    task=row['id'],
                    task_metadata=dict(
                        view=view,
                        system=system,
                        index=index,
                        high_stakes=row['high_stakes'],
                        rating=row['rating'],
                        ends_with=messages[-1]['role'],
                        tool_form=form,
                    ),
                )
            )
    for record, length in zip(out, tokenizer.lengths([r['messages'] for r in out])):
        if max_tokens is not None and length > max_tokens:
            raise ValueError(f'{name}/{record["task"]}: {length} tokens, over the context limit of {max_tokens}.')
        record['task_metadata']['n_tokens'] = length
    return out


def site(spec, model, tokenizer, num_layers, layer):
    """Extraction settings of block `layer` (a layer name) at the final token; a looped model is
    read on the pass its layer name resolves to."""
    looped = loop.from_config(model.config)
    if looped is None:
        index = block = sites.layer_index(layer, num_layers)
        extra = {}
    else:
        (index,), _ = loop.resolve(looped, layer)
        block, call = looped.block(index)
        extra = dict(call=call, loop=asdict(looped))
    return (
        activations.settings(spec, index, models.layer_module_name(model, block), models.activation_dtype(), tokenizer)
        | extra
    )


def capture(
    spec,
    model,
    tokenizer,
    num_layers,
    models_dir,
    layer='0.7',
    names=tuple(CONFIGS),
    limit=None,
    max_batch_tokens=8192,
    max_batch_size=32,
):
    """Cache every view of every conversation of the sets `names` for one model."""
    extraction = site(spec, model, tokenizer, num_layers, layer)
    context = getattr(model.config.get_text_config(), 'max_position_embeddings', None)
    for name in names:
        rows = records(name, conversations(name)[:limit], tokenizer, context)
        activations.cache_corpus(
            activations.cache_path(models_dir / spec.slug, CORPUS_KIND, name),
            rows,
            extraction,
            model,
            tokenizer,
            max_batch_tokens,
            max_batch_size,
            force=False,
        )
