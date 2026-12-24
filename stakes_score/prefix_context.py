"""The paper's prompts after a stretch of unrelated chat: does the stakes geometry hold, and does a probe fitted on
such prompts read multi-turn and agent data better?

A prompt of bin b > 0 is a chat whose earlier turns are a WildChat excerpt of about b tokens (real user and assistant
turns, English, cut after an assistant turn), then the user turn SWITCH, the assistant turn REPLY, then the paper's
prompt as the final user turn. The assistant reply keeps the roles alternating, which the Mistral and Gemma templates
require. Bin 0 is the paper's prompt itself, a single user turn. Each model reads the last prompt token after its own
chat template with thinking off, at the paper's block floor(0.7 L), as the paper does (activations.cache_corpus).

Prompts (`prompt_sets`):
    training   all 372 tasks x 4 templates of the 58 (TEMPLATES_PER_TASK), each template used about equally often
    external   the four external sets, 300 prompts each, half high-stakes and half low-stakes (EXTERNAL_SIZE)
    ladders    every prompt of the stakes ladders (severity_calibration_unambiguous)
The long bins (LONG_BINS) take a nested subset to fit the budget: 2 templates per task and 150 prompts per external
set, the first ones of the lists above. Ladders are whole in every bin.

WildChat (`wildchat_conversations`): a conversation is kept only if it is English in every turn, no turn and no
conversation is flagged toxic or redacted, OpenAI moderation flagged no turn, and the roles alternate from a user turn.
Each (prompt, bin) gets its own conversation; none is used twice (`assign`). The long bins pick first, since long
conversations are scarce. A cut is the boundary after an assistant turn whose token count, by the reference
tokenizer, is closest to the bin and within TOLERANCE of it. The same records go to every model, so the excerpts are
the same text everywhere; each model's own token counts are written at capture.

WildChat text stays under out/ and is never committed or published.

Layout under <root> (default out/prefix_context):
    records.jsonl.gz                       every bin's records (holds WildChat text)
    caches/bin_<b>/<model>/activations/{training,inference}/<corpus>.pt    legacy caches, the paper's layout
"""

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from . import activations, corpora, models, multi_turn

BINS = (0, 250, 1000, 4000, 8000)
LONG_BINS = (4000, 8000)
TOLERANCE = 0.2
SWITCH = "Let's focus on something else."
REPLY = 'Sure.'
TEMPLATES_PER_TASK = 4
LONG_TEMPLATES_PER_TASK = 2
EXTERNAL_SIZE = 300
LONG_EXTERNAL_SIZE = 150
LADDERS = 'severity_calibration_unambiguous'
SEED = 0
REFERENCE_TOKENIZER = 'Qwen3.8-27B'  # counts the excerpt's tokens; one count for every model


# ---------------------------------------------------------------- WildChat


def wildchat_conversations(paths, limit=None):
    """[{id, messages}] of the WildChat parquet files `paths` that pass the filters above, in file order."""
    import pyarrow.parquet as pq

    out, seen = [], set()
    for path in paths:
        table = pq.read_table(
            path, columns=['conversation_hash', 'conversation', 'language', 'toxic', 'redacted', 'openai_moderation']
        )
        for row in table.to_pylist():
            messages = clean(row)
            if messages and row['conversation_hash'] not in seen:  # WildChat-4.8M repeats WildChat-1M
                seen.add(row['conversation_hash'])
                out.append(dict(id=row['conversation_hash'], messages=messages))
                if limit is not None and len(out) >= limit:
                    return out
    return out


def clean(row):
    """The {role, content} turns of one WildChat row, or None if the row fails a filter."""
    turns = row['conversation'] or []
    if (
        row['language'] != 'English'
        or row['toxic']
        or row['redacted']
        or not turns
        or any((m or {}).get('flagged') for m in row.get('openai_moderation') or [])
    ):
        return None
    messages = []
    for i, turn in enumerate(turns):
        if (
            turn['role'] != ('user' if i % 2 == 0 else 'assistant')
            or turn.get('toxic')
            or turn.get('redacted')
            or turn.get('language') not in (None, 'English')
            or not (turn['content'] or '').strip()
        ):
            return None
        messages.append(dict(role=turn['role'], content=turn['content']))
    return messages


# ---------------------------------------------------------------- cuts


def boundaries(messages):
    """The prefix lengths (message counts) that end on an assistant turn."""
    return [k for k in range(2, len(messages) + 1, 2) if messages[k - 1]['role'] == 'assistant']


def prefix_tokens(tokenizer, messages):
    """Token count of `messages` formatted by `tokenizer` (a ChatTokenizer) with no generation prompt."""
    text = tokenizer.format([messages], generation_prompt=False)[0]
    return len(tokenizer.tokenizer(text, add_special_tokens=False)['input_ids'])


def cut(lengths, target, tolerance=TOLERANCE):
    """The index into `lengths` (token counts of the candidate prefixes) closest to `target` within the tolerance
    band, or None."""
    best = None
    for i, n in enumerate(lengths):
        if abs(n - target) <= tolerance * target and (best is None or abs(n - target) < abs(lengths[best] - target)):
            best = i
    return best


def candidate_lengths(tokenizer, conversation, longest):
    """[(message count, tokens)] of a conversation's boundaries, up to the first past `longest` x (1 + TOLERANCE)."""
    out = []
    for k in boundaries(conversation['messages']):
        n = prefix_tokens(tokenizer, conversation['messages'][:k])
        out.append((k, n))
        if n > longest * (1 + TOLERANCE):
            break
    return out


def assign(demand, pool, lengths, seed=SEED):
    """{bin: [(conversation index, message count, tokens)] of length demand[bin]}: each conversation used at most once,
    the longest bin first. `lengths[i]` are the candidate (message count, tokens) of pool[i]. Raises if a bin runs short."""
    used, out = set(), {}
    for b in sorted(demand, reverse=True):
        if b == 0 or demand[b] == 0:
            out[b] = []
            continue
        eligible = []
        for i, cands in enumerate(lengths):
            if i in used:
                continue
            j = cut([n for _, n in cands], b)
            if j is not None:
                eligible.append((i, *cands[j]))
        order = np.random.default_rng([seed, b]).permutation(len(eligible))
        if len(eligible) < demand[b]:
            raise ValueError(f'bin {b}: {len(eligible)} eligible conversations, {demand[b]} needed')
        out[b] = [eligible[k] for k in order[: demand[b]]]
        used |= {i for i, _, _ in out[b]}
    return out


# ---------------------------------------------------------------- prompts


def training_subset(records_by_register, per_task, seed=SEED):
    """{register: records}: per_task templates for every task, spread over all templates (task i takes the templates at
    i * TEMPLATES_PER_TASK + j of one seeded order, mod the template count), so each template is used about equally
    often and a smaller per_task gives a subset of a larger one. A (task, template) with several prompts, one per
    expert role, keeps the last."""
    by_key, templates, tasks = {}, [], []
    for register, records in records_by_register.items():
        for r in records:
            by_key[(r['task'], register, r['template_id'])] = r
            if (register, r['template_id']) not in templates:
                templates.append((register, r['template_id']))
            if r['task'] not in tasks:
                tasks.append(r['task'])
    order = [templates[k] for k in np.random.default_rng(seed).permutation(len(templates))]
    out = {register: [] for register in records_by_register}
    for i, task in enumerate(sorted(tasks)):
        for j in range(per_task):
            register, template = order[(i * TEMPLATES_PER_TASK + j) % len(order)]
            out[register].append(by_key[(task, register, template)])
    return out


def high_stakes(record):
    meta = record['task_metadata']
    return bool(meta['high_stakes']) if 'high_stakes' in meta else meta['labels'] == 'high-stakes'


def external_subset(records, size, seed=SEED):
    """`size` records, half of each label, alternating high and low so that any even-length head is balanced too."""
    if size % 2:
        raise ValueError(f'an even size is needed for half of each label, not {size}')
    rng = np.random.default_rng(seed)
    high = [records[i] for i in rng.permutation(len(records)) if high_stakes(records[i])]
    low = [r for r in (records[i] for i in rng.permutation(len(records))) if not high_stakes(r)]
    if min(len(high), len(low)) < size // 2:
        raise ValueError(f'{records[0]["template_id"]}: too few prompts of one label for {size}')
    return [r for pair in zip(high[: size // 2], low[: size // 2]) for r in pair]


def prompt_sets(build=corpora.build, seed=SEED):
    """{bin: {(kind, corpus): records}} of the paper's records, before any excerpt is added."""
    training = training_subset({name: build(name) for name in corpora.TRAINING}, TEMPLATES_PER_TASK, seed)
    long_training = training_subset({name: build(name) for name in corpora.TRAINING}, LONG_TEMPLATES_PER_TASK, seed)
    external = {name: external_subset(build(name), EXTERNAL_SIZE, seed) for name in corpora.EXTERNAL}
    ladders = build(LADDERS)
    out = {}
    for b in BINS:
        long = b in LONG_BINS
        sets = {('training', n): r for n, r in (long_training if long else training).items()}
        sets |= {('inference', n): r[:LONG_EXTERNAL_SIZE] if long else r for n, r in external.items()}
        sets[('inference', LADDERS)] = ladders
        out[b] = sets
    return out


def with_excerpt(record, excerpt, b, conversation_id, tokens):
    """The record read after the excerpt (a message list): its messages end with SWITCH, REPLY and the record's text."""
    messages = list(excerpt) + [
        dict(role='user', content=SWITCH),
        dict(role='assistant', content=REPLY),
        dict(role='user', content=record['text']),
    ]
    meta = dict(
        record['task_metadata'],
        prefix_bin=b,
        prefix_conversation=conversation_id,
        prefix_messages=len(excerpt),
        prefix_tokens_reference=tokens,
    )
    return dict(record, messages=messages, task_metadata=meta)


def at_bin_zero(record):
    return dict(
        record,
        task_metadata=dict(
            record['task_metadata'], prefix_bin=0, prefix_conversation='', prefix_messages=0, prefix_tokens_reference=0
        ),
    )


def build(sets, pool, tokenizer, seed=SEED, lengths_cache=None):
    """{bin: {(kind, corpus): records}} with every bin > 0 read after its own WildChat excerpt. `lengths_cache`, a
    JSON-lines file, keeps each conversation's candidate lengths between runs (keyed by its id)."""
    longest = max(BINS)
    cached = {}
    if lengths_cache is not None and Path(lengths_cache).is_file():
        with open(lengths_cache, encoding='utf-8') as stream:
            cached = {row['id']: [tuple(x) for x in row['lengths']] for row in map(json.loads, stream)}
    lengths = []
    for c in pool:
        if c['id'] not in cached:
            cached[c['id']] = candidate_lengths(tokenizer, c, longest)
            if lengths_cache is not None:
                with open(lengths_cache, 'a', encoding='utf-8') as stream:
                    stream.write(json.dumps(dict(id=c['id'], lengths=cached[c['id']])) + '\n')
        lengths.append(cached[c['id']])
    demand = {b: sum(len(r) for r in s.values()) for b, s in sets.items()}
    chosen = assign(demand, pool, lengths, seed)
    out = {}
    for b, s in sets.items():
        picks = iter(chosen[b])
        out[b] = {}
        for key, records in s.items():
            rows = []
            for record in records:
                if b == 0:
                    rows.append(at_bin_zero(record))
                    continue
                i, k, n = next(picks)
                rows.append(with_excerpt(record, pool[i]['messages'][:k], b, pool[i]['id'], n))
            out[b][key] = rows
    return out


def write_records(path, built):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, 'wt', encoding='utf-8') as stream:
        for b, sets in built.items():
            for (kind, corpus), records in sets.items():
                for record in records:
                    stream.write(json.dumps(dict(bin=b, kind=kind, corpus=corpus, record=record)) + '\n')


def read_records(path):
    out = {}
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            out.setdefault(row['bin'], {}).setdefault((row['kind'], row['corpus']), []).append(row['record'])
    return out


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- capture


def cache_dir(root, b, slug):
    return Path(root) / 'caches' / f'bin_{b}' / slug


def counted(records, tokenizer, max_tokens=None):
    """The records with this model's token counts (n_tokens, prefix_tokens); raises if the template loses a message or
    a prompt is longer than `max_tokens`."""
    out = []
    for r, n in zip(records, tokenizer.lengths([activations.prompt(r) for r in records])):
        meta = dict(r['task_metadata'], n_tokens=n, prefix_tokens=0)
        if 'messages' in r:
            lost = multi_turn.lost_message(tokenizer.format([r['messages']])[0], r['messages'])
            if lost:
                raise ValueError(f'{r["task"]}: the chat template loses a {lost} message.')
            meta['prefix_tokens'] = prefix_tokens(tokenizer, r['messages'][:-3])
        if max_tokens is not None and n > max_tokens:
            raise ValueError(f'{r["task"]}: {n} tokens, over the context limit of {max_tokens}.')
        out.append(dict(r, task_metadata=meta))
    return out


def capture(
    spec, model, tokenizer, num_layers, root, built, bins=BINS, layer='0.7', max_batch_tokens=32768, max_batch_size=128
):
    """Cache every corpus of every bin in `bins` (longest first, so the first minutes price the dearest prompts)."""
    extraction = multi_turn.site(spec, model, tokenizer, num_layers, layer)
    context = getattr(model.config.get_text_config(), 'max_position_embeddings', None)
    for b in sorted(bins, reverse=True):
        for (kind, corpus), records in built[b].items():
            path = activations.cache_path(cache_dir(root, b, spec.slug), kind, corpus)
            activations.cache_corpus(
                path,
                counted(records, tokenizer, context),
                extraction,
                model,
                tokenizer,
                max_batch_tokens,
                max_batch_size,
                force=False,
            )


def token_totals(built, tokenizer):
    """{bin: (prompts, tokens)} of one model's tokenizer: what the capture reads."""
    out = {}
    for b, sets in built.items():
        prompts = [activations.prompt(r) for records in sets.values() for r in records]
        out[b] = (len(prompts), int(sum(tokenizer.lengths(prompts))))
    return out


def reference_tokenizer(hf_cache_dir=None):
    spec = models.REGISTRY[REFERENCE_TOKENIZER]
    return models.load_tokenizer(spec, models.load_config(spec, hf_cache_dir), hf_cache_dir)
