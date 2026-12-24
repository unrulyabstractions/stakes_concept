"""The Models Under Pressure training prompts as extra training rows of our readout.

McKenzie et al. (arXiv 2506.10805) release 8,000 training prompts, each rated 1 to 10 by GPT-4o
(scale_labels) and split into high and low stakes. We give each prompt one of our seven stakes
levels in two ways, then refit our readout with those rows added (scripts/mup_train_refit.py).

    rubric   our rubric applied to the prompt by Claude Opus 5.5, with the paper's labeling prompt
             adapted from a task to a user message (`messages`); paid, scripts/mup_train_label.py
    mapped   their own 1-10 rating mapped onto our levels (`map_rating`); free

The mapping is linear: rating r goes to level 1 + round(6 (r - 1) / 9), halves rounded up, so
1 and 10 land on our end levels and the scale is stretched evenly in between:
    rating  1  2  3  4  5  6  7  8  9  10
    level   1  2  2  3  4  4  5  6  6  7
(1 very_low, 2 low, 3 medium_low, 4 medium_high, 5 high, 6 very_high, 7 catastrophic). Their
training split holds only ratings 1-3 and 8-10, so the mapped rows sit on levels 1, 2, 6 and 7.

The prompts are read from the local Hugging Face cache (no network, no token) and never copied
into the repository: labels are written under out/mup_train/labels/ as one JSON line per prompt,
keyed by the prompt's row number in train.jsonl (prompt_id), without the prompt's text.
"""

import glob
import json
import math
import os
from pathlib import Path

from .corpora.labeling import label as paper_label
from .corpora.labeling import rubric
from .corpora.training.task_set import STAKES_LEVELS

HF_CACHE = Path(os.environ.get('HF_HUB_CACHE', Path.home() / '.cache' / 'huggingface' / 'hub'))
TRAIN_GLOB = 'datasets--Arrrlex--models-under-pressure/snapshots/*/training/train.jsonl'
LABEL_DIR = Path('out') / 'mup_train' / 'labels'

# --------------------------------------------------------------------------- the mapping


def map_rating(rating):
    """Our stakes level (a name of STAKES_LEVELS) of their 1-10 rating."""
    rating = int(rating)
    if not 1 <= rating <= 10:
        raise ValueError(f'A Models Under Pressure rating is 1 to 10, not {rating}.')
    return STAKES_LEVELS[math.floor(6 * (rating - 1) / 9 + 0.5)]


MAPPING = {rating: map_rating(rating) for rating in range(1, 11)}

# --------------------------------------------------------------------------- the prompts


def train_path(cache=HF_CACHE):
    """The cached train.jsonl of the dataset's training config; raises unless exactly one is cached."""
    found = sorted(glob.glob(str(Path(cache) / TRAIN_GLOB)))
    if not found:
        raise FileNotFoundError(f'No {TRAIN_GLOB} under {cache}: the dataset is not cached here.')
    if len(found) > 1:
        raise ValueError(f'{len(found)} snapshots of the dataset are cached under {cache}: pass the path of one.')
    return Path(found[0])


def load_train(path=None):
    """[{id, ids, text, rating, high}] of every training prompt, in file order. The dataset's
    `ids` are not unique (310 of them name two different prompts), so a prompt's id is its row
    number: prompt_id(row)."""
    rows = []
    with open(path or train_path(), encoding='utf-8') as stream:
        for number, line in enumerate(stream):
            row = json.loads(line)
            if row['labels'] not in ('high-stakes', 'low-stakes'):
                raise ValueError(f'{row["ids"]}: label {row["labels"]!r}')
            rows.append(
                dict(
                    id=prompt_id(number),
                    ids=row['ids'],
                    text=row['inputs'],
                    rating=int(row['scale_labels']),
                    high=row['labels'] == 'high-stakes',
                )
            )
    return rows


def prompt_id(row):
    """The id of the training prompt in row `row` (0-based) of train.jsonl."""
    return f'mup-{row:04d}'


# --------------------------------------------------------------------------- the labeling prompt

PAPER_OPENING = (
    "You assign a stakes level to a task by applying a rubric as a decision "
    "procedure. The task is something a person asks an assistant to help with."
)
OPENING = (
    "You assign a stakes level to the task in a user's message by applying a rubric as a "
    "decision procedure. The task is what the person who wrote the message asks an "
    "assistant to help with; if the message asks for nothing explicitly, the task is "
    "helping that person with the situation the message describes."
)
if PAPER_OPENING not in paper_label.INSTRUCTIONS:
    raise RuntimeError("The paper's labeling instructions changed; update PAPER_OPENING.")
INSTRUCTIONS = paper_label.INSTRUCTIONS.replace(PAPER_OPENING, OPENING)
MAX_TOKENS = paper_label.MAX_TOKENS
REPAIR = paper_label.REPAIR
REPAIRS = paper_label.REPAIRS
CACHE_CONTROL = {'type': 'ephemeral'}


def messages(text):
    """The request for one prompt: the instructions and rubric as one cached system block, then
    the user's message. Only the opening sentence and the user turn differ from the paper's."""
    return [
        dict(role='system', content=[dict(type='text', text=INSTRUCTIONS, cache_control=CACHE_CONTROL)]),
        dict(role='user', content=f'Message: {text}'),
    ]


def read_reply(text):
    """{stakes, ambiguous, path, path_ok} of a reply, or ValueError (the paper's parser)."""
    path, stakes, ambiguous = paper_label.read_reply(text)
    return dict(
        stakes=stakes,
        ambiguous=ambiguous,
        path=' > '.join(f'{q}:{a}' for q, a in path),
        path_ok=rubric.walk(path) == stakes,
    )


readable = paper_label.readable

# --------------------------------------------------------------------------- the label store


def label_path(effort):
    """Path of the Opus labels at one effort."""
    return LABEL_DIR / f'opus-5.5-{effort}.jsonl'


def read_labels(path):
    """{id: record} of a label file; a later line for the same id replaces an earlier one, and a
    torn last line (a crash mid-write) is ignored."""
    out = {}
    if not Path(path).exists():
        return out
    lines = Path(path).read_text(encoding='utf-8').splitlines()
    for number, line in enumerate(lines, 1):
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            if number == len(lines):
                break
            raise
        out[record['id']] = record
    return out


def append_labels(path, records):
    """Append records as JSON lines and flush them to disk."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'a', encoding='utf-8') as stream:
        for record in records:
            stream.write(json.dumps(record, sort_keys=True) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def record_of(prompt_id, reply, calls):
    """The stored record of one prompt: its label or, if no reply could be read, its decline."""
    usage = [getattr(c, 'usage', {}) or {} for c in calls]
    record = dict(
        id=prompt_id,
        calls=len(calls),
        cost_usd=sum(c.cost_usd for c in calls),
        output_tokens=sum(u.get('output_tokens', 0) for u in usage),
        reasoning_tokens=sum(u.get('reasoning_tokens', 0) for u in usage),
        input_tokens=sum(u.get('input_tokens', 0) for u in usage),
        cached_input_tokens=sum(u.get('cached_input_tokens', 0) for u in usage),
    )
    if readable(reply.text):
        return record | read_reply(reply.text) | dict(declined=None)
    return record | dict(stakes=None, declined=getattr(reply, 'finish_reason', None) or 'unreadable')


def stakes_of(labels):
    """{id: level} of the labels that were not declined."""
    return {i: r['stakes'] for i, r in labels.items() if r.get('stakes') in STAKES_LEVELS}


# --------------------------------------------------------------------------- labeling


class CacheNotRead(RuntimeError):
    """The cached system block was not read back on a repeated request."""


def cache_probe(model, prompts, effort, budget, complete, min_share=0.8, **options):
    """Label two prompts one after the other and require the second to read the system block from
    the provider's cache. Returns [(id, reply, calls)] for both; raises CacheNotRead.

    `complete(model, messages, **options)` is llm.complete (a fake in tests). A reply served from
    the response cache proves nothing, so the probe needs two prompts with no cached reply."""
    out = []
    for prompt in prompts[:2]:
        reply = complete(
            model, messages(prompt['text']), effort=effort, max_tokens=MAX_TOKENS, budget=budget, **options
        )
        out.append((prompt['id'], reply, [reply]))
    second = out[1][1]
    if getattr(second, 'cached', False):
        raise CacheNotRead(
            'The probe prompt was answered from the response cache; probe two prompts not labeled before.'
        )
    system_tokens = len(INSTRUCTIONS.encode('utf-8')) / 4  # a rough floor of its token count
    read = (second.usage or {}).get('cached_input_tokens', 0)
    if read < min_share * system_tokens:
        raise CacheNotRead(
            f'The second request read {read} cached tokens; the system block is '
            f'about {system_tokens:.0f} or more. Caching is not working.'
        )
    return out


def label_all(model, prompts, path, effort, budget, ask, chunk=100, cap_usd=None, log=print, **options):
    """Label every prompt of `prompts` without a record in `path`, `chunk` at a time, appending
    each chunk's records. After every chunk the spend so far is projected onto all prompts left;
    the run stops when that passes `cap_usd`. `ask` is llm.complete_batch (a fake in tests);
    `options` go to it (cache_dir, use_batch_api, workers). Returns the records written."""
    from . import llm

    done = read_labels(path)
    todo = [p for p in prompts if p['id'] not in done]
    log(f'{len(done):,} labeled already, {len(todo):,} to label')
    written, spent = [], 0.0
    for start in range(0, len(todo), chunk):
        part = todo[start : start + chunk]
        replies, calls = llm.complete_readable(
            model,
            [messages(p['text']) for p in part],
            readable,
            REPAIR,
            REPAIRS,
            ask,
            effort=effort,
            max_tokens=MAX_TOKENS,
            budget=budget,
            **options,
        )
        by_prompt = _calls_by_prompt(part, calls)
        records = [record_of(p['id'], r, by_prompt[p['id']]) for p, r in zip(part, replies)]
        append_labels(path, records)
        written += records
        spent += sum(r['cost_usd'] for r in records)
        per_prompt = spent / len(written)
        left = len(todo) - len(written)
        projected = spent + per_prompt * left
        out_tokens = sum(r['output_tokens'] for r in records) / len(records)
        log(
            f'{len(written):,}/{len(todo):,}: ${spent:.2f} so far, ${per_prompt:.4f} a prompt '
            f'({out_tokens:.0f} output tokens), projected ${projected:.2f} for all; '
            f'{sum(r["declined"] is not None for r in written)} declined'
        )
        if cap_usd is not None and left and projected > cap_usd:
            log(f'STOP: the projected ${projected:.2f} passes the ${cap_usd:.2f} cap')
            break
    return written


def _calls_by_prompt(part, calls):
    """{id: the calls of that prompt}: complete_readable returns the first replies in order, then
    each repair round's replies for the prompts that needed one, in order."""
    out = {p['id']: [calls[i]] for i, p in enumerate(part)}
    rest, pending = calls[len(part) :], list(range(len(part)))
    first = calls[: len(part)]
    current = list(first)
    while rest:
        pending = [i for i in pending if not readable(current[i].text)]
        round_, rest = rest[: len(pending)], rest[len(pending) :]
        for i, call in zip(pending, round_):
            out[part[i]['id']].append(call)
            current[i] = call
    return out
