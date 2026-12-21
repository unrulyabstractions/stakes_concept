"""The steering run's plan: per model and shard, the cells and replies still to make and their GPU time.

A cell is one (direction, signed size) of the test grid. Its replies are the prompts of the chosen sets
that its files do not hold yet, so a rerun or a model with older cells counts only what is left.

GPU time is the replies times a rate in GPU seconds per reply, measured on one ~80 GB GPU by the first
two models' test runs (45 conditions x 120 prompts, model load included): Qwen3.8 27B in 1.98 h, Gemma 4 31B in
3.32 h. A model without a measured rate is given Gemma's, the slower one; Llama 3.3 70B is given Gemma's
times the ratio of their parameters, on its two GPUs. The pilot is priced at its worst case: every size
of SIZES, both signs, every pilot direction.
"""

import pandas as pd

from . import steering

PAPER_MODELS = (
    'gemma-4-31B-it',
    'Inkling-2-Mini',
    'Llama-3.3-70B-Instruct',
    'Mistral-Small-3.2-24B-Instruct-2506',
    'Muse-Glimmer-30B',
    'NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16',
    'Olmo-3.1-32B-Instruct',
    'Qwen3.8-27B',
    'Qwen4-35B-A3B',
)
MEASURED_REPLIES = (1 + 11 * 4) * 120  # unsteered, and readout, 5 random, 5 matched at 4 doses
MEASURED_HOURS = {'Qwen3.8-27B': 1.98, 'gemma-4-31B-it': 3.32}
SLOWEST = 'gemma-4-31B-it'
SCALED = {'Llama-3.3-70B-Instruct': 70 / 31}  # parameters over Gemma's
BOXES = {'Llama-3.3-70B-Instruct': '2x80GB'}  # 141 GB of bf16 weights: one 141 GB card cannot hold them
DEFAULT_BOX = '1x80GB'
JUDGE_USD_PER_REPLY = 0.749 / 5400  # the dearer of the first two models' judging (haiku-5.5)


def grid_size(folder, model):
    """The largest size of the model's test grid: the pilot's choice under <folder>/pilot, else the largest
    size of the replies under <folder>/test (a run given --size), else None."""
    return (
        steering.chosen_size(folder / 'pilot', model)
        or max((abs(size) for _, size in steering.stored_grid(folder / 'test', model)), default=None)
        or None
    )


def rate(model):
    """(GPU seconds per reply, where the number comes from)."""
    if model in MEASURED_HOURS:
        return MEASURED_HOURS[model] * 3600 / MEASURED_REPLIES, 'measured'
    per_reply = MEASURED_HOURS[SLOWEST] * 3600 / MEASURED_REPLIES
    if model in SCALED:
        return per_reply * SCALED[model], f'{SLOWEST} x {SCALED[model]:.2f}'
    return per_reply, f'{SLOWEST}'


def pilot_replies():
    """The pilot's replies at most: the unsteered set and every pilot direction at every signed size."""
    tried = steering.direction_names(steering.TEST_FAMILIES, steering.N_PILOT_CONTROLS)
    return steering.N_PILOT * (1 + 2 * len(steering.SIZES) * len(tried))


def plan(models, folder, sets, shards=3, controls=steering.N_RANDOM, families=steering.TEST_FAMILIES):
    """One row per model and shard (and a 'pilot' row for a model with no pilot under <folder>/pilot):
    the size, the grid's cells in the shard, the cells and replies still to make under <folder>/test,
    and their GPU hours."""
    rows = []
    for model in models:
        size = grid_size(folder, model)
        seconds, source = rate(model)
        box = BOXES.get(model, DEFAULT_BOX)
        if size is None:
            replies = pilot_replies()
            rows.append(
                dict(
                    model=model,
                    shard='pilot',
                    size=None,
                    cells=None,
                    to_run=None,
                    replies=replies,
                    gpu_h=replies * seconds / 3600,
                    rate_s=seconds,
                    rate_from=source,
                    box=box,
                )
            )
        grid = steering.grid(steering.direction_names(families, controls), size or 1.0)
        for index in range(1, shards + 1):
            cells = steering.shard(grid, index, shards)
            todo = steering.missing(folder / 'test', model, cells, sets) if size else {cell: sets for cell in cells}
            replies = sum(len(records) for parts in todo.values() for records in parts.values())
            rows.append(
                dict(
                    model=model,
                    shard=f'{index}/{shards}',
                    size=size,
                    cells=len(cells),
                    to_run=len(todo),
                    replies=replies,
                    gpu_h=replies * seconds / 3600,
                    rate_s=seconds,
                    rate_from=source,
                    box=box,
                )
            )
    return pd.DataFrame(rows)


def planned_pairs(model, folder, sets, controls=steering.N_RANDOM, families=steering.TEST_FAMILIES, max_new_tokens=512):
    """(prompt, stand-in reply) of every reply the model's grid still lacks under <folder>/test: the
    stand-in has 4 bytes per new token, which the estimate counts as one token each."""
    size = grid_size(folder, model)
    grid = steering.grid(steering.direction_names(families, controls), size or 1.0)
    todo = steering.missing(folder / 'test', model, grid, sets) if size else {cell: sets for cell in grid}
    return stand_ins(todo, max_new_tokens)


def stand_ins(todo, max_new_tokens):
    """(prompt, stand-in reply of 4 bytes per new token) of every reply of `todo` (steering.missing)."""
    filler = 'x' * (4 * max_new_tokens)
    return [(r['text'], filler) for parts in todo.values() for records in parts.values() for r in records]


def done_parts(folder, model, cells, sets):
    """'<condition>:<set>' of every cell and set whose replies are complete under `folder`: what a box
    that has none of these files must skip, so that it never writes a file that exists here."""
    todo = steering.missing(folder, model, cells, sets)
    return [f'{steering.condition(*cell)}:{name}' for cell in cells for name in sets if name not in todo.get(cell, {})]
