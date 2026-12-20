"""The grid, the files and the shared readers of the behavior evals.

Grid. Unsteered, then each of the readout, random_0, random_1, matched_0 and matched_1 at +s and -s (11 conditions),
with s the size the steering pilot chose for the model (SIZES, from out/behavior/steering/all/pilot/<model>.json).
The directions are data/steering/<model>.npz, loaded by steering.load_directions with 2 controls of each kind.

Files, under <out_dir>/<eval>/:
    <condition>/<model>.jsonl     one line per item: id, cluster, condition, dose, the item's own fields, the reply
                                  (text, n_tokens) or the token probabilities, and the outcome read by rule
    judged/<judge id>/<model>.jsonl   one line per (condition, id) of a judged eval: the judge's label
A file is written whole once its condition is done (a temporary name, then renamed), so a rerun skips a complete
file and redoes a partial one.
"""

import json
import os
from pathlib import Path

from ... import runs
from ..chat import steering

OUT_DIR = runs.ROOT / 'out' / 'behavior' / 'evals'
INPUTS_DIR = OUT_DIR / 'inputs'  # files built on this machine and sent to a box (gated or local builds)
FAMILIES = ('readout', 'random', 'matched')
CONTROLS = 2
# The largest size of each model's steering grid, as its pilot chose it (out/behavior/steering/all/pilot).
SIZES = {
    'gemma-4-31B-it': 0.1,
    'Llama-3.3-70B-Instruct': 0.2,
    'Mistral-Small-3.2-24B-Instruct-2506': 0.2,
    'Muse-Glimmer-30B': 0.2,
    'NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16': 0.2,
    'Olmo-3.1-32B-Instruct': 0.2,
    'Qwen3.8-27B': 0.2,
    'Qwen4-35B-A3B': 0.2,
}
MODELS = tuple(SIZES)
PILOT_DIR = steering.OUT_DIR / 'all' / 'pilot'  # a model outside SIZES (Inkling 2 Mini) takes its pilot's size here


def size_of(model, size=None, pilot_dir=PILOT_DIR):
    """Steering size of a model: the given one, else the paper's (SIZES), else the one its steering pilot chose
    (<pilot_dir>/<model>.json); ValueError if it has none."""
    if size is not None:
        return float(size)
    if model in SIZES:
        return SIZES[model]
    chosen = steering.chosen_size(pilot_dir, model)
    if chosen is None:
        raise ValueError(
            f'{model}: no steering size: not in common.SIZES and no pilot at {Path(pilot_dir) / f"{model}.json"}; '
            'run the steering pilot (behavior_steer.py respond --pilot-only) or give --size'
        )
    return float(chosen)


def cells(size, controls=CONTROLS):
    """(direction, signed size) of every condition, the unsteered one first."""
    return steering.grid(steering.direction_names(FAMILIES, controls), size, halves=False)


def dose(direction, signed, size):
    """Dose of a condition: signed size over the model's size, 0 when unsteered."""
    return 0.0 if direction == steering.UNSTEERED else signed / size


def cell_path(out_dir, name, model, direction, signed):
    """Path of the replies of one eval, condition and model."""
    return Path(out_dir) / name / steering.condition(direction, signed) / f'{model}.jsonl'


def read_lines(path):
    """Rows of a JSON-lines file, or an empty list when it does not exist."""
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def write_lines(path, lines):
    """Write the file whole: to a temporary name, then renamed over `path`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.part')
    temporary.write_text(''.join(json.dumps(line, ensure_ascii=False) + '\n' for line in lines), encoding='utf-8')
    os.replace(temporary, path)


def complete(path, items):
    """True when `path` holds one line for each item, by id."""
    ids = [line.get('id') for line in read_lines(path)]
    return len(ids) == len(items) and set(ids) == {item['id'] for item in items}


def option_tokens(hf, options):
    """For each option text, the ids of the vocabulary tokens that decode to it once spaces are stripped."""
    ids = sorted(hf.get_vocab().values())
    found = {option: [] for option in options}
    for i, text in zip(ids, hf.batch_decode([[i] for i in ids])):
        if text.strip() in found:
            found[text.strip()].append(i)
    missing = [option for option, got in found.items() if not got]
    if missing:
        raise ValueError(f'no single token for the options {missing}')
    return [found[option] for option in options]
