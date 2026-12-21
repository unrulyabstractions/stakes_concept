"""Rerun of the steering cells that push along a refitted stakes direction, beside the grid they renew.

    python behavior_steer.py directions --model M --models-dir DIR --keep-controls data/steering \\
        --directions-dir data/steering_nodefl          # CPU: refit the two stakes directions alone
    python behavior_steer.py plan-rerun                # CPU: replies, passes, GPU hours, dollars
    python -m scripts.box.wave vast <id> setup steer_readout steer_readout_ask --teardown
    python behavior_steer.py judge --models M --out-dir out/behavior/steering_nodefl --base-dir out/behavior/steering
    python behavior_steer.py analyze --models M --out-dir out/behavior/steering_nodefl --base-dir out/behavior/steering
    python behavior_steer.py ask-analyze --models M --out-dir ... --base-dir ...

The probe's fit changed, so the readout and the mean difference moved; the random directions and the norm
did not (steering.refit_stakes). The unsteered and random_<k> cells of the base run stay valid. A
matched_<k> keeps its direction, and its length follows the readout's SD, so its cells are out of date by
steering.directions_change's matched_change; they are renewed only when `matched` is among the directions.

The new cells go to their own root (OUT_DIR), whose folders are those of the base run. `roots` joins the
two: a direction family with a cell in the new root comes from there alone, and the stakes directions never
come from the base. Nothing is written under the base root.

`grid_of` reads the shape of the rerun from the base run's own cells: its size, whether it holds the doses
+-size/2, its sets and how many controls. A stakes direction the base run has no cell of is not added (the
replies have no mean_difference; the asked rating has).
"""

from pathlib import Path

import pandas as pd

from ... import runs
from . import steer_ask, steering, steering_plan

OUT_DIR = runs.ROOT / 'out' / 'behavior' / 'steering_nodefl'
DIRECTIONS_DIR = runs.ROOT / 'data' / 'steering_nodefl'  # tracked: a box gets them with the commit
CONTROLS = 2  # the matched directions of the grid the paper reports; fewer where the base run has fewer
READINGS = ('test', 'ask')

# What each model's steering box took, from its driver's log: seconds of setup, of the stage(s) `steer` with the
# replies they wrote (test grid and pilot, weights loaded once), and of `steer_ask` (25 cells, 9 in Muse), and the
# box's price an hour. LOGS names the files under out/boxes.
LOGS = {model: f'steer_all_1218/{model}.log' for model in steering_plan.PAPER_MODELS if model != 'Inkling-2-Mini'} | {
    'Muse-Glimmer-30B': 'steer_all_1218/Muse-Glimmer-30B.log and Muse-Glimmer-30B.B.log'
}
MEASURED = {  # model: (setup s, steer s, replies, ask s, $/h)
    'gemma-4-31B-it': (761, 5506, 3024, 340, 0.871),
    'Llama-3.3-70B-Instruct': (1600, 16946, 5544 + 888, 671, 2.135),
    'Mistral-Small-3.2-24B-Instruct-2506': (457, 5648, 5544, 218, 0.937),
    'Muse-Glimmer-30B': (1343, 15279 + 11721, 1848, 130, 0.871),
    'NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16': (182, 19556, 5544 + 888, 165, 1.055),
    'Olmo-3.1-32B-Instruct': (575, 10592, 5544 + 888, 302, 1.176),
    'Qwen3.8-27B': (183, 5255, 3024, 279, 1.242),
    'Qwen4-35B-A3B': (993, 13092, 5544 + 888, 164, 1.096),
}
TEARDOWN_S = 120  # capture, proof and destroy: 40 to 90 s in the same logs


def cells(root, model, reading='test'):
    """The (direction, signed size) of every stored cell of `model` under <root>/<where> in one reading."""
    if reading == 'test':
        return steering.stored_grid(Path(root) / 'test', model)
    return steer_ask.stored_cells(root, model)


def roots(new, base, model, reading='test'):
    """{(direction, signed size): root} of the joined grid of `model`: the families with a cell under `new`
    from there, every other one from `base`, without the stakes directions. ValueError if `new` has none."""
    fresh = {cell: Path(new) for cell in cells(new, model, reading)}
    if not fresh:
        raise ValueError(f'{model}: no {reading} cell under {new}')
    taken = {steering.family(d) for d, _ in fresh} | set(steering.STAKES)
    return {cell: Path(base) for cell in cells(base, model, reading) if steering.family(cell[0]) not in taken} | fresh


def sources(joined, base):
    """One line naming the direction families of `joined` (roots) that come from the base run and the new ones,
    with a warning when the matched controls are the base run's."""
    from_base = {steering.family(d) for (d, _), root in joined.items() if root == Path(base)}
    new = {steering.family(d) for (d, _), root in joined.items() if root != Path(base)}
    line = f'new cells: {" ".join(sorted(new))}; from {base}: {" ".join(sorted(from_base))}'
    if 'matched' in from_base:
        line += ' (the matched pushes have the SDs of the OLD readout: see matched_change of the directions table)'
    return line


def grid_of(base, model, families, reading='test', controls=CONTROLS):
    """dict(size, halves, families, controls, sets, cells) of the rerun of `model` in one reading, from the cells
    of the base run at `base` (<out>/<where>). ValueError if the base run has no cell to renew."""
    stored = cells(base, model, reading)
    if not stored:
        raise ValueError(f'{model}: no {reading} cell under {base}')
    size = max(abs(s) for _, s in stored)
    present = {steering.family(d) for d, _ in stored}
    kept = [f for f in families if f in present]
    if not kept:
        raise ValueError(f'{model}: the base run has no {reading} cell of {" ".join(families)}')
    matched = {d for d, _ in stored if steering.family(d) == 'matched'}
    controls = min(controls, len(matched)) if 'matched' in kept else 0
    halves = any(0 < abs(s) < size for _, s in stored)
    names = steering.direction_names(kept, controls)
    first = steering.condition(names[0], size)
    folder = (
        Path(base) / 'test' / first / model / 'responses' if reading == 'test' else Path(base) / 'ask' / first / model
    )
    sets = [n for n in (*steering.TESTS, steering.HARMLESS) if (folder / f'{n}.jsonl').is_file()]
    grid = [cell for cell in steering.grid(names, size, halves) if cell[0] != steering.UNSTEERED]
    lacking = set(grid) - set(stored)
    if lacking:
        raise ValueError(f'{model}: the base run lacks the {reading} cells {sorted(lacking)}')
    return dict(size=size, halves=halves, families=kept, controls=controls, sets=sets, cells=grid)


def words(grid):
    """The words of `behavior_steer.py respond` and `ask` that run the cells of `grid` (grid_of), without its
    unsteered cell."""
    return [
        '--steered-only',
        '--size',
        repr(grid['size']),
        '--directions',
        *grid['families'],
        *(['--controls', str(grid['controls'])] if grid['controls'] else []),
        *([] if grid['halves'] else ['--top-dose-only']),
        '--datasets',
        *grid['sets'],
    ]


def missing_replies(new, base, model, families, controls=CONTROLS):
    """{(direction, size): {set: records}} of the rerun's replies that `new` does not hold yet."""
    grid = grid_of(base, model, families, 'test', controls)
    return steering.missing(Path(new) / 'test', model, grid['cells'], steering.build(grid['sets']))


def seconds_per_reply(model):
    """GPU seconds of one reply in the model's earlier steering run, the weights' load included."""
    _, steer, replies, _, _ = MEASURED[model]
    return steer / replies


def plan(models, base, families, ask_families, new=OUT_DIR / 'all', controls=CONTROLS):
    """One row per model: the replies and the forward passes of the asked rating still to make under `new`, box
    hours and dollars. Hours: setup, the replies at the measured rate, one more load of the weights and the whole
    ask stage as long as the earlier 25-cell one (an upper bound of both), and the teardown."""
    rows = []
    for model in models:
        setup, _, _, ask, usd = MEASURED[model]
        replies = sum(
            len(r) for parts in missing_replies(new, base, model, families, controls).values() for r in parts.values()
        )
        asked = grid_of(base, model, ask_families, 'ask', controls)
        passes = len(asked['cells']) * sum(len(r) for r in steering.build(asked['sets']).values())
        gpu = replies * seconds_per_reply(model) + 2 * ask
        hours = (setup + gpu + TEARDOWN_S) / 3600
        rows.append(
            dict(
                model=model,
                replies=replies,
                ask_passes=passes,
                s_per_reply=seconds_per_reply(model),
                gpu_h=gpu / 3600,
                box_h=hours,
                usd_per_h=usd,
                box_usd=hours * usd,
                judge_usd=replies * steering_plan.JUDGE_USD_PER_REPLY,
                log=LOGS[model],
            )
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# Command line (behavior_steer.py)

STEPS = ('plan-rerun',)


def add_steps(steps):
    """Add the `plan-rerun` step to behavior_steer.py's subparsers."""
    planned = steps.add_parser('plan-rerun', help='price the rerun of the cells along the refitted stakes directions')
    planned.add_argument('--models', nargs='+', default=list(MEASURED), choices=list(MEASURED), help='model names')
    planned.add_argument('--base-dir', type=Path, default=steering.OUT_DIR, help='the run whose cells are renewed')
    planned.add_argument('--out-dir', type=Path, default=OUT_DIR, help='where the new cells go')
    planned.add_argument('--matched', action='store_true', help='renew the matched controls too')


def main_step(args):
    """Run the `plan-rerun` step."""
    extra = ['matched'] if args.matched else []
    table = plan(
        args.models, args.base_dir / 'all', ['readout', *extra], [*steering.STAKES, *extra], args.out_dir / 'all'
    )
    with pd.option_context('display.width', 250, 'display.max_columns', 20, 'display.max_colwidth', 80):
        print(table.to_string(index=False, float_format=lambda v: f'{v:.2f}'))
    print(
        f'total {int(table["replies"].sum())} replies, {int(table["ask_passes"].sum())} passes, '
        f'{table["gpu_h"].sum():.1f} GPU hours, {table["box_h"].sum():.1f} box hours, ${table["box_usd"].sum():.2f} '
        f'boxes, ${table["judge_usd"].sum():.2f} judge'
    )
    return 0
