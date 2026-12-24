"""How much longer the equal-SD random pushes are than pushes of the stakes push's length in SDs, and what it changes.

    python for_paper/rebuild/steering_tables/control_length.py

One row per analysed model: both lengths in standard deviations at the largest dose, their ratio, the largest cosine of
the stakes direction with a random one, and for caution and the self-rating the difference of the primary test against
the equal-SD control as run (`difference`) and with each control slope divided by the ratio (`rescaled`), its value at
the matched length if a reply's slope is proportional to the length of the push. Prints; writes nothing.
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd

from for_paper import steering_runs as runs
from stakes_score.behavior.chat import steer_ask, steer_rerun, steering, steering_analysis

CONTROLS = 2
JUDGE = 'haiku-5.5'


def rescaled(table, ratio):
    """`table` (prompts x directions slopes) with the slopes of the equal-SD controls divided by `ratio`."""
    return table.assign(**{c: table[c] / ratio for c in table if c.startswith('matched_')})


def outcomes(model, sets, controls):
    """{outcome: rows of the test sets} of the joined runs of `model`."""
    kept = {'readout', *steering.direction_names(('random', 'matched'), controls)}
    cells = steer_rerun.roots(runs.STEERED, runs.BASE, model)
    size = max(abs(s) for _, s in cells)
    folders = {cell: root / 'test' for cell, root in cells.items()}
    rated = steering_analysis.frame(runs.STEERED / 'test', model, JUDGE, sets, size, None, kept, roots=folders)
    asked = steer_rerun.roots(runs.STEERED, runs.BASE, model, 'ask')
    asked = {c: r for c, r in asked.items() if c[0] in kept or c[0] == steering.UNSTEERED}
    answers, _ = steer_ask.frame(runs.STEERED, model, sets, roots=asked)
    return size, dict(caution=rated, expected=answers)


def row(model, sets):
    controls = 1 if model == 'Muse-Glimmer-30B' else CONTROLS  # Muse ran one random direction of each control
    size, frames = outcomes(model, sets, controls)
    stakes, control = runs.stakes_push(model, size)['sds'], runs.control_sds(model, size)
    fitted = steering.load_directions(model, runs.DIRECTIONS, ('readout', 'random'), controls)
    unit = fitted['vectors'].astype(float)
    unit /= np.linalg.norm(unit, axis=1, keepdims=True)
    out = dict(model=model, stakes_sd=stakes, control_sd=control, ratio=control / stakes)
    out['max_cosine'] = float(np.abs(unit[1:] @ unit[0]).max())
    for outcome, rows in frames.items():
        slopes = steering_analysis.slopes(rows, outcome)
        clusters = rows.drop_duplicates('id').set_index('id')['pair']
        for name, table in (('difference', slopes), ('rescaled', rescaled(slopes, out['ratio']))):
            got = steering_analysis.contrast(table, 'readout', clusters, control='equal sds')
            out[f'{outcome} {name}'] = f"{got['difference']:.3f} [{got['low']:.3f}, {got['high']:.3f}]"
    return out


def main():
    sets = steering.build(steering.TESTS)
    models = pd.read_csv(runs.STEERED / 'claims.csv')['model']
    with pd.option_context('display.width', 250, 'display.max_columns', 20):
        print(pd.DataFrame([row(m, sets) for m in models]).round(3).to_string(index=False))


if __name__ == '__main__':
    main()
