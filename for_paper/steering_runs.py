"""Where the paper's steering tables and figures read their cells: one place for the two roots.

STEERED holds the cells steered along the stakes direction, their pushes and the analyses that join them with BASE
(behavior_steer.py analyze and ask-analyze, --out-dir STEERED --base-dir BASE). BASE holds the unsteered cell, the
random controls and the pilot. DIRECTIONS are the directions of STEERED.

An equal-SD control of BASE keeps the length it was run at. `control_sds` measures its length in standard
deviations, so a table can print it beside that of the stakes push.
"""

from pathlib import Path

import pandas as pd

from stakes_score.behavior.chat import steer_rerun, steering

ROOT = Path(__file__).resolve().parents[1]
STEERED = ROOT / 'out' / 'behavior' / 'steering_nodefl' / 'all'
BASE = ROOT / 'out' / 'behavior' / 'steering' / 'all'
DIRECTIONS = ROOT / 'data' / steer_rerun.DIRECTIONS_DIR.name


def cell_root(condition):
    """The root that holds the cell `condition` ('unsteered', 'readout_+0.2', 'random_0_-0.1')."""
    return STEERED if steering.family(condition.rpartition('_')[0]) in steering.STAKES else BASE


def pushes(model, root=None):
    """The push table of the test grid of `model` under `root` (default: STEERED)."""
    return pd.read_csv((root or STEERED) / 'pushes' / f'{model}__test.csv')


def stakes_push(model, size):
    """The row of the stakes push of signed `size`, as a dict."""
    table = pushes(model)
    (row,) = table[(table['direction'] == 'readout') & (table['size'] == size)].to_dict('records')
    return row


def control_sds(model, size):
    """The length of the equal-SD random pushes of `size`, in standard deviations of the training activations along
    their own direction; ValueError if they differ in it."""
    table = pushes(model, BASE)
    sds = table[table['direction'].str.startswith('matched_') & (table['size'] == size)]['sds']
    if sds.empty or sds.max() - sds.min() > 1e-4 * sds.max():
        raise ValueError(f'{model}: the equal-SD pushes have no common length in SDs: {list(sds)}')
    return float(sds.mean())
