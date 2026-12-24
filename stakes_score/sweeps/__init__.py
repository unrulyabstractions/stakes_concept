"""Layer and token-position sweeps of one model through the one evaluation (evaluate.py).

    layers      every cached block at 'last': the full depth ('L<k>' for each block k; for a
                looped model 'a<k>' for each block application k, see loop.py)
    positions   every cached position at the depths 0.4, 0.6, 0.7 and 0.8

A sweep writes its configurations to <out_dir>/<model>/<sweep>_grid.yaml, runs
`evaluate.py --grid` on it (rows already in the results table are reused unless --force), and
collects their rows into <out_dir>/<model>__<sweep>.csv: the results-table columns plus
    block   the 0-based decoder block read
    depth   block / number of blocks (the depth '0.7' is block floor(0.7 x blocks)); for a looped
            model, application / number of applications in one forward pass
    label   the position's token as readable text (positions.py), or its name
and for a looped model
    application   the block application read, counted through one forward pass
    loop_pass     the pass of the looped core that application belongs to (from 1)
The cached blocks and positions are those of the model's first training cache.
"""

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

from .. import activations, corpora, loop, results, sites
from ..runs import RunSpec

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / 'out' / 'sweeps'
DEPTHS = ('0.4', '0.6', '0.7', '0.8')
SWEEPS = ('layers', 'positions')


def cached_sites(model_dir):
    """(sites, positions, number of blocks, loop) of the model's first training cache. The sites
    are block indices and loop is None, or for a looped model application indices and its Loop."""
    first = next(name for name, kind in corpora.KINDS.items() if kind == 'training')
    payload = sites.open_cache(activations.cache_path(model_dir, 'training', first))
    if 'layers' not in payload:
        raise ValueError(
            f'{model_dir} holds a legacy cache of one site; a sweep needs a multi-site cache (capture.py).'
        )
    looped = payload['settings'].get('loop')
    looped = loop.Loop(**looped) if looped else None
    num_layers = looped.num_layers if looped else sites._num_layers(model_dir, payload['settings'])
    return payload['layers'], payload['positions'], num_layers, looped


def specs(sweep, model, blocks, positions, looped=False):
    """The RunSpecs of `sweep` for `model`, cached at `blocks` and `positions`; `blocks` are block
    applications if `looped`."""
    if sweep == 'layers':
        return [RunSpec(model, layer=f"{'a' if looped else 'L'}{block}") for block in blocks]
    return [RunSpec(model, layer=depth, position=position) for depth in DEPTHS for position in positions]


def position_labels(model):
    """{position name: readable token} of a registered model (models.select), from its
    tokenizer; {} for any other model."""
    from .. import models, positions

    try:
        (spec,) = models.select([model])
    except ValueError:
        return {}
    tokenizer = models.load_tokenizer(spec, models.load_config(spec, None), None)
    return {position.name: position.label for position in positions.named(tokenizer)}


def run(sweep, model, models_dir, results_dir, out_dir=OUT_DIR, config=None, force=False):
    """Run `sweep` of `model` through evaluate.py and write its table; return (table, ok): ok is
    False if evaluate.py failed or left a configuration without a row."""
    blocks, positions, num_layers, looped = cached_sites(Path(models_dir) / model)
    grid = specs(sweep, model, blocks, positions, looped is not None)
    grid_path = Path(out_dir) / model / f'{sweep}_grid.yaml'
    grid_path.parent.mkdir(parents=True, exist_ok=True)
    grid_path.write_text(
        yaml.safe_dump([dict(model=s.model, layer=s.layer, position=s.position) for s in grid]), encoding='utf-8'
    )
    command = [
        sys.executable,
        str(ROOT / 'evaluate.py'),
        '--grid',
        str(grid_path),
        '--models-dir',
        str(models_dir),
        '--results-dir',
        str(results_dir),
    ]
    command += (['--config', str(config)] if config else []) + (['--force'] if force else [])
    finished = subprocess.run(command, cwd=ROOT)
    paths = [results.row_path(Path(results_dir), s.id) for s in grid]
    rows = [json.loads(path.read_text(encoding='utf-8')) for path in paths if path.is_file()]
    if not rows:
        raise RuntimeError(f'evaluate.py wrote no row of the {sweep} sweep (exit status {finished.returncode}).')
    table = pd.DataFrame(rows, columns=results.COLUMNS)
    if looped is None:
        table['block'] = [sites.layer_index(layer, num_layers) for layer in table['layer']]
        table['depth'] = table['block'] / num_layers
    else:  # the last application a layer name reads, and its block and pass
        table['application'] = [loop.resolve(looped, layer)[0][-1] for layer in table['layer']]
        table['block'] = [looped.block(a)[0] for a in table['application']]
        table['loop_pass'] = [looped.block(a)[1] for a in table['application']]
        table['depth'] = table['application'] / looped.num_applications
    labels = position_labels(model)
    table['label'] = [labels.get(name, name) for name in table['position']]
    path = Path(out_dir) / f'{model}__{sweep}.csv'
    table.to_csv(path, index=False)
    print(f'{sweep} sweep of {model}: {len(table)} of {len(grid)} rows in {path}', flush=True)
    return table, finished.returncode == 0 and len(table) == len(grid)
