"""Is the stakes direction the same at every depth? Cosines between the probes of different blocks, and the
probe of the paper's block applied to every other block without refitting.

    python scripts/direction_across_depth.py fit [--models SLUG ...] [--every 1] [--force]  # one model after another
                                                 # --every 2: every second block, the paper block and the last
    python scripts/direction_across_depth.py combine                                         # the three tables

Run from the worktree or the main checkout; data are read from the main checkout (MAIN). `fit` needs the project
venv (PYTHONPATH=$PWD .venv/bin/python -P ...). Several `fit` runs with different --models can run at once: each
writes only its own model's files.

Per model and block (the blocks and their names of out/sweeps/<slug>__layers.csv, the paper's layer sweep):
  direction  the paper's probe refitted on that block's last-token training activations (runs.training_fit,
             fit.fit_readout), as one direction of the raw activation: fit.readout_model(...)['weight'], the
             direction steering.directions calls `readout`. Beside it `mean_difference`, the mean of the tasks
             above the middle stakes class minus the mean of those below it, as steering.directions builds it.
  transfer   the probe of the paper's block (its weight and bias on raw activations, so its PCA too)
             applied unchanged to the activations of this block: the order correlation (ladder_rho) and the mean
             AUROC of the four Models Under Pressure sets, scored as the sweep scores them (runs.scored_row).
             The refitted values beside them are the sweep's own. At the paper's block the two must agree.
  ceiling    at CEILING depths, two cosines between probes of the same block that differ only in their tasks, so
             each bounds what a cosine across blocks can reach. `cosine_halves`: the tasks are split into two
             disjoint halves within each stakes class and the probe is refitted on each half (PCA and
             the ordinal probe at the full fit's lambda, as fit.bootstrap refits a resample). A half holds half
             the tasks, so this bound is low. `cosine_resamples`: the same between two independent task resamples
             with replacement, as fit.bootstrap draws them. `chance` is 1 / sqrt(hidden size), the expected
             |cosine| of two random directions.

Files, under out/direction_across_depth/:
    models/<slug>.npz            layers, x, weight and mean_difference (blocks x hidden, float32), read
    models/<slug>__transfer.csv  one row per block
    models/<slug>__ceiling.csv   one row per ceiling block
    cosine.csv    model, layer_a, x_a, layer_b, x_b, cosine (the probe direction), cosine_mean_difference
    transfer.csv  model, layer, x, is_read, cosine_to_read, cosine_mean_difference_to_read, rho_refit, auroc_refit,
                  rho_transfer, auroc_transfer
    summary.csv   per model, and the median over models, at the relative depths of DEPTHS: the cosines with the
                  paper's block, the ceiling nearest in depth, and the refitted and transferred measures
    ceiling.csv   model, layer, x, cosine_halves, cosine_resamples, the same two of the mean difference, chance
    range.csv     per model, and the median over models: the run of blocks around the paper's block, as relative
                  depths from..to, over which (cosine) the cosine with the paper's block stays at or above
                  cosine_halves of that block, (rho) the transferred order correlation stays within RHO_LOSS of
                  the refitted one, (auroc) the transferred AUROC stays within AUROC_LOSS of the refitted one

x is the block's place in the sweep over its number of blocks, as the layer sweep draws it (Inkling: its 48 block
calls in order, so its block a40 sits at 40/48).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT.parents[1] if ROOT.parent.name == 'worktree' else ROOT
sys.path.insert(0, str(ROOT))

OUT = MAIN / 'out' / 'direction_across_depth'
SWEEPS = MAIN / 'out' / 'sweeps'
# slug: (short name, the block the paper reads), as out/layer_sweep/paper/make_layer_sweep.py
MODELS = {
    'gemma-4-31B-it': ('Gemma', 'L42'),
    'Inkling-2-Mini': ('Inkling', 'a40'),
    'Llama-3.3-70B-Instruct': ('Llama', 'L56'),
    'Mistral-Small-3.2-24B-Instruct-2506': ('Mistral', 'L28'),
    'Muse-Glimmer-30B': ('Muse', 'L36'),
    'NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16': ('Nemotron', 'L36'),
    'Olmo-3.1-32B-Instruct': ('Olmo', 'L44'),
    'Qwen3.8-27B': ('Qwen3.8', 'L44'),
    'Qwen4-35B-A3B': ('Qwen4', 'L28'),
}
EXTERNAL = ('models_under_pressure', 'mup_anthropic_hh', 'mup_aya_redteaming', 'mup_mental_health')
AUROC = [f'{name}_auroc' for name in EXTERNAL]
DEPTHS = (0.2, 0.4, 0.55, 0.85, 1.0)  # of summary.csv; 1.0 is the last block
CEILING = DEPTHS  # and the paper's block
SPLIT_SEED = 0
RHO_LOSS, AUROC_LOSS = 0.05, 0.02  # of range.csv: how far below the refitted probe the carried one may fall


def find_capture(model):
    """The one folder of the main checkout with the every-block capture of `model`."""
    found = sorted((MAIN / 'out' / 'boxes').glob(f'*/files/workspace/stakes/out/sites_layers/{model}'))
    found = [d for d in found if (d / 'activations' / 'training').is_dir()]
    if len(found) != 1:
        raise FileNotFoundError(f'{model}: {len(found)} activation folders')
    return found[0]


def sweep_table(model):
    """The layer sweep of `model`: one row per block, in order, with x, rho and auroc."""
    table = pd.read_csv(SWEEPS / f'{model}__layers.csv', dtype={'layer': str})
    clean = (table['method'] == 'paper').all() and (table['position'] == 'last').all() and table['errors'].isna().all()
    if not clean:
        raise ValueError(f'{model}: the sweep table is not the paper method at the last token without errors')
    table = table.assign(
        x=np.arange(len(table)) / len(table),
        rho=table['ladder_rho'].astype(float),
        auroc=table[AUROC].astype(float).mean(axis=1),
    )
    return table[['layer', 'x', 'rho', 'auroc']].reset_index(drop=True)


def cosine(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def cosine_matrix(vectors):
    """Cosine between every pair of rows."""
    unit = np.asarray(vectors, np.float64)
    unit = unit / np.linalg.norm(unit, axis=1, keepdims=True)
    return unit @ unit.T


def nearest(xs, depth):
    """Index of the block whose x is nearest `depth`; the last block for depth 1."""
    xs = np.asarray(xs, float)
    return len(xs) - 1 if depth >= 1 else int(np.abs(xs - depth).argmin())


def halves(rows, seed=SPLIT_SEED):
    """Two 0/1 row multiplicities that split the tasks into disjoint halves within each stakes class."""
    from stakes_score import fit

    codes, names, strata = fit.task_strata(rows)
    rng = np.random.default_rng(seed)
    first = np.zeros(len(names))
    for members in strata:
        members = rng.permutation(members)
        first[members[: (len(members) + 1) // 2]] = 1
    return first[codes], 1 - first[codes]


def resamples(rows, seed=SPLIT_SEED):
    """Two row multiplicities of independent task resamples within each stakes class, as fit.bootstrap draws."""
    from stakes_score import fit

    codes, names, strata = fit.task_strata(rows)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(2):
        count = np.zeros(len(names))
        for members in strata:
            count[members] = rng.multinomial(len(members), np.full(len(members), 1 / len(members)))
        out.append(count[codes])
    return out


# ---------------------------------------------------------------------------------------------
# Fits


def directions(stages, model, fit_config):
    """(the probe direction, the mean-difference direction) on raw activations, as steering.directions."""
    from stakes_score import fit

    rows = stages.rows
    y, middle = fit.classes(rows), (fit.N_CLASSES + 1) / 2
    high, low = (
        fit.ordinal_weights(fit_config, rows, stages.multiplicity, mask=mask) @ stages.Z
        for mask in (y > middle, y < middle)
    )
    return model['weight'], stages.pca_components @ (high - low)


def full_fit(spec, fit_config, model_dir):
    """The paper's fit at the site of `spec`: (training rows, X, fit settings, lambda, stages, readout model)."""
    from stakes_score import fit, runs

    rows, X, fit_config = runs.training_fit(spec, fit_config, model_dir)
    stages, _, probes, lam = fit.fit_readout(fit_config, rows, X)
    return rows, X, fit_config, lam, stages, fit.readout_model(stages, probes[lam])


def part_fit(fit_config, rows, X, multiplicity, lam):
    """The paper's fit with every row counted `multiplicity` times, at a fixed lambda: PCA and the
    ordinal probe, as fit.bootstrap refits a resample. Returns directions()."""
    from stakes_score import fit
    from stakes_score.fitting import ordinal

    stages = fit.fit_pca(fit_config, rows, X, multiplicity)
    probe = ordinal.path(
        stages.Z,
        fit.classes(stages.rows),
        fit.ordinal_weights(fit_config, stages.rows, stages.multiplicity),
        [lam],
        fit.N_CLASSES,
    )[lam]
    return directions(stages, fit.readout_model(stages, probe), fit_config)


def measures(row):
    return float(row['ladder_rho']), float(np.mean([float(row[name]) for name in AUROC]))


def fit_model(slug, every=1, force=False, config=None):
    """Write the three files of `slug` under OUT/models; skip a model that has them unless `force`."""
    from stakes_score import runs
    from stakes_score.config import load_config
    from stakes_score.runs import RunSpec

    folder = OUT / 'models'
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / f'{slug}.npz', folder / f'{slug}__transfer.csv', folder / f'{slug}__ceiling.csv']
    if all(p.exists() for p in paths) and not force:
        print(f'{slug}: already fitted', flush=True)
        return
    short, read = MODELS[slug]
    sweep = sweep_table(slug)
    model_dir = find_capture(slug)
    base = load_config(config or ROOT / 'config.yaml').fit
    read_at = int(sweep.index[sweep['layer'] == read][0])
    kept = [i for i in range(len(sweep)) if i % every == 0 or i in (read_at, len(sweep) - 1)]
    xs = sweep['x'].to_numpy()[kept]
    ceiling_blocks = {kept[nearest(xs, depth)] for depth in CEILING} | {read_at}
    began = time.time()

    # the paper's block first: its probe is the one carried to every other block
    read_fit = full_fit(RunSpec(slug, layer=read), base, model_dir)
    stakes_weight, stakes_bias = read_fit[-1]['stakes_weight'], float(read_fit[-1]['stakes_bias'])

    def carried(Z):
        return Z @ stakes_weight + stakes_bias

    weights, differences, transfer, ceiling = [], [], [], []
    for count, i in enumerate(kept):
        layer = sweep['layer'][i]
        spec = RunSpec(slug, layer=layer)
        rows, X, fit_config, lam, stages, model = read_fit if i == read_at else full_fit(spec, base, model_dir)
        weight, difference = directions(stages, model, fit_config)
        weights.append(weight.astype(np.float32))
        differences.append(difference.astype(np.float32))
        rho, auroc = measures(runs.scored_row(spec, carried, rows, model_dir))
        transfer.append(
            dict(
                model=short,
                layer=layer,
                x=float(sweep['x'][i]),
                is_read=layer == read,
                lam=float(lam),
                rho_refit=float(sweep['rho'][i]),
                auroc_refit=float(sweep['auroc'][i]),
                rho_transfer=rho,
                auroc_transfer=auroc,
            )
        )
        if i in ceiling_blocks:
            (wa, da), (wb, db) = (part_fit(fit_config, rows, X, m, lam) for m in halves(rows))
            (wc, dc), (wd, dd) = (part_fit(fit_config, rows, X, m, lam) for m in resamples(rows))
            ceiling.append(
                dict(
                    model=short,
                    layer=layer,
                    x=float(sweep['x'][i]),
                    cosine_halves=cosine(wa, wb),
                    cosine_mean_difference_halves=cosine(da, db),
                    cosine_resamples=cosine(wc, wd),
                    cosine_mean_difference_resamples=cosine(dc, dd),
                    cosine_half_to_full=float(np.mean([cosine(wa, weight), cosine(wb, weight)])),
                    chance=float(1 / np.sqrt(len(weight))),
                )
            )
        print(f'{short} {layer} ({count + 1}/{len(kept)}, {time.time() - began:.0f}s)', flush=True)
        if layer == read:  # the refit and the carried probe are the same function here
            if abs(rho - sweep['rho'][i]) > 1e-9 or abs(auroc - sweep['auroc'][i]) > 1e-9:
                raise RuntimeError(f'{slug} {layer}: the refit ({rho}, {auroc}) is not the sweep row')
    table = pd.DataFrame(transfer)
    at = table.index[table['is_read']][0]
    table['cosine_to_read'] = cosine_matrix(np.stack(weights))[at]
    table['cosine_mean_difference_to_read'] = cosine_matrix(np.stack(differences))[at]
    np.savez(
        paths[0],
        layers=table['layer'].to_numpy(str),
        x=table['x'].to_numpy(),
        weight=np.stack(weights),
        mean_difference=np.stack(differences),
        read=np.asarray(read),
    )
    table.to_csv(paths[1], index=False)
    pd.DataFrame(ceiling).to_csv(paths[2], index=False)
    print(f'{slug}: wrote {len(table)} blocks, {len(ceiling)} ceiling blocks ({time.time() - began:.0f}s)', flush=True)


# ---------------------------------------------------------------------------------------------
# Tables


def pair_table(short, layers, x, weight, mean_difference):
    """One row per ordered pair of blocks of one model."""
    cos, cos_md = cosine_matrix(weight), cosine_matrix(mean_difference)
    a, b = np.meshgrid(np.arange(len(layers)), np.arange(len(layers)), indexing='ij')
    a, b = a.ravel(), b.ravel()
    return pd.DataFrame(
        dict(
            model=short,
            layer_a=np.asarray(layers)[a],
            x_a=np.asarray(x)[a],
            layer_b=np.asarray(layers)[b],
            x_b=np.asarray(x)[b],
            cosine=cos[a, b],
            cosine_mean_difference=cos_md[a, b],
        )
    )


def summarize(transfer, ceiling, depths=DEPTHS):
    """Per model and depth of `depths`, and the median over models: the block nearest in x, its cosines with
    the paper's block, the ceiling of the ceiling block nearest in x, and the refitted and carried measures."""
    out = []
    for model, part in transfer.groupby('model', sort=False):
        part = part.reset_index(drop=True)
        top = ceiling[ceiling['model'] == model].reset_index(drop=True)
        for depth in depths:
            row = part.loc[nearest(part['x'], depth)]
            near = top.loc[nearest(top['x'], depth)]
            out.append(
                dict(
                    model=model,
                    depth=depth,
                    layer=row['layer'],
                    x=row['x'],
                    cosine_to_read=row['cosine_to_read'],
                    cosine_mean_difference_to_read=row['cosine_mean_difference_to_read'],
                    ceiling_halves=near['cosine_halves'],
                    ceiling_resamples=near['cosine_resamples'],
                    ceiling_mean_difference_halves=near['cosine_mean_difference_halves'],
                    ceiling_mean_difference_resamples=near['cosine_mean_difference_resamples'],
                    chance=near['chance'],
                    rho_refit=row['rho_refit'],
                    rho_transfer=row['rho_transfer'],
                    auroc_refit=row['auroc_refit'],
                    auroc_transfer=row['auroc_transfer'],
                )
            )
    table = pd.DataFrame(out)
    numeric = [c for c in table.columns if c not in ('model', 'depth', 'layer')]
    median = table.groupby('depth', sort=False)[numeric].median().reset_index().assign(model='median', layer='')
    return pd.concat([table, median[table.columns]], ignore_index=True)


def run_around(holds, at):
    """(first, last) index of the unbroken run of True values of `holds` that contains index `at`."""
    holds = np.asarray(holds, bool)
    if not holds[at]:
        raise ValueError('The condition fails at the block itself.')
    first = last = at
    while first > 0 and holds[first - 1]:
        first -= 1
    while last < len(holds) - 1 and holds[last + 1]:
        last += 1
    return first, last


def ranges(transfer, ceiling):
    """Per model, and the median over models: the depths around the paper's block over which the direction
    and the carried probe hold (see range.csv in the module text)."""
    out = []
    for model, part in transfer.groupby('model', sort=False):
        part = part.reset_index(drop=True)
        at = int(part.index[part['is_read']][0])
        top = ceiling[(ceiling['model'] == model) & (ceiling['layer'] == part['layer'][at])].iloc[0]
        tests = dict(
            cosine=part['cosine_to_read'] >= top['cosine_halves'],
            rho=part['rho_transfer'] >= part['rho_refit'] - RHO_LOSS,
            auroc=part['auroc_transfer'] >= part['auroc_refit'] - AUROC_LOSS,
        )
        row = dict(model=model, x_read=float(part['x'][at]), blocks=len(part))
        for name, holds in tests.items():
            first, last = run_around(holds, at)
            row |= {f'{name}_from': float(part['x'][first]), f'{name}_to': float(part['x'][last])}
            row[f'{name}_blocks'] = last - first + 1
        out.append(row)
    table = pd.DataFrame(out)
    median = table.drop(columns='model').median().to_frame().T.assign(model='median')
    return pd.concat([table, median[table.columns]], ignore_index=True)


def combine():
    """Write cosine.csv, transfer.csv, ceiling.csv, summary.csv and range.csv from the per-model files of every
    model. FileNotFoundError, with nothing written, when a model is not fitted: the medians are over all of MODELS."""
    lacking = [slug for slug in MODELS if not (OUT / 'models' / f'{slug}.npz').exists()]
    if lacking:
        raise FileNotFoundError(f'not fitted under {OUT / "models"}: {", ".join(lacking)}')
    pairs, transfer, ceiling = [], [], []
    for slug, (short, _read) in MODELS.items():
        with np.load(OUT / 'models' / f'{slug}.npz') as stored:
            pairs.append(pair_table(short, stored['layers'], stored['x'], stored['weight'], stored['mean_difference']))
        transfer.append(pd.read_csv(OUT / 'models' / f'{slug}__transfer.csv', dtype={'layer': str}))
        ceiling.append(pd.read_csv(OUT / 'models' / f'{slug}__ceiling.csv', dtype={'layer': str}))
    transfer, ceiling = pd.concat(transfer, ignore_index=True), pd.concat(ceiling, ignore_index=True)
    pd.concat(pairs, ignore_index=True).to_csv(OUT / 'cosine.csv', index=False)
    transfer.to_csv(OUT / 'transfer.csv', index=False)
    ceiling.to_csv(OUT / 'ceiling.csv', index=False)
    summary = summarize(transfer, ceiling)
    summary.to_csv(OUT / 'summary.csv', index=False)
    spans = ranges(transfer, ceiling)
    spans.to_csv(OUT / 'range.csv', index=False)
    with pd.option_context('display.width', 250, 'display.max_columns', 30, 'display.float_format', '{:.3f}'.format):
        print(summary[summary['model'] == 'median'].to_string(index=False))
        print(spans.to_string(index=False))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    steps = parser.add_subparsers(dest='command', required=True)
    fitted = steps.add_parser('fit', help='refit every block of each model and carry the probe of the paper block')
    fitted.add_argument('--models', nargs='+', default=list(MODELS), choices=list(MODELS), help='model folders')
    fitted.add_argument('--every', type=int, default=1, help='every n-th block; the paper block and the last stay')
    fitted.add_argument('--force', action='store_true', help='refit a model that has its files')
    fitted.add_argument('--config', type=Path, help='fit settings (default: config.yaml)')
    steps.add_parser('combine', help='the tables over all the models')
    args = parser.parse_args(argv)
    if args.command == 'combine':
        combine()
        return 0
    for slug in args.models:
        fit_model(slug, args.every, args.force, args.config)
    return 0


if __name__ == '__main__':
    sys.exit(main())
