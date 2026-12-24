"""The rubric-variant study: label the training tasks under four rubrics, refit the probe, compare.

    python scripts/rubric_variants.py pilot              20 tasks x 4 rubrics x 3 labelers x 1 sample,
                                                          then the plan of the full run (plan.json)
    python scripts/rubric_variants.py label              the full run, as plan.json says
    python scripts/rubric_variants.py check              the original-label refit reproduces the paper
    python scripts/rubric_variants.py agreement          label agreement with the original labels
    python scripts/rubric_variants.py refit [--model M]  the probe on every label set, per model
    python scripts/rubric_variants.py geometry --model M  only the curves, from the saved principal coordinates
    python scripts/rubric_variants.py stats              paired differences from the original probe

Every paid call goes through OpenRouter (OPENROUTER_API_KEY) under one LedgerBudget: CAP_USD for
the whole study, pilot included, kept in <out>/ledger.json. The full run is planned to stay under
FULL_LIMIT_USD. Outputs go to --out (default <main checkout>/out/rubric_variants); cached
activations are read from the main checkout's out/boxes, never written.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stakes_score import rubric_refit as rr  # noqa: E402
from stakes_score.corpora.labeling import rubric_variants as rv  # noqa: E402
from stakes_score.corpora.training.task_set import (
    DEFAULT_TASK_SET,
    STAKES_SCORES,  # noqa: E402
    load_tasks,
    task_set_dir,
)

# The main checkout, which holds out/, also when this runs from a worktree.
MAIN = Path(
    subprocess.run(
        ['git', 'rev-parse', '--path-format=absolute', '--git-common-dir'],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
).parent
OUT = MAIN / 'out' / 'rubric_variants'
CAP_USD = 4.00
FULL_LIMIT_USD = 3.50
PILOT_TASKS = 20
SAMPLES = 3
BOXES = MAIN / 'out' / 'boxes'
# Each model's activations, (box, capture folder): captures whose original-label refit reproduces
# the paper's row (out/results/<model>__opus-5.5__opus-5.5__0.7__last__paper); `check` tests it.
# Mistral's and Qwen4's task-set captures do not, so they read their layer captures.
MODEL_DIRS = {
    'Inkling-2-Mini': ('runpod-juarosvvyzvc5v', 'sites_task_sets'),
    'Mistral-Small-3.2-24B-Instruct-2506': ('runpod-i69w1jjbhkjwwk', 'sites_layers'),
    'Muse-Glimmer-30B': ('runpod-zplg83u8q2hma4', 'sites_task_sets'),
    'NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16': ('runpod-ofhghd3u9kusfh', 'sites_task_sets'),
    'Olmo-3.1-32B-Instruct': ('runpod-tbdevh4tvb35b6', 'sites_task_sets'),
    'Qwen3.8-27B': ('runpod-uq0kt1kqqojhub', 'sites_task_sets'),
    'Qwen4-35B-A3B': ('runpod-5bcn07mzwiuyc5', 'sites_layers'),
    'gemma-4-31B-it': ('runpod-4lwwdrfh4qqcfm', 'sites_task_sets'),
    'Llama-3.3-70B-Instruct': ('vast-66186227', 'sites_task_sets'),
}
PAPER_ROWS = MAIN / 'out' / 'results'
PAPER_FITS = MAIN / 'out' / 'paper_tables'


def models_dir(model):
    box, folder = MODEL_DIRS[model]
    return BOXES / box / 'files' / 'workspace' / 'stakes' / 'out' / folder


def cmd_check(args):
    """Refit every model on the original labels and compare with the paper's row; exit 1 on a
    mismatch, so the refit never compares against a probe that is not the paper's."""
    from stakes_score.config import load_config

    fit_config = load_config(ROOT / 'config.yaml').fit
    original, bad = original_scores(), []
    for model in args.model or list(MODEL_DIRS):
        row, _, _ = rr.ModelFit(model, models_dir(model), fit_config, original).cell('original', original)
        paper = json.loads((PAPER_ROWS / f'{model}__opus-5.5__opus-5.5__0.7__last__paper' / 'row.json').read_text())
        keys = ['ladder_rho'] + [k for k in row if k.endswith('_auroc') and k != 'ext_auroc']
        gaps = {k: abs(row[k] - paper[k]) for k in keys}
        ok = max(gaps.values()) < 1e-9
        bad += [] if ok else [model]
        print(
            f'{model}: {"reproduces" if ok else "DIFFERS FROM"} the paper row (largest gap {max(gaps.values()):.2e})',
            flush=True,
        )
    sys.exit(1 if bad else 0)


def all_tasks():
    return sorted(load_tasks(task_set_dir(DEFAULT_TASK_SET) / 'tasks.csv'))


def original_scores():
    tasks = load_tasks(task_set_dir(DEFAULT_TASK_SET) / 'tasks.csv')
    return {t: STAKES_SCORES[m['stakes']] for t, m in tasks.items()}


def budget(out):
    return rv.LedgerBudget(CAP_USD, out / 'ledger.json')


def run_labels(tasks, samples, labelers, out, name):
    """Label every rubric with every labeler (the labelers in parallel); write <name>_labels.csv
    and <name>_spend.csv."""
    from concurrent.futures import ThreadPoolExecutor

    spend_budget = budget(out)
    cache = out / 'llm_cache'

    def one(labeler):
        parts = [rv.label_rubric(r, labeler, tasks, samples, spend_budget, cache) for r in rv.RUBRIC_IDS]
        return (pd.concat([p[0] for p in parts]), pd.concat([p[1] for p in parts]))

    with ThreadPoolExecutor(len(labelers)) as pool:
        results = list(pool.map(one, labelers))
    labels = pd.concat([r[0] for r in results], ignore_index=True)
    spend = pd.concat([r[1] for r in results], ignore_index=True)
    labels.to_csv(out / f'{name}_labels.csv', index=False)
    spend.to_csv(out / f'{name}_spend.csv', index=False)
    print(f'ledger: ${spend_budget.spent_usd:.4f} of ${CAP_USD:.2f}')
    return labels, spend


def cmd_pilot(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    tasks = sorted(rng.choice(all_tasks(), PILOT_TASKS, replace=False).tolist())
    labels, spend = run_labels(tasks, 1, list(rv.LABELERS), out, 'pilot')
    if (spend['paid_calls'] < spend['calls']).any():
        print('warning: part of the pilot came from the cache; its projection undercounts')
    unreadable = labels['score'].isna().groupby([labels['rubric'], labels['labeler']]).mean()
    samples, labelers, projection, cuts = rv.plan(spend, len(all_tasks()), SAMPLES, FULL_LIMIT_USD)
    full = rv.project(spend, len(all_tasks()), SAMPLES)
    plan = dict(
        pilot_tasks=tasks,
        pilot_cost_usd=float(spend['cost_usd'].sum()),
        pilot_tokens=dict(input=int(spend['input_tokens'].sum()), output=int(spend['output_tokens'].sum())),
        pilot_unreadable={f'{r}:{l}': float(v) for (r, l), v in unreadable.items()},
        projection_full_usd=full,
        projection_full_total_usd=float(sum(full.values())),
        samples=samples,
        labelers=labelers,
        projection_usd=projection,
        projection_total_usd=float(sum(projection.values())),
        cuts=cuts,
        limit_usd=FULL_LIMIT_USD,
        cap_usd=CAP_USD,
    )
    (out / 'plan.json').write_text(json.dumps(plan, indent=1))
    print(json.dumps({k: v for k, v in plan.items() if k != 'pilot_tasks'}, indent=1))


def cmd_label(args):
    plan = json.loads((args.out / 'plan.json').read_text())
    run_labels(all_tasks(), plan['samples'], plan['labelers'], args.out, 'full')


def label_sets(out):
    """{cell: {task: score}}: original, each rubric's consensus, and each rubric x labeler."""
    labels = pd.read_csv(out / 'full_labels.csv')
    sets = {'original': original_scores()}
    for rubric, g in labels.groupby('rubric'):
        sets[rubric] = rv.consensus(g).to_dict()
        for labeler, h in g.groupby('labeler'):
            sets[f'{rubric}:{labeler}'] = rv.consensus(h).to_dict()
    return sets


def cmd_agreement(args):
    sets = label_sets(args.out)
    original = sets['original']
    rows = [dict(cell=c, **rr.agreement(s, original)) for c, s in sets.items() if c != 'original']
    labels = pd.read_csv(args.out / 'full_labels.csv')
    for (rubric, labeler, sample), g in labels.dropna(subset=['score']).groupby(['rubric', 'labeler', 'sample']):
        rows.append(
            dict(
                cell=f'{rubric}:{labeler}:s{sample}',
                **rr.agreement(dict(zip(g['task'], g['score'].astype(int))), original),
            )
        )
    # Agreement of each rubric's consensus with R0's: does the variant order tasks as our rubric does?
    for rubric in rv.RUBRIC_IDS[1:]:
        rows.append(dict(cell=f'{rubric} vs R0', **rr.agreement(sets[rubric], sets['R0'])))
    table = pd.DataFrame(rows)
    (args.out / 'stats').mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / 'stats' / 'agreement.csv', index=False)
    pd.DataFrame(sets).rename_axis('task').to_csv(args.out / 'label_sets.csv')
    print(table.to_string(index=False, float_format='%.3f'))


def cmd_refit(args):
    from stakes_score.config import load_config

    fit_config = load_config(ROOT / 'config.yaml').fit
    sets = label_sets(args.out)
    for model in args.model or list(MODEL_DIRS):
        path = args.out / 'refit' / f'{model}.json'
        if path.exists() and not args.force:
            print(f'{model}: done, skipped')
            continue
        start = time.time()
        fitted = rr.ModelFit(model, models_dir(model), fit_config, sets['original'])
        cells, units = [], {}
        reference, ref_units, ref_weight = fitted.cell('original', sets['original'])
        cells.append(reference)
        units['original'] = ref_units
        for name, scores in sets.items():
            if name == 'original':
                continue
            row, u, _ = fitted.cell(name, scores, ref_weight)
            cells.append(row)
            units[name] = u
            print(
                f'{model} {name}: ladder {row["ladder_rho"]:.3f} ext {row["ext_auroc"]:.3f} '
                f'pairs {row["pair_rank"]:.3f} cos {row["cosine"]:.3f} arch {row["arch"]} '
                f'orders {row["curve_orders"]} ({time.time() - start:.0f}s)',
                flush=True,
            )
        units = {
            c: dict(
                ladders=u['ladders'], external={s: [v[0], v[1]] for s, v in u['external'].items()}, heldout=u['heldout']
            )
            for c, u in units.items()
        }
        rr.write_json(path, dict(cells=cells, units=units))


def cmd_geometry(args):
    """Refit only the curves of the finished models named by --model, from the principal coordinates in PAPER_FITS,
    and update the geometry columns of their cells. The probe columns do not depend on the curve. Stops without
    writing when the coordinates come from another capture than the cells, so that a saved arch_fit differs."""
    from stakes_score.config import load_config

    fit_config = load_config(ROOT / 'config.yaml').fit
    sets = label_sets(args.out)
    if not args.model:
        raise SystemExit('geometry: name at least one --model')
    for model in args.model:
        path = args.out / 'refit' / f'{model}.json'
        saved = json.loads(path.read_text())
        found = sorted(PAPER_FITS.glob(f'{model}/pca/training.parquet')) + sorted(
            PAPER_FITS.glob(f'*/{model}/pca/training.parquet')
        )
        if len(found) != 1:
            raise SystemExit(f'{model}: expected one saved projection, found {found}')
        fitted = rr.ModelFit.from_projection(fit_config, pd.read_parquet(found[0]), sets['original'])
        changed = []
        for cell in saved['cells']:
            y, K, unlabeled = fitted.labels(sets[cell['cell']])
            new = fitted.geometry(y, K, rr.labeled_weights(unlabeled)(fitted.rows))
            if np.isfinite(cell['arch_fit']) and not abs(new['arch_fit'] - cell['arch_fit']) < 1e-9:
                raise SystemExit(
                    f'{model} {cell["cell"]}: arch_fit {new["arch_fit"]:.6f} does not reproduce the saved '
                    f'{cell["arch_fit"]:.6f}; refit from the activations instead'
                )
            if (new['curve_orders'], new['sign_changes']) != (cell['curve_orders'], cell['sign_changes']):
                changed.append(cell['cell'])
                cell.update(new)
        rr.write_json(path, saved)
        print(f'{model}: changed {changed or "no cell"}')


def read_external(e):
    return {s: (np.asarray(v[0], bool), np.asarray(v[1], float)) for s, v in e.items()}


def cmd_stats(args):
    cells, units = [], {}
    for path in sorted((args.out / 'refit').glob('*.json')):
        saved = json.loads(path.read_text())
        cells += saved['cells']
        for cell, u in saved['units'].items():
            units[(path.stem, cell)] = dict(
                ladders=u['ladders'],
                external=read_external(u['external']),
                heldout={t: tuple(v) for t, v in u['heldout'].items()},
            )
    cells = pd.DataFrame(cells)
    stats = args.out / 'stats'
    stats.mkdir(parents=True, exist_ok=True)
    cells.to_csv(stats / 'cells.csv', index=False)
    table = rr.probe_differences(units, cells['cell'].unique(), n=args.resamples)
    table.to_csv(stats / 'probe_differences.csv', index=False)
    print(table[table['cell'].isin(rv.RUBRIC_IDS)].to_string(index=False, float_format='%.4f'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument(
        'command', choices=['pilot', 'label', 'check', 'agreement', 'refit', 'geometry', 'stats'], help='step to run'
    )
    parser.add_argument('--out', type=Path, default=OUT, help='output folder')
    parser.add_argument('--model', action='append', help='refit, geometry: only these models')
    parser.add_argument('--force', action='store_true', help='refit: redo finished models')
    parser.add_argument('--resamples', type=int, default=rr.B, help='bootstrap resamples for the intervals')
    args = parser.parse_args(argv)
    globals()[f'cmd_{args.command}'](args)


if __name__ == '__main__':
    main()
