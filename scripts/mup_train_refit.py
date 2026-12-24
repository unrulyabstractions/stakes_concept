"""Refit our readout with the Models Under Pressure training prompts added; compare with their probes.

    PYTHONPATH=$PWD .venv/bin/python -P scripts/mup_train_refit.py --models gemma-4-31B-it
    PYTHONPATH=$PWD .venv/bin/python -P scripts/mup_train_refit.py          # every model, every
                                                                           # condition with labels

Conditions are those of stakes_score.mup_refit.CONDITIONS. The rubric conditions need the labels of
scripts/mup_train_label.py (out/mup_train/labels/opus-5.5-<effort>.jsonl) for at least
--min-labeled of the prompts; a condition without them is skipped and said so. The mapped conditions
need nothing paid (stakes_score.mup_train.MAPPING).

Inputs (no model is run), all in the main checkout's out/:
    hf_stage/activations/sites_mup_baseline/<model>/   the capture of mup_baseline.py: our training
        corpora, every evaluation set and the 8,000 training prompts, at block 0.7 and 'last'
        (--models-dir)
    paper_tables/<group>/<model>/ordinal/inference/<set>.parquet   the paper's scores, for the
        prompt order of the probes' per-prompt scores
    token_probes/<model>/results.csv, mup_baseline*/table.csv   the dedicated probes' AUROCs
    boxes/*/.../token_probes/<model>/runs/*.csv   their per-prompt scores (triage)

Writes out/mup_train/refit/:
    <model>/<condition>/row.json      the paper's results row (ladders, controlled sets, external
                                      AUROC, TPR, rank correlations)
    <model>/<condition>/scores.parquet  test_set, task, stakes_score of the four external sets
    summary.csv     one row per model and condition: the row's metrics and the shift from base
    vs_probes.csv   one row per model, condition and external set: AUROC, the paper's AUROC (base
                    must repeat it), the best dedicated probe's and their attention probe's AUROC
    triage.csv      recall@k, aurbc, rating@k, recall10@k (triage_simulation.metrics) of every
                    condition, the best dedicated probe per metric, attention, random and oracle
The test split of Models Under Pressure stays held out: it is one of the four external sets.
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.box import registry  # noqa: E402
from stakes_score import corpora, mup_refit, mup_train  # noqa: E402
from stakes_score.metrics import auroc  # noqa: E402

MAIN = registry.main_checkout(ROOT)
MODELS_DIR = MAIN / 'out' / 'hf_stage' / 'activations' / 'sites_mup_baseline'
OUT = MAIN / 'out' / 'mup_train' / 'refit'
NORMED_INPUTS = ('rms', 'input_normed_residual', 'unit_rms_residual')


def triage_module(root=MAIN):
    """scripts/triage_simulation.py as a module, reading the main checkout's out/."""
    spec = importlib.util.spec_from_file_location('triage_simulation', ROOT / 'scripts' / 'triage_simulation.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT = root
    return module


def label_sources(records, label_file, min_labeled, log=print):
    """{source: stakes level or None per record} of the label sources available."""
    train = mup_train.load_train()
    if len(train) != len(records) or any(t['text'] != r['text'] for t, r in zip(train, records)):
        raise ValueError('The cached training prompts are not train.jsonl in order.')
    ratings = [int(r['task_metadata']['scale_labels']) for r in records]
    if ratings != [t['rating'] for t in train]:
        raise ValueError('The cache and train.jsonl disagree on the ratings.')
    out = dict(mapped=[mup_train.map_rating(r) for r in ratings])
    stakes = mup_train.stakes_of(mup_train.read_labels(label_file))
    rubric = [stakes.get(mup_train.prompt_id(i)) for i in range(len(records))]
    share = sum(level is not None for level in rubric) / len(rubric)
    if share >= min_labeled:
        out['rubric'] = rubric
    log(
        f'rubric labels: {share:.1%} of {len(rubric):,} prompts in {label_file}'
        + ('' if 'rubric' in out else f' (< {min_labeled:.0%}: rubric conditions skipped)')
    )
    return out


def probe_aurocs(model, main=MAIN):
    """DataFrame(test_set, probe, input, auroc) of the dedicated probes of `model`, the mean over
    their seeds: token-pooling probes and the mean and last-token probes."""
    frames = []
    tokens = main / 'out' / 'token_probes' / model / 'results.csv'
    if tokens.exists():
        t = pd.read_csv(tokens)
        frames.append(t.groupby(['test_set', 'probe', 'input'], as_index=False)['auroc'].mean())
    for folder in ('mup_baseline', 'mup_baseline_llama'):  # mup_baseline_depths holds probes of other blocks
        table = main / 'out' / folder / 'table.csv'
        if not table.exists():
            continue
        t = pd.read_csv(table)
        t = t[(t['model'] == model) & (t['position'] != 'last')]
        frames.append(t[['test_set', 'probe', 'input', 'auroc']])
    return (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=['test_set', 'probe', 'input', 'auroc'])
    )


def paper_order(triage, model, name):
    """The task order of the paper's scores of `name`, which the probes' per-prompt scores follow."""
    group = triage.MODELS[model][0]
    path = triage.ROOT / 'out' / 'paper_tables' / group / model / 'ordinal' / 'inference' / f'{name}.parquet'
    return pd.read_parquet(path, columns=['task'])['task'].to_numpy()


def triage_rows(triage, model, results, entries):
    """Rows of triage.csv for one model: every condition, the probes, random and oracle."""
    names = triage.metric_names()
    rows = []
    for name in triage.SETS:
        entry = entries.get((model, name))
        frames = {c: frames[name] for c, (_, frames) in results.items()}
        any_frame = next(iter(frames.values()))
        high = (any_frame['task_metadata.labels'] == 'high-stakes').to_numpy()
        rating = any_frame['task_metadata.scale_labels'].astype(int).to_numpy()
        point = {c: triage.metrics(f['stakes_score'].to_numpy()[None], high, rating)[0] for c, f in frames.items()}
        rand, oracle = triage.reference(high, rating)
        point |= {'random': rand, 'oracle': oracle}
        if entry is not None:
            order = paper_order(triage, model, name)
            # Task ids repeat in these sets, so the prompts are matched by row, in dataset order.
            tasks = any_frame['task'].to_numpy()
            if (
                not (any_frame['source_row'].to_numpy() == np.arange(len(tasks))).all()
                or len(tasks) != len(order)
                or not (tasks == order).all()
                or not (entry['high'] == high).all()
                or not (entry['rating'] == rating).all()
            ):
                raise ValueError(f'{model} {name}: the prompts differ from the paper scores.')
            for (kind, probe), s in entry['probes'].items():
                if triage.INPUTS[kind] == 'norm':
                    point[probe] = triage.metrics(s, high, rating).mean(0)
        for scorer, values in point.items():
            rows += [dict(model=model, test_set=name, scorer=scorer, metric=k, value=v) for k, v in zip(names, values)]
    table = pd.DataFrame(rows)
    probes = table[table['scorer'].isin(triage.PROBES)]
    if len(probes):
        best = probes.loc[probes.groupby(['test_set', 'metric'])['value'].idxmax()]
        table = pd.concat([table, best.assign(scorer='best_probe')], ignore_index=True)
    return table


def vs_probes(model, results, triage, entries):
    """Rows of vs_probes.csv for one model."""
    probes = probe_aurocs(model)
    normed = probes[probes['input'].isin(NORMED_INPUTS)]
    rows = []
    for condition, (row, frames) in results.items():
        for name in corpora.EXTERNAL:
            f = frames[name]
            entry = entries.get((model, name))
            mine = normed[normed['test_set'] == name]
            rows.append(
                dict(
                    model=model,
                    condition=condition,
                    test_set=name,
                    auroc=row[f'{name}_auroc'],
                    tpr_1pct_fpr=row[f'{name}_tpr_1pct_fpr'],
                    paper_auroc=None if entry is None else entry['paper_auroc'],
                    best_probe=None if mine.empty else mine.loc[mine['auroc'].idxmax(), 'probe'],
                    best_probe_auroc=None if mine.empty else mine['auroc'].max(),
                    attention_auroc=_one(mine[mine['probe'] == 'attention']['auroc']),
                    check_auroc=auroc(
                        (f['task_metadata.labels'] == 'high-stakes').to_numpy(), f['stakes_score'].to_numpy()
                    ),
                )
            )
    out = pd.DataFrame(rows)
    out['minus_best_probe'] = out['auroc'] - out['best_probe_auroc']
    return out


def _one(values):
    return None if values.empty else float(values.iloc[0])


def write_model(model, results, out_dir):
    for condition, (row, frames) in results.items():
        folder = out_dir / model / condition.replace('+', '_plus_')
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'row.json').write_text(json.dumps(row, indent=1) + '\n', encoding='utf-8')
        pd.concat(
            [frames[n][['task', 'stakes_score']].assign(test_set=n) for n in corpora.EXTERNAL], ignore_index=True
        ).to_parquet(folder / 'scores.parquet', index=False)


def summary(rows):
    table = pd.DataFrame(rows)
    from stakes_score.results import METRIC_COLUMNS

    metrics = [c for c in METRIC_COLUMNS if c in table.columns]
    base = table.loc[table['condition'] == 'base', ['model', *metrics]]
    merged = table[['model']].merge(base, on='model', how='left')
    shift = table[metrics].to_numpy(float) - merged[metrics].to_numpy(float)
    return table.assign(**{f'{c}_minus_base': shift[:, j] for j, c in enumerate(metrics)})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--models', nargs='+', help='default: every folder under --models-dir')
    parser.add_argument(
        '--models-dir', type=Path, default=MODELS_DIR, help='folder of the per-model sites (activation caches and fits)'
    )
    parser.add_argument(
        '--conditions',
        nargs='+',
        default=list(mup_refit.CONDITIONS),
        choices=list(mup_refit.CONDITIONS),
        help='refit conditions to run',
    )
    parser.add_argument(
        '--labels', type=Path, default=MAIN / mup_train.label_path('medium'), help='CSV of the new labels'
    )
    parser.add_argument(
        '--min-labeled', type=float, default=0.95, help='share of prompts with a rubric label a rubric condition needs'
    )
    parser.add_argument('--out-dir', type=Path, default=OUT, help='output folder')
    parser.add_argument('--config', type=Path, default=ROOT / 'config.yaml', help='pipeline config file')
    parser.add_argument('--no-triage', action='store_true', help='skip the probes and triage')
    args = parser.parse_args(argv)

    from stakes_score.config import load_config

    fit_config = load_config(args.config).fit
    models = args.models or sorted(p.name for p in args.models_dir.iterdir() if p.is_dir())
    triage = None if args.no_triage else triage_module()
    summaries, versus, triaged = [], [], []
    for model in models:
        model_dir = args.models_dir / model
        records, _ = mup_refit.load_prompts(model_dir)
        labels = label_sources(records, args.labels, args.min_labeled)
        conditions = [c for c in args.conditions if mup_refit.CONDITIONS[c][1] in (None, *labels)]
        skipped = sorted(set(args.conditions) - set(conditions))
        if skipped:
            print(f'{model}: skipped {skipped} (no labels)', flush=True)
        results = mup_refit.run_model(
            model, model_dir, fit_config, labels, conditions, log=lambda line: print(line, flush=True)
        )
        write_model(model, results, args.out_dir)
        summaries += [dict(condition=c, **row) for c, (row, _) in results.items()]
        entries = {}
        if triage is not None and model in triage.MODELS:
            saved = triage.MODELS
            triage.MODELS = {model: saved[model]}
            try:
                entries = triage.load()
            finally:
                triage.MODELS = saved
        if triage is not None:
            versus.append(vs_probes(model, results, triage, entries))
            triaged.append(triage_rows(triage, model, results, entries))
        args.out_dir.mkdir(parents=True, exist_ok=True)
        summary(summaries).to_csv(args.out_dir / 'summary.csv', index=False)
        if versus:
            pd.concat(versus).to_csv(args.out_dir / 'vs_probes.csv', index=False)
            pd.concat(triaged).to_csv(args.out_dir / 'triage.csv', index=False)
    print(f'Wrote {args.out_dir}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
