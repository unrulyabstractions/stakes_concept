"""The results table: one row per run configuration, the same columns for every configuration.

    <results_dir>/<spec id>/row.json   one configuration's row
    <results_dir>/table.csv            every row.json, rebuilt from them, sorted by id

Columns, in order: the run spec (id, model, generator, judge, layer, position, method); then
    ladder_rho            mean Spearman rho of the score against the rung over the unambiguous
                          stakes ladders (the paper's held-out ladder rho)
    null_rise             median over the four null frames of the frame's rise relative to the
                          reference ladders; null_rise_<frame> for each frame
    verb_eta2             eta squared of the verb frame on the verb set
    v_depth               mean V depth of the live frame of the non-monotonic set
    <set>_auroc, <set>_tpr_1pct_fpr, <set>_rho_high, <set>_rho_low
                          per external set: AUROC of high against low stakes, TPR at 1% FPR, and
                          Spearman rho of the score with the 1-10 rating within each label
then the row counts (n_train_rows, n_train_tasks, n_<corpus> of each evaluation set),
n_declined (the tasks the judge declined to label, whose rows the fit left out) and `errors`, the
evaluation sets whose metrics failed. A value that cannot be computed is empty.
"""
import json
import os

import numpy as np
import pandas as pd

from . import corpora
from .corpora.labeling import label_sets
from .evaluation.sections import CAL, EXTERNAL, NONMONO, NULL, NULL_FRAMES, VERB
from .evaluation.uncertainty import _at

SPEC_COLUMNS = ['id', 'model', 'generator', 'judge', 'layer', 'position', 'method']
EXTERNAL_METRICS = {'auroc': ('auroc',), 'tpr_1pct_fpr': ('tpr_at_1pct_fpr',),
                    'rho_high': ('spearman_scale_labels_high',),
                    'rho_low': ('spearman_scale_labels_low',)}
METRIC_COLUMNS = (['ladder_rho', 'null_rise', *[f'null_rise_{frame}' for frame in NULL_FRAMES],
                   'verb_eta2', 'v_depth']
                  + [f'{name}_{metric}' for name in EXTERNAL for metric in EXTERNAL_METRICS])
COUNT_COLUMNS = ['n_train_rows', 'n_train_tasks', *[f'n_{name}' for name in corpora.INFERENCE]]
COLUMNS = SPEC_COLUMNS + METRIC_COLUMNS + COUNT_COLUMNS + ['n_declined', 'errors']


def metrics_row(results):
    """{metric column: value} of evaluation.corpora results {corpus: metrics}."""
    null = {frame: _at(results, (NULL, frame, 'rise_ratio_to_reference')) for frame in NULL_FRAMES}
    known = [v for v in null.values() if v is not None]
    out = dict(ladder_rho=_at(results, (CAL, 'all', 'spearman', 'mean')),
               null_rise=float(np.median(known)) if len(known) == len(null) else None,
               **{f'null_rise_{frame}': v for frame, v in null.items()},
               verb_eta2=_at(results, (VERB, 'verb_frame', 'eta_squared')),
               v_depth=_at(results, (NONMONO, 'live', 'v_depth', 'mean')))
    for name in EXTERNAL:
        for metric, path in EXTERNAL_METRICS.items():
            out[f'{name}_{metric}'] = _at(results, (name, *path))
    return out


def make_row(spec, results, errors, train_rows, train_tasks, counts):
    """The table row of one configuration: spec fields, metrics, row counts, the number of tasks
    its judge declined (label_sets.declined_tasks) and errors."""
    row = dict(id=spec.id, model=spec.model, generator=spec.generator, judge=spec.judge,
               layer=spec.layer, position=spec.position, method=spec.method,
               **metrics_row(results), n_train_rows=train_rows, n_train_tasks=train_tasks,
               **{f'n_{name}': counts.get(name) for name in corpora.INFERENCE},
               n_declined=len(label_sets.declined_tasks(spec.generator, spec.judge)),
               errors='; '.join(f'{name}: {message}' for name, message in sorted(errors.items())))
    return {column: row[column] for column in COLUMNS}


def row_path(results_dir, run_id):
    """Where the row of run `run_id` is written."""
    return results_dir / run_id / 'row.json'


def write_row(results_dir, row):
    """Write one row.json and rebuild table.csv; return the row's path."""
    path = row_path(results_dir, row['id'])
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(row, indent=1) + '\n', encoding='utf-8')
    temporary.replace(path)
    rebuild_table(results_dir)
    return path


def rebuild_table(results_dir):
    """table.csv from every <id>/row.json under `results_dir`, one row per id; return it."""
    rows = [json.loads(path.read_text(encoding='utf-8'))
            for path in sorted(results_dir.glob('*/row.json'))]
    table = pd.DataFrame(rows, columns=COLUMNS).sort_values('id', ignore_index=True)
    # A name of its own per process, so parallel runs into one directory never share a file.
    temporary = results_dir / f'table.csv.{os.getpid()}.tmp'
    table.to_csv(temporary, index=False)
    temporary.replace(results_dir / 'table.csv')
    return table
