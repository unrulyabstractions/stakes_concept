"""Run configurations of the one evaluation, and how each resolves into data and a results row.

A RunSpec names the target model (its folder under the models directory), the generator of the
training task set, the judge of its stakes labels, the layer and token position the activations
are read at, and the readout method (methods.METHODS). `evaluate` fits the method on that
configuration's training activations, scores every evaluation set and writes one row of the
results table (results.py).

Where the data come from:
    task set     corpora/training/task_set.task_set_dir(generator)
    labels       corpora/labeling/label_sets.load_labels(generator, judge)
    activations  <models_dir>/<model>/activations/<kind>/<corpus>.pt, read by sites.load at
                 (layer, position); capture.py writes them under out/sites. The training
                 corpora of a generated task set are under the kind training/<generator>.
"""
import re
from dataclasses import astuple, dataclass, fields, replace
from pathlib import Path

import numpy as np

from . import corpora, fit, methods, results, sites
from .corpora.labeling import label_sets
from .corpora.training.generate_prompts import load_templates
from .corpora.training.task_set import DEFAULT_TASK_SET, load_tasks, task_set_dir
from .evaluation.corpora import score_corpora
from .metrics import SCORE

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / 'out' / 'sites'
RESULTS_DIR = ROOT / 'out' / 'results'


@dataclass(frozen=True)
class RunSpec:
    """One evaluation run: model, task set, judge, layer, token position and method."""
    model: str
    generator: str = DEFAULT_TASK_SET
    judge: str = label_sets.REFERENCE_JUDGE
    layer: str = '0.7'
    position: str = 'last'
    method: str = 'paper'

    @property
    def id(self):
        """Stable slug of every field, in field order, joined by '__'."""
        return '__'.join(re.sub(r'[^A-Za-z0-9._-]+', '-', str(v)) for v in astuple(self))


FIELDS = tuple(field.name for field in fields(RunSpec))


def training_data(spec, model_dir):
    """(rows, X float64) of the configuration's training corpora, stakes from its judge and the
    task set's id in the column task_set. The rows of the tasks the judge declined to label
    (label_sets.declined_tasks) are left out."""
    loaded = {register: sites.load(model_dir, corpora.training_kind(spec.generator), register, spec.layer,
                                   spec.position)
              for register in load_templates(task_set_dir(spec.generator))}
    rows = fit.training_rows({register: records for register, (records, _) in loaded.items()})
    X = np.concatenate([X for _, X in loaded.values()]).astype(np.float64)
    rows = label_sets.relabel(rows, label_sets.load_labels(spec.generator, spec.judge),
                              label_sets.declined_tasks(spec.generator, spec.judge))
    rows['task_set'] = spec.generator     # where methods find the tasks' metadata
    return rows.reset_index(drop=True), X[rows.index.to_numpy()]


def evaluation_data(spec, model_dir):
    """{corpus: (rows, X)} of every cached evaluation set at the configuration's layer and
    position. A set with no cache file is left out; its metrics are then reported as errors."""
    out = {}
    for name in corpora.INFERENCE:
        if not (Path(model_dir) / 'activations' / 'inference' / f'{name}.pt').is_file():
            continue
        records, X = sites.load(model_dir, 'inference', name, spec.layer, spec.position)
        out[name] = fit.inference_rows(records), X
    return out


def task_table(spec):
    """{task: metadata} of the configuration's task set."""
    return load_tasks(task_set_dir(spec.generator) / 'tasks.csv')


def training_fit(spec, fit_config, model_dir):
    """(training rows, X, fit_config) of the configuration. fit_config.ordinal_exclude_tasks is
    kept for the tasks the task set holds, and the judge's ambiguous tasks are added when its id
    asks for it (label_sets.dropped_tasks)."""
    rows, X = training_data(spec, model_dir)
    present = set(rows['task'])
    excluded = (*fit_config.ordinal_exclude_tasks,
                *label_sets.dropped_tasks(spec.generator, spec.judge))
    fit_config = replace(fit_config, ordinal_exclude_tasks=tuple(
        dict.fromkeys(t for t in excluded if t in present)))
    return rows, X, fit_config


def check_method(name):
    """Raise ValueError when a method name is unknown."""
    if name not in methods.METHODS and name not in methods.RUNNERS:
        raise ValueError(f'Unknown method {name!r}; methods {sorted(methods.METHODS)}, '
                         f'runners {sorted(methods.RUNNERS)}')


def fit_scorer(spec, fit_config, model_dir):
    """(scorer, training rows): `spec.method` fitted on the configuration's training activations
    in `model_dir` (training_fit)."""
    check_method(spec.method)
    if spec.method in methods.RUNNERS:
        raise ValueError(f'{spec.method!r} is a runner, a set of fits, not one scorer.')
    rows, X, fit_config = training_fit(spec, fit_config, model_dir)
    return methods.METHODS[spec.method](X, rows, fit_config), rows


def evaluate(spec, fit_config, models_dir=MODELS_DIR, results_dir=RESULTS_DIR):
    """Fit `spec.method` on the configuration's training activations (fit_scorer), score every
    evaluation set, write its row (results.write_row) and return the row. A runner's row is the
    mean over its splits (methods.grid.runner_entry)."""
    check_method(spec.method)
    model_dir = Path(models_dir) / spec.model
    if spec.method in methods.RUNNERS:
        from .methods import grid

        rows, X, fit_config = training_fit(spec, fit_config, model_dir)
        entry = grid.runner_entry(spec, rows, X, evaluation_data(spec, model_dir), fit_config,
                                  task_table(spec))
        row = {column: entry[column] for column in results.COLUMNS}
    else:
        scorer, rows = fit_scorer(spec, fit_config, model_dir)
        row = scored_row(spec, scorer, rows, model_dir)
    results.write_row(Path(results_dir), row)
    return row


def scored_row(spec, scorer, train_rows, model_dir):
    """The results row of `scorer`, fitted on `train_rows`, on every evaluation set cached in
    `model_dir` at the site of `spec`."""
    frames = {name: rows.assign(**{SCORE: np.asarray(scorer(X), np.float64)})
              for name, (rows, X) in evaluation_data(spec, model_dir).items()}
    scored, errors = score_corpora(frames)
    return results.make_row(spec, scored, errors, len(train_rows), train_rows['task'].nunique(),
                            {name: len(frame) for name, frame in frames.items()})
