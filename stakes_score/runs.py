"""Run configurations of the one evaluation, and how each resolves into data and a results row.

A RunSpec names the target model (its folder under the models directory), the generator of the
training task set, the judge of its stakes labels, the layer and token position the activations
are read at, and the readout method (methods.METHODS). `evaluate` fits the method on that
configuration's training activations, scores every evaluation set and writes one row of the
results table (results.py).

Where the data come from:
    task set     corpora/training/task_set.task_set_dir(generator)
    labels       corpora/labeling/label_sets.load_labels(generator, judge)
    activations  <models_dir>/<model>/activations/<kind>/<corpus>.pt, read by `load_site` at
                 (layer, position); training caches of a generator other than the shipped one
                 are under the kind training/<generator>
"""
import re
from dataclasses import astuple, dataclass, fields, replace
from pathlib import Path

import numpy as np

from . import corpora, fit, methods, results
from .metrics import SCORE
from .corpora.labeling import label_sets
from .corpora.training.generate_prompts import load_templates
from .corpora.training.task_set import DEFAULT_TASK_SET, task_set_dir
from .evaluation.corpora import score_corpora

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / 'out' / 'models'
RESULTS_DIR = ROOT / 'out' / 'results'


@dataclass(frozen=True)
class RunSpec:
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


def training_kind(generator):
    """The cache kind of a task set's training corpora."""
    return 'training' if generator == DEFAULT_TASK_SET else f'training/{generator}'


def load_site(model_dir, corpus_kind, corpus, layer, position):
    """(records, X (N, hidden) float32) of one corpus at (layer, position).

    Stand-in for sites.load until it lands: reads the legacy payload, which holds the paper's
    site only (the default layer, position 'last')."""
    import torch

    if position != 'last' or layer != RunSpec.layer:
        raise NotImplementedError(f'layer {layer!r} at position {position!r} needs sites.load; '
                                  'the legacy cache holds layer 0.7 at the last token only.')
    cache = torch.load(Path(model_dir) / 'activations' / corpus_kind / f'{corpus}.pt',
                       map_location='cpu', weights_only=True)
    if cache['activations'].ndim != 2:
        raise NotImplementedError('An all-layers cache needs sites.load.')
    return cache['records'], cache['activations'].float().numpy()


def training_data(spec, model_dir):
    """(rows, X float64) of the configuration's training corpora, stakes from its judge."""
    loaded = {register: load_site(model_dir, training_kind(spec.generator), register, spec.layer,
                                  spec.position)
              for register in load_templates(task_set_dir(spec.generator))}
    rows = fit.training_rows({register: records for register, (records, _) in loaded.items()})
    rows, _ = label_sets.relabel(rows, label_sets.load_labels(spec.generator, spec.judge))
    X = np.concatenate([X for _, X in loaded.values()]).astype(np.float64)
    return rows, X


def evaluation_data(spec, model_dir):
    """{corpus: (rows, X)} of every evaluation set at the configuration's layer and position."""
    out = {}
    for name in corpora.INFERENCE:
        records, X = load_site(model_dir, 'inference', name, spec.layer, spec.position)
        out[name] = fit.inference_rows(records), X
    return out


def evaluate(spec, fit_config, models_dir=MODELS_DIR, results_dir=RESULTS_DIR):
    """Fit `spec.method` on the configuration's training activations, score every evaluation
    set, write its row (results.write_row) and return the row.

    fit_config.ordinal_exclude_tasks is kept for the tasks the task set holds."""
    if spec.method not in methods.METHODS:
        raise ValueError(f'Unknown method {spec.method!r}; registered: {sorted(methods.METHODS)}')
    model_dir = Path(models_dir) / spec.model
    rows, X = training_data(spec, model_dir)
    present = set(rows['task'])
    fit_config = replace(fit_config, ordinal_exclude_tasks=tuple(
        t for t in fit_config.ordinal_exclude_tasks if t in present))
    scorer = methods.METHODS[spec.method](X, rows, fit_config)
    del X
    frames = {name: rows_.assign(**{SCORE: np.asarray(scorer(X_), np.float64)})
              for name, (rows_, X_) in evaluation_data(spec, model_dir).items()}
    scored, errors = score_corpora(frames)
    row = results.make_row(spec, scored, errors, len(rows), len(present),
                           {name: len(frame) for name, frame in frames.items()})
    results.write_row(Path(results_dir), row)
    return row
