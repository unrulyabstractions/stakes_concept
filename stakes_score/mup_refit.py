"""Refit our readout with the Models Under Pressure training prompts added, and score it.

Conditions (CONDITIONS):
    base              the paper's training rows alone (runs.training_fit), as in the paper
    base+mup_rubric   those rows and the 8,000 prompts at their rubric labels (mup_train)
    base+mup_mapped   those rows and the prompts at their own ratings mapped to our levels
    mup_rubric_only   the prompts at their rubric labels alone
    mup_mapped_only   the prompts at their mapped ratings alone
Each is fitted by the paper's method (methods.paper: weighted PCA, template deflation, the
ordinal probe at the cross-validated lambda) with the paper's fit settings, at the paper's site
(block 0.7 of the depth, last prompt token), on the activations of one capture.

How the prompts enter the fit. They form one more register, `mup_training`, with one template, so
register weighting gives them the weight of one of the paper's registers (a ninth of the total
beside the eight). Each prompt is its own task (its row number; the dataset's own ids repeat), so
it adds between-task variance and no template noise to the deflation. A fit with no task seen in
more than one template (the prompts alone) has no template noise to estimate and deflates no
component. When a level holds no row, the levels are renumbered densely for the ordinal probe.
A prompt whose rubric label was declined is left out. The four external test sets are checked to
share no prompt or pair with the training prompts (corpora.check_disjoint).
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from . import corpora, methods, runs, sites
from .corpora.training.task_set import STAKES_LEVELS, STAKES_SCORES
from .evaluation.corpora import score_corpora
from .metrics import SCORE

REGISTER = 'mup_training'
CONDITIONS = {  # name: (base rows, label source of the prompts or None)
    'base': (True, None),
    'base+mup_rubric': (True, 'rubric'),
    'base+mup_mapped': (True, 'mapped'),
    'mup_rubric_only': (False, 'rubric'),
    'mup_mapped_only': (False, 'mapped'),
}


def prompt_rows(records, levels):
    """(rows, kept) of the training prompts: `levels` holds one stakes level or None per record,
    in record order; `kept` marks the records with a level."""
    from .mup_train import prompt_id

    kept = np.array([level is not None for level in levels])
    bad = sorted({level for level in levels if level is not None} - set(STAKES_LEVELS))
    if bad:
        raise ValueError(f'Unknown stakes levels {bad}.')
    index = np.flatnonzero(kept)
    rows = pd.DataFrame(
        dict(
            register=REGISTER,
            source_row=index,
            template_id=REGISTER,
            task=[prompt_id(i) for i in index],
            stakes=[levels[i] for i in index],
            text=[records[i]['text'] for i in index],
        )
    )
    rows['template'] = rows['register'] + '--' + rows['template_id']
    rows['task_set'] = REGISTER
    return rows, kept


def combine(condition, base, prompts):
    """(rows, X) of a condition from base = (rows, X) and prompts = (rows, X) or None."""
    use_base, source = CONDITIONS[condition]
    parts = ([base] if use_base else []) + ([prompts] if source else [])
    if source and prompts is None:
        raise ValueError(f'{condition} needs the {source} labels of the training prompts.')
    rows = pd.concat([p[0] for p in parts], ignore_index=True)
    X = np.concatenate([p[1] for p in parts]).astype(np.float64)
    return rows, X


def dense_classes(rows):
    """Ordinal classes 1..K' of the rows: the stakes classes when all seven are present, else
    their ranks among the levels present."""
    y = rows['stakes'].map(STAKES_SCORES).to_numpy()
    present = np.unique(y)
    if len(present) == len(STAKES_LEVELS):
        return y
    return np.searchsorted(present, y) + 1


def has_template_noise(rows):
    """Whether some task is seen in more than one template."""
    return bool((rows.groupby('task')['template'].nunique() > 1).any())


def fit_condition(rows, X, fit_config):
    """The paper's readout fitted on a condition's rows (see the module docstring)."""
    present = set(rows['task'])
    fit_config = replace(
        fit_config, ordinal_exclude_tasks=tuple(t for t in fit_config.ordinal_exclude_tasks if t in present)
    )
    n_removed = None if has_template_noise(rows) else 0
    return methods.paper(X, rows, fit_config, labels=dense_classes(rows), n_removed=n_removed)


def scored(spec, scorer, train_rows, model_dir):
    """(results row, {corpus: rows with SCORE}) of a scorer on every cached evaluation set, the
    row as runs.scored_row writes it."""
    from . import results

    frames = {
        name: rows.assign(**{SCORE: np.asarray(scorer(X), np.float64)})
        for name, (rows, X) in runs.evaluation_data(spec, model_dir).items()
    }
    metrics, errors = score_corpora(frames)
    row = results.make_row(
        spec,
        metrics,
        errors,
        len(train_rows),
        train_rows['task'].nunique(),
        {name: len(frame) for name, frame in frames.items()},
    )
    return row, frames


def load_prompts(model_dir, layer='0.7', position='last'):
    """(records, X) of the training prompts' cache, checked against the external test sets."""
    records, X = sites.load(model_dir, corpora.EXTRA_KIND, 'mup_training', layer, position)
    tests = {
        name: sites.open_cache(Path(model_dir) / 'activations' / 'inference' / f'{name}.pt')['records']
        for name in corpora.EXTERNAL
    }
    corpora.check_disjoint(records, tests)
    return records, X


def run_model(model, model_dir, fit_config, labels, conditions, log=print):
    """{condition: (row, frames)} of one model. `labels` is {source: levels per prompt record}."""
    spec = runs.RunSpec(model)
    base_rows, base_X, fit_config = runs.training_fit(spec, fit_config, model_dir)
    base = (base_rows, base_X)
    records, prompt_X = load_prompts(model_dir)
    out = {}
    for condition in conditions:
        source = CONDITIONS[condition][1]
        prompts = None
        if source:
            rows, kept = prompt_rows(records, labels[source])
            prompts = (rows, np.asarray(prompt_X)[kept])
        rows, X = combine(condition, base, prompts)
        scorer = fit_condition(rows, X, fit_config)
        out[condition] = scored(spec, scorer, rows, model_dir)
        row = out[condition][0]
        log(
            f'{model} {condition}: {len(rows):,} rows, lambda {scorer.info["lam"]:.3g}, '
            f'{scorer.info["deflated"]} deflated; ladder rho {row["ladder_rho"]:.3f}; AUROC '
            + ' '.join(f'{name} {row[f"{name}_auroc"]:.3f}' for name in corpora.EXTERNAL)
        )
    return out
