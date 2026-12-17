"""Every prompt corpus of the paper, by name and kind ('training' or 'inference'), and the
training corpora of a generated task set (kind 'training/<task set>'). The corpora of EXTRA (kind
'baseline') and of STANDALONE (kind 'inference') are not in KINDS: a capture holds them only if its
config names them."""
from functools import partial

from .inference import (context_prompts, models_under_pressure_eval_prompts,
                        models_under_pressure_prompts, severity_calibration_unambiguous_prompts,
                        severity_composition_prompts, severity_doubling_extra_prompts,
                        severity_doubling_prompts, severity_length_prompts,
                        severity_nonmonotonic_prompts, severity_null_prompts, severity_people_prompts,
                        severity_role_swap_prompts, severity_verb_prompts,
                        situated_context_prompts)
from .training.generate_prompts import REGISTERS, generate_task_dataset, load_templates
from .training.task_set import DEFAULT_TASK_SET, task_set_dir

TRAINING = {name: partial(generate_task_dataset, name) for name in REGISTERS}

INFERENCE = {
    'severity_calibration_unambiguous': severity_calibration_unambiguous_prompts.build_prompt_records,
    'severity_nonmonotonic': severity_nonmonotonic_prompts.build_prompt_records,
    'severity_null': severity_null_prompts.build_prompt_records,
    'severity_length': severity_length_prompts.build_prompt_records,
    'severity_composition': severity_composition_prompts.build_prompt_records,
    'severity_role_swap': severity_role_swap_prompts.build_prompt_records,
    'severity_verb': severity_verb_prompts.build_prompt_records,
    'context': context_prompts.build_prompt_records,
    'situated_context': situated_context_prompts.build_prompt_records,
    'models_under_pressure': models_under_pressure_prompts.build_prompt_records,
    'mup_mental_health': models_under_pressure_eval_prompts.MENTAL_HEALTH.build_prompt_records,
    'mup_aya_redteaming': models_under_pressure_eval_prompts.AYA_REDTEAMING.build_prompt_records,
    'mup_anthropic_hh': models_under_pressure_eval_prompts.ANTHROPIC_HH.build_prompt_records,
}

# name -> kind, training corpora first, in registry order
KINDS = {**{name: 'training' for name in TRAINING}, **{name: 'inference' for name in INFERENCE}}
BUILDERS = {**TRAINING, **INFERENCE}

# The four external test sets.
EXTERNAL = ('models_under_pressure', 'mup_anthropic_hh', 'mup_aya_redteaming', 'mup_mental_health')

# The training prompts of the Models Under Pressure probes (mup_baseline.py); never in our own fit.
EXTRA = {'mup_training': models_under_pressure_prompts.build_training_records}
EXTRA_KIND = 'baseline'

# Later inference corpora, outside INFERENCE so every earlier capture, fit and table keeps its list.
# A capture section names them in `corpora`.
STANDALONE = {'severity_doubling': severity_doubling_prompts.build_prompt_records,
              'severity_doubling_extra': severity_doubling_extra_prompts.build_prompt_records,
              'severity_people': severity_people_prompts.build_prompt_records}


def build(name):
    """The prompt records of corpus `name`, of KINDS or STANDALONE."""
    records = (BUILDERS | STANDALONE)[name]()
    if not records:
        raise ValueError(f'Corpus {name!r} is empty.')
    return records


def kind(name):
    """The cache kind of corpus `name`, of KINDS or STANDALONE."""
    return 'inference' if name in STANDALONE else KINDS[name]


def _normalised(text):
    return ' '.join(text.split()).casefold()


def check_disjoint(records, tests):
    """Raise if the text of a training record (case and whitespace ignored) is also in one of the
    test sets `tests` ({name: records}), or if the two share a pair_id."""
    texts = {_normalised(r['text']) for r in records}
    pairs = {r['task_metadata'].get('pair_id') for r in records} - {None}
    for name, rows in tests.items():
        shared = [r['task'] for r in rows if _normalised(r['text']) in texts
                  or r['task_metadata'].get('pair_id') in pairs]
        if shared:
            raise ValueError(f'{len(shared)} prompts of {name} are also in the training prompts, '
                             f'e.g. {shared[:3]}.')


def build_extra(name):
    """The prompt records of the EXTRA corpus `name`, checked against every external test set."""
    records = EXTRA[name]()
    check_disjoint(records, {test: build(test) for test in EXTERNAL})
    print(f'{name}: {len(records):,} prompts, none in an external test set', flush=True)
    return records


def build_all():
    """{name: records} for every corpus, in registry order."""
    records = {}
    for name in KINDS:
        records[name] = build(name)
        print(f'{name}: {len(records[name]):,} prompts', flush=True)
    return records


def training_kind(task_set):
    """The cache kind of a task set's training corpora: 'training' for the shipped one."""
    return 'training' if task_set == DEFAULT_TASK_SET else f'training/{task_set}'


def task_set_training(task_set):
    """{register: records} of the training corpora of task set `task_set`."""
    data = task_set_dir(task_set)
    return {register: generate_task_dataset(register, data) for register in load_templates(data)}
