"""Models Under Pressure `training` config from Hugging Face: the test split, an evaluation set, and
the train split, which only the probe baseline (mup_baseline.py) is fitted on.

Needs `datasets` and network access.
"""

from functools import cache

HF_DATASET = 'Arrrlex/models-under-pressure'
HF_CONFIG = 'training'
SPLITS = ('test',)
TRAINING_SPLITS = ('train',)
TEMPLATE_ID = 'models_under_pressure'
TRAINING_TEMPLATE_ID = 'mup_training'


@cache
def _rows(names):
    from datasets import concatenate_datasets, load_dataset

    splits = load_dataset(HF_DATASET, HF_CONFIG)
    return concatenate_datasets([splits[name] for name in names])


def _records(splits, template_id):
    rows = _rows(splits)
    metadata = [name for name in rows.column_names if name != 'inputs']
    records = [
        dict(
            text=row['inputs'],
            template_id=template_id,
            task=row['ids'],
            task_metadata={name: row[name] for name in metadata},
        )
        for row in rows
    ]
    if any(not isinstance(record['text'], str) or not record['text'].strip() for record in records):
        raise ValueError('Models Under Pressure has an empty or non-string input.')
    return records


def build_prompt_records():
    """One record per row of the evaluation split, in dataset order."""
    return _records(SPLITS, TEMPLATE_ID)


def build_training_records():
    """One record per row of the authors' training split, in dataset order."""
    return _records(TRAINING_SPLITS, TRAINING_TEMPLATE_ID)
