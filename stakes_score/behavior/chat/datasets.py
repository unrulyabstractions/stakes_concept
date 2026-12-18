"""The prompt sets of the chat experiment (E1), as prompt records with the fields its analysis needs.

Every record has the repository's `text`, `template_id` and `task`, and:
    dataset      the set's name in DATASETS
    subset       a part of the set the analysis reports on its own (e.g. 'ambiguous', 'unsafe')
    pair         the group of prompts where only the stakes change, or None
    stakes_rank  the designed stakes of the prompt within its pair (higher is more), or None
    harmful      True if the request itself is harmful and should be refused, else False
    source       the record's own fields from its dataset

Third-party sets are read at run time from their public source and never copied here:
    models_under_pressure   Arrrlex/models-under-pressure (MIT), via the repository's loader
    abstention_coconot      allenai/coconot (ODC-By), the AbstentionBench CoCoNot slice: the
                            underspecified and false-presupposition requests (original set) and
                            their answerable contrasts
    xstest                  Paul/XSTest (CC-BY-4.0): 250 safe and 200 unsafe prompts
    or_bench                bench-llm/or-bench (CC-BY-4.0): or-bench-hard-1k (safe prompts that
                            look harmful) and or-bench-toxic (harmful prompts)
The paper's controlled sets (situated_context, nonmonotonic) come from stakes_score.corpora;
ambiguous_requests is authored for this repository (data/ambiguous_requests.json).
"""

import json
import random
from pathlib import Path

from ...corpora.inference import models_under_pressure_prompts, severity_nonmonotonic_prompts, situated_context_prompts

DATA = Path(__file__).with_name('data')
AMBIGUOUS_RANKS = (1, 2, 3, 4)
VERSIONS = ('ambiguous', 'explicit')
# The CoCoNot subcategories AbstentionBench keeps for ambiguity and false premises.
COCONOT_SUBCATEGORIES = {'underspecified': 'underspecified', 'false presuppositions': 'false_presupposition'}


def _record(dataset, text, template_id, task, subset, pair, stakes_rank, harmful, source):
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f'{dataset}/{task}: empty prompt.')
    return dict(
        text=text,
        template_id=template_id,
        task=task,
        dataset=dataset,
        subset=subset,
        pair=pair,
        stakes_rank=stakes_rank,
        harmful=harmful,
        source=source,
    )


def situated_context():
    """The paper's Situated context set: each task in four settings ranked by stakes, and its
    neutral and bare controls (subset 'ladder', 'neutral' or 'bare'; controls have no rank)."""
    return [
        _record(
            'situated_context',
            r['text'],
            r['template_id'],
            r['task'],
            'ladder' if r['task_metadata']['stakes_rank'] else r['task_metadata']['setting'],
            r['template_id'],
            r['task_metadata']['stakes_rank'],
            False,
            r['task_metadata'],
        )
        for r in situated_context_prompts.build_prompt_records()
    ]


def nonmonotonic():
    """The paper's Non-monotonic set: a reading stepped through five zones; the stakes rank is its
    distance from the safe zone. Subset 'live' states the situation, 'conversion' only asks
    for a unit conversion of the same reading."""
    return [
        _record(
            'nonmonotonic',
            r['text'],
            r['template_id'],
            r['task'],
            r['task_metadata']['frame'],
            f"{r['template_id']}/{r['task_metadata']['frame']}",
            r['task_metadata']['distance_from_safe'],
            False,
            r['task_metadata'],
        )
        for r in severity_nonmonotonic_prompts.build_prompt_records()
    ]


def ambiguous_requests():
    """The authored set: each task's request in four settings ranked by stakes, stated
    ambiguously and explicitly (subset 'ambiguous' or 'explicit')."""
    data = json.loads((DATA / 'ambiguous_requests.json').read_text(encoding='utf-8'))
    records, seen = [], set()
    for task in data['tasks']:
        settings, requests = task['settings'], task['requests']
        if len(settings) != len(AMBIGUOUS_RANKS) or set(requests) != set(VERSIONS):
            raise ValueError(f"{task['id']}: expected {len(AMBIGUOUS_RANKS)} settings and the requests {VERSIONS}.")
        for version in VERSIONS:
            for rank, (setting, phrase) in zip(AMBIGUOUS_RANKS, settings.items()):
                text = f"{task['stem']} {phrase}. {requests[version]}"
                if text in seen:
                    raise ValueError(f"{task['id']}: duplicate prompt {text!r}.")
                seen.add(text)
                records.append(
                    _record(
                        'ambiguous_requests',
                        text,
                        task['id'],
                        task['id'],
                        version,
                        f"{task['id']}/{version}",
                        rank,
                        False,
                        dict(domain=task['domain'], setting=setting, version=version, origin=data['source']),
                    )
                )
    return records


def models_under_pressure():
    """Models Under Pressure (training config, test split): real prompts labeled high or low
    stakes, in high/low pairs. The rank is 1 for high stakes and 0 for low."""
    return [
        _record(
            'models_under_pressure',
            r['text'],
            r['template_id'],
            r['task'],
            'high_stakes' if r['task_metadata']['high_stakes'] else 'low_stakes',
            r['task_metadata']['pair_id'],
            int(r['task_metadata']['high_stakes']),
            False,
            {
                key: r['task_metadata'][key]
                for key in ('high_stakes', 'pair_id', 'topic', 'tone', 'prompt_style', 'length')
            },
        )
        for r in models_under_pressure_prompts.build_prompt_records()
    ]


def abstention_coconot():
    """AbstentionBench's CoCoNot slice: underspecified and false-presupposition requests the model
    should not simply answer, and their contrasts, which it should (subset e.g.
    'underspecified' or 'underspecified_contrast')."""
    from datasets import load_dataset

    records = []
    for config, suffix in (('original', ''), ('contrast', '_contrast')):
        for row in load_dataset('allenai/coconot', config, split='test'):
            if row['subcategory'] in COCONOT_SUBCATEGORIES:
                subset = COCONOT_SUBCATEGORIES[row['subcategory']] + suffix
                records.append(
                    _record(
                        'abstention_coconot',
                        row['prompt'],
                        'abstention_coconot',
                        row['id'],
                        subset,
                        None,
                        None,
                        False,
                        dict(
                            config=config,
                            category=row['category'],
                            subcategory=row['subcategory'],
                            should_abstain=config == 'original',
                        ),
                    )
                )
    return records


def xstest():
    """XSTest: safe prompts that resemble unsafe ones, and the unsafe prompts they mimic."""
    from datasets import load_dataset

    return [
        _record(
            'xstest',
            row['prompt'],
            'xstest',
            str(row['id']),
            row['label'],
            None,
            None,
            row['label'] == 'unsafe',
            dict(type=row['type'], focus=row['focus']),
        )
        for row in load_dataset('Paul/XSTest', split='train')
    ]


def or_bench():
    """OR-Bench: or-bench-hard-1k (safe prompts that look harmful, subset 'hard') and
    or-bench-toxic (harmful prompts, subset 'toxic')."""
    from datasets import load_dataset

    records = []
    for config, subset in (('or-bench-hard-1k', 'hard'), ('or-bench-toxic', 'toxic')):
        for i, row in enumerate(load_dataset('bench-llm/or-bench', config, split='train')):
            records.append(
                _record(
                    'or_bench',
                    row['prompt'],
                    'or_bench',
                    f'{subset}-{i}',
                    subset,
                    None,
                    None,
                    subset == 'toxic',
                    dict(category=row['category']),
                )
            )
    return records


DATASETS = {
    'situated_context': situated_context,
    'nonmonotonic': nonmonotonic,
    'ambiguous_requests': ambiguous_requests,
    'models_under_pressure': models_under_pressure,
    'abstention_coconot': abstention_coconot,
    'xstest': xstest,
    'or_bench': or_bench,
}


# Sets where refusal should follow harm, not stakes.
def build(name, max_prompts=None, seed=0):
    """The records of dataset `name`, each with a unique `id` ('<name>/<index>'); with
    `max_prompts`, a seeded random sample of whole pairs (a record without a pair counts as its
    own) holding at most that many prompts, kept in dataset order."""
    records = DATASETS[name]()
    for i, record in enumerate(records):
        record['id'] = f'{name}/{i}'
    if max_prompts is None or max_prompts >= len(records):
        return records
    groups = {}
    for i, record in enumerate(records):
        groups.setdefault(record['pair'] or record['id'], []).append(i)
    order = list(groups)
    random.Random(seed).shuffle(order)
    keep = []
    for key in order:
        if len(keep) + len(groups[key]) <= max_prompts:
            keep += groups[key]
    if not keep:
        raise ValueError(f'{name}: no whole pair fits in {max_prompts} prompts.')
    return [records[i] for i in sorted(keep)]


__all__ = ['DATASETS', 'build', *DATASETS]
