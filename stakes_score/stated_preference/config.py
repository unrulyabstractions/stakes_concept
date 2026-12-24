"""Load and validate configs/stated_preference.yaml."""

import string
from dataclasses import dataclass, replace
from pathlib import Path

import yaml

from ..config import _bool, _check_keys, _nonnegative_int, _number, _positive_int

KEYS = {'batch', 'sample', 'compare', 'bt', 'rate', 'level'}
SECTION_KEYS = {
    'batch': {'max_batch_tokens', 'max_batch_size'},
    'sample': {'n_tasks', 'bins', 'seed'},
    'compare': {'instruction', 'layout', 'variants'},
    'bt': {'ridge', 'folds', 'replicates', 'seed'},
    'rate': {'template', 'low_anchor', 'high_anchor', 'variants', 'replicates', 'seed'},
}


@dataclass(frozen=True)
class LabelVariant:
    """One way to label the two options of a comparison."""

    name: str
    labels: tuple[str, str]  # label of the first- and of the second-listed option
    kind: str  # what the labels are called in the instruction


@dataclass(frozen=True)
class ScaleVariant:
    """One direction of the 1-7 scale."""

    name: str
    reversed: bool  # True: 1 is shown as the highest stakes


@dataclass(frozen=True)
class Settings:
    """Every setting of the experiment."""

    max_batch_tokens: int
    max_batch_size: int
    n_tasks: int
    bins: int
    sample_seed: int
    instruction: str
    layout: str
    label_variants: tuple[LabelVariant, ...]
    ridge: float
    folds: int
    bt_replicates: int  # 0: no bootstrap, so no intervals
    bt_seed: int
    template: str
    low_anchor: str
    high_anchor: str
    scale_variants: tuple[ScaleVariant, ...]
    rate_replicates: int  # 0: no bootstrap, so no intervals
    rate_seed: int
    level: float

    def without_bootstrap(self):
        """The same settings with no bootstrap refits, so no intervals."""
        return replace(self, bt_replicates=0, rate_replicates=0)


def _text(value, where):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{where} must be a nonempty string.')
    return value


def _level(value):
    if _number(value, 'level', 0, 1, low_open=True) == 1:
        raise ValueError('level must be below 1: the interval of level 1 has no end.')
    return float(value)


def _template(value, fields, where):
    used = {name for _, name, _, _ in string.Formatter().parse(_text(value, where)) if name is not None}
    if used != fields:
        raise ValueError(f'{where} must use exactly the fields {sorted(fields)}; it uses {sorted(used)}.')
    return value


def _variants(raw, where):
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f'{where} must be a nonempty mapping.')
    return [(str(name), spec, f'{where}.{name}') for name, spec in raw.items()]


def _label_variant(name, spec, where):
    _check_keys(spec, {'labels', 'kind'}, where)
    labels = spec['labels']
    if (
        not isinstance(labels, list)
        or len(labels) != 2
        or not all(isinstance(label, str) and label and label.strip() == label for label in labels)
        or labels[0] == labels[1]
    ):
        raise ValueError(f'{where}.labels must be two distinct nonempty strings without surrounding spaces.')
    return LabelVariant(name, tuple(labels), _text(spec['kind'], f'{where}.kind'))


def _scale_variant(name, spec, where):
    _check_keys(spec, {'reversed'}, where)
    return ScaleVariant(name, _bool(spec['reversed'], f'{where}.reversed'))


def _at_least_two(value, where):
    if value < 2:
        raise ValueError(f'{where} must be at least 2.')
    return value


def _replicates(value, where):
    if _nonnegative_int(value, where) == 1:
        raise ValueError(f'{where} must be 0 (no intervals) or at least 2.')
    return value


def load_settings(path):
    """The Settings in the YAML file `path`."""
    raw = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    _check_keys(raw, KEYS, str(path))
    for name, keys in SECTION_KEYS.items():
        _check_keys(raw[name], keys, name)
    batch, sample, compare, bt, rate = (raw[k] for k in ('batch', 'sample', 'compare', 'bt', 'rate'))
    return Settings(
        max_batch_tokens=_positive_int(batch['max_batch_tokens'], 'batch.max_batch_tokens'),
        max_batch_size=_positive_int(batch['max_batch_size'], 'batch.max_batch_size'),
        n_tasks=_at_least_two(_positive_int(sample['n_tasks'], 'sample.n_tasks'), 'sample.n_tasks'),
        bins=_positive_int(sample['bins'], 'sample.bins'),
        sample_seed=_nonnegative_int(sample['seed'], 'sample.seed'),
        instruction=_template(compare['instruction'], {'kind', 'first', 'second'}, 'compare.instruction'),
        layout=_template(
            compare['layout'], {'instruction', 'first', 'second', 'task_first', 'task_second'}, 'compare.layout'
        ),
        label_variants=tuple(_label_variant(*v) for v in _variants(compare['variants'], 'compare.variants')),
        ridge=_number(bt['ridge'], 'bt.ridge', 0, low_open=True),
        folds=_at_least_two(_positive_int(bt['folds'], 'bt.folds'), 'bt.folds'),
        bt_replicates=_replicates(bt['replicates'], 'bt.replicates'),
        bt_seed=_nonnegative_int(bt['seed'], 'bt.seed'),
        template=_template(rate['template'], {'low', 'high', 'task'}, 'rate.template'),
        low_anchor=_text(rate['low_anchor'], 'rate.low_anchor'),
        high_anchor=_text(rate['high_anchor'], 'rate.high_anchor'),
        scale_variants=tuple(_scale_variant(*v) for v in _variants(rate['variants'], 'rate.variants')),
        rate_replicates=_replicates(rate['replicates'], 'rate.replicates'),
        rate_seed=_nonnegative_int(rate['seed'], 'rate.seed'),
        level=_level(raw['level']),
    )
