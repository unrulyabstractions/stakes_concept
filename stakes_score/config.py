"""Load and validate config.yaml and the configs in configs/."""

from dataclasses import dataclass, replace
from pathlib import Path

import yaml

RANDOM_INIT_SUFFIX = '-random-init'  # model folder of a capture of randomly initialised weights


@dataclass(frozen=True)
class CacheConfig:
    """Settings of the activation cache stage."""

    max_batch_tokens: int
    max_batch_size: int
    delete_weights: bool
    force: bool


@dataclass(frozen=True)
class CaptureConfig:
    """Multi-site capture: every listed block at every listed position, in one forward pass."""

    layers: str | tuple  # 'all', or layer names ('0.7', 'L12') and block indices
    positions: tuple[str, ...]  # position names (sites.py)
    limit: int | None  # prompts kept per training and external corpus; None: all
    extra_corpora: tuple[str, ...] = ()  # corpora of corpora.EXTRA to cache too
    corpora: tuple[str, ...] = ()  # cache only these, of corpora.KINDS or STANDALONE; (): all of KINDS
    batch_seeds: tuple[int, ...] = ()  # one more capture per seed, its batches drawn at random


@dataclass(frozen=True)
class FitConfig:
    """Settings of the fit stage."""

    pca_components: int
    bcpc_components: int
    curve_degree: tuple[int, ...]  # one per BCPC
    curve_smoothing: tuple[float, ...]  # one per BCPC
    curve_extension: str  # 'polynomial' or 'ray': the curve past the end centroids
    readout_shrinkage: float
    readout_iterations: int
    ordinal_exclude_tasks: tuple[str, ...]  # scored, but left out of the ordinal probe's fits
    bootstrap_replicates: int  # 0: no bootstrap refits
    bootstrap_seed: int


@dataclass(frozen=True)
class EvaluateConfig:
    """Settings of the evaluation stage."""

    test_resamples: int  # 0: no test resamples
    level: float  # confidence level of the intervals
    seed: int  # seed of the test resamples and the permutations
    permutations: int  # label permutations per model, Guttman control
    variants: bool  # the Bayesian bootstrap check
    workers: int | None  # processes for the test resamples; None: every CPU


@dataclass(frozen=True)
class StabilityConfig:
    """Settings of the label-noise stability check (stability.py)."""

    curve_noise_levels: tuple[float, ...]  # shares of training tasks relabelled
    tau: float  # decay, in levels, of the partner level's weight in the 'decaying' scheme
    replicates: int  # label draws per scheme and noise level


@dataclass(frozen=True)
class Config:
    """The pipeline config, read from config.yaml."""

    output_dir: Path
    hf_cache_dir: Path | None
    cache: CacheConfig
    fit: FitConfig
    evaluate: EvaluateConfig
    capture: CaptureConfig | None = None  # None: the paper's legacy cache of one block at 'last'
    models: tuple[str, ...] = ()  # names, slugs or labels (models.select); (): the paper's
    activations_dirs: tuple[Path, ...] = ()  # models dirs to read caches from; (): output_dir
    stability: StabilityConfig | None = None  # None: the check cannot be run
    init_seed: int | None = None  # set by capture.py --random-init: untrained weights

    def model_dir(self, spec):
        """<output_dir>/<slug>, and <slug>-random-init for a capture of untrained weights."""
        return self.output_dir / (spec.slug + ('' if self.init_seed is None else RANDOM_INIT_SUFFIX))

    def activations_dir(self, spec):
        """The folder whose activations/ holds the caches of `spec`: the first of
        activations_dirs that has <slug>/activations, else model_dir (the caches stage 1 wrote).
        Raises if activations_dirs is set and none of them has the model."""
        if not self.activations_dirs:
            return self.model_dir(spec)
        for root in self.activations_dirs:
            if (root / spec.slug / 'activations').is_dir():
                return root / spec.slug
        raise FileNotFoundError(f'No {spec.slug}/activations under any of {[str(d) for d in self.activations_dirs]}.')

    def without_bootstrap(self):
        """No bootstrap refits, test resamples or bootstrap variants: no intervals."""
        return replace(
            self,
            fit=replace(self.fit, bootstrap_replicates=0),
            evaluate=replace(self.evaluate, test_resamples=0, variants=False),
        )


KEYS = {'output_dir', 'hf_cache_dir', 'cache', 'fit', 'evaluate'}
OPTIONAL_KEYS = {'capture', 'models', 'stability'}
CAPTURE_KEYS = {'layers', 'positions', 'limit'}
CAPTURE_OPTIONAL_KEYS = {'extra_corpora', 'corpora', 'batch_seeds'}
EVALUATE_KEYS = {'test_resamples', 'level', 'seed', 'permutations', 'variants', 'workers'}
CACHE_KEYS = {'max_batch_tokens', 'max_batch_size', 'delete_weights', 'force'}
FIT_KEYS = {'pca_components', 'bcpc', 'ordinal', 'bootstrap'}
STABILITY_KEYS = {'curve_noise_levels', 'tau', 'replicates'}
BCPC_KEYS = {'components', 'curve_degree', 'smoothing', 'extension', 'readout_shrinkage', 'readout_iterations'}
ORDINAL_KEYS = {'exclude_tasks'}
BOOTSTRAP_KEYS = {'replicates', 'seed'}
CURVE_EXTENSIONS = ('polynomial', 'ray')
MAX_BCPC = 6  # one fewer than the stakes classes
MAX_CURVE_DEGREE = 5  # the curve is fitted to 7 centroids


def _check_keys(mapping, required, where, optional=frozenset()):
    if not isinstance(mapping, dict):
        raise ValueError(f'{where} must be a mapping.')
    unknown, missing = set(mapping) - required - optional, required - set(mapping)
    if unknown or missing:
        raise ValueError(f'{where}: unknown keys {sorted(unknown)}, missing keys {sorted(missing)}.')


def _positive_int(value, where):
    if type(value) is not int or value < 1:
        raise ValueError(f'{where} must be a positive integer.')
    return value


def _nonnegative_int(value, where):
    if type(value) is not int or value < 0:
        raise ValueError(f'{where} must be a nonnegative integer.')
    return value


def _number(value, where, low, high=float('inf'), low_open=False):
    if type(value) not in (int, float) or value > high or (value <= low if low_open else value < low):
        raise ValueError(f'{where} must be a number in {"(" if low_open else "["}{low}, {high}].')
    return float(value)


def _bool(value, where):
    if type(value) is not bool:
        raise ValueError(f'{where} must be true or false.')
    return value


def _path(value, where, base):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{where} must be a nonempty path.')
    path = Path(value).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def _str_list(value, where):
    if value is None:
        return ()
    if (
        not isinstance(value, list)
        or len(set(value)) != len(value)
        or not all(isinstance(v, str) and v.strip() for v in value)
    ):
        raise ValueError(f'{where} must be a list of distinct nonempty strings.')
    return tuple(value)


def _per_bcpc(value, components, where):
    """`value` as one entry per BCPC: a scalar is used for all of them."""
    if not isinstance(value, list):
        return [value] * components
    if len(value) != components:
        raise ValueError(f'{where} must be one value or a list of {components}, one per BCPC.')
    return value


def _capture(raw):
    from . import sites
    from .corpora import EXTRA, KINDS, STANDALONE
    from .positions import MODEL_NAMES

    _check_keys(raw, CAPTURE_KEYS, 'capture', CAPTURE_OPTIONAL_KEYS)
    layers = raw['layers']
    if layers != 'all':
        if not isinstance(layers, list) or not layers or not all(type(v) in (int, str) for v in layers):
            raise ValueError(
                "capture.layers must be 'all' or a nonempty list of layer names ('0.7', 'L12') and block indices."
            )
        for layer in layers:
            sites.layer_index(layer, 10**6)
        layers = tuple(layers)
    positions = _str_list(raw['positions'], 'capture.positions')
    if not positions:
        raise ValueError('capture.positions must list at least one position.')
    sites.check_positions([p for p in positions if sites.split_normed(p)[0] not in MODEL_NAMES])
    extra = _str_list(raw.get('extra_corpora'), 'capture.extra_corpora')
    if set(extra) - set(EXTRA):
        raise ValueError(f'capture.extra_corpora must be among {sorted(EXTRA)}.')
    only = _str_list(raw.get('corpora'), 'capture.corpora')
    if set(only) - set(KINDS) - set(STANDALONE):
        raise ValueError(f'capture.corpora must be among {sorted({*KINDS, *STANDALONE})}.')
    seeds = raw.get('batch_seeds') or []
    if not isinstance(seeds, list) or len(set(seeds)) != len(seeds):
        raise ValueError('capture.batch_seeds must be a list of distinct integers.')
    return CaptureConfig(
        batch_seeds=tuple(_nonnegative_int(seed, 'capture.batch_seeds') for seed in seeds),
        layers=layers,
        positions=tuple(positions),
        extra_corpora=extra,
        corpora=only,
        limit=None if raw['limit'] is None else _positive_int(raw['limit'], 'capture.limit'),
    )


def _cache(raw):
    _check_keys(raw, CACHE_KEYS, 'cache')
    return CacheConfig(
        max_batch_tokens=_positive_int(raw['max_batch_tokens'], 'cache.max_batch_tokens'),
        max_batch_size=_positive_int(raw['max_batch_size'], 'cache.max_batch_size'),
        delete_weights=_bool(raw['delete_weights'], 'cache.delete_weights'),
        force=_bool(raw['force'], 'cache.force'),
    )


def _fit(raw):
    _check_keys(raw, FIT_KEYS, 'fit')
    for name, keys in (
        ('bcpc', BCPC_KEYS),
        ('ordinal', ORDINAL_KEYS),
        ('bootstrap', BOOTSTRAP_KEYS),
    ):
        _check_keys(raw[name], keys, f'fit.{name}')
    bcpc, bootstrap = raw['bcpc'], raw['bootstrap']

    components = _positive_int(bcpc['components'], 'fit.bcpc.components')
    if components > MAX_BCPC:
        raise ValueError(f'fit.bcpc.components must be at most {MAX_BCPC}, one fewer than the stakes classes.')
    curve_degree = tuple(
        _positive_int(d, 'fit.bcpc.curve_degree')
        for d in _per_bcpc(bcpc['curve_degree'], components, 'fit.bcpc.curve_degree')
    )
    if max(curve_degree) > MAX_CURVE_DEGREE:
        raise ValueError(
            f'fit.bcpc.curve_degree must be at most {MAX_CURVE_DEGREE}: the curve is fitted to 7 centroids.'
        )
    curve_smoothing = tuple(
        _number(v, 'fit.bcpc.smoothing', 0) for v in _per_bcpc(bcpc['smoothing'], components, 'fit.bcpc.smoothing')
    )
    if bcpc['extension'] not in CURVE_EXTENSIONS:
        raise ValueError(f'fit.bcpc.extension must be one of {CURVE_EXTENSIONS}.')
    replicates = _nonnegative_int(bootstrap['replicates'], 'fit.bootstrap.replicates')
    if replicates == 1:
        raise ValueError('fit.bootstrap.replicates must be 0 (off) or at least 2.')

    return FitConfig(
        pca_components=_positive_int(raw['pca_components'], 'fit.pca_components'),
        bcpc_components=components,
        curve_degree=curve_degree,
        curve_smoothing=curve_smoothing,
        curve_extension=bcpc['extension'],
        readout_shrinkage=_number(bcpc['readout_shrinkage'], 'fit.bcpc.readout_shrinkage', 0, 1, low_open=True),
        readout_iterations=_positive_int(bcpc['readout_iterations'], 'fit.bcpc.readout_iterations'),
        ordinal_exclude_tasks=_str_list(raw['ordinal']['exclude_tasks'], 'fit.ordinal.exclude_tasks'),
        bootstrap_replicates=replicates,
        bootstrap_seed=_nonnegative_int(bootstrap['seed'], 'fit.bootstrap.seed'),
    )


def _evaluate(raw):
    _check_keys(raw, EVALUATE_KEYS, 'evaluate')
    test_resamples = _nonnegative_int(raw['test_resamples'], 'evaluate.test_resamples')
    if test_resamples == 1:
        raise ValueError('evaluate.test_resamples must be 0 (off) or at least 2.')
    workers = raw['workers']
    return EvaluateConfig(
        test_resamples=test_resamples,
        level=_number(raw['level'], 'evaluate.level', 0, 1, low_open=True),
        seed=_nonnegative_int(raw['seed'], 'evaluate.seed'),
        permutations=_positive_int(raw['permutations'], 'evaluate.permutations'),
        variants=_bool(raw['variants'], 'evaluate.variants'),
        workers=None if workers is None else _positive_int(workers, 'evaluate.workers'),
    )


def _stability(raw):
    _check_keys(raw, STABILITY_KEYS, 'stability')
    levels = raw['curve_noise_levels']
    if not isinstance(levels, list) or not levels or len(set(levels)) != len(levels):
        raise ValueError('stability.curve_noise_levels must be a nonempty list of distinct shares.')
    return StabilityConfig(
        curve_noise_levels=tuple(_number(p, 'stability.curve_noise_levels', 0, 1, low_open=True) for p in levels),
        tau=_number(raw['tau'], 'stability.tau', 0, low_open=True),
        replicates=_positive_int(raw['replicates'], 'stability.replicates'),
    )


def load_config(path):
    """Parse `path` into a Config. Relative paths resolve against the config file's folder."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding='utf-8'))
    _check_keys(raw, KEYS, str(path), OPTIONAL_KEYS)
    base = path.resolve().parent
    return Config(
        output_dir=_path(raw['output_dir'], 'output_dir', base),
        hf_cache_dir=(None if raw['hf_cache_dir'] is None else _path(raw['hf_cache_dir'], 'hf_cache_dir', base)),
        cache=_cache(raw['cache']),
        fit=_fit(raw['fit']),
        evaluate=_evaluate(raw['evaluate']),
        capture=None if raw.get('capture') is None else _capture(raw['capture']),
        models=_str_list(raw.get('models'), 'models'),
        stability=None if raw.get('stability') is None else _stability(raw['stability']),
    )
