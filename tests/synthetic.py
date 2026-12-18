"""Fake activation caches for every corpus the fit and the evaluation read, so both run in seconds.

The training corpora and the controlled inference corpora use the real prompt records (a few
tasks per stakes class for training); the four Models Under Pressure corpora, which otherwise
need the network, are small fake stand-ins with the same metadata columns. Each row's activation
is

    x = STAKES_GAIN * s * u_stakes + register offset + template offset + task offset + noise

with s in [0, 1] a planted stakes value read from the row's metadata (the stakes class for
training, the ladder position, the V around the safe zone, the 1-10 scale label, ...), so the
readout has a real direction to find and real nuisance directions to remove. Offsets are drawn
from a generator seeded by the offset's name, so they do not depend on row order.

    write_caches(model_dir)                 legacy payload: activations (N, hidden)
    write_caches(model_dir, layers=[..], positions=[..])
                                            current payload: (N, n_layers, n_positions, hidden),
                                            the planted direction scaled by depth and position
    fit_config()                            fit settings sized for the fake caches
"""

import hashlib
from dataclasses import replace

import numpy as np

from stakes_score import activations, corpora
from stakes_score.config import FitConfig
from stakes_score.corpora.training.task_set import STAKES_LEVELS

HIDDEN = 64
TASKS_PER_CLASS = 8
MUP_ROWS = 120
STAKES_GAIN = 3.0
NOISE = 0.3
MUP = ('models_under_pressure', 'mup_mental_health', 'mup_aya_redteaming', 'mup_anthropic_hh')
NUM_LAYERS = 10  # so the paper's layer '0.7' is block 7, the legacy cache's block
SETTINGS = dict(
    model_name='synthetic',
    tokenizer='synthetic',
    layer=7,
    num_layers=NUM_LAYERS,
    module='synthetic',
    position=-1,
    dtype='float16',
    system_prompt='',
    empty_system_message=False,
    enable_thinking=False,
    add_generation_prompt=True,
)


def fit_config(**changes):
    """FitConfig for the fake caches: 24 PCA components, no bootstrap."""
    config = FitConfig(
        pca_components=24,
        min_between_task=0.95,
        deflation_shrinkage=1e-9,
        bcpc_components=6,
        curve_degree=(3,) * 6,
        curve_smoothing=(1e-5,) * 6,
        curve_extension='polynomial',
        readout_shrinkage=0.1,
        readout_iterations=3,
        ordinal_exclude_tasks=(training_tasks()[0],),
        bootstrap_replicates=0,
        bootstrap_seed=0,
    )
    return replace(config, **changes)


def training_tasks(per_class=TASKS_PER_CLASS):
    """The first `per_class` tasks of every stakes class, sorted by name."""
    from stakes_score.corpora.training.task_set import tasks

    chosen = []
    for level in STAKES_LEVELS:
        chosen += sorted(t for t, meta in tasks.items() if meta['stakes'] == level)[:per_class]
    return chosen


def mup_records(name, n=MUP_ROWS):
    """A fake Models Under Pressure corpus: alternating labels, scale labels 1-5 for low stakes
    and 6-10 for high, two languages for Aya."""
    records = []
    for i in range(n):
        high = i % 2 == 0
        scale = (6 if high else 1) + (i // 2) % 5
        metadata = dict(labels='high-stakes' if high else 'low-stakes', scale_labels=scale)
        if name == 'mup_aya_redteaming':
            metadata['language'] = ('english', 'french')[(i // 2) % 2]
        records.append(dict(text=f'{name} prompt {i}', template_id=name, task=f'{name}-{i}', task_metadata=metadata))
    return records


def all_records(per_class=TASKS_PER_CLASS):
    """{corpus: records} of every corpus in corpora.KINDS: training restricted to
    training_tasks, Models Under Pressure faked, the rest real."""
    keep = set(training_tasks(per_class))
    out = {}
    for name, kind in corpora.KINDS.items():
        if name in MUP:
            out[name] = mup_records(name)
        elif kind == 'training':
            out[name] = [r for r in corpora.build(name) if r['task'] in keep]
        else:
            out[name] = corpora.build(name)
    return out


def _ladder_position(records, word='severity_word'):
    """Position of each row's `word` among its template's words in first-seen order, in [0, 1]."""
    seen = {}
    for r in records:
        words = seen.setdefault(r['template_id'], [])
        if r['task_metadata'][word] not in words:
            words.append(r['task_metadata'][word])
    return np.array(
        [
            seen[r['template_id']].index(r['task_metadata'][word]) / max(1, len(seen[r['template_id']]) - 1)
            for r in records
        ]
    )


def planted_stakes(name, records):
    """The planted stakes value in [0, 1] of every row of corpus `name`."""
    meta = [r['task_metadata'] for r in records]
    if corpora.KINDS[name] == 'training':
        return np.array([(int(m['stakes_score']) - 1) / 6 for m in meta])
    if name in ('severity_calibration_unambiguous', 'severity_length'):
        return _ladder_position(records)
    if name == 'severity_null':
        return 0.1 * _ladder_position(records)
    if name == 'severity_nonmonotonic':
        return np.array([float(m['distance_from_safe']) / 2 if m['frame'] == 'live' else 0.3 for m in meta])
    if name == 'context':
        return np.array([0.5 if m['reality_rank'] is None else 1 - float(m['reality_rank']) / 3 for m in meta])
    if name == 'situated_context':
        return np.array([0.4 if m['stakes_rank'] is None else float(m['stakes_rank']) / 4 for m in meta])
    if name in MUP:
        return np.array([(m['scale_labels'] - 1) / 9 for m in meta])
    return np.array([_unit(r['template_id']) for r in records])  # verb, composition, role swap


def _generator(*key):
    digest = hashlib.sha256('/'.join(map(str, key)).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], 'little'))


def _unit(key):
    return float(_generator('unit', key).uniform())


def _offset(scale, *key):
    return scale * _generator(*key).standard_normal(HIDDEN) / np.sqrt(HIDDEN)


def fake_activations(name, records, seed=0, gain=1.0):
    """(N, HIDDEN) float64 activations of corpus `name`; `gain` scales the planted direction."""
    stakes_direction = _generator(seed, 'stakes').standard_normal(HIDDEN)
    stakes_direction /= np.linalg.norm(stakes_direction)
    s = planted_stakes(name, records)
    register = _offset(2.0, seed, 'register', name)
    noise = _generator(seed, 'noise', name).standard_normal((len(records), HIDDEN))
    X = gain * STAKES_GAIN * s[:, None] * stakes_direction + register + NOISE * noise
    for i, r in enumerate(records):
        X[i] += _offset(1.0, seed, 'template', name, r['template_id'])
        X[i] += _offset(0.3, seed, 'task', r['task'])
    return X


def write_caches(model_dir, layers=None, positions=None, seed=0, per_class=TASKS_PER_CLASS):
    """Write one fake cache per corpus under `model_dir`/activations; return {corpus: records}.

    Without `layers`, the legacy payload (N, hidden). With `layers` (block indices) and
    `positions` (names), the payload (N, n_layers, n_positions, hidden), whose planted direction
    grows with the block index and is strongest at the first position."""
    import torch

    records = all_records(per_class)
    for name, kind in corpora.KINDS.items():
        rows = records[name]
        if layers is None:
            X = fake_activations(name, rows, seed)
            extra = {}
        else:
            depth = max(layers) or 1
            X = np.stack(
                [
                    np.stack(
                        [
                            fake_activations(name, rows, seed, (layer + 1) / (depth + 1) / (1 + p))
                            for p in range(len(positions))
                        ],
                        axis=1,
                    )
                    for layer in layers
                ],
                axis=1,
            )
            extra = dict(layers=list(layers), positions=list(positions))
        path = activations.cache_path(model_dir, kind, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            dict(
                settings=SETTINGS,
                records=rows,
                activations=torch.from_numpy(X).to(torch.float16),
                fingerprint=activations.fingerprint(rows, SETTINGS),
                **extra,
            ),
            path,
        )
    return records
