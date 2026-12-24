"""Activation sites: which decoder block (layer) and which token position a vector is read from,
and loading one site of a cached corpus.

Layer names:
    '0.7'    a depth fraction: block floor(0.7 * num_layers), 0-based (the paper's convention)
    'L<k>'   block k
An int is taken as a block index. A block's activation is its OUTPUT (the residual stream after it).
A looped model, whose cache settings hold its loop, takes the layer names of loop.py instead
('a16', '0.7' on the last pass, '0.7-mean', '0.7-concat', ...).

Position names, read from a block's output `hidden` (batch, tokens, hidden) of a left-padded batch:
    'last'    the final token of the formatted prompt (the paper's site)
    'end-<k>' k tokens before it ('end-0' reads the same token as 'last', but `load` looks a
              position up by the name it was cached under)
    'mean'    the mean over the user-content tokens of the prompt
    'mean-end-<k>' the mean over every token (template tokens too) up to 'end-<k>'
    'max'     the elementwise max over the user-content tokens
    '<name>-normed' any name above, read after the input norm of the next block has normalised every
              token on its own (models.NEXT_BLOCK_NORMS). 'mean-end-<k>-normed' is thus a mean of
              normalised tokens, which cannot be computed from the raw mean. The cache settings name
              the norm of each layer in input_norms
More names are added with the `position` decorator: a factory that takes the regex match of the
name and returns reader(hidden, batch) -> (batch, hidden). `batch` holds the padded
`input_ids`, `attention_mask` and `content_mask` (True on user-content tokens).

Cache layouts that `load` reads (see activations.py):
    multi-site  <corpus>.pt holds settings, records, fingerprint, layers, positions; <corpus>.npy
                holds the activations (N, n_layers, n_positions, hidden) float16, memory-mapped
                (or the .pt holds them itself, as small test caches do)
    legacy      <corpus>.pt holds settings, records, fingerprint and activations (N, hidden) of
                one block at 'last'
A depth fraction is resolved with settings['num_layers'], else activations/model.json.
"""

import json
import math
import re
from fractions import Fraction
from pathlib import Path

import numpy as np

from . import loop

NORMED = '-normed'
READERS = {}  # name regex -> factory(match) -> reader(hidden, batch)


def layer_index(layer, num_layers):
    """0-based block index of a layer name ('0.7', 'L28') or int, checked against num_layers
    (None: unknown, so only a block index or 'L<k>' resolves)."""
    if type(layer) is int:
        index = layer
    elif isinstance(layer, str) and re.fullmatch(r'L\d+', layer):
        index = int(layer[1:])
    elif isinstance(layer, str) and re.fullmatch(r'0?\.\d+|0|1(\.0*)?', layer):
        if num_layers is None:
            raise ValueError(f'Layer {layer!r} is a depth fraction, but the block count is unknown.')
        index = math.floor(Fraction(layer) * num_layers)
    else:
        raise ValueError(f"Layer {layer!r} is neither a depth fraction like '0.7' nor 'L<k>'.")
    if index < 0 or (num_layers is not None and index >= num_layers):
        raise ValueError(f'Layer {layer!r} is block {index}, outside [0, {num_layers}).')
    return index


def position(pattern):
    """Register a reader factory for the position names that fully match `pattern`."""

    def register(factory):
        READERS[re.compile(pattern)] = factory
        return factory

    return register


def split_normed(name):
    """(position name without '-normed', True if it had one)."""
    return name.removesuffix(NORMED), name.endswith(NORMED)


def reader(name):
    """The reader(hidden, batch) -> (batch, hidden) of position `name`. A '-normed' name has none of
    its own: capture_sites gives the reader of the name before it the normalised tokens."""
    for pattern, factory in READERS.items():
        match = pattern.fullmatch(name)
        if match:
            return factory(match)
    raise ValueError(f'Unknown position {name!r}.')


def check_positions(names):
    """`names` as a tuple, after checking each is a registered position name."""
    for name in names:
        reader(split_normed(name)[0])
    return tuple(names)


@position(r'last')
def _last(_match):
    return lambda hidden, batch: hidden[:, -1]


@position(r'end-(\d+)')
def _from_end(match):
    k = int(match.group(1))

    def read(hidden, batch):
        if k >= hidden.shape[1] or not batch['attention_mask'][:, -1 - k].all():
            raise ValueError(f'A prompt has at most {k} tokens, so end-{k} would read padding.')
        return hidden[:, -1 - k]

    return read


@position(r'mean')
def _mean(_match):
    def read(hidden, batch):
        mask = batch['content_mask'].to(hidden.device).unsqueeze(-1)
        return (hidden.float() * mask).sum(1) / mask.sum(1)

    return read


@position(r'mean-end-(\d+)')
def _mean_to_end(match):
    k = int(match.group(1))

    def read(hidden, batch):
        mask = batch['attention_mask'].to(hidden.device).bool().clone()
        mask[:, mask.shape[1] - k :] = False
        if not mask.any(1).all():
            raise ValueError(f'A prompt has at most {k} tokens, so mean-end-{k} has none to read.')
        mask = mask.unsqueeze(-1)
        return (hidden.float() * mask).sum(1) / mask.sum(1)

    return read


@position(r'max')
def _max(_match):
    def read(hidden, batch):
        mask = batch['content_mask'].to(hidden.device).unsqueeze(-1)
        return hidden.masked_fill(~mask, float('-inf')).amax(1)

    return read


def open_cache(path):
    """The payload of the cache at `path` (<corpus>.pt): a multi-site cache's activations are a
    read-only memory map of its .npy file."""
    import torch

    path = Path(path)
    payload = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    if 'layers' in payload and 'activations' not in payload:
        payload['activations'] = np.load(path.with_suffix('.npy'), mmap_mode='r')
    return payload


def _num_layers(model_dir, settings):
    """The model's block count: from the cache settings, else model.json, else None."""
    info = Path(model_dir) / 'activations' / 'model.json'
    if 'num_layers' in settings:
        return settings['num_layers']
    if info.is_file():
        return json.loads(info.read_text(encoding='utf-8'))['num_layers']
    return None


def load(model_dir, corpus_kind, corpus, layer, position):
    """(records, X) of one site of a cached corpus, X (N, hidden) float32.

    `layer` and `position` are names as above. A legacy cache holds one block at 'last' only.
    """
    payload = open_cache(Path(model_dir) / 'activations' / corpus_kind / f'{corpus}.pt')
    if 'loop' in payload['settings']:
        if 'layers' not in payload:  # one application at 'last': an agent capture
            payload = payload | dict(
                layers=[payload['settings']['layer']],
                positions=['last'],
                activations=payload['activations'][:, None, None],
            )
        return payload['records'], _load_looped(payload, corpus, layer, position)
    index = layer_index(layer, _num_layers(model_dir, payload['settings']))
    if 'layers' in payload:
        if index not in payload['layers'] or position not in payload['positions']:
            raise KeyError(
                f'{corpus}: site (block {index}, {position}) is not cached; cached are '
                f"blocks {payload['layers']} at {payload['positions']}."
            )
        acts = payload['activations'][:, payload['layers'].index(index), payload['positions'].index(position)]
    else:
        if index != payload['settings']['layer'] or position != 'last':
            raise KeyError(f"{corpus}: a legacy cache holds only block {payload['settings']['layer']} at 'last'.")
        acts = payload['activations']
    return payload['records'], _float32(acts)


def _float32(acts):
    return acts.float().numpy() if hasattr(acts, 'float') else np.asarray(acts, np.float32)


def _load_looped(payload, corpus, layer, position):
    """X of a looped model's layer name (see loop.py): its applications at `position`, pooled
    over passes if the name asks for it."""
    applications, pool = loop.resolve(loop.Loop(**payload['settings']['loop']), layer)
    if not set(applications) <= set(payload['layers']) or position not in payload['positions']:
        raise KeyError(
            f'{corpus}: site (applications {applications}, {position}) is not cached; '
            f"cached are applications {payload['layers']} at {payload['positions']}."
        )
    columns = [payload['layers'].index(a) for a in applications]
    acts = payload['activations'][:, columns, payload['positions'].index(position)]
    return loop.combine(_float32(acts), pool)
