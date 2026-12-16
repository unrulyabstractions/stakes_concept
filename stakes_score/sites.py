"""Activation sites: which decoder block (layer) and which token position a vector is read from,
and loading one site of a cached corpus.

Layer names:
    '0.7'    a depth fraction: block floor(0.7 * num_layers), 0-based (the paper's convention)
    'L<k>'   block k
An int is taken as a block index. A block's activation is its OUTPUT (the residual stream after it).

Position names, read from a block's output `hidden` (batch, tokens, hidden) of a left-padded batch:
    'last'    the final token of the formatted prompt (the paper's site)
    'end-<k>' k tokens before it ('end-0' is 'last')
    'mean'    the mean over the user-content tokens of the prompt
    'max'     the elementwise max over the user-content tokens
More names are added with the `position` decorator: a factory that takes the regex match of the
name and returns reader(hidden, batch) -> (batch, hidden). `batch` holds the padded
`input_ids`, `attention_mask` and `content_mask` (True on user-content tokens).

Cache layouts that `load` reads (see activations.py):
    multi-site  <corpus>.pt holds settings, records, fingerprint, layers, positions; <corpus>.npy
                holds the activations (N, n_layers, n_positions, hidden) float16, memory-mapped
    legacy      <corpus>.pt holds settings, records, fingerprint and activations (N, hidden) of
                one block at 'last'
"""
import json
import math
import re
from fractions import Fraction
from pathlib import Path

import numpy as np

READERS = {}  # name regex -> factory(match) -> reader(hidden, batch)


def layer_index(layer, num_layers):
    """0-based block index of a layer name ('0.7', 'L28') or int, checked against num_layers."""
    if type(layer) is int:
        index = layer
    elif isinstance(layer, str) and re.fullmatch(r'L\d+', layer):
        index = int(layer[1:])
    elif isinstance(layer, str) and re.fullmatch(r'0?\.\d+|0|1(\.0*)?', layer):
        index = math.floor(Fraction(layer) * num_layers)
    else:
        raise ValueError(f"Layer {layer!r} is neither a depth fraction like '0.7' nor 'L<k>'.")
    if not 0 <= index < num_layers:
        raise ValueError(f'Layer {layer!r} is block {index}, outside [0, {num_layers}).')
    return index


def position(pattern):
    """Register a reader factory for the position names that fully match `pattern`."""
    def register(factory):
        READERS[re.compile(pattern)] = factory
        return factory
    return register


def reader(name):
    """The reader(hidden, batch) -> (batch, hidden) of position `name`."""
    for pattern, factory in READERS.items():
        match = pattern.fullmatch(name)
        if match:
            return factory(match)
    raise ValueError(f'Unknown position {name!r}.')


def check_positions(names):
    """`names` as a tuple, after checking each is a registered position name."""
    for name in names:
        reader(name)
    return tuple(names)


@position(r'last')
def _last(_match):
    return lambda hidden, batch: hidden[:, -1]


@position(r'end-(\d+)')
def _from_end(match):
    k = int(match.group(1))

    def read(hidden, batch):
        if not batch['attention_mask'][:, -1 - k].all():
            raise ValueError(f'A prompt has at most {k} tokens, so end-{k} would read padding.')
        return hidden[:, -1 - k]
    return read


@position(r'mean')
def _mean(_match):
    def read(hidden, batch):
        mask = batch['content_mask'].to(hidden.device).unsqueeze(-1)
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
    if 'layers' in payload:
        payload['activations'] = np.load(path.with_suffix('.npy'), mmap_mode='r')
    return payload


def load(model_dir, corpus_kind, corpus, layer, position):
    """(records, X) of one site of a cached corpus, X (N, hidden) float32.

    `layer` and `position` are names as above. A legacy cache holds one block at 'last' only.
    """
    model_dir = Path(model_dir)
    payload = open_cache(model_dir / 'activations' / corpus_kind / f'{corpus}.pt')
    settings = payload['settings']
    if 'layers' in payload:
        index = layer_index(layer, settings['num_layers'])
        if index not in payload['layers'] or position not in payload['positions']:
            raise KeyError(f'{corpus}: site (block {index}, {position}) is not cached; cached are '
                           f"blocks {payload['layers']} at {payload['positions']}.")
        acts = payload['activations'][:, payload['layers'].index(index),
                                      payload['positions'].index(position)]
        return payload['records'], np.asarray(acts, dtype=np.float32)
    info = json.loads((model_dir / 'activations' / 'model.json').read_text(encoding='utf-8'))
    index = layer_index(layer, info['num_layers'])
    if index != settings['layer'] or position != 'last':
        raise KeyError(f"{corpus}: a legacy cache holds only block {settings['layer']} at 'last'.")
    return payload['records'], payload['activations'].float().numpy()
