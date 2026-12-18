"""Capture decoder-block outputs at the prompt's tokens and cache them, one cache per corpus.

Legacy cache (the paper's: one block at the final prompt token), <corpus>.pt (`torch.save`,
loadable with `weights_only=True`):
    settings      extraction settings (model, tokenizer, layer, module, dtype, chat formatting)
    records       the corpus's prompt records, in order
    activations   (len(records), hidden_size) tensor, row i belonging to records[i]
    fingerprint   sha256 of records and settings

Multi-site cache (several blocks and positions from one forward pass): <corpus>.pt holds
settings (with the layers, positions and num_layers), records, fingerprint, layers (0-based block
indices; for a looped model, application indices, and its settings hold the loop: see loop.py)
and positions (names, see sites.py); <corpus>.npy holds the activations
(len(records), n_layers, n_positions, hidden_size) float16, written batch by batch to a memory
map so the corpus is never held in memory. The .pt is written last, so it marks a finished cache.
It also records the batch limits, the GPUs and the package versions of the capture (environment).
"""

import hashlib
import json
import os
import time
from collections import Counter
from dataclasses import asdict
from importlib import metadata
from pathlib import Path

import numpy as np

from . import progress, sites
from .models import UNIT_RMS, block_output_size, unit_rms
from .loop import Loop


def settings(spec, layer, module_name, dtype, tokenizer):
    """Extraction settings of the legacy capture of block `layer` (0-based) at the final token.
    A tokenizer read from a subfolder of its repo records that subfolder too, and a fixed template
    date is recorded."""
    out = dict(
        model_name=spec.ref,
        tokenizer=spec.tokenizer or spec.name,
        layer=layer,
        module=module_name,
        position=-1,
        dtype=dtype,
        system_prompt='',
        empty_system_message=tokenizer.send_empty_system_prompt,
        enable_thinking=False,
        add_generation_prompt=True,
    )
    if spec.tokenizer_subfolder:
        out['tokenizer_subfolder'] = spec.tokenizer_subfolder
    if spec.date_string:
        out['date_string'] = spec.date_string
    return out


def site_settings(spec, module_names, dtype, tokenizer, layers, positions, num_layers, loop=None, input_norms=None):
    """Extraction settings of a multi-site capture: `settings` with the block indices `layers`,
    their `module_names`, the position names and the model's block count. For a looped model
    (`loop`, a loop.Loop), `layers` are application indices and the loop is recorded too.
    `input_norms` (models.input_norm_names) is recorded for a capture with '-normed' positions."""
    out = settings(spec, None, None, dtype, tokenizer)
    del out['layer'], out['module'], out['position']
    out |= dict(
        layers=list(layers),
        modules=list(module_names),
        positions=list(positions),
        num_layers=num_layers,
        storage_dtype='float16',
    )
    if loop is not None:
        out['loop'] = asdict(loop)
    if input_norms is not None:
        out['input_norms'] = list(input_norms)
    return out


ENVIRONMENT = (
    'torch',
    'transformers',
    'accelerate',
    'kernels',
    'flash-linear-attention',
    'causal-conv1d',
    'mamba-ssm',
    'triton',
)


def environment(max_batch_tokens, max_batch_size):
    """What the numbers may depend on beyond the settings: the batch limits, the GPUs and the package
    versions (None: not installed). A multi-site cache holds it outside its fingerprint."""
    import torch

    def version(name):
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return None

    return dict(
        max_batch_tokens=max_batch_tokens,
        max_batch_size=max_batch_size,
        gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        cuda=torch.version.cuda,
        hub_kernels=os.environ.get('USE_HUB_KERNELS'),
        versions={name: version(name) for name in ENVIRONMENT},
    )


def fingerprint(records, settings):
    """SHA-256 of the records and settings, which names one activation cache."""
    payload = json.dumps(
        dict(records=records, settings=settings), sort_keys=True, ensure_ascii=False, separators=(',', ':')
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def cache_path(model_dir, corpus_kind, corpus):
    """Path of one corpus's activation cache."""
    return Path(model_dir) / 'activations' / corpus_kind / f'{corpus}.pt'


def token_batches(lengths, max_batch_tokens, max_batch_size, seed=None):
    """Index batches, longest prompt first, each padding to at most `max_batch_tokens` and
    holding at most `max_batch_size` prompts. With a `seed` the prompts come in a random order, so
    a prompt's batch and padding do not depend on its length.

    A batch costs (size x its longest prompt). A prompt over the token budget on its own gets
    a batch of one. The prompt cap bounds per-sequence memory, such as the recurrent state of
    linear-attention layers.
    """
    order = (
        sorted(range(len(lengths)), key=lambda i: -lengths[i])
        if seed is None
        else np.random.default_rng(seed).permutation(len(lengths)).tolist()
    )
    batches, current, longest = [], [], 0
    for i in order:
        longest = max(longest, lengths[i])
        if current and (len(current) == max_batch_size or (len(current) + 1) * longest > max_batch_tokens):
            batches.append(current)
            current, longest = [], lengths[i]
        current.append(i)
    if current:
        batches.append(current)
    return batches


def prompt(record):
    """What the model reads for a record: its `messages` (a multi-turn conversation) if it has
    them, else its `text` as one user turn. The multi-site capture reads `text` only."""
    return record.get('messages', record['text'])


class _StopForward(Exception):
    """Raised once the hooked block has run, so later blocks are skipped."""


def _report(corpus, prompts, tokens, padded_tokens, seconds):
    """Print the throughput of one corpus's capture, from which GPU time is priced."""
    print(
        f'{corpus}: {prompts:,} prompts, {tokens:,} tokens, {padded_tokens:,} padded tokens, '
        f'{seconds:.1f} s, {prompts / seconds:.1f} prompts/s, {tokens / seconds:,.0f} tokens/s, '
        f'{padded_tokens / seconds:,.0f} padded tokens/s',
        flush=True,
    )


def capture_sites(
    model,
    tokenizer,
    module_names,
    positions,
    records,
    out,
    max_batch_tokens,
    max_batch_size,
    corpus='',
    calls=None,
    input_norms=None,
    batch_seed=None,
):
    """Write the outputs of the blocks `module_names` at the position names `positions` into
    `out[i, layer, position]` for record i, in one forward pass per batch; `out` is a writable
    (len(records), len(module_names), len(positions), hidden_size) float16 array.

    `calls[j]` (default 1) is which call of module_names[j] in a forward pass is captured: a
    looped model runs its core blocks once per pass (see loop.py). Calls are counted per module
    from zero at every forward pass. Blocks after the last call listed are skipped. The blocks may
    sit on several devices: each one is read on its own and moved to the CPU before stacking.
    Prints the corpus's throughput. `batch_seed` is the seed of token_batches.

    A '-normed' position is read after `input_norms[j]` (a module path, or models.UNIT_RMS) has
    normalised every token of block j's output, so a mean is taken over normalised tokens.
    """
    import torch

    modules = dict(model.named_modules())
    split = [sites.split_normed(name) for name in positions]
    readers = [(sites.reader(name), normed) for name, normed in split]
    any_normed = any(normed for _, normed in split)
    if any_normed and input_norms is None:
        raise ValueError(f'The positions {list(positions)} need the input norms of the blocks.')

    def normalise(hidden, j):
        if input_norms[j] == UNIT_RMS:
            return unit_rms(hidden)
        norm = modules[input_norms[j]]  # of the next block, which may sit on another device
        return norm(hidden.to(next(norm.parameters()).device)).to(hidden.device)

    slots = {site: j for j, site in enumerate(zip(module_names, calls or [1] * len(module_names)))}
    texts = [record['text'] for record in records]
    lengths = tokenizer.lengths(texts)
    padded, start = 0, time.perf_counter()
    for indices in token_batches(lengths, max_batch_tokens, max_batch_size, batch_seed):
        batch = {
            key: value.to(model.device)
            for key, value in tokenizer.encode_with_content([texts[i] for i in indices]).items()
        }
        padded += batch['input_ids'].numel()
        captured, seen = {}, Counter()

        def hook_for(name):
            def hook(_module, _inputs, output):
                seen[name] += 1
                j = slots.get((name, seen[name]))
                if j is None:
                    return
                hidden = output[0] if isinstance(output, (tuple, list)) else output
                tokens = {False: hidden, True: normalise(hidden, j) if any_normed else None}
                captured[j] = torch.stack([read(tokens[normed], batch) for read, normed in readers], 1).half()
                if len(captured) == len(module_names):
                    raise _StopForward

            return hook

        handles = [modules[name].register_forward_hook(hook_for(name)) for name in dict.fromkeys(module_names)]
        try:
            with torch.inference_mode():
                model(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'], use_cache=False)
        except _StopForward:
            pass
        finally:
            for handle in handles:
                handle.remove()
        if len(captured) != len(module_names):
            raise RuntimeError(f'Captured {len(captured)} of {len(module_names)} blocks.')
        rows = torch.stack([captured[j].cpu() for j in range(len(module_names))], 1)
        if not torch.isfinite(rows).all():
            bad = (~torch.isfinite(rows)).nonzero()[0].tolist()
            raise RuntimeError(
                f'Non-finite float16 activation at block {module_names[bad[1]]}, position {positions[bad[2]]}.'
            )
        order = np.argsort(indices)
        out[np.asarray(indices)[order]] = rows.numpy()[order]
        progress.record(len(indices), sum(lengths[i] for i in indices))
    _report(corpus, len(records), sum(lengths), padded, time.perf_counter() - start)


def capture(model, tokenizer, module_name, records, max_batch_tokens, max_batch_size, corpus='', call=1):
    """(len(records), hidden_size) final-token outputs of `module_name` at its `call`-th call in
    a forward pass (a looped model runs its core blocks once per pass). Prints the corpus's
    throughput."""
    import torch

    module = dict(model.named_modules())[module_name]
    prompts = [prompt(record) for record in records]
    lengths = tokenizer.lengths(prompts)
    acts, padded, start = None, 0, time.perf_counter()
    for indices in token_batches(lengths, max_batch_tokens, max_batch_size):
        inputs = {key: value.to(model.device) for key, value in tokenizer.encode([prompts[i] for i in indices]).items()}
        padded += inputs['input_ids'].numel()
        captured, seen = [], Counter()

        def hook(_module, _inputs, output):
            seen['calls'] += 1
            if seen['calls'] < call:
                return
            hidden = output[0] if isinstance(output, (tuple, list)) else output
            captured.append(hidden[:, -1, :].detach().to('cpu').clone())
            raise _StopForward

        handle = module.register_forward_hook(hook)
        try:
            with torch.inference_mode():
                model(**inputs, use_cache=False)
        except _StopForward:
            pass
        finally:
            handle.remove()
        if len(captured) != 1 or not torch.isfinite(captured[0]).all():
            raise RuntimeError('Expected exactly one finite layer capture per batch.')
        if acts is None:
            acts = torch.empty((len(records), captured[0].shape[-1]), dtype=captured[0].dtype)
        acts[torch.tensor(indices)] = captured[0]
        progress.record(len(indices), sum(lengths[i] for i in indices))
    _report(corpus, len(records), sum(lengths), padded, time.perf_counter() - start)
    return acts


def reusable(path, records, extraction, force):
    """True if `path` holds a valid cache of `records` under `extraction`, which is then reused;
    False if there is no cache or `force` asks for a rebuild. Needs no model, so it can run
    before one is loaded.

    An existing cache with a different fingerprint raises unless `force`.
    """
    import torch

    path = Path(path)
    if force or not path.exists():
        return False
    multi = 'layers' in extraction
    if multi and not path.with_suffix('.npy').exists():
        raise RuntimeError(f'{path} has no {path.with_suffix(".npy").name}; set force: true to rebuild it.')
    cached = sites.open_cache(path) if multi else torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    acts = cached.get('activations')
    shape = (len(records), len(extraction['layers']), len(extraction['positions'])) if multi else (len(records),)
    valid = (
        cached.get('fingerprint') == fingerprint(records, extraction)
        and acts is not None
        and acts.ndim == len(shape) + 1
        and tuple(acts.shape[:-1]) == shape
    )
    del cached, acts
    if not valid:
        raise RuntimeError(f'Stale cache {path}; set force: true to rebuild it.')
    print(f'Reused: {path}', flush=True)
    return True


def cache_corpus(path, records, extraction, model, tokenizer, max_batch_tokens, max_batch_size, force):
    """Write the cache for one corpus, or reuse a valid existing one; return its path.

    An existing cache with a different fingerprint raises unless `force`.
    """
    import torch

    path = Path(path)
    if reusable(path, records, extraction, force):
        return path

    digest = fingerprint(records, extraction)
    acts = capture(
        model,
        tokenizer,
        extraction['module'],
        records,
        max_batch_tokens,
        max_batch_size,
        corpus=path.stem,
        call=extraction.get('call', 1),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.pt.tmp')
    torch.save(dict(settings=extraction, records=records, activations=acts, fingerprint=digest), temporary)
    temporary.replace(path)
    print(f'Cached: {path} ({len(records):,} prompts, {path.stat().st_size / 2**20:.1f} MiB)', flush=True)
    return path


def cache_sites_corpus(path, records, extraction, model, tokenizer, max_batch_tokens, max_batch_size, force):
    """Write the multi-site cache of one corpus (`extraction` from `site_settings`), or reuse a
    valid existing one; return the path of its .pt.

    An existing cache with a different fingerprint raises unless `force`.
    """
    import torch

    path = Path(path)
    if reusable(path, records, extraction, force):
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    array_path = path.with_suffix('.npy')
    temporary = path.with_suffix('.npy.tmp')
    shape = (len(records), len(extraction['layers']), len(extraction['positions']), block_output_size(model.config))
    out = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.float16, shape=shape)
    calls = None if 'loop' not in extraction else [Loop(**extraction['loop']).block(a)[1] for a in extraction['layers']]
    capture_sites(
        model,
        tokenizer,
        extraction['modules'],
        extraction['positions'],
        records,
        out,
        max_batch_tokens,
        max_batch_size,
        corpus=path.stem,
        calls=calls,
        input_norms=extraction.get('input_norms'),
        batch_seed=extraction.get('batch_seed'),
    )
    out.flush()
    del out
    path.unlink(missing_ok=True)
    temporary.replace(array_path)
    meta = path.with_suffix('.pt.tmp')
    torch.save(
        dict(
            settings=extraction,
            records=records,
            layers=extraction['layers'],
            positions=extraction['positions'],
            environment=environment(max_batch_tokens, max_batch_size),
            fingerprint=fingerprint(records, extraction),
        ),
        meta,
    )
    meta.replace(path)
    print(f'Cached: {array_path} ({shape}, {array_path.stat().st_size / 2**20:.1f} MiB)', flush=True)
    return path
