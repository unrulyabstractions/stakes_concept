"""The activation of every prompt token of a corpus, at one decoder block, in one flat array.

A store is a folder that holds three files per corpus:
    <corpus>.npy    (tokens, hidden) float16: each token's activation divided by its root mean square
    <corpus>.npz    scale (tokens,): that root mean square; offsets (prompts + 1,): prompt i holds the
                    rows offsets[i] to offsets[i + 1]
    <corpus>.json   the fingerprint of the records and settings, written last: it marks a finished corpus
The root mean square is kept apart because some models have tokens whose activation overflows float16.
Prompts are formatted as for our readout, and every token counts: the template's as well as the user's.
"""

import json
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np

from . import activations, loop, models, progress, sites

LAYER = '0.7'
SUFFIXES = ('.npy', '.npz', '.json')
FREE_MARGIN_BYTES = 2 * 2**30


def site(model_config, layer=LAYER):
    """(block index, which call of it in a forward pass) of the depth `layer`; a looped model's last pass."""
    looped = loop.from_config(model_config)
    if looped is None:
        return sites.layer_index(layer, models.num_layers(model_config)), 1
    (application,), _ = loop.resolve(looped, layer)
    return looped.block(application)


def settings(spec, model_config, tokenizer, layer=LAYER):
    """Extraction settings of the store at depth `layer`: those of our readout's capture, at every token."""
    block, call = site(model_config, layer)
    return activations.settings(spec, block, None, models.activation_dtype(), tokenizer) | dict(
        position='every token', call=call, num_layers=models.num_layers(model_config)
    )


def size(lengths, hidden):
    """Bytes of the store of prompts with these token counts."""
    return int(sum(lengths)) * (hidden * 2 + 4)


def finished(folder, corpus, digest):
    """True if `folder` holds the store of `corpus` with this fingerprint; another one raises."""
    marker = Path(folder) / f'{corpus}.json'
    if not marker.is_file():
        return False
    if json.loads(marker.read_text(encoding='utf-8'))['fingerprint'] != digest:
        raise RuntimeError(f'{marker} was captured from other prompts or settings; move it away.')
    return True


def capture(folder, corpus, records, digest, model, tokenizer, block, call, max_batch_tokens, max_batch_size):
    """Write the store of one corpus from one forward pass per batch, stopped after the block."""
    import torch

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    texts = [record['text'] for record in records]
    lengths = tokenizer.lengths(texts)
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    n_tokens, hidden = int(offsets[-1]), models.block_output_size(model.config)
    needed = size(lengths, hidden)
    if shutil.disk_usage(folder).free < needed + FREE_MARGIN_BYTES:
        raise RuntimeError(f'{corpus}: the store needs {needed / 2**30:.1f} GiB free in {folder}.')
    out = np.lib.format.open_memmap(folder / f'{corpus}.npy', mode='w+', dtype=np.float16, shape=(n_tokens, hidden))
    scale = np.empty(n_tokens, np.float32)
    module = dict(model.named_modules())[models.layer_module_name(model, block)]
    captured, seen = [], Counter()

    def hook(_module, _inputs, output):
        seen['calls'] += 1
        if seen['calls'] == call:
            captured.append(output[0] if isinstance(output, (tuple, list)) else output)
            raise activations._StopForward

    start = time.perf_counter()
    handle = module.register_forward_hook(hook)
    try:
        for rows in activations.token_batches(lengths, max_batch_tokens, max_batch_size):
            batch = {key: value.to(model.device) for key, value in tokenizer.encode([texts[i] for i in rows]).items()}
            captured.clear()
            seen.clear()
            with torch.inference_mode():
                try:
                    model(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'], use_cache=False)
                except activations._StopForward:
                    pass
                if len(captured) != 1:
                    raise RuntimeError(f'{corpus}: the hooked block ran {seen["calls"]} times, not {call}.')
                acts = captured[0]
                acts = acts[batch['attention_mask'].bool().to(acts.device)].float()
                rms = acts.square().mean(1).sqrt()
                unit = (acts / rms.clamp_min(1e-12).unsqueeze(1)).half().cpu().numpy()
                rms = rms.cpu().numpy()
            if len(rms) != sum(lengths[i] for i in rows) or not (np.isfinite(rms).all() and np.isfinite(unit).all()):
                raise RuntimeError(f'{corpus}: a non-finite activation or a wrong token count.')
            first = 0
            for i in rows:
                last = first + lengths[i]
                out[offsets[i] : offsets[i + 1]] = unit[first:last]
                scale[offsets[i] : offsets[i + 1]] = rms[first:last]
                first = last
            progress.record(len(rows), len(rms))
    finally:
        handle.remove()
    out.flush()
    np.savez(folder / f'{corpus}.npz', scale=scale, offsets=offsets)
    marker = folder / f'{corpus}.json.tmp'
    marker.write_text(json.dumps(dict(fingerprint=digest)), encoding='utf-8')
    marker.replace(folder / f'{corpus}.json')
    print(
        f'{corpus}: stored {len(records):,} prompts, {n_tokens:,} tokens, {needed / 2**30:.2f} '
        f'GiB in {time.perf_counter() - start:.0f} s',
        flush=True,
    )


class Tokens:
    """A stored corpus as padded batches. It sits on `device` if it fits there, else on disk."""

    def __init__(self, folder, corpus, device):
        import torch

        # mode 'c' (copy on write) gives torch a writable array and never changes the file.
        values = torch.from_numpy(np.load(Path(folder) / f'{corpus}.npy', mmap_mode='c'))
        with np.load(Path(folder) / f'{corpus}.npz') as arrays:
            scale, offsets = (torch.from_numpy(arrays[name]) for name in ('scale', 'offsets'))
        self.device = torch.device(device)
        fits = self.device.type == 'cuda' and 1.5 * values.numel() * 2 < torch.cuda.mem_get_info(self.device)[0]
        home = self.device if fits else 'cpu'
        self.values, self.scale, self.offsets = (t.to(home) for t in (values, scale, offsets))
        self.lengths = np.diff(offsets.numpy())

    def batch(self, rows, residual):
        """(x (*rows, tokens, hidden) float32, mask (*rows, tokens)) of the prompts `rows`, padded on
        the right. x holds the activations if `residual`, else each divided by its root mean square.
        A padded place repeats a real token, so only the mask tells them apart."""
        import torch

        rows = torch.as_tensor(rows, device=self.offsets.device)
        start, end = self.offsets[rows], self.offsets[rows + 1]
        steps = torch.arange(int((end - start).max()), device=start.device)
        places = start.unsqueeze(-1) + steps
        mask = places < end.unsqueeze(-1)
        places = torch.where(mask, places, start.unsqueeze(-1))
        x = self.values[places].to(self.device).float()
        if residual:
            x *= self.scale[places].to(self.device).unsqueeze(-1)
        return x, mask.to(self.device)


def free(folder, corpora):
    """Delete the store's own files, and the folder if nothing else is in it."""
    folder = Path(folder)
    for corpus in corpora:
        for suffix in SUFFIXES:
            (folder / f'{corpus}{suffix}').unlink(missing_ok=True)
    if folder.is_dir() and not any(folder.iterdir()):
        folder.rmdir()
