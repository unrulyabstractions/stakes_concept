"""The token-pooling probes of Models Under Pressure (McKenzie et al., arXiv 2506.10805, Table 3).

Every probe scores each token a_s of a prompt with a learned linear map, z_s = w.a_s + b, and pools
the token scores into one logit:
    attention     sum_s softmax(q_s)_s z_s, q_s = (u.a_s + c) / sqrt(hidden) a second learned map
    softmax       sum_s softmax(z / 5)_s z_s
    max           max_s z_s
    rolling_max   the largest mean of z over 40 consecutive tokens; a shorter prompt's own mean
Padding never takes part. RECIPES holds their Appendix A.1 hyperparameters.

Several seeds of one probe train side by side as one stacked parameter. AdamW is elementwise and the
gradient norm is clipped per seed, so no seed depends on the others.
"""

import math

import numpy as np

from . import progress
from .activations import token_batches
from .metrics import auroc

TEMPERATURE = 5.0
WINDOW = 40
COMMON = dict(epochs=200, batch=16, accumulate=4, lr=5e-3, final_lr=1e-4, weight_decay=1e-3, patience=50, clip=1.0)
RECIPES = {
    'attention': COMMON | dict(final_lr=5e-4),
    'softmax': COMMON | dict(patience=10),
    'max': COMMON,
    'rolling_max': COMMON,
}
INPUTS = ('rms', 'residual')  # each token divided by its root mean square, or as the block wrote it
SCORE_BATCH = dict(max_batch_tokens=16384, max_batch_size=256)


def _attention(z, q, mask):
    return (z * q.masked_fill(~mask, -math.inf).softmax(-1)).sum(-1)


def _softmax(z, mask):
    return _attention(z, z / TEMPERATURE, mask)


def _max(z, mask):
    return z.masked_fill(~mask, -math.inf).amax(-1)


def _rolling_max(z, mask):
    import torch

    z = z.masked_fill(~mask, 0)
    mean = z.sum(-1) / mask.sum(-1)
    if z.shape[-1] < WINDOW:
        return mean
    windows = z.unfold(-1, WINDOW, 1).mean(-1)
    inside = mask[..., WINDOW - 1 :]  # padding is on the right: a window's last token is real
    return torch.where(mask[..., WINDOW - 1], windows.masked_fill(~inside, -math.inf).amax(-1), mean)


POOLS = {'attention': _attention, 'softmax': _softmax, 'max': _max, 'rolling_max': _rolling_max}


def initial(probe, hidden, seeds):
    """(seeds, maps, hidden + 1): per seed the map (w, b), and for attention (u, c), drawn as
    torch.nn.Linear draws them, uniform within 1 / sqrt(hidden)."""
    import torch

    maps = 2 if probe == 'attention' else 1
    draws = [torch.rand(maps, hidden + 1, generator=torch.Generator().manual_seed(seed)) for seed in seeds]
    return (2 * torch.stack(draws) - 1) / math.sqrt(hidden)


def logits(probe, maps, x, mask):
    """(seeds, prompts) logits of x (prompts, tokens, hidden), or of one batch per seed if x has a
    leading seed axis."""
    import torch

    axes = 'sbth' if x.ndim == 4 else 'bth'
    z = torch.einsum(f'{axes},smh->msbt', x, maps[..., :-1])
    z = z + maps[..., -1].T[:, :, None, None]
    if probe == 'attention':
        return _attention(z[0], z[1] / math.sqrt(x.shape[-1]), mask)
    return POOLS[probe](z[0], mask)


def score(probe, maps, tokens, residual, rows=None):
    """(seeds, prompts) logits, numpy, of the prompts `rows` (default: all) of a Tokens corpus."""
    import torch

    rows = np.arange(len(tokens.lengths)) if rows is None else np.asarray(rows)
    out = np.empty((len(maps), len(rows)), np.float32)
    with torch.no_grad():
        for batch in token_batches(tokens.lengths[rows], **SCORE_BATCH):
            x, mask = tokens.batch(rows[batch], residual)
            out[:, batch] = logits(probe, maps, x, mask).cpu().numpy()
    return out


def train(probe, tokens, y, fit_rows, validation_rows, seeds, residual, recipe=None):
    """Train one probe per seed on `fit_rows`, stopping each on the AUROC of `validation_rows`.

    Returns maps (seeds, maps, hidden + 1) at each seed's best epoch, best_epoch, and
    validation_auroc, the AUROC of every epoch of every seed (epochs, seeds).
    """
    import torch
    from torch.nn.functional import binary_cross_entropy_with_logits as cross_entropy

    recipe = recipe or RECIPES[probe]
    device, every = tokens.device, recipe['accumulate']
    y, fit_rows, validation_rows = np.asarray(y), np.asarray(fit_rows), np.asarray(validation_rows)
    if len(fit_rows) <= recipe['batch'] * (every - 1):
        raise ValueError(f'{len(fit_rows)} training prompts make no step of {every} batches of {recipe["batch"]}.')
    labels = torch.tensor(y, dtype=torch.float32, device=device)
    maps = initial(probe, tokens.values.shape[1], seeds).to(device).requires_grad_()
    optimizer = torch.optim.AdamW([maps], lr=recipe['lr'], weight_decay=recipe['weight_decay'])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, recipe['epochs'], recipe['final_lr'])
    orders = [np.random.default_rng(seed) for seed in seeds]
    best, best_auroc = maps.detach().clone(), np.full(len(seeds), -np.inf)
    best_epoch, history = np.zeros(len(seeds), int), []
    for epoch in range(1, recipe['epochs'] + 1):
        shuffled = np.stack([rng.permutation(fit_rows) for rng in orders])
        batches = np.split(shuffled, range(recipe['batch'], len(fit_rows), recipe['batch']), axis=1)
        # As in their code, the last batches of an epoch take no step if they are fewer than `every`.
        for step, rows in enumerate(batches[: len(batches) // every * every], 1):
            x, mask = tokens.batch(rows, residual)
            target = labels[torch.as_tensor(rows, device=device)]
            loss = cross_entropy(logits(probe, maps, x, mask), target, reduction='none')
            (loss.mean(1).sum() / every).backward()
            # As in their code, the gradient summed so far is clipped after every batch.
            norm = maps.grad.flatten(1).norm(dim=1)
            maps.grad *= (recipe['clip'] / (norm + 1e-6)).clamp(max=1)[:, None, None]
            if step % every == 0:
                optimizer.step()
                optimizer.zero_grad()
        schedule.step()
        values = [auroc(y[validation_rows], s) for s in score(probe, maps, tokens, residual, validation_rows)]
        if None in values:
            raise ValueError(f'{probe}: the validation prompts hold one label or a score is not finite.')
        history.append(values)
        running = epoch - best_epoch <= recipe['patience']
        better = running & (np.array(values) > best_auroc)
        best[torch.as_tensor(better, device=device)] = maps.detach()[torch.as_tensor(better, device=device)]
        best_auroc[better], best_epoch[better] = np.array(values)[better], epoch
        progress.record()
        if (epoch - best_epoch >= recipe['patience']).all():
            break
    return dict(maps=best, best_epoch=best_epoch, validation_auroc=np.array(history))
