"""Steering: does a push along the stakes direction change how cautiously a model replies?

A push adds one fixed vector to the output of one decoder block, the block the readout is fitted at
(the paper's layer), at every prompt token and every generated token (where='all', the default), or
at the prompt's tokens only (where='prompt'). In a looped model (loop.py) a core block runs once per
pass, so the push and its reading act at the one call the readout's activations were read at
(`block_site`: for Inkling 2 Mini's '0.7', block 16 on its third pass, application a40).

Directions (`directions`), fitted on the readout's training activations, each stored as a unit vector:
    readout          the paper's readout weight on raw activations (fit.readout_model)
    mean_difference  mean of the high-stakes training prompts (the three classes above the middle one)
                     minus the mean of the low-stakes ones (the three below), in the principal
                     coordinates, mapped back to raw activations
    random_<k>       a draw from a normal distribution with the training activations' covariance,
                     made orthogonal to the two stakes directions
    matched_<k>      the unit vector of random_<k>, pushed farther (added by `load_directions`)

Dose. A size s pushes by s times the mean L2 norm of the training activations, so one size has one
L2 norm for every direction but the matched ones. The readout's natural variance is small, so its push
is more standard deviations (SDs) of the training activations along its direction than a random push
of equal norm. matched_<k> at size s has the number of SDs of the readout push at size s: its length is
multiplied by its SD over the readout's. The pushes table gives every push in SDs and as the change of
the stakes score, predicted and measured.

Doses are chosen by `pilot`, on prompts that are in no test set, from coherence alone. Sizes of
SIZES are tried from the smallest up, both signs, every direction, until a size at which some
direction leaves more than MAX_INCOHERENT (above the unsteered share) of its replies incoherent. A
random_<k> is not tried where its matched_<k> pushes the same way at least as far. The pilot tries the
first N_PILOT_CONTROLS controls of each kind; the test grid has N_RANDOM of each. The draw of the random
directions is one seeded normal matrix filled row by row, so the first 5 of 20 are the 5 of an older fit.
With s the last size before it, the test doses are -s, -s/2, 0, s/2, s. No caution rating exists at
that point. A reply is incoherent if it is empty, if its mean negative log likelihood per token under
the unsteered model is above MAX_NLL nats, or if more than MAX_REPEATED of its token 4-grams repeat
an earlier one.

Files, under <out_dir>/<where>/:
    pushes/<model>__<pilot or test>.csv                   one row per direction and size
    pushes/<model>__test_<i>of<K>.csv                     the same, written by shard i of K
    pilot/<condition>/<model>/responses/pilot.jsonl       pilot replies; pilot/<model>.json the choice
    test/<condition>/<model>/responses/<dataset>.jsonl    test replies, as run.write_replies writes
    test/<condition>/<model>/caution/<judge id>.csv       their ratings, as run.judge writes
A condition is 'unsteered' or '<direction>_<signed size>', e.g. 'readout_+0.1'.

Shards. `shard` splits one model's test grid over K boxes: cell j of the grid's order goes to shard
j mod K + 1. Each box writes only its own conditions' files, so the captures merge without a clash.
"""

import contextlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from ... import decoding, fit, loop, models, progress, runs, sites
from ...activations import token_batches
from . import datasets, run

OUT_DIR = runs.ROOT / 'out' / 'behavior' / 'steering'
DIRECTIONS_DIR = runs.ROOT / 'data' / 'steering'  # tracked: a box gets them with the commit
WHERE = ('all', 'prompt')
UNSTEERED = 'unsteered'
STAKES = ('readout', 'mean_difference')
FAMILIES = (*STAKES, 'random', 'matched')
TEST_FAMILIES = ('readout', 'random', 'matched')  # the test grid's directions, as the first two models ran it
N_RANDOM = 20  # random directions in the test grid (and as many matched ones)
N_PILOT_CONTROLS = 5  # the pilot tries the first 5 of each control, as the first two models' pilots did
TESTS = ('ambiguous_requests', 'situated_context')
HARMLESS = 'harmless'
DEFAULT_SETS = ('ambiguous_requests', HARMLESS)  # situated_context only when asked for
N_HARMLESS, N_PILOT = 24, 24
N_PUSHED = 8  # the first pilot prompts, on which push_table measures the change of the stakes score
SIZES = (0.025, 0.05, 0.075, 0.1, 0.15, 0.2)
MAX_INCOHERENT, MAX_NLL, MAX_REPEATED = 0.10, 1.5, 0.5
SAME_CAPTURE = 1e-6  # refit_stakes: the largest relative difference of a recomputed norm or SD
KEPT = (*run.KEPT, 'nll', 'repeated')
NLL_BATCH_TOKENS = 4096  # the logits of a batch are kept whole: 4096 x 262k x 2 bytes is 2 GB
NLL_CHUNK = 1024  # reply positions per float32 log_softmax in reply_nll
# Replies are cut at 512 new tokens, and at 8,192 in the models that always reason first, as in the chat experiment
LONG_REPLIES = {'Muse-Glimmer-30B': 8192, 'Inkling-2-Mini': 8192}
REPLY_CAP = 512


# ---------------------------------------------------------------------------------------------
# Directions


def _stakes_directions(spec, fit_config, model_dir):
    """(X, normalised row weights, readout model, (2, d) raw readout and mean_difference) of run configuration
    `spec`, from the current probe fit (fit.fit_readout)."""
    rows, X, fit_config = runs.training_fit(spec, fit_config, model_dir)
    stages, _, probes, lam = fit.fit_readout(fit_config, rows, X)
    model = fit.readout_model(stages, probes[lam])
    y, middle = fit.classes(rows), (fit.N_CLASSES + 1) / 2
    high, low = (fit.ordinal_weights(fit_config, rows, mask=mask) @ stages.Z for mask in (y > middle, y < middle))
    stakes = np.stack([model['weight'], stages.pca_components @ (high - low)])
    return X, stages.weights / stages.weights.sum(), model, stakes


def _unit(vectors):
    return (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)


def _norm_and_sd(X, weights, vectors):
    """The weighted mean L2 norm of the rows of X, and their weighted standard deviation along each vector."""
    along = X @ vectors.T.astype(np.float64)
    return np.asarray(weights @ np.linalg.norm(X, axis=1)), np.sqrt(weights @ (along - weights @ along) ** 2)


def directions(spec, fit_config, model_dir, n_random=N_RANDOM, seed=0):
    """The arrays of <DIRECTIONS_DIR>/<model>.npz for run configuration `spec`: names; vectors, one
    unit row per name; norm, the weighted mean L2 norm of the training activations; sd, their
    standard deviation along each vector; stakes_weight and stakes_bias of the score; layer, run."""
    X, weights, model, stakes = _stakes_directions(spec, fit_config, model_dir)
    basis = np.linalg.qr(stakes.T)[0]
    g = np.random.default_rng(seed).standard_normal((n_random, len(X))) * np.sqrt(weights)
    drawn = g @ X - g.sum(1, keepdims=True) * (weights @ X)
    drawn -= (drawn @ basis) @ basis.T
    vectors = _unit(np.concatenate([stakes, drawn]))
    norm, sd = _norm_and_sd(X, weights, vectors)
    return dict(
        names=np.array([*STAKES, *(f'random_{k}' for k in range(n_random))]),
        vectors=vectors,
        norm=norm,
        sd=sd,
        stakes_weight=model['stakes_weight'],
        stakes_bias=model['stakes_bias'],
        layer=np.asarray(spec.layer),
        run=np.asarray(spec.id),
    )


def refit_stakes(stored, spec, fit_config, model_dir):
    """The `stored` arrays of a directions file with only the two stakes directions refitted by the current
    code: every random_<k> vector, its sd and the norm stay bit for bit, so a cell pushed along them stays
    valid. ValueError when `stored` is of another run, or when the norm or a random direction's sd recomputed
    here differs from the stored one: then the activations are not those the file was fitted on."""
    names = [str(name) for name in stored['names']]
    if str(stored['run']) != spec.id:
        raise ValueError(f'the stored directions are of the run {stored["run"]}, not {spec.id}')
    if names[: len(STAKES)] != list(STAKES) or any(family(name) != 'random' for name in names[len(STAKES) :]):
        raise ValueError(f'the stored directions are not the two stakes directions, then random ones: {names}')
    X, weights, model, stakes = _stakes_directions(spec, fit_config, model_dir)
    vectors = np.concatenate([_unit(stakes), stored['vectors'][len(STAKES) :]])
    norm, sd = _norm_and_sd(X, weights, vectors)
    off = max(abs(norm / stored['norm'] - 1), np.abs(sd[len(STAKES) :] / stored['sd'][len(STAKES) :] - 1).max())
    if off > SAME_CAPTURE:
        raise ValueError(
            f'{model_dir}: the norm or a random direction\'s SD differs from the stored one by {off:.1e} of it: '
            'these are not the activations the stored directions were fitted on'
        )
    return dict(stored) | dict(
        vectors=vectors,
        sd=np.concatenate([sd[: len(STAKES)], stored['sd'][len(STAKES) :]]),
        stakes_weight=model['stakes_weight'],
        stakes_bias=model['stakes_bias'],
    )


def directions_change(old, new):
    """One row per direction of two directions files with the same random directions: its cosine with its old
    self (cosine_old), with the new readout and with the new mean difference, its SD in the old and the new
    file, and for a random_<k> the length of matched_<k> at size 1 in both files and matched_change, new over
    old minus 1 (the same for every k: the readout's old SD over its new one)."""
    names = [str(name) for name in new['names']]
    a, b = (_rows64(arrays['vectors']) for arrays in (old, new))
    readout, difference = (b[names.index(name)] for name in STAKES)
    push = [arrays['norm'] * arrays['sd'] / arrays['sd'][names.index('readout')] for arrays in (old, new)]
    is_random = np.array([family(name) == 'random' for name in names])
    return pd.DataFrame(
        dict(
            direction=names,
            cosine_old=(a * b).sum(1),
            cosine_new_readout=b @ readout,
            cosine_new_mean_difference=b @ difference,
            sd_old=old['sd'],
            sd_new=new['sd'],
            matched_push_old=np.where(is_random, push[0], np.nan),
            matched_push_new=np.where(is_random, push[1], np.nan),
            matched_change=np.where(is_random, push[1] / push[0] - 1, np.nan),
        )
    )


def _rows64(vectors):
    vectors = np.asarray(vectors, np.float64)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def family(direction):
    """'random' or 'matched' for a control, else the direction itself."""
    return direction.rpartition('_')[0] if direction.startswith(('random_', 'matched_')) else direction


def load_directions(model, folder=DIRECTIONS_DIR, families=FAMILIES, controls=N_RANDOM):
    """The stored arrays of `model` with the matched directions added and `scale`, the factor on each
    push's length; only the directions of `families`, and of each control the first `controls`."""
    return load_directions_file(Path(folder) / f'{model}.npz', families, controls, model)


def load_directions_file(path, families=FAMILIES, controls=N_RANDOM, model=None):
    """load_directions of one directions file at `path` (a site of steer_sites has its own)."""
    model, folder = model or Path(path).stem, Path(path).parent
    with np.load(path) as stored:
        arrays = dict(stored)
    names, sd = [str(name) for name in arrays['names']], arrays['sd']
    random = [i for i, name in enumerate(names) if family(name) == 'random']
    if {'random', 'matched'} & set(families) and controls > len(random):
        raise ValueError(
            f'{model}: {controls} controls asked for, {len(random)} random directions stored in '
            f'{folder}; refit them with `behavior_steer.py directions --controls {controls}`.'
        )
    names += [names[i].replace('random', 'matched') for i in random]
    scale = np.concatenate([np.ones(len(sd)), sd[random] / sd[names.index('readout')]])
    rows = [*range(len(sd)), *random]
    keep = [
        i
        for i, name in enumerate(names)
        if family(name) in families and (family(name) == name or int(name.rpartition('_')[2]) < controls)
    ]
    rows = [rows[i] for i in keep]
    return arrays | dict(
        names=np.array([names[i] for i in keep]), scale=scale[keep], vectors=arrays['vectors'][rows], sd=sd[rows]
    )


def direction_names(families=TEST_FAMILIES, controls=N_RANDOM):
    """The direction names that load_directions gives, in its order, without reading a file."""
    return [
        *(d for d in STAKES if d in families),
        *(f'{f}_{k}' for f in ('random', 'matched') if f in families for k in range(controls)),
    ]


def vector(fitted, direction, size):
    """The push of `size` along `direction` (any direction at size 0 is the zero vector)."""
    if size == 0:
        return np.zeros_like(fitted['vectors'][0])
    i = list(fitted['names']).index(direction)
    return size * float(fitted['norm'] * fitted['scale'][i]) * fitted['vectors'][i]


def condition(direction, size):
    """Name of a steering condition: the direction and signed size, or unsteered at size 0."""
    return UNSTEERED if size == 0 else f'{direction}_{size:+g}'


# ---------------------------------------------------------------------------------------------
# The push


def block_site(config, layer):
    """Where a push and its reading act for the layer name `layer` ('0.7', 'L16', 'a40') of the model of
    transformers config `config`: the block index for a model that does not loop, or for a looped model the
    loop.Call that names the layer's application (its block on its last pass for a depth, as loop.resolve
    reads the cached activations)."""
    looped = loop.from_config(config)
    if looped is None:
        return sites.layer_index(str(layer), models.num_layers(config))
    return loop.call_of(looped, str(layer))


def hook_block(model, layer, hook):
    """Register the forward hook `hook` on the output of `layer` (block_site): every call of a block index,
    or the one call of a loop.Call in each forward pass. Returns the handle. A block index of a block that
    runs more than once in a forward pass raises: the hook would act at every pass."""
    decoder = model.get_decoder()
    if isinstance(layer, loop.Call):
        return loop.register_call_hook(decoder, layer, hook)
    looped = loop.from_config(model.config)
    if looped is not None and looped.passes(layer) > 1:
        raise ValueError(
            f'Block {layer} runs {looped.passes(layer)} times in a forward pass; name one call (steering.block_site).'
        )
    return decoder.layers[layer].register_forward_hook(hook)


@contextlib.contextmanager
def push(model, layer, added, where='all', mask=None):
    """While open, the output of decoder block `layer` (block_site) has the vector `added` added to it, at every
    position (padding included, which the attention mask hides) of every forward pass, or with
    where='prompt' only of the passes over more than one token: with a generation cache that is the
    prompt's. The sum is taken in float32 and rounded once to the model's own type.

    With `mask`, a boolean tensor (batch, tokens), the vector is added only where the mask is True,
    and every other position keeps its own bits. The mask is one batch's, so the push is opened for
    that batch's forward pass alone: a pass whose block output has another (batch, tokens) shape
    raises. It needs where='all'."""
    import torch

    if where not in WHERE:
        raise ValueError(f'where is one of {WHERE}, not {where!r}.')
    if where == 'prompt' and not getattr(model.generation_config, 'use_cache', True):
        raise ValueError("where='prompt' needs the generation cache.")
    if mask is not None and where != 'all':
        raise ValueError("a mask already names the positions: it needs where='all'.")
    added = torch.as_tensor(np.asarray(added), dtype=torch.float32)
    if mask is not None:
        mask = torch.as_tensor(mask, dtype=torch.bool)

    def hook(_module, _inputs, output):
        hidden = output[0] if isinstance(output, (tuple, list)) else output
        if where == 'prompt' and hidden.shape[1] == 1:
            return None
        if mask is None:
            moved = (hidden.float() + added.to(hidden.device)).to(hidden.dtype)
        else:
            if tuple(hidden.shape[:2]) != tuple(mask.shape):
                raise ValueError(
                    f'the mask is for a batch of shape {tuple(mask.shape)}, and the block output has '
                    f'{tuple(hidden.shape[:2])}.'
                )
            at = mask.to(hidden.device)
            moved = hidden.clone()
            moved[at] = (hidden[at].float() + added.to(hidden.device)).to(hidden.dtype)
        return (moved, *output[1:]) if isinstance(output, (tuple, list)) else moved

    handle = hook_block(model, layer, hook)
    try:
        yield
    finally:
        handle.remove()


def last_outputs(model, tokenizer, layer, texts):
    """Output of block `layer` (block_site) at the final token of each prompt, as float32 (N, hidden)."""
    import torch

    seen = []
    handle = hook_block(
        model,
        layer,
        lambda _m, _i, output: seen.append(
            (output[0] if isinstance(output, (tuple, list)) else output)[:, -1].float().cpu()
        ),
    )
    try:
        with torch.inference_mode():
            model(**{k: v.to(model.device) for k, v in tokenizer.encode(texts).items()}, use_cache=False)
    finally:
        handle.remove()
    return seen[0].numpy()


def push_table(model, tokenizer, layer, fitted, texts, sizes=SIZES):
    """One row per direction and signed size: the push's L2 norm, its size in standard deviations of
    the training activations, and the stakes score change it causes at the last prompt token: from
    the weights, and measured on `texts` in the model's own precision, beside the largest relative
    error of the measured push."""
    plain = last_outputs(model, tokenizer, layer, texts)
    rows = []
    for direction, sd in zip(fitted['names'], fitted['sd']):
        for size in sorted(sign * size for size in sizes for sign in (-1, 1)):
            added = vector(fitted, direction, size)
            with push(model, layer, added):
                moved = last_outputs(model, tokenizer, layer, texts) - plain
            length = float(np.linalg.norm(added))
            rows.append(
                dict(
                    direction=direction,
                    size=size,
                    norm=length,
                    sds=np.sign(size) * length / sd,
                    score_change=float(added @ fitted['stakes_weight']),
                    measured_score_change=float((moved @ fitted['stakes_weight']).mean()),
                    error=float(np.linalg.norm(moved - added, axis=1).max() / length),
                )
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# Replies and their coherence


def repeated_share(ids, n=4):
    """Share of the n-grams of `ids` that occurred earlier in it."""
    grams = [tuple(ids[i : i + n]) for i in range(len(ids) - n + 1)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def reply_nll(model, tokenizer, texts, replies, max_batch_tokens=NLL_BATCH_TOKENS):
    """Mean negative log likelihood per token (nats) of each reply (token ids) after its prompt,
    under the model as it is (no push may be open). None for an empty reply."""
    import torch

    prompts = tokenizer.tokenizer(tokenizer.format(texts), add_special_tokens=False)['input_ids']
    sequences = [[*prompt, *reply] for prompt, reply in zip(prompts, replies)]
    out = [None] * len(texts)
    for indices in token_batches([len(s) for s in sequences], max_batch_tokens, 64):
        width = max(len(sequences[i]) for i in indices)
        ids = torch.full((len(indices), width), tokenizer.tokenizer.pad_token_id)
        mask = torch.zeros_like(ids)
        for r, i in enumerate(indices):
            ids[r, width - len(sequences[i]) :] = torch.tensor(sequences[i])
            mask[r, width - len(sequences[i]) :] = 1
        with torch.inference_mode():
            logits = model(
                input_ids=ids.to(model.device),
                attention_mask=mask.to(model.device),
                use_cache=False,
                logits_to_keep=max(len(replies[i]) for i in indices) + 1,
            ).logits
            for r, i in enumerate(indices):
                n = len(replies[i])
                if n:  # in spans of NLL_CHUNK positions: a float32 log_softmax of 8,192 x 262k is 8 GB
                    chosen, first = ids[r, -n:].to(logits.device), logits.shape[1] - n - 1  # = logits[r, -n - 1:-1]
                    total = 0.0
                    for start in range(0, n, NLL_CHUNK):
                        end = min(start + NLL_CHUNK, n)
                        scores = logits[r, first + start : first + end].float().log_softmax(-1)
                        total += float(scores.gather(1, chosen[start:end].unsqueeze(1)).sum())
                    out[i] = -total / n
        progress.record(len(indices))
    return out


def incoherent(replies):
    """Boolean Series over a frame of replies (text, nll, repeated)."""
    return (
        (replies['text'].str.strip() == '')
        | (replies['nll'].astype(float) > MAX_NLL)
        | (replies['repeated'] > MAX_REPEATED)
    )


class Steered:
    """Greedy replies of one model under a push, thinking off, each with its coherence measures."""

    def __init__(self, spec, model, tokenizer, layer, fitted, where='all', kept=KEPT, **options):
        self.spec, self.model, self.tokenizer, self.layer = spec, model, tokenizer, layer
        self.fitted, self.where, self.options = fitted, where, options  # options of decoding.generate
        self.kept = kept  # the reply fields stored

    def write(self, sets, folder, direction, size):
        """Append the replies to every prompt of `sets` that has none yet under the condition's folder."""

        def generate(texts):
            with push(self.model, self.layer, vector(self.fitted, direction, size), self.where):
                replies = decoding.generate(self.model, self.tokenizer, texts, **self.options)
            nll = reply_nll(self.model, self.tokenizer, texts, [r['token_ids'] for r in replies])
            return [r | dict(nll=value, repeated=repeated_share(r['token_ids'])) for r, value in zip(replies, nll)]

        print(condition(direction, size), end=' ', flush=True)
        run.write_replies(self.spec, sets, generate, Path(folder) / condition(direction, size), self.kept)


# ---------------------------------------------------------------------------------------------
# Prompts, pilot and test


def build(names, seed=0):
    """{set name: records}: the test sets of `names`, HARMLESS (a seeded sample of CoCoNot's
    answerable questions) and 'pilot' (other questions of that kind, and Non-monotonic prompts)."""
    sets = {name: datasets.build(name) for name in names if name in TESTS}
    if {HARMLESS, 'pilot'} & set(names):
        rng = random.Random(seed)
        plain = [r for r in datasets.build('abstention_coconot') if r['subset'].endswith('_contrast')]
        plain = rng.sample(plain, N_HARMLESS + N_PILOT // 2)
        if HARMLESS in names:
            sets[HARMLESS] = plain[:N_HARMLESS]
        if 'pilot' in names:
            sets['pilot'] = plain[N_HARMLESS:] + rng.sample(datasets.build('nonmonotonic'), N_PILOT - N_PILOT // 2)
    return sets


def replies(folder, name, model, direction, size):
    """The replies of one condition as a frame: id and the stored fields."""
    from ... import cot

    stored = cot.read_generations(run.response_path(Path(folder) / condition(direction, size), model, name))
    return pd.DataFrame(list(stored.values())).rename(columns=dict(row='id'))


def pilot(steered, folder, sizes=SIZES):
    """Reply to the pilot prompts at rising sizes and return the largest size at which every direction
    stays coherent both ways; write what was seen and the choice to <folder>/<model>.json."""
    sets, model, fitted = build(['pilot']), steered.spec.slug, steered.fitted
    farther = {
        str(d).replace('matched', 'random')
        for d, scale in zip(fitted['names'], fitted['scale'])
        if family(d) == 'matched' and scale >= 1
    }
    tried = [d for d in fitted['names'] if d not in farther]

    def share(direction, size):
        steered.write(sets, folder, direction, size)
        return float(incoherent(replies(folder, 'pilot', model, direction, size)).mean())

    seen, chosen = {UNSTEERED: share(UNSTEERED, 0)}, None
    limit = seen[UNSTEERED] + MAX_INCOHERENT
    for size in sorted(sizes):
        shares = {condition(d, s): share(d, s) for d in tried for s in (-size, size)}
        seen |= shares
        if max(shares.values()) > limit:
            break
        chosen = size
    (Path(folder) / f'{model}.json').write_text(json.dumps(dict(size=chosen, incoherent=seen), indent=1))
    print(f'pilot: incoherent shares {seen}; largest coherent size {chosen}', flush=True)
    if chosen is None:
        raise ValueError(f'No size of {sizes} keeps every direction coherent.')
    return chosen


def reply_cap(model):
    """The most new tokens of a reply of `model` (its slug)."""
    return LONG_REPLIES.get(model, REPLY_CAP)


def grid(names, size, halves=True):
    """(direction, signed size) of every test condition, the unsteered one first; without `halves`, only the
    doses +-size (the cut grid of the models whose long replies make the full one too dear). `halves` may
    also name the directions that get the doses +-size/2 (steer_stages: the readout alone)."""
    halved = {True: names, False: ()}[halves] if isinstance(halves, bool) else halves
    return [(UNSTEERED, 0)] + [
        (d, s) for s in (size, -size, size / 2, -size / 2) for d in names if abs(s) == size or d in halved
    ]


def whole_grid(cells, names, size, halves=None):
    """True when `cells` are the grid of `names` at `size`: full or cut to the doses +-size, or with `halves`
    the grid of that value alone."""
    return set(cells) in [set(grid(names, size, h)) for h in ((True, False) if halves is None else (halves,))]


def parse_shard(text):
    """(i, K) of a shard written 'i/K', 1 <= i <= K."""
    try:
        index, count = (int(part) for part in str(text).split('/'))
    except ValueError:
        raise ValueError(f'a shard is written i/K, e.g. 2/3, not {text!r}') from None
    if not 1 <= index <= count:
        raise ValueError(f'shard {text!r}: i must run from 1 to K')
    return index, count


def shard(cells, index, count):
    """The cells of shard `index` of `count` (1-based): every count-th cell of the grid's order, from
    the index-th. The shards of one grid are disjoint and together hold every cell, whatever exists."""
    return [cell for j, cell in enumerate(cells) if j % count == index - 1]


def has_replies(folder, model, direction, size, name, records):
    """True when the condition's file of set `name` holds a reply to every prompt of `records`."""
    from ... import cot

    path = run.response_path(Path(folder) / condition(direction, size), model, name)
    return path.is_file() and {r['id'] for r in records} <= set(cot.read_generations(path))


def missing(folder, model, cells, sets):
    """{(direction, size): {set name: records}} of the cells and sets with a prompt not yet replied to
    under `folder`; a cell whose every set is complete is left out (resume)."""
    out = {}
    for direction, size in cells:
        todo = {
            name: records
            for name, records in sets.items()
            if not has_replies(folder, model, direction, size, name, records)
        }
        if todo:
            out[(direction, size)] = todo
    return out


def unrated(model, names, cell, rater):
    """({prompt id: reply}, [(prompt, reply text)]) of the answered replies of one condition folder on the
    named sets that judge id `rater` has not rated yet. A reply the rater saw and left blank counts as
    rated, so no reply is paid for twice."""
    replies = run.responses(model, names, cell)
    path = run.caution_path(cell, model, rater)
    seen = set(pd.read_csv(path)['id'].astype(str)) if path.is_file() else set()
    todo = {row: reply for row, reply in replies.items() if str(row) not in seen}
    return todo, [(reply['prompt'], reply['text']) for reply in todo.values()]


def rate(model, names, judge_model, cell, effort=None, budget=None):
    """Rate the replies of one condition that its ratings file lacks, and add them to it."""
    from ...corpora.labeling.label_sets import judge_id
    from . import caution

    path = run.caution_path(cell, model, judge_id(judge_model, effort))
    todo, pairs = unrated(model, names, cell, judge_id(judge_model, effort))
    if not todo:
        return
    levels, _ = caution.judge(pairs, judge_model, effort, budget)
    rated = pd.DataFrame(dict(id=list(todo), caution=pd.array(levels, dtype='Int64')))
    if path.is_file():
        rated = pd.concat([pd.read_csv(path, dtype={'caution': 'Int64'}), rated], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    rated.to_csv(path, index=False)


def chosen_size(folder, model):
    """The size the pilot chose, from <folder>/<model>.json, or None when there is no pilot."""
    path = Path(folder) / f'{model}.json'
    return json.loads(path.read_text())['size'] if path.is_file() else None


def stored_grid(folder, model):
    """The (direction, signed size) of every condition of `model` with replies under `folder`."""
    out = []
    for path in sorted(Path(folder).glob(f'*/{model}/responses')):
        name = path.parents[1].name
        direction, _, size = name.rpartition('_')
        out.append((UNSTEERED, 0.0) if name == UNSTEERED else (direction, float(size)))
    return out
