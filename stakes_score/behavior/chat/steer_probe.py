"""Steering, read by the probe on the model's own steered reply.

    python behavior_steer.py probe_replies --model gemma-4-31B-it [--shard 0/4]          # GPU
    python behavior_steer.py probe_replies_analyze --models gemma-4-31B-it Qwen3.8-27B   # CPU

For every reply that `respond` wrote (<out_dir>/<where>/test/<condition>/<model>/responses/<dataset>.jsonl),
one teacher-forced forward pass runs over the prompt, formatted as respond formatted it (thinking off),
followed by the reply, with the cell's push open as respond had it: with where='all' at every position
(steering.push), with where='prompt' at the prompt's positions only. The pass stops at the output of
the push's block, the paper's layer, which is read after the push is added. The stakes probe is applied
there as the fit applies it to raw activations (fit.readout_model, ordinal/model.npz): eta = x @ weight +
bias and stakes_score = x @ stakes_weight + stakes_bias, at each reply token.

The probe comes from --readout (an ordinal/model.npz), else the one ordinal/model.npz of the model under
out/paper_tables, else the steering directions file (stakes_weight and stakes_bias only, so no eta).
--probe-from-directions skips the search and takes the directions file's score.
<out_dir>/<where>/probe_replies/<model>.json records which, and the cosine of its weight with the readout
direction that is pushed.

The push's own share. At the read block a push adds the vector a = size * norm * scale * v to every
pushed position, so it adds a @ stakes_weight (push_score) to the score of every pushed reply token,
and a @ weight (push_eta) to eta: for the readout direction, v is the probe's own direction, so the
raw score is partly circular. The *_removed readings subtract it. Since the read block's input does not
see its own push, a removed reading is the probe on the unpushed block output: the push reaches it only
through the tokens the steered model wrote. With where='prompt' the reply tokens are not pushed and
the push's share is 0.

The reply is encoded again from its stored text (respond keeps no token ids), so its tokens can
differ from the generated ones at the edges; n_read (tokens read) stands beside n_tokens (generated,
the end-of-turn token included).

Files, under <out_dir>/<where>/probe_replies/:
    <condition>/<model>/<dataset>.jsonl   one line a reply: row, reply (digest of its text), n_tokens,
        n_read, push_score, push_eta; score_first, score_last, score_mean, score_quarters (means over
        four equal spans of the reply tokens), eta_last, eta_mean; score_last_removed,
        score_mean_removed, eta_last_removed, eta_mean_removed. Empty reply: the readings are null.
    tests.csv, by_dose.csv                probe_replies_analyze
A file is written whole once its cell and set are done and holds a line for every stored reply, so a
rerun skips it; a file read against other replies (another text, or more of them) is redone.

Analysis: as steer_ask.tests, for each of OUTCOMES: each prompt's slope of the reading on dose, the
contrast of readout and mean_difference with the random and matched controls, and the rank.
late_minus_early is the last quarter's mean score minus the first's, which the push's constant share
cancels from.
"""

import contextlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ... import asking, cot, runs
from ...activations import token_batches
from . import run as chat_run
from . import steer_ask, steering
from . import steering_analysis as analysis

SUBDIR = 'probe_replies'
FITS_DIR = runs.ROOT / 'out' / 'paper_tables'
OUTCOMES = (
    'score_mean',
    'score_mean_removed',
    'score_last',
    'score_last_removed',
    'late_minus_early',
    'eta_mean_removed',
)


class _Read(Exception):
    """Raised by the capture hook once the read block is done, to skip the blocks above it."""


# ---------------------------------------------------------------------------------------------
# The probe


def load_probe(model, fitted, readout=None, fits_dir=FITS_DIR):
    """{stakes_weight, stakes_bias, weight, bias (None without eta), source, cosine}: the probe of
    ordinal/model.npz `readout`, else of the one such file of `model` under `fits_dir` (None: no search),
    else the steering directions' `fitted` score."""
    if readout is None:
        found = (
            sorted(Path(fits_dir).glob(f'**/{model}/ordinal/model.npz'))
            if fits_dir is not None and Path(fits_dir).exists()
            else []
        )
        if len(found) > 1:
            raise ValueError(f'{model}: several fits {found}; pass --readout.')
        readout = found[0] if found else None
    if readout is not None:
        with np.load(readout) as stored:
            probe = dict(
                stakes_weight=stored['stakes_weight'],
                stakes_bias=float(stored['stakes_bias']),
                weight=stored['weight'],
                bias=float(stored['bias']),
                source=str(readout),
            )
    else:
        probe = dict(
            stakes_weight=fitted['stakes_weight'],
            stakes_bias=float(fitted['stakes_bias']),
            weight=None,
            bias=None,
            source='steering directions (no eta)',
        )
    w = np.asarray(probe['stakes_weight'], dtype=float)
    v = np.asarray(fitted['vectors'][list(fitted['names']).index('readout')], dtype=float)
    probe['cosine'] = float(w @ v / np.linalg.norm(w) / np.linalg.norm(v))
    return probe


# ---------------------------------------------------------------------------------------------
# The pass


@contextlib.contextmanager
def prompt_push(model, layer, added, pushed):
    """Like steering.push, but only at the positions where the boolean (batch, positions) tensor
    `pushed` is True: respond's where='prompt' pushed the prompt's tokens and not the reply's."""
    import torch

    added = torch.as_tensor(np.asarray(added), dtype=torch.float32)

    def hook(_module, _inputs, output):
        hidden = output[0] if isinstance(output, (tuple, list)) else output
        where = pushed.to(hidden.device).unsqueeze(-1).float()
        moved = (hidden.float() + where * added.to(hidden.device)).to(hidden.dtype)
        return (moved, *output[1:]) if isinstance(output, (tuple, list)) else moved

    handle = model.get_decoder().layers[layer].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def token_readings(
    model, tokenizer, layer, prompts, replies, probe, added, where='all', max_batch_tokens=16384, max_batch_size=64
):
    """For each (prompt, reply text): (stakes scores, etas or None) at the reply's tokens, as float
    arrays, read at block `layer` after the push `added`."""
    import torch

    hf = tokenizer.tokenizer
    heads = hf(tokenizer.format(prompts), add_special_tokens=False)['input_ids']
    tails = [hf(text, add_special_tokens=False)['input_ids'] if text else [] for text in replies]
    sequences = [[*h, *t] for h, t in zip(heads, tails)]
    columns = [probe['stakes_weight']] + ([probe['weight']] if probe['weight'] is not None else [])
    weights = torch.as_tensor(np.stack(columns, 1), dtype=torch.float32)
    biases = np.array([probe['stakes_bias']] + ([probe['bias']] if probe['weight'] is not None else []))
    block = model.get_decoder().layers[layer]
    out = [None] * len(prompts)
    for indices in token_batches([len(s) for s in sequences], max_batch_tokens, max_batch_size):
        width = max(len(sequences[i]) for i in indices)
        ids = torch.full((len(indices), width), hf.pad_token_id)
        mask = torch.zeros_like(ids)
        pushed = torch.zeros_like(ids, dtype=torch.bool)
        for r, i in enumerate(indices):
            start = width - len(sequences[i])
            ids[r, start:] = torch.tensor(sequences[i])
            mask[r, start:] = 1
            pushed[r, start : start + len(heads[i])] = True
        seen = {}

        def capture(_module, _inputs, output):
            hidden = output[0] if isinstance(output, (tuple, list)) else output
            seen['read'] = (hidden.float() @ weights.to(hidden.device)).cpu().numpy()
            raise _Read

        opened = steering.push(model, layer, added) if where == 'all' else prompt_push(model, layer, added, pushed)
        with opened:
            handle = block.register_forward_hook(capture)  # after the push's hook: sees its sum
            try:
                with torch.inference_mode():
                    model(input_ids=ids.to(model.device), attention_mask=mask.to(model.device), use_cache=False)
            except _Read:
                pass
            finally:
                handle.remove()
        for r, i in enumerate(indices):
            n = len(tails[i])
            read = seen['read'][r, width - n :] + biases if n else np.zeros((0, len(biases)))
            out[i] = (read[:, 0].astype(float), read[:, 1].astype(float) if len(biases) > 1 else None)
    return out, [len(t) for t in tails]


def summary(scores, etas, push_score, push_eta):
    """The stored readings of one reply from its per-token scores and etas."""
    if not len(scores):
        keys = (
            'score_first',
            'score_last',
            'score_mean',
            'score_quarters',
            'eta_last',
            'eta_mean',
            'score_last_removed',
            'score_mean_removed',
            'eta_last_removed',
            'eta_mean_removed',
        )
        return dict.fromkeys(keys)
    quarters = [float(part.mean()) if len(part) else None for part in np.array_split(scores, 4)]
    eta = (
        dict(
            eta_last=float(etas[-1]),
            eta_mean=float(etas.mean()),
            eta_last_removed=float(etas[-1] - push_eta),
            eta_mean_removed=float(etas.mean() - push_eta),
        )
        if etas is not None
        else dict.fromkeys(('eta_last', 'eta_mean', 'eta_last_removed', 'eta_mean_removed'))
    )
    return dict(
        score_first=float(scores[0]),
        score_last=float(scores[-1]),
        score_mean=float(scores.mean()),
        score_quarters=quarters,
        score_last_removed=float(scores[-1] - push_score),
        score_mean_removed=float(scores.mean() - push_score),
        **eta,
    )


# ---------------------------------------------------------------------------------------------
# Cells and files


def probe_path(folder, model, direction, size, dataset):
    """Path of the probe readings of one model, condition and dataset."""
    return Path(folder) / SUBDIR / steering.condition(direction, size) / model / f'{dataset}.jsonl'


def stored_replies(folder, model, direction, size, dataset):
    """{row: reply} that respond wrote for one cell and set ({} if none)."""
    return cot.read_generations(
        chat_run.response_path(Path(folder) / 'test' / steering.condition(direction, size), model, dataset)
    )


def complete(path, replies):
    """True if `path` holds one line for every reply of `replies`, each read from that reply's text."""
    if not Path(path).exists():
        return False
    try:
        stored = {r['row']: r['reply'] for r in steer_ask.read_cell(path)}
    except (json.JSONDecodeError, KeyError):
        return False
    return stored == {row: asking.digest(reply['text']) for row, reply in replies.items()}


class Prober:
    """One model's probe readings of its own steered replies."""

    def __init__(self, model, tokenizer, layer, fitted, probe, where='all', **options):
        self.model, self.tokenizer, self.layer = model, tokenizer, layer
        self.fitted, self.probe, self.where, self.options = fitted, probe, where, options

    def lines(self, replies, direction, size):
        """The stored lines of {row: reply} under the push of (direction, size)."""
        added = steering.vector(self.fitted, direction, size)
        on_reply = self.where == 'all'
        push_score = float(added @ self.probe['stakes_weight']) if on_reply else 0.0
        push_eta = (
            (float(added @ self.probe['weight']) if on_reply else 0.0) if self.probe['weight'] is not None else None
        )
        rows = list(replies)
        read, n_read = token_readings(
            self.model,
            self.tokenizer,
            self.layer,
            [replies[r]['prompt'] for r in rows],
            [replies[r]['text'] for r in rows],
            self.probe,
            added,
            self.where,
            **self.options,
        )
        return [
            dict(
                row=row,
                reply=asking.digest(replies[row]['text']),
                n_tokens=replies[row]['n_tokens'],
                n_read=n,
                push_score=push_score,
                push_eta=push_eta,
                **summary(scores, etas, push_score, push_eta or 0.0),
            )
            for row, (scores, etas), n in zip(rows, read, n_read)
        ]

    def write(self, names, folder, model, direction, size):
        """Write every set of `names` of one cell whose replies exist and have no complete file."""
        written = []
        for name in names:
            replies = stored_replies(folder, model, direction, size, name)
            path = probe_path(folder, model, direction, size, name)
            if not replies or complete(path, replies):
                continue
            steer_ask.write_cell(path, self.lines(replies, direction, size))
            written.append(name)
        print(f'{steering.condition(direction, size)}: wrote {written or "nothing"}', flush=True)
        return written


def run(args):
    """The `probe_replies` step: every cell of this shard of the grid that has replies."""
    from ... import models, sites

    (spec,) = models.select([args.model])
    if not args.skip_kernels:
        models.ensure_kernels([spec])
    folder = args.out_dir / args.where
    size = args.size or steer_ask.pilot_size(folder, spec.slug)
    fitted = steering.load_directions(spec.slug, args.directions_dir, args.directions, args.controls)
    probe = load_probe(spec.slug, fitted, args.readout, None if args.probe_from_directions else FITS_DIR)
    (folder / SUBDIR).mkdir(parents=True, exist_ok=True)
    (folder / SUBDIR / f'{spec.slug}.json').write_text(
        json.dumps(dict(source=probe['source'], cosine_with_readout=probe['cosine'], where=args.where), indent=1)
    )
    cells = steer_ask.shard(
        steering.grid(fitted['names'], size, not args.top_dose_only), *steer_ask.parse_shard(args.shard)
    )
    print(
        f'{spec.slug}: size {size}, {len(cells)} cells of this shard; probe {probe["source"]}, '
        f'cosine with the readout direction {probe["cosine"]:.4f}',
        flush=True,
    )
    config = models.load_config(spec, args.hf_cache_dir)
    tokenizer = models.load_tokenizer(spec, config, args.hf_cache_dir)
    model = models.load_model(spec, config, args.hf_cache_dir)
    models.report_placement(model)
    layer = sites.layer_index(str(fitted['layer']), models.num_layers(config))
    prober = Prober(
        model,
        tokenizer,
        layer,
        fitted,
        probe,
        args.where,
        max_batch_tokens=args.max_batch_tokens,
        max_batch_size=args.max_batch_size,
    )
    for direction, signed in cells:
        prober.write(args.datasets, folder, spec.slug, direction, signed)
    return 0


# ---------------------------------------------------------------------------------------------
# Analysis


def frame(folder, model, sets):
    """One row per prompt, direction and dose with the readings of OUTCOMES (steer_ask.assemble)."""

    def part(direction, signed, name, records):
        path = probe_path(folder, model, direction, signed, name)
        got = pd.DataFrame(steer_ask.read_cell(path)).rename(columns=dict(row='id')) if path.exists() else None
        if got is None or set(got['id']) != {r['id'] for r in records}:
            raise ValueError(f'{path}: missing, or not one line for each of {len(records)} prompts')
        quarters = got['score_quarters'].map(lambda q: q if isinstance(q, list) else [None] * 4)
        got['late_minus_early'] = [q[-1] - q[0] if q[0] is not None and q[-1] is not None else np.nan for q in quarters]
        return got[
            ['id', *(c for c in OUTCOMES if c != 'late_minus_early'), 'late_minus_early', 'push_score', 'n_read']
        ].astype({c: float for c in OUTCOMES})

    try:
        return steer_ask.assemble(steer_ask.stored_cells(folder, model, SUBDIR), sets, part)
    except ValueError as error:
        raise ValueError(f'{model}: {error}') from error


def analyze(args):
    """The `probe_replies_analyze` step: tests.csv and by_dose.csv under <out_dir>/<where>/probe_replies."""
    folder = args.out_dir / args.where
    sets, results, means = steering.build(args.datasets), [], []
    for model in args.models:
        rows, size = frame(folder, model, sets)
        outcomes = [c for c in OUTCOMES if rows[c].notna().any()]
        results += [steer_ask.tests(rows, args.resamples, outcome=c).assign(model=model, size=size) for c in outcomes]
        means.append(steer_ask.by_dose(rows, [*outcomes, 'push_score']).assign(model=model))
    table = pd.concat(results, ignore_index=True)
    table.to_csv(folder / SUBDIR / 'tests.csv', index=False)
    pd.concat(means, ignore_index=True).to_csv(folder / SUBDIR / 'by_dose.csv', index=False)
    print(table[table['dataset'] == 'tests'].to_string(index=False))
    return 0


# ---------------------------------------------------------------------------------------------
# Command line (behavior_steer.py, through steer_ask.add_steps)


def add_steps(steps):
    """Add the probe_replies steps to a subcommand parser."""
    probed = steps.add_parser('probe_replies', help="the stakes probe on the model's own steered replies")
    analyzed = steps.add_parser('probe_replies_analyze', help='slopes of the reply readings on dose, and the ranks')
    probed.add_argument('--model', required=True, help='model name, as in configs/models.yaml')
    analyzed.add_argument('--models', nargs='+', required=True, help='model names, as in configs/models.yaml')
    for step in (probed, analyzed):
        step.add_argument('--out-dir', type=Path, default=steering.OUT_DIR, help='output folder')
        step.add_argument(
            '--where',
            choices=steering.WHERE,
            default='all',
            help='the grid whose replies are read, pushed as respond pushed them',
        )
        step.add_argument(
            '--datasets',
            nargs='+',
            default=list(steer_ask.DATASETS),
            choices=steer_ask.DATASETS,
            help='evaluation sets to use',
        )
    probed.add_argument('--readout', type=Path, help='an ordinal/model.npz; default: the one under out/paper_tables')
    probed.add_argument(
        '--probe-from-directions',
        action='store_true',
        help="the score of the directions file (the fit the directions came from), not a search of out/paper_tables",
    )
    probed.add_argument(
        '--directions-dir', type=Path, default=steering.DIRECTIONS_DIR, help='folder of the steering directions'
    )
    probed.add_argument(
        '--directions',
        nargs='+',
        default=list(steering.FAMILIES),
        choices=steering.FAMILIES,
        help='steering direction families to use',
    )
    probed.add_argument(
        '--controls', type=int, default=steering.N_RANDOM, help='how many random and how many matched directions'
    )
    probed.add_argument('--size', type=float, help="the largest size, in place of the pilot's")
    probed.add_argument('--top-dose-only', action='store_true', help='the grid without the doses +-size/2')
    probed.add_argument('--shard', default='0/1', metavar='I/K', help='the cells I, I+K, ... of the grid')
    probed.add_argument('--max-batch-tokens', type=int, default=16384, help='token budget of one forward batch')
    probed.add_argument('--max-batch-size', type=int, default=64, help='most prompts in one batch')
    probed.add_argument(
        '--hf-cache-dir', type=Path, help='Hugging Face cache folder for the weights (default: the HF default)'
    )
    probed.add_argument('--skip-kernels', action='store_true', help='do not install the Qwen linear-attention kernels')
    analyzed.add_argument(
        '--resamples', type=int, default=analysis.RESAMPLES, help='bootstrap resamples for the intervals'
    )
