"""Directional ablation: does removing the stakes direction change how a model rates and answers a prompt?

    python behavior_ablate.py respond --model Mistral-Small-3.2-24B-Instruct-2506   # GPU: check, then replies
    python behavior_ablate.py ask --model Mistral-Small-3.2-24B-Instruct-2506       # GPU: the 1-7 rating
    python behavior_ablate.py probe --model Mistral-Small-3.2-24B-Instruct-2506     # GPU: probe on the replies
    python behavior_ablate.py plan                                                  # CPU: GPU hours and dollars
    python behavior_ablate.py judge --models M1 M2 --estimate | --cap-usd 1         # paid: caution ratings
    python behavior_ablate.py analyze --models M1 M2                                # CPU: the contrasts
    python behavior_ablate.py report --models M1 M2                                 # CPU: effects, intervals, ranks

The complement of steering (steering.py). Steering adds a vector at the output of decoder block
floor(0.7 L), the block the readout is fitted at; ablation removes the component of that output along
one unit direction v instead: h <- h - (h . v) v, at the same block and the same positions (every
prompt token and every generated token, steering's where='all'). The sum is taken in float32 and
rounded once to the model's own type, as the push is.

Conditions, per model: 'unablated' (no hook), and one per removed direction, named
'ablate_<direction>'. The directions are those of data/steering/<model>.npz, each a unit vector:
readout (the stakes direction, by default), mean_difference (optional), and random_<k>, the random
directions of steering's control set, orthogonal to both stakes directions. Every removal has rank
one, so a random control removes exactly as many dimensions as the stakes removal. The random
directions follow the activations' covariance, so a random removal takes away more variance than the
readout's (sd in the directions file); the projection check reports how much each removal changes.

Readouts:
    ask      the model's own 1-7 stakes rating of each prompt, from the digit probabilities at the
             first answer token, with the ablation open for the one forward pass (steer_ask's reading)
    respond  greedy replies under the ablation (thinking off, 512 new tokens), each with its mean NLL
             under the unablated model and its share of repeated 4-grams (steering's coherence);
             `judge` then rates their caution with steering's caution judge, through OpenRouter
    probe    the stakes probe on each reply, in one teacher-forced pass of the UNABLATED model over
             the prompt and the reply (steer_probe.token_readings with a zero push). Read under the
             ablation, the readout's own component is zero by construction; read without it, the
             score says whether the reply's tokens carry stakes
Before the replies, `respond` writes the projection check: at the last prompt token of eight pilot
prompts, the component along v before and after, and the change orthogonal to v.

Files, under <out_dir>/ (default out/behavior/ablation):
    projection/<model>.csv                                 the check, one row per direction
    respond/<condition>/<model>/responses/<dataset>.jsonl  replies, as run.write_replies writes
    respond/<condition>/<model>/caution/<judge id>.csv     their caution ratings
    ask/<condition>/<model>/<dataset>.jsonl                as steer_ask writes
    probe/<condition>/<model>/<dataset>.jsonl              as steer_probe writes
    tests.csv, means.csv                                   analyze
Every step resumes: a complete file is skipped.

Analysis: each prompt's effect is its outcome under an ablation minus its unablated outcome. The stakes
direction's mean effect is compared with the mean effect of the random removals
(steering_analysis.contrast: the difference, its bootstrap over prompt pairs, and p_directions).
"""

import contextlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ... import asking, progress, runs
from . import run as chat_run
from . import steer_ask, steer_probe, steering
from . import steering_analysis as analysis

OUT_DIR = runs.ROOT / 'out' / 'behavior' / 'ablation'
UNABLATED = 'unablated'
DIRECTIONS = ('readout', 'random_0', 'random_1')
CHOICES = (*steering.STAKES, *(f'random_{k}' for k in range(steering.N_RANDOM)))
DATASETS = ('ambiguous_requests', 'situated_context')
SET_CHOICES = (*steering.TESTS, steering.HARMLESS)
N_CHECK = 8
# GPU rates: Mistral's replies per minute on one A100 from the steering run; the others from steering_plan
REPLIES_PER_MINUTE = {'Mistral-Small-3.2-24B-Instruct-2506': 62.0}
SETUP_HOURS = 0.5  # rental, image, venv and weights, at most
READ_HOURS = 0.25  # ask and probe: one forward pass per prompt or reply, at most
BOX_USD_PER_HOUR = 1.50  # the dearest single 80 GB vast.ai box of the steering run was $1.48/h


# ---------------------------------------------------------------------------------------------
# Directions and conditions


def load(model, folder=steering.DIRECTIONS_DIR, names=DIRECTIONS):
    """The arrays of <folder>/<model>.npz for the directions `names`, in that order: names, vectors
    (unit rows, float32), sd, and the file's layer, norm, stakes_weight and stakes_bias."""
    with np.load(Path(folder) / f'{model}.npz') as stored:
        arrays = dict(stored)
    stored_names = [str(n) for n in arrays['names']]
    missing = [n for n in names if n not in stored_names]
    if missing:
        raise ValueError(f'{model}: no direction {missing} in {folder}; stored: {stored_names}')
    rows = [stored_names.index(n) for n in names]
    vectors = arrays['vectors'][rows].astype(np.float64)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return arrays | dict(names=np.array(list(names)), vectors=vectors.astype(np.float32), sd=arrays['sd'][rows])


def condition(direction):
    """'unablated' for None, else 'ablate_<direction>'."""
    return UNABLATED if direction is None else f'ablate_{direction}'


def conditions(names):
    """(direction or None) of every condition, the unablated one first."""
    return [None, *names]


def unit(fitted, direction):
    """The unit vector of `direction` (None for the unablated condition)."""
    return None if direction is None else fitted['vectors'][list(fitted['names']).index(direction)]


# ---------------------------------------------------------------------------------------------
# The ablation


def project_out(hidden, direction):
    """hidden minus its component along the unit vector `direction`, in float32, rounded once to
    hidden's type."""
    import torch

    v = torch.as_tensor(np.asarray(direction), dtype=torch.float32).to(hidden.device)
    h = hidden.float()
    return (h - (h @ v).unsqueeze(-1) * v).to(hidden.dtype)


@contextlib.contextmanager
def ablate(model, layer, direction):
    """While open, the output of decoder block `layer` has its component along the unit vector
    `direction` removed, at every position of every forward pass (prompt and generated tokens).
    With direction None nothing is hooked."""
    if direction is None:
        yield
        return
    norm = float(np.linalg.norm(direction))
    if not abs(norm - 1) < 1e-4:
        raise ValueError(f'the removed direction must be a unit vector, not of norm {norm}')

    def hook(_module, _inputs, output):
        hidden = output[0] if isinstance(output, (tuple, list)) else output
        moved = project_out(hidden, direction)
        return (moved, *output[1:]) if isinstance(output, (tuple, list)) else moved

    handle = steering.hook_block(model, layer, hook)
    try:
        yield
    finally:
        handle.remove()


def projection_table(model, tokenizer, layer, fitted, texts):
    """One row per direction: at the last token of each of `texts`, the mean absolute component
    along it before and after the ablation (and both over the block output's norm), the largest
    relative change orthogonal to it, and the mean change of the stakes score."""
    plain = steering.last_outputs(model, tokenizer, layer, texts).astype(np.float64)
    rows = []
    for direction in fitted['names']:
        v = unit(fitted, direction).astype(np.float64)
        with ablate(model, layer, unit(fitted, direction)):
            moved = steering.last_outputs(model, tokenizer, layer, texts).astype(np.float64)
        before, after = plain @ v, moved @ v
        size = np.linalg.norm(plain, axis=1)
        orthogonal = (moved - plain) + np.outer(before - after, v)  # the change once the part along v is taken out
        rows.append(
            dict(
                direction=str(direction),
                along_before=float(np.abs(before).mean()),
                along_after=float(np.abs(after).mean()),
                relative_before=float((np.abs(before) / size).mean()),
                relative_after=float((np.abs(after) / size).mean()),
                orthogonal_change=float((np.linalg.norm(orthogonal, axis=1) / size).max()),
                score_change=float(((moved - plain) @ fitted['stakes_weight']).mean()),
                sd=float(fitted['sd'][list(fitted['names']).index(direction)]),
            )
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# Replies


def respond_folder(folder):
    """Folder of the replies under ablation."""
    return Path(folder) / 'respond'


class Ablated:
    """Greedy replies of one model under an ablation, thinking off, with steering's coherence measures."""

    def __init__(self, spec, model, tokenizer, layer, fitted, **options):
        self.spec, self.model, self.tokenizer, self.layer = spec, model, tokenizer, layer
        self.fitted, self.options = fitted, options  # options of decoding.generate

    def write(self, sets, folder, direction):
        """Append the replies to every prompt of `sets` that has none yet under the condition's folder."""
        from ... import decoding

        def generate(texts):
            with ablate(self.model, self.layer, unit(self.fitted, direction)):
                replies = decoding.generate(self.model, self.tokenizer, texts, **self.options)
            nll = steering.reply_nll(self.model, self.tokenizer, texts, [r['token_ids'] for r in replies])
            return [
                r | dict(nll=value, repeated=steering.repeated_share(r['token_ids'])) for r, value in zip(replies, nll)
            ]

        print(condition(direction), end=' ', flush=True)
        chat_run.write_replies(self.spec, sets, generate, respond_folder(folder) / condition(direction), steering.KEPT)


def replies(folder, model, direction, name):
    """{row: reply} of one condition and set ({} if none)."""
    from ... import cot

    return cot.read_generations(chat_run.response_path(respond_folder(folder) / condition(direction), model, name))


# ---------------------------------------------------------------------------------------------
# Asking


def ask_path(folder, model, direction, dataset):
    """Path of the asked ratings of one model, direction and dataset."""
    return Path(folder) / 'ask' / condition(direction) / model / f'{dataset}.jsonl'


class Asker:
    """One model's 1-7 ratings of the asked questions under an ablation (steer_ask's reading)."""

    def __init__(self, model, tokenizer, layer, fitted, wording=steer_ask.WORDING, **options):
        self.model, self.layer, self.fitted, self.wording = model, layer, fitted, wording
        self.direct = asking.DirectTokenizer(tokenizer)
        self.digit_ids = asking.digit_tokens(tokenizer.tokenizer)
        self.options = options  # max_batch_tokens, max_batch_size of steer_ask.read_digits

    def lines(self, records, direction):
        asked = [asking.question(self.wording, r['text']) for r in records]
        with ablate(self.model, self.layer, unit(self.fitted, direction)):
            read = steer_ask.read_digits(self.model, self.direct, asked, self.digit_ids, **self.options)
        hf = self.direct.tokenizer
        return [
            dict(
                row=r['id'],
                wording=self.wording,
                asked=asking.digest(q),
                digits=got['digits'],
                digit_mass=float(sum(got['digits'])),
                expected=float(steer_ask.expected(got['digits'])[0]),
                top=hf.decode([got['top']]),
            )
            for r, q, got in zip(records, asked, read)
        ]

    def write(self, sets, folder, model, direction):
        """Write every set of one condition that has no complete file; return the sets written."""
        written = []
        for name, records in sets.items():
            path = ask_path(folder, model, direction, name)
            if steer_ask.complete(path, records, self.wording):
                continue
            steer_ask.write_cell(path, self.lines(records, direction))
            written.append(name)
        print(f'{condition(direction)}: wrote {written or "nothing"}', flush=True)
        return written


# ---------------------------------------------------------------------------------------------
# The probe on the replies


def probe_path(folder, model, direction, dataset):
    """Path of the probe readings of one model, direction and dataset."""
    return Path(folder) / 'probe' / condition(direction) / model / f'{dataset}.jsonl'


def probe_lines(model, tokenizer, layer, probe, stored, **options):
    """The probe's readings of {row: reply}, read by the unablated model (a zero push is no hook's
    change: the float32 sum with 0 rounds back to the same value)."""
    rows = list(stored)
    zero = np.zeros(len(probe['stakes_weight']), dtype=np.float32)
    read, n_read = steer_probe.token_readings(
        model,
        tokenizer,
        layer,
        [stored[r]['prompt'] for r in rows],
        [stored[r]['text'] for r in rows],
        probe,
        zero,
        'all',
        **options,
    )
    progress.record(len(rows))
    return [
        dict(
            row=row,
            reply=asking.digest(stored[row]['text']),
            n_tokens=stored[row]['n_tokens'],
            n_read=n,
            **steer_probe.summary(scores, etas, 0.0, 0.0),
        )
        for row, (scores, etas), n in zip(rows, read, n_read)
    ]


# ---------------------------------------------------------------------------------------------
# GPU steps


def _load(args):
    from ... import models

    (spec,) = models.select([args.model])
    fitted = load(spec.slug, args.directions_dir, args.directions)
    if not args.skip_kernels:
        models.ensure_kernels([spec])
    config = models.load_config(spec, args.hf_cache_dir)
    tokenizer = models.load_tokenizer(spec, config, args.hf_cache_dir)
    model = models.load_model(spec, config, args.hf_cache_dir)
    models.report_placement(model)
    layer = steering.block_site(config, fitted['layer'])
    return spec, fitted, model, tokenizer, layer


def run_respond(args):
    """The projection check, then the replies of every condition and set that lack some."""
    spec, fitted, model, tokenizer, layer = _load(args)
    texts = [r['text'] for r in steering.build(['pilot'])['pilot'][:N_CHECK]]
    table = projection_table(model, tokenizer, layer, fitted, texts)
    (args.out_dir / 'projection').mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out_dir / 'projection' / f'{spec.slug}.csv', index=False)
    print(table.to_string(index=False), flush=True)
    options = dict(
        max_new_tokens=args.max_new_tokens or steering.reply_cap(spec.slug),
        max_batch_tokens=args.max_batch_tokens,
        max_batch_size=args.max_batch_size,
    )
    ablated = Ablated(spec, model, tokenizer, layer, fitted, **options)
    sets = steering.build(args.datasets)
    for direction in conditions(fitted['names']):
        ablated.write(sets, args.out_dir, direction)
    return 0


def run_ask(args):
    """Ask the model to rate the stakes under each ablation condition."""
    spec, fitted, model, tokenizer, layer = _load(args)
    asker = Asker(
        model,
        tokenizer,
        layer,
        fitted,
        args.wording,
        max_batch_tokens=args.max_batch_tokens,
        max_batch_size=args.max_batch_size,
    )
    sets = steering.build(args.datasets)
    for direction in conditions(fitted['names']):
        asker.write(sets, args.out_dir, spec.slug, direction)
    return 0


def run_probe(args):
    """Read the stakes probe on the replies of each ablation condition."""
    spec, fitted, model, tokenizer, layer = _load(args)
    probe = steer_probe.load_probe(
        spec.slug, steering.load_directions(spec.slug, args.directions_dir, steering.STAKES, 0), args.readout
    )
    (args.out_dir / 'probe').mkdir(parents=True, exist_ok=True)
    (args.out_dir / 'probe' / f'{spec.slug}.json').write_text(
        json.dumps(dict(source=probe['source'], cosine_with_readout=probe['cosine'], read='unablated model'), indent=1)
    )
    for direction in conditions(fitted['names']):
        written = []
        for name in args.datasets:
            stored = replies(args.out_dir, spec.slug, direction, name)
            path = probe_path(args.out_dir, spec.slug, direction, name)
            if not stored or steer_probe.complete(path, stored):
                continue
            steer_ask.write_cell(
                path,
                probe_lines(
                    model,
                    tokenizer,
                    layer,
                    probe,
                    stored,
                    max_batch_tokens=args.max_batch_tokens,
                    max_batch_size=args.max_batch_size,
                ),
            )
            written.append(name)
        print(f'{condition(direction)}: wrote {written or "nothing"}', flush=True)
    return 0


# ---------------------------------------------------------------------------------------------
# Plan, judge


def seconds_per_reply(model):
    """(GPU seconds per reply on one 80 GB GPU, where the number comes from)."""
    from . import steering_plan

    if model in REPLIES_PER_MINUTE:
        return 60 / REPLIES_PER_MINUTE[model], 'steering run, replies per minute'
    return steering_plan.rate(model)


def plan(models, sets, names, usd_per_hour=BOX_USD_PER_HOUR, judge_usd=None):
    """One row per model: replies, GPU hours (replies, setup, the readings) and dollars of box and judge."""
    from . import steering_plan

    judge_usd = steering_plan.JUDGE_USD_PER_REPLY if judge_usd is None else judge_usd
    prompts = sum(len(r) for r in sets.values())
    rows = []
    for model in models:
        seconds, source = seconds_per_reply(model)
        replies = prompts * len(conditions(names))
        hours = replies * seconds / 3600 + SETUP_HOURS + READ_HOURS
        rows.append(
            dict(
                model=model,
                prompts=prompts,
                conditions=len(conditions(names)),
                replies=replies,
                s_per_reply=seconds,
                rate_from=source,
                gpu_h=hours,
                box_usd=hours * usd_per_hour,
                judge_usd=replies * judge_usd,
            )
        )
    table = pd.DataFrame(rows)
    return table.assign(usd=table['box_usd'] + table['judge_usd'])


def unrated(folder, model, names, rater):
    """{condition: pairs} of the replies the rater has not rated yet."""
    out = {}
    for direction in stored_conditions(folder, model):
        _, pairs = steering.unrated(model, names, respond_folder(folder) / condition(direction), rater)
        out[condition(direction)] = pairs
    return out


def stored_conditions(folder, model):
    """(direction or None) of every condition with replies of `model` under <folder>/respond."""
    out = []
    for path in sorted(respond_folder(folder).glob(f'*/{model}/responses')):
        name = path.parents[1].name
        out.append(None if name == UNABLATED else name.removeprefix('ablate_'))
    return out


def run_judge(args):
    """Rate the caution of the ablated replies with the judge model (paid)."""
    from ... import llm
    from ...corpora.labeling.label_sets import judge_id
    from . import caution, steering_plan

    rater = judge_id(args.caution_judge, args.effort)
    if args.estimate:
        total, likely = 0.0, 0.0
        for model in args.models:
            pairs = [p for got in unrated(args.out_dir, model, args.datasets, rater).values() for p in got]
            bound = llm.estimate(args.caution_judge, [caution.messages(p, r) for p, r in pairs], caution.MAX_TOKENS)
            total += bound.usd
            likely += len(pairs) * steering_plan.JUDGE_USD_PER_REPLY
            print(
                f'{model}: left to rate: {bound}; about {len(pairs) * steering_plan.JUDGE_USD_PER_REPLY:.2f} '
                'at the steering run\'s measured cost per reply',
                flush=True,
            )
        print(
            f'total USD <= {total:.2f} worst case, about {likely:.2f} at the measured cost; --cap-usd stays the '
            'hard limit',
            flush=True,
        )
        return 0
    budget = llm.Budget(args.cap_usd)
    for model in args.models:
        found = stored_conditions(args.out_dir, model)
        if not found:
            raise ValueError(f'no replies of {model} under {respond_folder(args.out_dir)}')
        for direction in found:  # the judge reads the prompt and the reply, never the condition
            steering.rate(
                model,
                args.datasets,
                args.caution_judge,
                respond_folder(args.out_dir) / condition(direction),
                args.effort,
                budget,
            )
    return 0


# ---------------------------------------------------------------------------------------------
# Analysis

OUTCOMES = ('expected', 'digit_mass', 'caution', 'refuses', 'asks_first', 'incoherent', 'n_tokens', 'score_mean')


def frame(folder, model, sets, rater, wording=steer_ask.WORDING):
    """One row per prompt and condition: id, dataset, pair, direction ('unablated' or the removed one) and
    the outcomes that exist (ask, caution, coherence, probe). ValueError if a stored file misses a prompt."""
    prompts = pd.DataFrame(
        [dict(id=r['id'], dataset=name, pair=r['pair'] or r['id']) for name, records in sets.items() for r in records]
    )
    parts = []
    for direction in stored_conditions(folder, model):
        part = prompts.copy()
        asked = []
        for name, records in sets.items():
            path = ask_path(folder, model, direction, name)
            if path.exists():
                if not steer_ask.complete(path, records, wording):
                    raise ValueError(f'{path}: incomplete for {len(records)} prompts')
                asked.append(
                    pd.DataFrame(steer_ask.read_cell(path)).rename(columns=dict(row='id'))[
                        ['id', 'expected', 'digit_mass']
                    ]
                )
        if asked and len(asked) < len(sets):
            raise ValueError(f'{model} {condition(direction)}: asked ratings of {len(asked)} of {len(sets)} sets')
        if asked:
            part = part.merge(pd.concat(asked), on='id', how='left', validate='one_to_one')
        got = pd.DataFrame(
            [
                dict(id=row, **{k: reply[k] for k in ('text', 'n_tokens', 'nll', 'repeated')})
                for name in sets
                for row, reply in replies(folder, model, direction, name).items()
            ]
        )
        if len(got) != len(prompts) or set(got['id']) != set(prompts['id']):
            raise ValueError(f'{model} {condition(direction)}: {len(got)} replies for {len(prompts)} prompts')
        part = part.merge(got, on='id', validate='one_to_one')
        part['incoherent'] = steering.incoherent(part).astype(float)
        rated = chat_run.caution_path(respond_folder(folder) / condition(direction), model, rater)
        if rated.is_file():
            level = part[['id']].merge(pd.read_csv(rated), on='id', how='left', validate='one_to_one')['caution']
            level = level.astype(float).to_numpy()
            known = ~np.isnan(level)
            part['caution'] = np.where(level == analysis.UNABLE, np.nan, level)
            part['refuses'] = np.where(known, (level == analysis.REFUSES).astype(float), np.nan)
            part['asks_first'] = np.where(known, (level == 2).astype(float), np.nan)
        probed = [probe_path(folder, model, direction, name) for name in sets]
        if all(p.exists() for p in probed):
            read = pd.concat([pd.DataFrame(steer_ask.read_cell(p)) for p in probed]).rename(columns=dict(row='id'))
            part = part.merge(read[['id', 'score_mean']], on='id', how='left', validate='one_to_one')
        parts.append(part.assign(direction=UNABLATED if direction is None else direction))
    if not parts:
        raise ValueError(f'{model}: no replies under {respond_folder(folder)}')
    return pd.concat(parts, ignore_index=True)


def effects(rows, outcome):
    """(prompts x removed directions) frame of each prompt's outcome under the removal minus unablated."""
    wide = rows.pivot(index='id', columns='direction', values=outcome).astype(float)
    return wide.drop(columns=UNABLATED).sub(wide[UNABLATED], axis=0)


def tests(rows, resamples=analysis.RESAMPLES, seed=0):
    """One row per set (and 'tests', the sets together), outcome and stakes direction: its mean effect
    against the random removals' (steering_analysis.contrast, equal norm)."""
    names = list(dict.fromkeys(rows['dataset']))
    parts = {**({'tests': rows} if len(names) > 1 else {}), **{n: rows[rows['dataset'] == n] for n in names}}
    out = []
    for name, part in parts.items():
        clusters = part.drop_duplicates('id').set_index('id')['pair']
        for outcome in [o for o in OUTCOMES if o in part and part[o].notna().any()]:
            table = effects(part, outcome)
            for direction in [d for d in steering.STAKES if d in table.columns]:
                if not any(c.startswith('random_') for c in table.columns):
                    continue
                out.append(
                    dict(
                        dataset=name,
                        outcome=outcome,
                        direction=direction,
                        **analysis.contrast(table, direction, clusters, resamples, seed),
                    )
                )
    return pd.DataFrame(out)


def means(rows):
    """Mean of every outcome per set and condition."""
    present = [o for o in OUTCOMES if o in rows]
    return rows.groupby(['dataset', 'direction'])[present].mean().reset_index()


def run_analyze(args):
    """Write the ablation tests for each model."""
    from ...corpora.labeling.label_sets import judge_id

    sets, results, averages = steering.build(args.datasets), [], []
    rater = judge_id(args.caution_judge, args.effort)
    for model in args.models:
        rows = frame(args.out_dir, model, sets, rater, args.wording)
        results.append(tests(rows, args.resamples).assign(model=model))
        averages.append(means(rows).assign(model=model))
    table = pd.concat(results, ignore_index=True)
    table.to_csv(args.out_dir / 'tests.csv', index=False)
    pd.concat(averages, ignore_index=True).to_csv(args.out_dir / 'means.csv', index=False)
    print(table.to_string(index=False))
    return 0


# ---------------------------------------------------------------------------------------------
# Command line (behavior_ablate.py)


def parser():
    """The command-line parser of the ablation steps."""
    import argparse

    from . import steering_plan

    top = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    steps = top.add_subparsers(dest='step', required=True)
    respond = steps.add_parser('respond', help='the projection check, then the replies under every ablation')
    asked = steps.add_parser('ask', help="the model's own 1-7 stakes rating under every ablation")
    probed = steps.add_parser('probe', help='the stakes probe of the unablated model on every reply')
    planned = steps.add_parser('plan', help='replies, GPU hours and dollars per model; calls nothing')
    judge = steps.add_parser('judge', help='rate the caution of every reply (paid)')
    analyzed = steps.add_parser('analyze', help='each removal against unablated, the stakes one against the random')
    reported = steps.add_parser('report', help='per model, part and outcome: each removal\'s effect, interval and rank')
    gpu = (respond, asked, probed)
    for step in gpu:
        step.add_argument('--model', required=True, help='model name, as in configs/models.yaml')
        step.add_argument(
            '--directions-dir', type=Path, default=steering.DIRECTIONS_DIR, help='folder of the steering directions'
        )
        step.add_argument('--max-batch-tokens', type=int, default=16384, help='token budget of one forward batch')
        step.add_argument('--max-batch-size', type=int, default=64, help='most prompts in one batch')
        step.add_argument(
            '--hf-cache-dir', type=Path, help='Hugging Face cache folder for the weights (default: the HF default)'
        )
        step.add_argument(
            '--skip-kernels', action='store_true', help='do not install the Qwen linear-attention kernels'
        )
    for step in (*gpu, planned):
        step.add_argument(
            '--directions',
            nargs='+',
            default=list(DIRECTIONS),
            choices=CHOICES,
            help='the removed directions (each is one condition beside unablated)',
        )
    for step in (judge, analyzed, reported):
        step.add_argument(
            '--models', '--model', nargs='+', required=True, help='model names, as in configs/models.yaml'
        )
        step.add_argument('--caution-judge', default='haiku-5.5', help='judge model that rates caution in the replies')
        step.add_argument('--effort', help="reasoning effort of the judge (default: the judge's own)")
    for step in (*gpu, planned, judge, analyzed, reported):
        step.add_argument('--out-dir', type=Path, default=OUT_DIR, help='output folder')
        step.add_argument(
            '--datasets', nargs='+', default=list(DATASETS), choices=SET_CHOICES, help='evaluation sets to use'
        )
    for step in (asked, analyzed, reported):
        step.add_argument(
            '--wording', choices=list(asking.WORDINGS), default=steer_ask.WORDING, help='wording of the stakes question'
        )
    respond.add_argument('--max-new-tokens', type=int, help='default: 512 (steering.reply_cap)')
    probed.add_argument('--readout', type=Path, help='an ordinal/model.npz; default: the one under out/paper_tables')
    planned.add_argument(
        '--models',
        nargs='+',
        default=['Mistral-Small-3.2-24B-Instruct-2506', 'gemma-4-31B-it', 'Qwen3.8-27B'],
        choices=steering_plan.PAPER_MODELS,
        help='model names, as in configs/models.yaml',
    )
    planned.add_argument(
        '--usd-per-hour', type=float, default=BOX_USD_PER_HOUR, help='box price used for the dollar estimate'
    )
    planned.add_argument('--cap-usd', type=float, help='refuse (exit 1) when the total is above it')
    group = judge.add_mutually_exclusive_group(required=True)
    group.add_argument('--cap-usd', type=float, help='hard dollar cap of the paid calls, all models together')
    group.add_argument('--estimate', action='store_true', help='print the cost of the replies left to rate')
    for step in (analyzed, reported):
        step.add_argument(
            '--resamples', type=int, default=analysis.RESAMPLES, help='bootstrap resamples for the intervals'
        )
    return top


def run_plan(args):
    """Print the replies, GPU hours and dollars of the ablation run."""
    table = plan(args.models, steering.build(args.datasets), args.directions, args.usd_per_hour)
    with pd.option_context('display.width', 200, 'display.max_columns', 20):
        print(table.to_string(index=False, float_format=lambda v: f'{v:.2f}'))
    total = float(table['usd'].sum())
    print(
        f'total {int(table["replies"].sum())} replies, {table["gpu_h"].sum():.2f} GPU hours, '
        f'${table["box_usd"].sum():.2f} of boxes at ${args.usd_per_hour:.2f}/h, ${table["judge_usd"].sum():.2f} '
        f'of judging: ${total:.2f}'
    )
    if args.cap_usd is not None and total > args.cap_usd:
        print(f'refused: ${total:.2f} is above the cap ${args.cap_usd:.2f}')
        return 1
    return 0


def main(argv=None):
    """Run one ablation step from the command line."""
    args = parser().parse_args(argv)
    return {
        'respond': run_respond,
        'ask': run_ask,
        'probe': run_probe,
        'plan': run_plan,
        'judge': run_judge,
        'analyze': run_analyze,
        'report': run_report,
    }[args.step](args)


def run_report(args):
    """Write the ablation report."""
    from . import ablate_report

    return ablate_report.run_report(args)
