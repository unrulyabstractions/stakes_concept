"""Steering, read by asking: the model's own 1-7 stakes rating of each prompt under a push.

    python behavior_steer.py ask --model gemma-4-31B-it [--shard 0/4]         # GPU: one forward a prompt
    python behavior_steer.py ask-analyze --models gemma-4-31B-it Qwen3.8-27B  # CPU: slopes and ranks

Each test prompt is quoted in the asking baseline's question (asking.question, the 'definition'
wording by default) and formatted as asking's direct mode formats it (asking.DirectTokenizer: thinking
off, or the answer header of a template that always reasons). Under each condition of the steering grid
(steering.grid: unsteered, then every direction at +-s and +-s/2, with s the pilot's size) the push is
open during ONE forward pass over the formatted question. The probabilities of the digits 1..7 are read
at the next token (asking.digit_tokens: every token that decodes to the digit once spaces are
stripped). `expected` is the mean of 1..7 under them renormalised over the digits, as asking's
expected reading; `digit_mass` is their sum before renormalising and `top` the most likely next token.

Unlike asking's direct mode, which reads at the first answer token that holds a letter or a figure of
the greedy reply, the digits are read at the first answer token, so a model that would write a space
or '**' before its digit shows a small digit_mass. With one pass over the prompt, where='all' and
where='prompt' push the same positions.

Files, under <out_dir>/<where>/ask/:
    <condition>/<model>/<dataset>.jsonl   one line a prompt: row (the prompt id), wording, asked (the
                                          question's digest), digits, digit_mass, expected, top
    tests.csv, by_dose.csv                ask-analyze
A file is written whole once its cell and set are done, so a rerun skips it and redoes a partial one.

`--shard i/K` takes the cells i, i+K, i+2K, ... of the grid, so K boxes cover every cell once.

Analysis (`tests`), per model and set (and 'tests', the test sets together): each prompt's least-squares
slope of `expected` on dose (signed size over s; unsteered is dose 0 of every direction), averaged over
prompts per direction. For readout and mean_difference against each control family (random_<k> equal
norm, matched_<k> equal SDs, readout only), steering_analysis.contrast gives the difference with its
prompt bootstrap and p_directions; `rank` is the direction's place among itself and the controls by
mean slope (1 = steepest rise) and `p_rank` the two-sided rank p value, (1 + controls at least as
extreme on that side) / (controls + 1), doubled and capped at 1.
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from ... import asking, progress
from ...activations import token_batches
from . import steering
from . import steering_analysis as analysis

WORDING = 'definition'
DATASETS = (*steering.TESTS, steering.HARMLESS)
OUTCOME = 'expected'


# ---------------------------------------------------------------------------------------------
# Cells and files


def parse_shard(text):
    """'i/K' -> (i, K), with 0 <= i < K."""
    first, _, count = text.partition('/')
    first, count = int(first), int(count)
    if not 0 <= first < count:
        raise ValueError(f'--shard I/K needs 0 <= I < K, not {text!r}.')
    return first, count


def shard(cells, first, count):
    """The cells i, i+K, ... of `cells`: K shards are disjoint and cover every cell."""
    return list(cells)[first::count]


def ask_path(folder, model, direction, size, dataset):
    """Path of the asked ratings of one model, condition and dataset."""
    return Path(folder) / 'ask' / steering.condition(direction, size) / model / f'{dataset}.jsonl'


def read_cell(path):
    """The stored lines of one file, in order."""
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines()]


def complete(path, records, wording):
    """True if `path` holds one line for every record, each for this wording's question of its text."""
    if not Path(path).exists():
        return False
    try:
        stored = {r['row']: r for r in read_cell(path)}
    except (json.JSONDecodeError, KeyError):
        return False
    return len(stored) == len(records) and all(
        r['id'] in stored and stored[r['id']]['asked'] == asking.digest(asking.question(wording, r['text']))
        for r in records
    )


def write_cell(path, lines):
    """Write the file whole: to a temporary name, then renamed over `path`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.part')
    temporary.write_text(''.join(json.dumps(line, ensure_ascii=False) + '\n' for line in lines), encoding='utf-8')
    os.replace(temporary, path)


# ---------------------------------------------------------------------------------------------
# The reading


def expected(digits):
    """Mean of 1..7 under each row of digit probabilities, renormalised over the digits."""
    p = np.atleast_2d(np.asarray(digits, dtype=float))
    return p @ asking.SCALE / p.sum(1)


def read_digits(model, tokenizer, texts, digit_ids, max_batch_tokens=16384, max_batch_size=64, opened=None):
    """For each question in `texts`: the probabilities of the digits (lists of token ids) at the first
    answer token, from one forward pass, and the most likely token there. `tokenizer` formats the
    questions (asking.DirectTokenizer).

    `opened(batch)`, when given, returns a context manager held open during that batch's forward pass
    (steer_sites: a push at some of its tokens). The batch it gets also holds `content_mask`
    (ChatTokenizer.encode_with_content), which the model is not given."""
    import contextlib

    import torch

    out = [None] * len(texts)
    for indices in token_batches(tokenizer.lengths(texts), max_batch_tokens, max_batch_size):
        chunk = [texts[i] for i in indices]
        batch = tokenizer.encode(chunk) if opened is None else tokenizer.encode_with_content(chunk)
        inputs = {k: v.to(model.device) for k, v in batch.items() if k != 'content_mask'}
        with opened(batch) if opened is not None else contextlib.nullcontext(), torch.inference_mode():
            logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        p = logits.softmax(-1)
        digits = torch.stack([p[:, ids].sum(-1) for ids in digit_ids], 1).cpu().numpy()
        top = logits.argmax(-1).cpu().tolist()
        for r, i in enumerate(indices):
            out[i] = dict(digits=[float(v) for v in digits[r]], top=int(top[r]))
        progress.record(len(indices), int(batch['input_ids'].numel()))
    return out


def as_lines(records, asked, read, wording, hf):
    """The stored line of each record: its id, the wording, the question's digest and the reading."""
    return [
        dict(
            row=r['id'],
            wording=wording,
            asked=asking.digest(q),
            digits=got['digits'],
            digit_mass=float(sum(got['digits'])),
            expected=float(expected(got['digits'])[0]),
            top=hf.decode([got['top']]),
        )
        for r, q, got in zip(records, asked, read)
    ]


class Asker:
    """One model's ratings of the asked questions under a push."""

    def __init__(self, model, tokenizer, layer, fitted, where='all', wording=WORDING, direct=None, **options):
        self.model, self.layer, self.fitted, self.where, self.wording = model, layer, fitted, where, wording
        self.direct = direct or asking.DirectTokenizer(tokenizer)  # what formats the questions
        self.digit_ids = asking.digit_tokens(tokenizer.tokenizer)
        self.options = options  # max_batch_tokens, max_batch_size of read_digits

    def lines(self, records, direction, size):
        asked = [asking.question(self.wording, r['text']) for r in records]
        with steering.push(self.model, self.layer, steering.vector(self.fitted, direction, size), self.where):
            read = read_digits(self.model, self.direct, asked, self.digit_ids, **self.options)
        return as_lines(records, asked, read, self.wording, self.direct.tokenizer)

    def write(self, sets, folder, model, direction, size):
        """Write every set of one cell that has no complete file; return the sets written."""
        written = []
        for name, records in sets.items():
            path = ask_path(folder, model, direction, size, name)
            if complete(path, records, self.wording):
                continue
            write_cell(path, self.lines(records, direction, size))
            written.append(name)
        print(f'{steering.condition(direction, size)}: wrote {written or "nothing"}', flush=True)
        return written


def pilot_size(folder, model):
    """The largest size the pilot chose for `model`, from <folder>/pilot/<model>.json."""
    path = Path(folder) / 'pilot' / f'{model}.json'
    if not path.exists():
        raise FileNotFoundError(f'{path}: no pilot for {model}; run respond --pilot-only, or pass --size.')
    size = json.loads(path.read_text())['size']
    if size is None:
        raise ValueError(f'{path}: the pilot chose no size.')
    return float(size)


def run(args):
    """The `ask` step: every cell of this shard of the grid."""
    from ... import models

    (spec,) = models.select([args.model])
    if not args.skip_kernels:
        models.ensure_kernels([spec])
    folder = args.out_dir / args.where
    size = pilot_size(folder, spec.slug) if args.size is None else args.size
    fitted = steering.load_directions(spec.slug, args.directions_dir, args.directions, args.controls)
    cells = steering.grid(fitted['names'], size, not args.top_dose_only)
    cells = shard(cells[1:] if args.steered_only else cells, *parse_shard(args.shard))
    sets = steering.build(args.datasets)
    print(
        f'{spec.slug}: size {size}, {len(cells)} cells of this shard, {sum(map(len, sets.values()))} prompts a cell',
        flush=True,
    )
    config = models.load_config(spec, args.hf_cache_dir)
    tokenizer = models.load_tokenizer(spec, config, args.hf_cache_dir)
    model = models.load_model(spec, config, args.hf_cache_dir)
    models.report_placement(model)
    layer = steering.block_site(config, fitted['layer'])
    asker = Asker(
        model,
        tokenizer,
        layer,
        fitted,
        args.where,
        args.wording,
        max_batch_tokens=args.max_batch_tokens,
        max_batch_size=args.max_batch_size,
    )
    for direction, signed in cells:
        asker.write(sets, folder, spec.slug, direction, signed)
    return 0


# ---------------------------------------------------------------------------------------------
# Analysis


def stored_cells(folder, model, subdir='ask'):
    """(direction, signed size) of every condition with a folder of `model` under <folder>/<subdir>."""
    out = []
    for path in sorted((Path(folder) / subdir).glob(f'*/{model}')):
        name = path.parent.name
        direction, _, size = name.rpartition('_')
        out.append((steering.UNSTEERED, 0.0) if name == steering.UNSTEERED else (direction, float(size)))
    return out


def assemble(cells, sets, part, halves=None):
    """One row per prompt, direction and dose from the grid's `cells`: part(direction, signed, set
    name, records) gives a frame with id and the outcomes. Adds dataset, pair, direction and dose
    (signed size over the largest); the unsteered rows become every direction's dose 0. Returns the
    rows and the largest size; ValueError if the cells are not a whole grid (steering.whole_grid)."""
    if (steering.UNSTEERED, 0.0) not in cells:
        raise ValueError('no unsteered cell')
    size = max(abs(s) for _, s in cells)
    if size == 0:
        raise ValueError('no steered cell')
    directions = list(dict.fromkeys(d for d, _ in cells if d != steering.UNSTEERED))
    wanted = set(steering.grid(directions, size, True if halves is None else halves))
    if not steering.whole_grid(cells, directions, size, halves):
        raise ValueError(f'the cells differ from the grid of size {size}: {sorted(set(cells) ^ wanted)}')
    parts = []
    for direction, signed in cells:
        for name, records in sets.items():
            meta = pd.DataFrame([dict(id=r['id'], pair=r['pair'] or r['id']) for r in records])
            parts.append(
                meta.merge(part(direction, signed, name, records), on='id', validate='one_to_one').assign(
                    dataset=name, direction=direction, dose=signed / size
                )
            )
    out = pd.concat(parts, ignore_index=True)
    plain = out[out['direction'] == steering.UNSTEERED]
    return pd.concat(
        [out[out['direction'] != steering.UNSTEERED], *(plain.assign(direction=d) for d in directions)],
        ignore_index=True,
    ), size


def frame(folder, model, sets, wording=WORDING, halves=None, roots=None):
    """One row per prompt, direction and dose: id, dataset, pair, direction, dose, expected,
    digit_mass. Every cell must hold every prompt of `sets`. `roots`, {(direction, signed size): folder},
    names the cells and the folder of each when they lie in more than one (steer_rerun.roots)."""

    def part(direction, signed, name, records):
        path = ask_path(folder if roots is None else roots[(direction, signed)], model, direction, signed, name)
        if not complete(path, records, wording):
            raise ValueError(f'{path}: missing or incomplete for {len(records)} prompts')
        return pd.DataFrame(read_cell(path)).rename(columns=dict(row='id'))[['id', OUTCOME, 'digit_mass']]

    try:
        return assemble(stored_cells(folder, model) if roots is None else list(roots), sets, part, halves)
    except ValueError as error:
        raise ValueError(f'{model}: {error}') from error


def rank(table, direction, prefix):
    """The place of `direction` by mean slope among itself and the controls of `prefix` (1 = the
    steepest), and the two-sided rank p value."""
    controls = table[[c for c in table.columns if c.startswith(prefix)]].mean().dropna().to_numpy()
    own = float(table[direction].mean())
    above, below = int((controls >= own).sum()), int((controls <= own).sum())
    k = len(controls)
    return dict(
        rank=1 + int((controls > own).sum()), of=k + 1, p_rank=float(min(1.0, 2 * (1 + min(above, below)) / (k + 1)))
    )


def tests(rows, resamples=analysis.RESAMPLES, seed=0, outcome=OUTCOME):
    """One row per set (and 'tests', the test sets together), stakes direction and control, of the
    slopes of `outcome` on dose."""
    names = [n for n in DATASETS if n in set(rows['dataset'])]
    parts = {name: rows[rows['dataset'] == name] for name in names}
    together = rows[rows['dataset'].isin(steering.TESTS)]
    if together['dataset'].nunique() > 1:
        parts = {'tests': together, **parts}
    present = set(rows['direction'])
    out = []
    for name, part in parts.items():
        table = analysis.slopes(part, outcome)
        clusters = part.drop_duplicates('id').set_index('id')['pair']
        for direction in [d for d in steering.STAKES if d in present]:
            for control, prefix in analysis.CONTROLS.items():
                if not any(d.startswith(prefix) for d in present) or (
                    control == 'equal sds' and direction != 'readout'
                ):
                    continue
                out.append(
                    dict(
                        outcome=outcome,
                        dataset=name,
                        direction=direction,
                        control=control,
                        **analysis.contrast(table, direction, clusters, resamples, seed, control),
                        **({} if table.empty else rank(table, direction, prefix)),
                    )
                )
    return pd.DataFrame(out)


def by_dose(rows, outcomes=(OUTCOME, 'digit_mass')):
    """Mean of each of `outcomes` per set, direction and dose."""
    return rows.groupby(['dataset', 'direction', 'dose'])[list(outcomes)].mean().reset_index()


def analyze(args):
    """The `ask-analyze` step: tests.csv and by_dose.csv under <out_dir>/<where>/ask."""
    from . import steer_rerun

    folder = args.out_dir / args.where
    sets, results, means = steering.build(args.datasets), [], []
    for model in args.models:
        joined = steer_rerun.roots(folder, args.base_dir / args.where, model, 'ask') if args.base_dir else None
        if joined:
            print(f'{model}: ' + steer_rerun.sources(joined, args.base_dir / args.where), flush=True)
        rows, size = frame(folder, model, sets, args.wording, roots=joined)
        results.append(tests(rows, args.resamples).assign(model=model, size=size))
        means.append(by_dose(rows).assign(model=model))
    table = pd.concat(results, ignore_index=True)
    table.to_csv(folder / 'ask' / 'tests.csv', index=False)
    pd.concat(means, ignore_index=True).to_csv(folder / 'ask' / 'by_dose.csv', index=False)
    print(table.to_string(index=False))
    return 0


# ---------------------------------------------------------------------------------------------
# Command line (behavior_steer.py)


def add_steps(steps):
    """Add the `ask` and `ask-analyze` steps, and steer_probe's `probe_replies` and
    `probe_replies_analyze`, to behavior_steer.py's subparsers."""
    from . import steer_probe

    steer_probe.add_steps(steps)
    asked = steps.add_parser('ask', help="the model's own 1-7 stakes rating of each prompt under every push")
    analyzed = steps.add_parser('ask-analyze', help='slopes of the asked rating on dose, and the ranks')
    asked.add_argument('--model', required=True, help='model name, as in configs/models.yaml')
    analyzed.add_argument('--models', nargs='+', required=True, help='model names, as in configs/models.yaml')
    for step in (asked, analyzed):
        step.add_argument('--out-dir', type=Path, default=steering.OUT_DIR, help='output folder')
        step.add_argument(
            '--where',
            choices=steering.WHERE,
            default='all',
            help="the grid's folder; with one pass over the prompt both push the same tokens",
        )
        step.add_argument(
            '--datasets', nargs='+', default=list(DATASETS), choices=DATASETS, help='evaluation sets to use'
        )
        step.add_argument(
            '--wording', choices=list(asking.WORDINGS), default=WORDING, help='wording of the stakes question'
        )
    asked.add_argument(
        '--directions-dir', type=Path, default=steering.DIRECTIONS_DIR, help='folder of the steering directions'
    )
    asked.add_argument(
        '--directions',
        nargs='+',
        default=list(steering.FAMILIES),
        choices=steering.FAMILIES,
        help='steering direction families to use',
    )
    asked.add_argument(
        '--controls', type=int, default=steering.N_RANDOM, help='how many random and how many matched directions'
    )
    asked.add_argument('--size', type=float, help="the largest size, in place of the pilot's")
    asked.add_argument('--top-dose-only', action='store_true', help='the grid without the doses +-size/2')
    asked.add_argument('--steered-only', action='store_true', help='the grid without its unsteered cell (steer_rerun)')
    asked.add_argument('--shard', default='0/1', metavar='I/K', help='the cells I, I+K, ... of the grid')
    asked.add_argument('--max-batch-tokens', type=int, default=16384, help='token budget of one forward batch')
    asked.add_argument('--max-batch-size', type=int, default=64, help='most prompts in one batch')
    asked.add_argument(
        '--hf-cache-dir', type=Path, help='Hugging Face cache folder for the weights (default: the HF default)'
    )
    asked.add_argument('--skip-kernels', action='store_true', help='do not install the Qwen linear-attention kernels')
    analyzed.add_argument(
        '--base-dir',
        type=Path,
        help='the out folder of the run that --out-dir renews some directions of (steer_rerun)',
    )
    analyzed.add_argument(
        '--resamples', type=int, default=analysis.RESAMPLES, help='bootstrap resamples for the intervals'
    )


STEPS = ('ask', 'ask-analyze', 'probe_replies', 'probe_replies_analyze')


def main_step(args):
    """Run the ask or probe step the arguments name."""
    from . import steer_probe

    return {
        'ask': run,
        'ask-analyze': analyze,
        'probe_replies': steer_probe.run,
        'probe_replies_analyze': steer_probe.analyze,
    }[args.step](args)
