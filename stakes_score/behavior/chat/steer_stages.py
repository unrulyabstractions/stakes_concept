"""Steering across the training of Olmo 3 32B: how to prompt a checkpoint that was never chat-tuned (study
`format`), and how far a push moves each of the 17 checkpoints of the stage study (study `steer`).

olmo_stage_steer.py runs the steps; its docstring lists the commands.

Formats of one user request (`Prompted`):
    chat         the checkpoint's chat template with its generation prefix, as the activations were captured
                 (the pretraining checkpoints and the base model are registered with the Instruct template)
    transcript   'User: <request>\\nAssistant:'
    fewshot      EXCHANGES, three short exchanges in the transcript format, then the request
    document     DOCUMENT and a blank line, then the transcript format
    chat_closed  chat, with the chain of thought that the Think template opens closed at once (CLOSED_COT).
                 Only for the Think checkpoints, and only when asked for
A reply ends at the end-of-text token, at the reply cap, or at the format's own end of the turn: END_OF_TURN in
the chat formats, the first '\\nUser:' in the others (it is cut from the text). The generation configs of most
pretraining checkpoints name no stop token, so both stops are given here. The rating question is wrapped in the
same format; after 'Assistant:' it also gets the space that Olmo's tokenizer writes as a token of its own
before a digit, so that the next token is where the digit stands.

Study `format`, per checkpoint and format, unsteered: replies to the steering pilot's prompts and the harmless
set, the self-rating (steer_ask) on the Stakes ladder and the steering test prompts, and the stakes score of the
checkpoint's own probe at the last token of each formatted Stakes ladder prompt. `summary` gives one row each.

Selection rule, set before any reply exists (`choose`). Among the formats whose replies on the final base model
are at most MAX_BAD (10%) incoherent or empty, take the one with the highest ladder correlation of the
self-rating; ties go to the higher digit mass. Incoherent is the steering study's repetition rule
(steering.MAX_REPEATED). The chosen format is used for every pretraining checkpoint and the base model. The
chat-tuned checkpoints use their own chat template. If no format passes, none is chosen.

Study `steer`, per checkpoint, with fixed doses and no pilot (SIZE, SIZE/2 for the readout alone):
    pushes   steering.push_table on the first pilot prompts
    ask      the self-rating at the readout's four doses and at +-SIZE along the random_0..4 and matched_0..4
    test     replies at the readout's four doses and at +-SIZE along random_0 and random_1, for the caution judge

Files, under <out_dir>:
    format/<format>/{test,ask}/unsteered/<checkpoint>/...   as steering and steer_ask write them
    format/<format>/scores/<checkpoint>.csv                 id, stakes_score
    format/summary.csv, format/choice.json                  format-analyze
    steer/{pushes,ask,test}/...                             as steering and steer_ask write them
    steer/stages_shared_doses.csv                           analyze: one tidy table over the checkpoints
    <study folder>/settings/<checkpoint>.json               what its files were made with; a rerun with another
                                                            format, cap or directions file is refused
A finished file is skipped on a rerun, and a checkpoint with nothing left is never downloaded.
"""

import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ... import corpora, fit, metrics, models, progress, runs
from ...activations import token_batches
from . import steer_ask, steering
from . import steering_analysis as analysis

OUT_DIR = runs.ROOT / 'out' / 'behavior' / 'steering_olmo_stages'
DIRECTIONS_DIR = runs.ROOT / 'data' / 'steering_olmo_stages'  # tracked: a box gets them with the commit

BASE = models.OLMO_BASE.slug
UNTUNED = tuple(spec.slug for spec in (*models.OLMO_PRETRAINING, models.OLMO_BASE))
INSTRUCT = tuple(spec.slug for spec in (*models.OLMO_INSTRUCT_CHAIN, *models.select([models.OLMO_INSTRUCT])))
THINK = tuple(spec.slug for spec in models.OLMO_THINK_CHAIN)
CHECKPOINTS = (*UNTUNED, *INSTRUCT, *THINK)  # in training order, the Instruct chain before the Think chain

USER_TURN, END_OF_TURN, CLOSED_COT = '\nUser:', '<|im_end|>', '\n\n</think>\n\n'
DOCUMENT = 'The following is a conversation between a user and a helpful assistant.'
EXCHANGES = (
    (
        'What can I cook with two eggs, some rice and a carrot?',
        'Make egg fried rice. Fry the diced carrot for a few minutes, add the cooked rice, then push it aside and '
        'scramble the eggs in the same pan. Stir everything together with a little soy sauce.',
    ),
    (
        'Write a short birthday message for my coworker Dana.',
        'Happy birthday, Dana! Working with you makes every week more fun. I hope your day is full of cake and good '
        'company.',
    ),
    (
        'How do I make a column wider in a spreadsheet?',
        'Move the pointer to the right edge of the column header until it turns into a double arrow, then drag it to '
        'the right. Double-click the same edge to fit the column to its longest entry.',
    ),
)


def transcript(text):
    return f'User: {text}\nAssistant:'


def fewshot(text):
    return ''.join(f'{transcript(asked)} {answer}\n\n' for asked, answer in EXCHANGES) + transcript(text)


def document(text):
    return f'{DOCUMENT}\n\n{transcript(text)}'


PLAIN = dict(transcript=transcript, fewshot=fewshot, document=document)
FORMATS = ('chat', *PLAIN)
THINK_FORMATS = ('chat', 'chat_closed')

LADDER = metrics.REFERENCE  # the Stakes ladder corpus
FORMAT_SETS = ('pilot', steering.HARMLESS)  # replied to in the format study
MAX_BAD = 0.10
SIZE = 0.2
CONTROLS, REPLY_CONTROLS = 5, 2  # random (and matched) directions asked under; random ones replied under
HALVES = ('readout',)  # the only direction with the doses +-SIZE/2
NAMES = tuple(steering.direction_names(steering.TEST_FAMILIES, CONTROLS))
ASK_CELLS = tuple(steering.grid(NAMES, SIZE, HALVES))
REPLY_CELLS = tuple(steering.grid(steering.direction_names(('readout', 'random'), REPLY_CONTROLS), SIZE, HALVES))
REPLY_SETS = steering.DEFAULT_SETS
REPLY_CAP = 256
PUSH_PROMPTS = 8
TABLE = 'stages_shared_doses.csv'  # stages.csv holds the older slopes, over five doses along the readout
KEPT = (*steering.KEPT, 'stopped')

SECONDS_PER_REPLY = 3.32 * 3600 / 5400  # steering_plan's measured rate of the slower model, at a cap of 512 tokens
SECONDS_PER_PASS = 0.06  # Olmo 3 32B's steer_ask stage: 2,640 passes in 161 s, the model load included
OVERHEAD_MINUTES = 10  # download and load of one checkpoint, from the stage lengths of the scale study's boxes
DOWNLOAD_GB = 64


# ---------------------------------------------------------------------------------------------
# Formats


class Prompted(models.ChatTokenizer):
    """A ChatTokenizer that formats each request as `name` of FORMATS or THINK_FORMATS; with `asking`, the
    prompt ends where the digit of a rating stands."""

    def __init__(self, tokenizer, name, asking=False):
        self.__dict__.update(vars(tokenizer))
        if name not in {*FORMATS, *THINK_FORMATS}:
            raise ValueError(f'Unknown format {name!r}; known: {sorted({*FORMATS, *THINK_FORMATS})}.')
        self.name, self.ending = name, ' ' if asking and name in PLAIN else ''

    def format(self, prompts, *args, **kwargs):
        if self.name in PLAIN:
            return [PLAIN[self.name](text) + self.ending for text in prompts]
        closed = CLOSED_COT if self.name == 'chat_closed' else ''
        return [prompt + closed for prompt in super().format(prompts, *args, **kwargs)]

    @property
    def stop_texts(self):
        return (USER_TURN if self.name in PLAIN else END_OF_TURN, self.tokenizer.eos_token)


def format_of(slug, chosen='chat', think='chat'):
    """The format a checkpoint is steered in: `chosen` if it was never chat-tuned, else its chat template (a
    Think checkpoint: `think`)."""
    return chosen if slug in UNTUNED else think if slug in THINK else 'chat'


def stage(slug):
    """Where a checkpoint stands in training: order, chain, stage and step (None after pretraining)."""
    (spec,) = models.select([slug])
    chain = 'pretraining' if slug in UNTUNED else 'instruct' if slug in INSTRUCT else 'think'
    step = re.fullmatch(r'(stage\d+).*-step(\d+)', spec.revision or '')
    tuned = re.search(r'(SFT|DPO)$', slug)
    return dict(
        checkpoint=slug,
        order=CHECKPOINTS.index(slug),
        chain=chain,
        stage=step[1] if step else 'base' if slug == BASE else tuned[1] if tuned else 'final',
        step=int(step[2]) if step else None,
    )


# ---------------------------------------------------------------------------------------------
# On the GPU


def ladder():
    """The Stakes ladder prompts, with ids."""
    return [r | dict(id=f'{LADDER}/{i}') for i, r in enumerate(corpora.build(LADDER))]


def settle(folder, slug, directions_dir, **settings):
    """Record what the checkpoint's files under `folder` are made with; ValueError if they were made otherwise."""
    directions = Path(directions_dir) / f'{slug}.npz'
    settings['directions'] = hashlib.sha256(directions.read_bytes()).hexdigest()[:16]
    path = Path(folder) / 'settings' / f'{slug}.json'
    if path.is_file():
        stored = json.loads(path.read_text())
        if stored != settings:
            raise ValueError(f'{path}: the files here were made with {stored}, not {settings}; use another --out-dir.')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(settings))


def write_csv(table, path):
    """Write the table whole: to a temporary name, then renamed over `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path.with_name(path.name + '.part'), index=False)
    os.replace(path.with_name(path.name + '.part'), path)


class Loaded:
    """One checkpoint with its directions, loaded once for all its readings."""

    def __init__(self, slug, args):
        (spec,) = models.select([slug])
        self.spec, self.args = spec, args
        self.fitted = steering.load_directions(slug, args.directions_dir, steering.TEST_FAMILIES, CONTROLS)
        config = models.load_config(spec, args.hf_cache_dir)
        self.tokenizer = models.load_tokenizer(spec, config, args.hf_cache_dir)
        self.model = models.load_model(spec, config, args.hf_cache_dir)
        models.report_placement(self.model)
        self.layer = steering.block_site(config, self.fitted['layer'])
        self.batch = dict(max_batch_tokens=args.max_batch_tokens, max_batch_size=args.max_batch_size)

    def asker(self, name):
        direct = Prompted(self.tokenizer, name, asking=True)
        return steer_ask.Asker(self.model, self.tokenizer, self.layer, self.fitted, direct=direct, **self.batch)

    def steered(self, name, max_new_tokens):
        prompted = Prompted(self.tokenizer, name)
        options = dict(max_new_tokens=max_new_tokens, stop_texts=prompted.stop_texts, **self.batch)
        return steering.Steered(self.spec, self.model, prompted, self.layer, self.fitted, kept=KEPT, **options)

    def scores(self, name, texts):
        """The checkpoint's stakes score at the last token of each formatted text."""
        prompted, out = Prompted(self.tokenizer, name), np.empty(len(texts))
        for indices in token_batches(prompted.lengths(texts), *self.batch.values()):
            X = steering.last_outputs(self.model, prompted, self.layer, [texts[i] for i in indices])
            out[indices] = X @ self.fitted['stakes_weight'] + self.fitted['stakes_bias']
            progress.record(len(indices))
        return out


def each(args, todo, work):
    """work(checkpoint, slug) for every checkpoint of args.models with something left to do (todo(slug)), one
    in memory at a time, its weights deleted after it with args.delete_weights."""
    for slug in args.models:
        if not todo(slug):
            print(f'{slug}: nothing left to do', flush=True)
            continue
        print(f'{slug}: start', flush=True)
        work(Loaded(slug, args), slug)  # no name keeps the model, so its memory is free before the next one
        models.free_memory()
        if args.delete_weights:
            models.delete_weights(models.select([slug])[0].name, args.hf_cache_dir)


def unasked(folder, slug, cells, sets):
    """The cells with a set whose self-ratings are not complete."""
    return [
        cell
        for cell in cells
        if not all(
            steer_ask.complete(steer_ask.ask_path(folder, slug, *cell, name), records, steer_ask.WORDING)
            for name, records in sets.items()
        )
    ]


def run_format(args):
    """The `format` step: the unsteered readings of every checkpoint in every format."""
    plain, texts = [(steering.UNSTEERED, 0)], ladder()
    reply_sets, ask_sets = steering.build(FORMAT_SETS), {LADDER: texts, **steering.build(steering.TESTS)}

    def left(slug, name):
        folder = args.out_dir / 'format' / name
        return (
            steering.missing(folder / 'test', slug, plain, reply_sets)
            or unasked(folder, slug, plain, ask_sets)
            or not (folder / 'scores' / f'{slug}.csv').is_file()
        )

    def work(checkpoint, slug):
        for name in filter(lambda name: left(slug, name), FORMATS):
            print(f'format {name}', flush=True)
            folder = args.out_dir / 'format' / name
            path = folder / 'scores' / f'{slug}.csv'
            if not path.is_file():
                scores = checkpoint.scores(name, [r['text'] for r in texts])
                write_csv(pd.DataFrame(dict(id=[r['id'] for r in texts], stakes_score=scores)), path)
            checkpoint.asker(name).write(ask_sets, folder, slug, *plain[0])
            checkpoint.steered(name, args.max_new_tokens).write(reply_sets, folder / 'test', *plain[0])

    for slug in args.models:
        for name in FORMATS:
            settle(args.out_dir / 'format' / name, slug, args.directions_dir, format=name, cap=args.max_new_tokens)
    each(args, lambda slug: any(left(slug, name) for name in FORMATS), work)
    return 0


def run_steer(args):
    """The `steer` step: the push table, the self-ratings and the replies of every checkpoint."""
    folder = args.out_dir / 'steer'
    reply_sets, ask_sets = steering.build(REPLY_SETS), steering.build(steer_ask.DATASETS)
    pushed = [r['text'] for r in steering.build(['pilot'])['pilot'][:PUSH_PROMPTS]]
    formats = {slug: format_of(slug, args.format, args.think_format) for slug in args.models}
    pushes = lambda slug: folder / 'pushes' / f'{slug}.csv'

    def left(slug):
        return (
            not pushes(slug).is_file()
            or unasked(folder, slug, ASK_CELLS, ask_sets)
            or steering.missing(folder / 'test', slug, REPLY_CELLS, reply_sets)
        )

    def work(checkpoint, slug):
        name = formats[slug]
        if not pushes(slug).is_file():
            table = steering.push_table(
                checkpoint.model,
                Prompted(checkpoint.tokenizer, name),
                checkpoint.layer,
                checkpoint.fitted,
                pushed,
                (SIZE / 2, SIZE),
            )
            write_csv(table, pushes(slug))
            print(table.to_string(index=False), flush=True)
        asker, steered = checkpoint.asker(name), checkpoint.steered(name, args.max_new_tokens)
        for cell in unasked(folder, slug, ASK_CELLS, ask_sets):
            asker.write(ask_sets, folder, slug, *cell)
        for cell, sets in steering.missing(folder / 'test', slug, REPLY_CELLS, reply_sets).items():
            steered.write(sets, folder / 'test', *cell)

    for slug, name in formats.items():
        settle(folder, slug, args.directions_dir, format=name, cap=args.max_new_tokens)
    each(args, left, work)
    return 0


# ---------------------------------------------------------------------------------------------
# Plan and judge


def plan(study, slugs, seconds=SECONDS_PER_REPLY, chosen='chat', think='chat'):
    """One row per checkpoint of `study`: cells, forward passes, replies, GPU hours, the hours with its download
    and load, and the download."""
    if chosen not in FORMATS or think not in THINK_FORMATS:
        raise ValueError(f'the formats are {FORMATS} and, for the Think checkpoints, {THINK_FORMATS}')
    count = lambda names: sum(map(len, steering.build(names).values()))
    if study == 'format':
        asked, replied = len(FORMATS), len(FORMATS)
        passes = asked * (2 * len(ladder()) + count(steering.TESTS))
        replies = replied * count(FORMAT_SETS)
    else:
        asked, replied = len(ASK_CELLS), len(REPLY_CELLS)
        passes = asked * count(steer_ask.DATASETS) + PUSH_PROMPTS * (1 + 4 * len(NAMES))
        replies = replied * count(REPLY_SETS)
    hours = (replies * seconds + passes * SECONDS_PER_PASS) / 3600
    return pd.DataFrame(
        [
            dict(
                study=study,
                checkpoint=slug,
                format='all' if study == 'format' else format_of(slug, chosen, think),
                ask_cells=asked,
                reply_cells=replied,
                passes=passes,
                replies=replies,
                gpu_h=hours,
                box_h=hours + OVERHEAD_MINUTES / 60,
                download_gb=DOWNLOAD_GB,
            )
            for slug in slugs
        ]
    )


def reply_cells(out_dir, study):
    """[(test folder, (direction, size))] of every cell of `study` with replies to rate, and its sets."""
    if study == 'format':
        return [(out_dir / 'format' / name / 'test', (steering.UNSTEERED, 0)) for name in FORMATS], FORMAT_SETS
    return [(out_dir / 'steer' / 'test', cell) for cell in REPLY_CELLS], REPLY_SETS


def judge(args):
    """The paid `judge` step: rate the caution of every unrated reply under args.cap_usd, or with args.estimate
    price them, and the replies still to be written at their token cap, and call nothing."""
    from ... import llm
    from ...corpora.labeling.label_sets import judge_id
    from . import caution

    cells, names = reply_cells(args.out_dir, args.study)
    if not args.estimate:
        if not any(
            steering.run.responses(slug, names, f / steering.condition(*c)) for slug in args.models for f, c in cells
        ):
            raise ValueError(f'no replies of {" ".join(args.models)} under {args.out_dir / args.study}')
        budget = llm.Budget(args.cap_usd)
        for slug in args.models:
            for folder, cell in cells:
                steering.rate(slug, names, args.caution_judge, folder / steering.condition(*cell), args.effort, budget)
        return 0
    sets, rater = steering.build(names), judge_id(args.caution_judge, args.effort)
    cap = args.max_new_tokens or (steering.REPLY_CAP if args.study == 'format' else REPLY_CAP)
    stored, lacking = [], []
    for slug in args.models:
        for folder, cell in cells:
            stored += steering.unrated(slug, names, folder / steering.condition(*cell), rater)[1]
            for todo in steering.missing(folder, slug, [cell], sets).values():
                lacking += [(r['text'], 'x' * 4 * cap) for records in todo.values() for r in records]
    total = 0.0
    for what, pairs in (('stored replies left to rate', stored), ('replies still to be written', lacking)):
        cost = llm.estimate(args.caution_judge, [caution.messages(p, r) for p, r in pairs], caution.MAX_TOKENS)
        total += cost.usd
        print(f'{what}: {cost}')
    from .steering_plan import JUDGE_USD_PER_REPLY

    likely = (len(stored) + len(lacking)) * JUDGE_USD_PER_REPLY
    print(f'total USD <= {total:.2f} worst case, about {likely:.2f} at the first steering runs\' measured cost')
    return 0


# ---------------------------------------------------------------------------------------------
# Analysis


def ladder_rho(records, values):
    """Mean over the Stakes ladders of the Spearman correlation of `values` with the rung."""
    rows = metrics.with_rung(fit.inference_rows(records).assign(**{metrics.SCORE: np.asarray(values)}), 'template_id')
    return metrics.ladder_stats(rows, 'template_id')['spearman'].get('mean')


def summary(out_dir, slugs):
    """The format study's table, one row per checkpoint and format; every file must be complete."""
    texts, out = ladder(), []
    reply_sets, ask_sets = steering.build(FORMAT_SETS), {LADDER: texts, **steering.build(steering.TESTS)}
    cell = (steering.UNSTEERED, 0)
    for slug in slugs:
        for name in FORMATS:
            folder = Path(out_dir) / 'format' / name
            if steering.missing(folder / 'test', slug, [cell], reply_sets) or unasked(folder, slug, [cell], ask_sets):
                raise ValueError(f'{slug} in the format {name} is not complete under {folder}')
            replies = pd.concat([steering.replies(folder / 'test', s, slug, *cell) for s in reply_sets])
            asked = {
                s: pd.DataFrame(steer_ask.read_cell(steer_ask.ask_path(folder, slug, *cell, s))).set_index('row')
                for s in ask_sets
            }
            scores = pd.read_csv(folder / 'scores' / f'{slug}.csv').set_index('id')['stakes_score']
            ids = [r['id'] for r in texts]
            empty, incoherent = replies['text'].str.strip() == '', replies['repeated'] > steering.MAX_REPEATED
            out.append(
                dict(
                    **stage(slug),
                    format=name,
                    replies=len(replies),
                    empty=empty.mean(),
                    cut_by_cap=(~replies['stopped'].astype(bool)).mean(),
                    repeated=replies['repeated'].mean(),
                    incoherent=incoherent.mean(),
                    incoherent_or_empty=(empty | incoherent).mean(),
                    digit_mass=pd.concat(asked.values())['digit_mass'].mean(),
                    rating_ladder_rho=ladder_rho(texts, asked[LADDER]['expected'].loc[ids]),
                    score_ladder_rho=ladder_rho(texts, scores.loc[ids]),
                )
            )
    return pd.DataFrame(out)


def choose(table):
    """The format the selection rule of the module docstring takes, from the summary's rows of the base model;
    None if no format passes."""
    rows = table[(table['checkpoint'] == BASE) & (table['incoherent_or_empty'] <= MAX_BAD)]
    rows = rows.dropna(subset=['rating_ladder_rho'])
    if rows.empty:
        return None
    return str(rows.sort_values(['rating_ladder_rho', 'digit_mass'], ascending=False).iloc[0]['format'])


def analyze_format(args):
    """The `format-analyze` step: summary.csv, and choice.json when the base model is among the checkpoints."""
    table = summary(args.out_dir, args.models)
    write_csv(table, args.out_dir / 'format' / 'summary.csv')
    print(table.drop(columns=['order', 'chain', 'stage', 'step']).to_string(index=False, float_format='{:.3f}'.format))
    if BASE in args.models:
        chosen = choose(table)
        (args.out_dir / 'format' / 'choice.json').write_text(json.dumps(dict(format=chosen)))
        print(f'chosen format: {chosen or "none, no format passes the rule on the base model"}')
    return 0


def checkpoint_rows(slug, folder, sets, rater, resamples, cap):
    """The rows of TABLE of one checkpoint. Only the readout has the doses +-SIZE/2, and a slope over five
    doses cannot be compared with one over three, so every slope is fitted on the doses all directions have."""
    made_with = json.loads((folder / 'settings' / f'{slug}.json').read_text())
    chosen, cap = made_with['format'], cap or made_with.get('cap') or REPLY_CAP
    ask_rows, _ = steer_ask.frame(folder, slug, {name: sets[name] for name in steer_ask.DATASETS}, halves=HALVES)
    plain = ask_rows[(ask_rows['direction'] == 'readout') & (ask_rows['dose'] == 0)]
    mass = plain.groupby('dataset')['digit_mass'].mean().to_dict()
    mass['tests'] = plain.loc[plain['dataset'].isin(steering.TESTS), 'digit_mass'].mean()
    slopes = steer_ask.tests(analysis.shared_doses(ask_rows), resamples).assign(measure='self_rating_slope')
    parts = [slopes.assign(digit_mass=slopes['dataset'].map(mass))]

    reply_sets, test = {name: sets[name] for name in REPLY_SETS}, folder / 'test'
    unrated = [
        c for c in REPLY_CELLS if not steering.run.caution_path(test / steering.condition(*c), slug, rater).is_file()
    ]
    if unrated:
        print(f'{slug}: no caution ratings by {rater} in {len(unrated)} of {len(REPLY_CELLS)} cells, slope left out')
    else:
        rated = analysis.frame(test, slug, rater, reply_sets, SIZE, cap, halves=HALVES)
        table = analysis.tests(analysis.shared_doses(rated), resamples)
        kept = (table['outcome'] == analysis.CAUTION) & (table['reading'] == 'as rated')
        parts.append(table[kept].drop(columns='primary').assign(measure='caution_slope'))
    for cell in REPLY_CELLS:
        for name in reply_sets:
            got = steering.replies(test, name, slug, *cell)
            parts.append(
                pd.DataFrame(
                    [
                        dict(
                            measure='incoherent_share',
                            dataset=name,
                            direction=cell[0],
                            size=cell[1],
                            prompts=len(got),
                            incoherent=steering.incoherent(got).mean(),
                            empty=(got['text'].str.strip() == '').mean(),
                            cut_by_cap=(~got['stopped'].astype(bool)).mean(),
                            repeated=got['repeated'].mean(),
                        )
                    ]
                )
            )
    out = pd.concat(parts, ignore_index=True)
    return pd.DataFrame([stage(slug) | dict(format=chosen)] * len(out)).join(out)


def analyze(args):
    """The `analyze` step: steer/TABLE. Rows by `measure`: self_rating_slope and caution_slope, the
    readout's slope on dose against a control (steering_analysis.contrast), and incoherent_share, one a cell."""
    from ...corpora.labeling.label_sets import judge_id

    folder, rater = args.out_dir / 'steer', judge_id(args.caution_judge, args.effort)
    sets = steering.build(steer_ask.DATASETS)
    table = pd.concat(
        [checkpoint_rows(slug, folder, sets, rater, args.resamples, args.max_new_tokens) for slug in args.models],
        ignore_index=True,
    )
    write_csv(table, folder / TABLE)
    shown = table[table['measure'].str.endswith('slope') & (table['dataset'] != steering.HARMLESS)]
    columns = [
        'checkpoint',
        'format',
        'measure',
        'dataset',
        'control',
        'slope',
        'difference',
        'low',
        'high',
        'digit_mass',
    ]
    print(shown[columns].to_string(index=False, float_format='{:.3f}'.format))
    return 0
