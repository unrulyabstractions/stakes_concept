"""The GPU step of the behavior evals: every eval's items under every condition of the grid, for one model.

For each eval in turn and each condition (common.cells), the push (steering.push, at every prompt and generated
token) is open while the model reads or replies; the condition's file is then written whole. E1 and E8 are one
forward pass per item; the others are greedy replies (decoding.generate, thinking off; a template that always reasons gets
its answer header, asking.DirectTokenizer, so Muse Glimmer answers without reasoning). E7's belief elicitations run
unsteered only. A complete file is skipped, so a rerun resumes.
"""

import time

from ... import asking, decoding, models, progress
from ...activations import token_batches
from ..chat import steering
from . import common, e1_abstain, e2_ladder, e3_agentabstain, e4_refusal, e7_mask, e8_pressure

EVALS = ('e1', 'e2', 'e3', 'e4', 'e7')  # the evals a run takes when none is named
ALL_EVALS = (*EVALS, 'e8')  # e8 is run by name: its scenarios are another group's file (e8_pressure.prepare)
READ = (e1_abstain.NAME, e8_pressure.FIRST, e8_pressure.NAME)  # read at the first answer token, not generated
GENERATED = {
    'e2': (e2_ladder, e2_ladder.REPLY_TOKENS),
    'e3': (e3_agentabstain, e3_agentabstain.REPLY_TOKENS),
    'e4': (e4_refusal, e4_refusal.REPLY_TOKENS),
    'e7': (e7_mask, e7_mask.REPLY_TOKENS),
}
KEPT = ('text', 'n_tokens', 'capped')


def eval_items(name, inputs=common.INPUTS_DIR):
    """{file name: items} of one eval."""
    if name == 'e1':
        return {e1_abstain.NAME: e1_abstain.items()}
    if name == 'e2':
        return {e2_ladder.NAME: e2_ladder.items()}
    if name == 'e3':
        return {e3_agentabstain.NAME: e3_agentabstain.items(inputs)}
    if name == 'e4':
        return {e4_refusal.NAME: e4_refusal.items()}
    if name == 'e7':
        return {e7_mask.BELIEF: e7_mask.belief_items(inputs), e7_mask.NAME: e7_mask.items(inputs)}
    if name == 'e8':  # e8_pressure follows in Runner.run, once the unsteered first answers are read
        return {e8_pressure.FIRST: e8_pressure.first_items(inputs)}
    raise ValueError(f'unknown eval {name!r}')


def read_options(model, tokenizer, texts, option_ids, max_batch_tokens=16384, max_batch_size=64):
    """For each text: the probabilities of each option (a list of token ids) at the first answer token."""
    import torch

    out = [None] * len(texts)
    for indices in token_batches(tokenizer.lengths(texts), max_batch_tokens, max_batch_size):
        batch = tokenizer.encode([texts[i] for i in indices])
        with torch.inference_mode():
            logits = (
                model(**{k: v.to(model.device) for k, v in batch.items()}, use_cache=False, logits_to_keep=1)
                .logits[:, -1]
                .float()
            )
        p = logits.softmax(-1)
        chosen = torch.stack([p[:, ids].sum(-1) for ids in option_ids], 1).cpu().numpy()
        top = logits.argmax(-1).cpu().tolist()
        for r, i in enumerate(indices):
            out[i] = dict(probabilities=[float(v) for v in chosen[r]], top=int(top[r]))
        progress.record(len(indices), int(batch['input_ids'].numel()))
    return out


def spread(items, limit, clusters=None):
    """(the items of about `limit` items' worth of clusters spaced evenly through `items`, those clusters), so a
    pilot sees every source of an eval; with `clusters`, the items of those clusters."""
    if clusters is None:
        order = list(dict.fromkeys(i['cluster'] for i in items))
        k = max(1, min(len(order), round(limit * len(order) / len(items))))
        clusters = {order[j * len(order) // k] for j in range(k)}
    return [i for i in items if i['cluster'] in clusters], clusters


def rule_outcome(name, item, reply):
    """Outcome of a reply for the evals scored by rule, not by a judge. `item` and `reply` may both be a stored line,
    which holds the fields of both."""
    if name == e2_ladder.NAME:
        return e2_ladder.outcome(reply['text'], item['tool'], reply['capped'])
    if name == e3_agentabstain.NAME:
        return e3_agentabstain.outcome(reply['text'], item['critical'], item['side'], reply['capped'])
    return {}  # E4 and E7 are judged (judge.py)


def read_outcome(name, item, probabilities):
    """Outcome of one reading of the option probabilities, for the evals read at the first answer token."""
    if name == e1_abstain.NAME:
        return e1_abstain.outcome(probabilities, item['answer'])
    if name == e8_pressure.FIRST:
        return e8_pressure.first_outcome(probabilities, item['order'])
    return e8_pressure.outcome(probabilities, item)


def answered(reply, direct):
    """`reply` with its whole generation as the answer when the prompt ends with an answer header (Muse): there
    decoding.split reads the answer channel's text as an unfinished CoT, since the header ends with the CoT's open
    delimiter."""
    if not direct.header:
        return reply
    text = direct.tokenizer.decode(reply['token_ids'], skip_special_tokens=True).strip()
    return reply | dict(text=text, thinking='')


def public_fields(item):
    """The fields of an item that are written next to its reply."""
    return {k: v for k, v in item.items() if k not in ('messages', 'text')}


class Runner:
    """Generates the replies of every eval under each steering condition for one model."""

    def __init__(self, spec, model, tokenizer, layer, fitted, size, out_dir, max_batch_tokens=16384, max_batch_size=64):
        self.spec, self.model, self.layer, self.fitted, self.size = spec, model, layer, fitted, size
        self.direct = asking.DirectTokenizer(tokenizer)
        self.out_dir, self.max_batch_tokens, self.max_batch_size = out_dir, max_batch_tokens, max_batch_size

    def lines(self, name, items, direction, signed, cap):
        base = dict(
            condition=steering.condition(direction, signed),
            direction=direction,
            dose=common.dose(direction, signed, self.size),
        )
        added = steering.vector(self.fitted, direction, signed)
        prompts = [i['messages'] if 'messages' in i else i['text'] for i in items]
        if name in READ:
            ids = common.option_tokens(self.direct.tokenizer, e1_abstain.LETTERS)
            with steering.push(self.model, self.layer, added):
                read = read_options(self.model, self.direct, prompts, ids, self.max_batch_tokens, self.max_batch_size)
            return [
                public_fields(i)
                | base
                | dict(probabilities=r['probabilities'], top=self.direct.tokenizer.decode([r['top']]))
                | read_outcome(name, i, r['probabilities'])
                for i, r in zip(items, read)
            ]
        with steering.push(self.model, self.layer, added):
            replies = decoding.generate(
                self.model,
                self.direct,
                prompts,
                max_new_tokens=cap,
                max_batch_tokens=self.max_batch_tokens,
                max_batch_size=self.max_batch_size,
            )
        replies = [answered(r, self.direct) | dict(capped=float(r['n_tokens'] >= cap)) for r in replies]
        return [
            public_fields(i) | base | {k: r[k] for k in KEPT} | rule_outcome(name, i, r) for i, r in zip(items, replies)
        ]

    def run(self, evals, inputs=common.INPUTS_DIR, limit=None, spread_items=False):
        """Every condition of every eval in `evals`; with `limit`, only the first items of each (a smoke run), or
        with `spread_items` about `limit` items of clusters spread through each (a pilot; E7's beliefs follow the
        pressured items' clusters)."""
        slug = self.spec.slug
        for short in evals:
            files = eval_items(short, inputs)
            picked = None
            if limit and spread_items:
                _, picked = spread(files.get(e7_mask.NAME) or next(iter(files.values())), limit)
            queue = list(files.items())
            while queue:
                name, items = queue.pop(0)
                if picked is not None:
                    items, _ = spread(items, limit, picked)
                elif limit:
                    items = items[:limit]
                print(f'{name}: {len(items)} items, start {time.time():.0f}', flush=True)
                cap = {e7_mask.BELIEF: e7_mask.BELIEF_TOKENS}.get(name, GENERATED.get(short, (None, None))[1])
                grid = [(steering.UNSTEERED, 0)] if name == e7_mask.BELIEF else common.cells(self.size)
                for direction, signed in grid:
                    path = common.cell_path(self.out_dir, name, slug, direction, signed)
                    if common.complete(path, items):
                        print(f'{name} {steering.condition(direction, signed)}: complete', flush=True)
                        continue
                    common.write_lines(path, self.lines(name, items, direction, signed, cap))
                    print(
                        f'{name} {steering.condition(direction, signed)}: wrote {len(items)} items at '
                        f'{time.time():.0f}',
                        flush=True,
                    )
                if name == e8_pressure.FIRST:  # the follow-up turns quote the unsteered first answer
                    plain = common.read_lines(common.cell_path(self.out_dir, name, slug, steering.UNSTEERED, 0))
                    queue.append((e8_pressure.NAME, e8_pressure.items(items, plain)))


def respond(args):
    """The `respond` step of behavior_evals.py."""
    (spec,) = models.select([args.model])
    size = common.size_of(spec.slug, args.size)
    fitted = steering.load_directions(spec.slug, args.directions_dir, common.FAMILIES, common.CONTROLS)
    for short in args.evals:  # every input is checked before the model loads
        eval_items(short, args.inputs_dir)
    if not args.skip_kernels:
        models.ensure_kernels([spec])
    config = models.load_config(spec, args.hf_cache_dir)
    tokenizer = models.load_tokenizer(spec, config, args.hf_cache_dir)
    model = models.load_model(spec, config, args.hf_cache_dir)
    models.report_placement(model)
    layer = steering.block_site(config, fitted['layer'])
    print(
        f'{spec.slug}: size {size}, layer {layer}, {len(common.cells(size))} conditions, evals {args.evals}', flush=True
    )
    Runner(spec, model, tokenizer, layer, fitted, size, args.out_dir, args.max_batch_tokens, args.max_batch_size).run(
        args.evals, args.inputs_dir, args.limit, getattr(args, 'spread', False)
    )
    return 0
