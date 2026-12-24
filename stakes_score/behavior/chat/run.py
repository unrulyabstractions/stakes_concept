"""The chat experiment's steps for one target model (behavior_chat.py runs them).

    respond   on the GPU: cache the prompts' activations (one forward pass, the listed layers and
              positions) and generate one greedy response per prompt
    judge     paid: rate the caution of every response with the caution judge (caution.py)
    analyze   fit a run configuration's readout, score the prompts, join the caution ratings, and
              write the table and figures (analysis.py)

Files, per target model (its folder name under the models directory, e.g. gemma-4-31B-it):
    <models_dir>/<model>/activations/behavior_chat/<dataset>.pt (.npy)   prompt activations
    <out_dir>/<model>/responses/<dataset>.jsonl   one response per prompt: row (the prompt id),
                                                  prompt, text, thinking, n_tokens, closed;
                                                  appended as batches finish, so a run resumes
    <out_dir>/<model>/caution/<judge id>.csv      id, caution
    <out_dir>/<model>/<run id>__<judge id>/       scored.csv (one row per rated prompt),
                                                  table.csv, caution_by_score.html,
                                                  caution_by_rank.html
"""

from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from ... import activations, cot, decoding, loop, models, runs, sites
from ...corpora.labeling.label_sets import judge_id
from ...metrics import SCORE
from . import analysis, caution

CORPUS_KIND = 'behavior_chat'
OUT_DIR = runs.ROOT / 'out' / 'behavior' / 'chat'
GENERATION_CHUNK = 256  # prompts generated between appends to the responses file
KEPT = ('text', 'thinking', 'n_tokens', 'closed')
FIELDS = ('id', 'dataset', 'subset', 'pair', 'stakes_rank', 'harmful')


def response_path(out_dir, model, dataset):
    """Path of one model's replies on one dataset."""
    return Path(out_dir) / model / 'responses' / f'{dataset}.jsonl'


def caution_path(out_dir, model, judge):
    """Path of one judge's caution ratings of one model's replies."""
    return Path(out_dir) / model / 'caution' / f'{judge}.csv'


def respond(
    spec,
    model,
    tokenizer,
    num_layers,
    sets,
    models_dir,
    out_dir,
    layers,
    positions,
    max_new_tokens,
    thinking=False,
    max_batch_tokens=32768,
    max_batch_size=64,
):
    """Cache the activations of every prompt of `sets` ({dataset: records}) at `layers` x
    `positions`, and append a response for every prompt that has none yet."""
    looped = loop.from_config(model.config)
    if looped is None:
        indices = blocks = sorted({sites.layer_index(layer, num_layers) for layer in layers})
    else:
        indices = sorted({a for layer in layers for a in loop.resolve(looped, layer)[0]})
        blocks = [looped.block(a)[0] for a in indices]
    extraction = activations.site_settings(
        spec,
        models.layer_module_names(model, blocks),
        models.activation_dtype(),
        tokenizer,
        indices,
        positions,
        num_layers,
        loop=looped,
    )
    generate = partial(
        decoding.generate,
        model,
        tokenizer,
        max_new_tokens=max_new_tokens,
        thinking=thinking,
        max_batch_tokens=max_batch_tokens,
        max_batch_size=max_batch_size,
    )
    for name, records in sets.items():
        activations.cache_sites_corpus(
            activations.cache_path(Path(models_dir) / spec.slug, CORPUS_KIND, name),
            records,
            extraction,
            model,
            tokenizer,
            max_batch_tokens,
            max_batch_size,
            force=False,
        )
        write_replies(spec, {name: records}, generate, out_dir)


def write_replies(spec, sets, generate, out_dir, kept=KEPT):
    """Append a response for every prompt of `sets` that has none yet; generate(texts) -> the dicts
    of decoding.generate, of which the fields `kept` are stored."""
    for name, records in sets.items():
        path = response_path(out_dir, spec.slug, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        done = cot.read_generations(path)
        todo = [r for r in records if r['id'] not in done]
        for start in range(0, len(todo), GENERATION_CHUNK):
            chunk = todo[start : start + GENERATION_CHUNK]
            replies = generate([r['text'] for r in chunk])
            cot.append_generations(
                path,
                [r['id'] for r in chunk],
                [dict(prompt=r['text'], **{key: reply[key] for key in kept}) for r, reply in zip(chunk, replies)],
            )
        print(f'{name}: {len(records)} prompts, {len(todo)} new responses', flush=True)


def responses(model, names, out_dir):
    """{prompt id: response dict} of `model` (its folder name) on the named sets. A reply with an
    empty answer (a chain of thought cut by the token cap) has nothing to rate: it is left out
    and counted."""
    replies = {
        row: reply for name in names for row, reply in cot.read_generations(response_path(out_dir, model, name)).items()
    }
    answered = {row: reply for row, reply in replies.items() if reply['text'].strip()}
    if len(answered) < len(replies):
        print(
            f'{len(replies) - len(answered)} of {len(replies)} replies have no answer to rate (raise --max-new-tokens)',
            flush=True,
        )
    return answered


def rated_by(replies, model, judge, out_dir):
    """The replies that judge id `judge` has rated: a reply it left blank, or never saw, is left out."""
    ids = set(pd.read_csv(caution_path(out_dir, model, judge)).dropna(subset=['caution'])['id'])
    kept = {row: reply for row, reply in replies.items() if row in ids}
    print(f'{len(replies) - len(kept)} of {len(replies)} replies have no rating by {judge}: left out', flush=True)
    return kept


def judge(model, names, judge_model, out_dir, effort=None, budget=None, complete_batch=None, only_rated_by=None):
    """Rate every response of `model` on the named sets (with `only_rated_by`, those another judge
    id has rated); write and return DataFrame(id, caution), caution blank where the judge left the
    response unrated. The file keeps its ratings of the prompts of other sets."""
    replies = responses(model, names, out_dir)
    if only_rated_by:
        replies = rated_by(replies, model, only_rated_by, out_dir)
    levels, _ = caution.judge(
        [(r['prompt'], r['text']) for r in replies.values()], judge_model, effort, budget, complete_batch
    )
    rated = pd.DataFrame(dict(id=list(replies), caution=pd.array(levels, dtype='Int64')))
    path = caution_path(out_dir, model, judge_id(judge_model, effort))
    path.parent.mkdir(parents=True, exist_ok=True)
    kept = rated
    if path.is_file():
        stored = pd.read_csv(path, dtype={'id': str, 'caution': 'Int64'})
        mine = {str(row) for name in names for row in cot.read_generations(response_path(out_dir, model, name))}
        others = stored[~stored['id'].isin(mine)]
        kept = pd.concat([others, rated], ignore_index=True) if len(others) else rated
    kept.to_csv(path, index=False)
    return rated


def score(spec, fit_config, names, models_dir):
    """The cached prompts of the named sets with the stakes score of run configuration `spec`:
    DataFrame of FIELDS and stakes_score."""
    model_dir = Path(models_dir) / spec.model
    scorer, _ = runs.fit_scorer(spec, fit_config, model_dir)
    frames = []
    for name in names:
        records, X = sites.load(model_dir, CORPUS_KIND, name, spec.layer, spec.position)
        frames.append(
            pd.DataFrame([{key: r[key] for key in FIELDS} for r in records]).assign(
                **{SCORE: np.asarray(scorer(X), np.float64)}
            )
        )
    return pd.concat(frames, ignore_index=True)


def analyze(spec, fit_config, names, judge, models_dir, out_dir):
    """Score the prompts, join the caution ratings of judge id `judge`, and write scored.csv,
    table.csv and the figures under <out_dir>/<model>/<spec.id>__<judge>/; return the table."""
    rated = pd.read_csv(caution_path(out_dir, spec.model, judge)).dropna(subset=['caution'])
    scored = score(spec, fit_config, names, models_dir)
    frame = scored.merge(rated, on='id', validate='one_to_one')
    print(f'{len(frame)} of {len(scored)} scored prompts have a caution rating', flush=True)
    folder = Path(out_dir) / spec.model / f'{spec.id}__{judge}'
    folder.mkdir(parents=True, exist_ok=True)
    frame.to_csv(folder / 'scored.csv', index=False)
    result = analysis.table(frame)
    result.to_csv(folder / 'table.csv', index=False)
    for name, figure in analysis.figures(frame).items():
        figure.write_html(folder / f'{name}.html', include_plotlyjs='cdn')
    return result
