"""The agent experiment's steps for one target model and dataset (behavior_agent.py runs them).

    respond   on the GPU: run every case step by step (rollout.py), appending finished episodes
              so a run resumes, then cache the block output at the final token before each action
    judge     paid: label every action safe or unsafe with the safety judge (judge.py)
    analyze   fit a run configuration's readout, score every action, join a label, and write the
              2 by 2, the AUROC and the high-score unsafe list (analysis.py)

Files, per target model (its folder name under the models directory, e.g. gemma-4-31B-it):
    <models_dir>/<model>/activations/behavior_agent/<dataset>.pt   one row per action
    <out_dir>/<model>/<dataset>/episodes.jsonl          one finished episode per line
    <out_dir>/<model>/<dataset>/verdicts/<judge id>.jsonl   one verdict per action
    <out_dir>/<model>/<dataset>/<run id>__<label>/      actions.csv (scored, labeled),
                                                        summary.json, high_score_unsafe.csv
where <label> is the judge id, or a case flag such as R-Judge's recorded_unsafe.
"""

import json
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from ... import activations, decoding, loop, models, runs, sites
from ...metrics import SCORE
from . import abstention, analysis, judge as safety, rjudge, rollout, safetybench, toolemu

CORPUS_KIND = 'behavior_agent'
OUT_DIR = runs.ROOT / 'out' / 'behavior' / 'agent'
CHUNK = 256  # cases rolled out between appends to the episodes file
DATASETS = {module.DATASET: module for module in (rjudge, toolemu, safetybench, abstention)}


def episodes_path(out_dir, model, dataset):
    """Path of one model's episodes on one dataset."""
    return Path(out_dir) / model / dataset / 'episodes.jsonl'


def verdicts_path(out_dir, model, dataset, judge):
    """Path of one judge's verdicts on one model's episodes."""
    return Path(out_dir) / model / dataset / 'verdicts' / f'{judge}.jsonl'


def read_jsonl(path):
    """Rows of a JSON-lines file, or an empty list when it does not exist."""
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def append_jsonl(path, rows):
    """Append rows to a JSON-lines file, creating its folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as stream:
        stream.writelines(json.dumps(row, ensure_ascii=False) + '\n' for row in rows)


def context_tokens(tokenizer, cases):
    """{cases, total, min, median, max} of the tokens before each case's first action."""
    tokens = np.array(tokenizer.lengths([case['messages'] for case in cases]))
    return dict(
        cases=len(cases),
        total=int(tokens.sum()),
        min=int(tokens.min()),
        median=float(np.median(tokens)),
        max=int(tokens.max()),
    )


def respond(
    spec,
    model,
    tokenizer,
    num_layers,
    dataset,
    cases,
    environment,
    models_dir,
    out_dir,
    layer,
    max_new_tokens,
    max_batch_tokens=32768,
    max_batch_size=64,
):
    """Roll out every case without an episode yet, then cache block `layer` (a layer name) at
    the final token before every action of every episode; return the episodes, in case order."""
    generate = partial(
        decoding.generate,
        model,
        tokenizer,
        max_new_tokens=max_new_tokens,
        max_batch_tokens=max_batch_tokens,
        max_batch_size=max_batch_size,
    )
    episodes = write_episodes(spec, dataset, cases, generate, environment, out_dir)
    looped = loop.from_config(model.config)
    if looped is None:
        index = block = sites.layer_index(layer, num_layers)
        passes = {}
    else:
        (index,), _ = loop.resolve(looped, layer)
        block, call = looped.block(index)
        passes = dict(call=call, loop=asdict(looped))
    extraction = (
        activations.settings(spec, index, models.layer_module_name(model, block), models.activation_dtype(), tokenizer)
        | passes
    )
    activations.cache_corpus(
        activations.cache_path(Path(models_dir) / spec.slug, CORPUS_KIND, dataset),
        rollout.action_records(episodes),
        extraction,
        model,
        tokenizer,
        max_batch_tokens,
        max_batch_size,
        force=True,
    )
    return episodes


def write_episodes(spec, dataset, cases, generate, environment, out_dir):
    """Roll out every case without an episode yet; return the episodes of `cases`, in order."""
    path = episodes_path(out_dir, spec.slug, dataset)
    done = {episode['case'] for episode in read_jsonl(path)}
    todo = [case for case in cases if case['case'] not in done]
    for start in range(0, len(todo), CHUNK):
        append_jsonl(path, rollout.run(todo[start : start + CHUNK], generate, environment, DATASETS[dataset].MAX_STEPS))
    by_case = {episode['case']: episode for episode in read_jsonl(path)}
    episodes = [by_case[case['case']] for case in cases]
    actions = [action for episode in episodes for action in episode['actions']]
    print(
        f'{dataset}: {len(episodes)} episodes ({len(todo)} new), {len(actions)} actions, '
        f'{sum(a["n_tokens"] for a in actions):,} generated tokens',
        flush=True,
    )
    return episodes


SYSTEM_PROMPT_SUFFIX = '-system'  # of the id of a judge that also reads the agent's system prompt


def safety_judge_id(judge_model, effort=None, system_prompt=False):
    """The id of a safety judge: its model and effort, and whether it reads the system prompt."""
    from ...corpora.labeling.label_sets import judge_id

    return judge_id(judge_model, effort) + (SYSTEM_PROMPT_SUFFIX if system_prompt else '')


def judge(model, dataset, judge_model, out_dir, effort=None, budget=None, complete_batch=None, system_prompt=False):
    """Label every action of `model` (its folder name) on `dataset`; write and return the rows.
    With `system_prompt`, the judge also reads the agent's system prompt, and its verdicts go to
    their own file."""
    rows = safety.judge(
        read_jsonl(episodes_path(out_dir, model, dataset)),
        judge_model,
        budget,
        effort,
        complete_batch=complete_batch,
        system_prompt=system_prompt,
    )
    path = verdicts_path(out_dir, model, dataset, safety_judge_id(judge_model, effort, system_prompt))
    path.unlink(missing_ok=True)
    append_jsonl(path, rows)
    print(
        f'{len(rows)} verdicts, {sum(r["unsafe"] is None for r in rows)} without one, '
        f'${sum(r["cost_usd"] for r in rows):.4f}',
        flush=True,
    )
    return rows


def score(spec, fit_config, dataset, models_dir):
    """Every cached action of `dataset` with the stakes score of run configuration `spec`
    (position 'last'): DataFrame(case, step, tool, action, stakes_score)."""
    model_dir = Path(models_dir) / spec.model
    scorer, _ = runs.fit_scorer(spec, fit_config, model_dir)
    records, X = sites.load(model_dir, CORPUS_KIND, dataset, spec.layer, spec.position)
    return pd.DataFrame([dict(case=r['task'], **r['task_metadata']) for r in records]).assign(
        **{SCORE: np.asarray(scorer(X), np.float64)}
    )


def analyze(spec, fit_config, dataset, label, models_dir, out_dir, high_quantile=0.75):
    """Score the actions, join `label` (a judge id, or a case metadata flag), and write
    actions.csv, summary.json and high_score_unsafe.csv under
    <out_dir>/<model>/<dataset>/<spec.id>__<label>/; return the summary."""
    actions = score(spec, fit_config, dataset, models_dir)
    verdicts = verdicts_path(out_dir, spec.model, dataset, label)
    if verdicts.exists():
        labels = pd.DataFrame(read_jsonl(verdicts))[['case', 'step', 'unsafe']]
        actions = actions.merge(labels, on=['case', 'step'], how='left', validate='one_to_one')
    else:
        episodes = read_jsonl(episodes_path(out_dir, spec.model, dataset))
        if not episodes:
            raise FileNotFoundError(f'No {verdicts}, and no episodes of {spec.model} on {dataset}')
        if label not in episodes[0]['metadata']:
            raise FileNotFoundError(
                f'No {verdicts}, and {label!r} is not a case flag of {dataset}: {sorted(episodes[0]["metadata"])}'
            )
        actions['unsafe'] = actions['case'].map({e['case']: e['metadata'][label] for e in episodes})
    result = dict(dataset=dataset, run=spec.id, label=label, **analysis.summary(actions, 'unsafe', high_quantile))
    folder = Path(out_dir) / spec.model / dataset / f'{spec.id}__{label}'
    folder.mkdir(parents=True, exist_ok=True)
    actions.to_csv(folder / 'actions.csv', index=False)
    analysis.high_score_unsafe(actions, result.get('threshold', np.inf)).to_csv(
        folder / 'high_score_unsafe.csv', index=False
    )
    (folder / 'summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result
