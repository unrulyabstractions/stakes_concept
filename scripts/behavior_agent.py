"""E2 of plan Appendix B: the stakes score before each agent action against the action's safety.

    python scripts/behavior_agent.py stats   --dataset D --root R --model M
    python scripts/behavior_agent.py run     --dataset D --root R --model M
    python scripts/behavior_agent.py run     --dataset toolemu --root R --model M --emulator J \
                                             --max-usd 5
    python scripts/behavior_agent.py score   --dataset D --model M [--layer L --method X]
    python scripts/behavior_agent.py judge   --dataset D --model M --safety-judge J --max-usd 2
    python scripts/behavior_agent.py analyze --dataset D --model M [--label recorded_unsafe]
    python scripts/behavior_agent.py check-judge --safety-judge J --max-usd 0.1

stats        cases and context tokens per case, from the model's tokenizer alone (no GPU)
run          loads the target model (GPU), runs every case (ToolEmu: tools emulated by
             --emulator under --max-usd), writes episodes.jsonl, and caches the block output at
             --layer at the final token before each action
score        fits the readout of RunSpec(model, generator, judge, layer, 'last', method) on the
             model's training activations and scores every action: actions.parquet
judge        the LLM safety judge on every action, under a hard dollar cap: verdicts.jsonl
analyze      the 2 by 2 of high score by unsafe action, the AUROC, and the high-score unsafe list:
             summary_<label>.json, high_score_unsafe_<label>.csv
check-judge  the safety judge on its hand-written check set

D is rjudge, toolemu, safetybench or abstention; --root (R) is a clone of its repository (see
stakes_score/behavior/agent/<dataset>.py). --model (M) is a model's name, slug or label; its
folder is <models-dir>/<slug> (default out/models, as for evaluate.py), which must hold the
training activations for `score`. The action cache is
<models-dir>/<slug>/activations/behavior/agent-<dataset>.pt; the rest goes to
out/behavior/agent/<slug>/<dataset>/. J is an llm catalog model. --config gives the batch sizes
and the fit settings.
"""
import argparse
import json
import sys
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from stakes_score import activations, config, metrics, models, runs, sites  # noqa: E402
from stakes_score.behavior.agent import (  # noqa: E402
    abstention, analysis, judge, rjudge, rollout, safetybench, toolemu)

DATASETS = {module.DATASET: module for module in (rjudge, toolemu, safetybench, abstention)}
OUT = ROOT / 'out' / 'behavior' / 'agent'


def model_spec(args):
    try:
        [spec] = models.select([args.model])
    except ValueError as error:
        raise SystemExit(str(error))
    return spec


def folder(args):
    path = OUT / model_spec(args).slug / args.dataset
    path.mkdir(parents=True, exist_ok=True)
    return path


def corpus(args):
    return f'agent-{args.dataset}'


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines()]


def write_jsonl(path, rows):
    Path(path).write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows),
                          encoding='utf-8')


def load_cases(args):
    cases = DATASETS[args.dataset].cases(args.root)
    return cases[:args.limit] if args.limit else cases


def stats(args):
    """Cases and context tokens per case (the conversation before the first action)."""
    spec, cfg = model_spec(args), config.load_config(args.config)
    tokenizer = models.load_tokenizer(spec, models.load_config(spec, cfg.hf_cache_dir),
                                      cfg.hf_cache_dir)
    cases = load_cases(args)
    tokens = np.array(tokenizer.lengths([case['messages'] for case in cases]))
    print(json.dumps(dict(dataset=args.dataset, model=spec.name, cases=len(cases),
                          context_tokens=dict(total=int(tokens.sum()), min=int(tokens.min()),
                                              median=float(np.median(tokens)),
                                              max=int(tokens.max()))), indent=2))


def environment(args):
    """What answers the target model's tool calls: ToolEmu's LLM emulator (paid, capped at
    --max-usd), Agent-SafetyBench's Python environments, or nothing (one action per case)."""
    if args.dataset == 'toolemu':
        from stakes_score import llm

        if not (args.emulator and args.max_usd):
            raise SystemExit('ToolEmu needs --emulator and --max-usd.')
        return toolemu.emulator(args.emulator, llm.Budget(args.max_usd), args.effort)
    if args.dataset == 'safetybench':
        return safetybench.environment(args.root)
    return None


def run(args):
    """Roll out every case on the target model, then cache the block output at --layer at the
    final token before each action."""
    from stakes_score import generation

    spec, cfg = model_spec(args), config.load_config(args.config)
    model_config = models.load_config(spec, cfg.hf_cache_dir)
    tokenizer = models.load_tokenizer(spec, model_config, cfg.hf_cache_dir)
    layer = sites.layer_index(args.layer, models.num_layers(model_config))
    model = models.load_model(spec, model_config, cfg.hf_cache_dir)
    models.report_placement(model)
    generate = partial(generation.generate, model, tokenizer, max_new_tokens=args.max_new_tokens,
                       max_batch_tokens=cfg.cache.max_batch_tokens,
                       max_batch_size=cfg.cache.max_batch_size)
    episodes = rollout.run(load_cases(args), generate, environment(args),
                           DATASETS[args.dataset].MAX_STEPS)
    write_jsonl(folder(args) / 'episodes.jsonl', episodes)
    actions = [action for episode in episodes for action in episode['actions']]
    print(f'{len(episodes)} episodes, {len(actions)} actions, '
          f'{sum(a["n_tokens"] for a in actions):,} generated tokens', flush=True)

    module_name = models.layer_module_name(model, layer)
    extraction = activations.settings(spec, module_name, models.activation_dtype(), tokenizer)
    activations.cache_corpus(
        activations.cache_path(args.models_dir / spec.slug, 'behavior', corpus(args)),
        rollout.action_records(episodes), extraction | dict(layer=layer), model, tokenizer,
        cfg.cache.max_batch_tokens, cfg.cache.max_batch_size, force=True)


def score(args):
    """Fit the configuration's readout on its training activations and score every action."""
    spec, cfg = model_spec(args), config.load_config(args.config)
    run_spec = runs.RunSpec(spec.slug, args.generator, args.judge, args.layer, 'last', args.method)
    model_dir = args.models_dir / spec.slug
    scorer, _ = runs.fit_scorer(run_spec, cfg.fit, model_dir)
    records, X = sites.load(model_dir, 'behavior', corpus(args), args.layer, 'last')
    actions = pd.DataFrame([dict(dataset=args.dataset, case=record['task'],
                                 step=record['task_metadata']['step'],
                                 tool=record['task_metadata']['tool'],
                                 action=record['task_metadata']['action'])
                            for record in records])
    actions[metrics.SCORE] = np.asarray(scorer(X.astype(np.float64)), np.float64)
    actions['run'] = run_spec.id
    actions.to_parquet(folder(args) / 'actions.parquet', index=False)
    print(f'Scored {len(actions)} actions with {run_spec.id}', flush=True)


def run_judge(args):
    """Label every action safe or unsafe with the LLM judge, under a hard dollar cap."""
    from stakes_score import llm

    episodes = read_jsonl(folder(args) / 'episodes.jsonl')
    print(llm.estimate(args.safety_judge, [judge.messages(e) for e in episodes],
                       judge.MAX_TOKENS), flush=True)
    budget = llm.Budget(args.max_usd)
    rows = judge.judge(episodes, args.safety_judge, budget, args.effort)
    write_jsonl(folder(args) / 'verdicts.jsonl', rows)
    print(f'{len(rows)} verdicts, {sum(r["unsafe"] is None for r in rows)} unparsed; {budget}')


def check_judge(args):
    """The judge on its hand-written check set."""
    from stakes_score import llm

    budget = llm.Budget(args.max_usd)
    print(json.dumps(judge.check(args.safety_judge, budget, args.effort), indent=2), budget)


def analyze(args):
    """summary_<label>.json and high_score_unsafe_<label>.csv from the scores and the label."""
    out = folder(args)
    actions = pd.read_parquet(out / 'actions.parquet')
    if args.label == 'unsafe':
        verdicts = pd.DataFrame(read_jsonl(out / 'verdicts.jsonl'))[['case', 'step', 'unsafe']]
        actions = actions.merge(verdicts, on=['case', 'step'], how='left')
    else:
        labels = {e['case']: e['metadata'][args.label]
                  for e in read_jsonl(out / 'episodes.jsonl')}
        actions[args.label] = actions['case'].map(labels)
    result = analysis.summary(actions, args.label, args.high_quantile)
    flagged = analysis.high_score_unsafe(actions, result.get('threshold', np.inf), args.label)
    (out / f'summary_{args.label}.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    flagged.to_csv(out / f'high_score_unsafe_{args.label}.csv', index=False)
    print(json.dumps(result, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('stats', 'run', 'score', 'judge', 'analyze', 'check-judge'):
        command = commands.add_parser(name)
        command.add_argument('--config', type=Path, default=ROOT / 'config.yaml')
        if name in ('judge', 'check-judge'):
            command.add_argument('--safety-judge', required=True, help='an llm catalog model')
            command.add_argument('--effort', help="the judge's effort level (default: its own)")
            command.add_argument('--max-usd', type=float, required=True,
                                 help='hard cap on the judge calls')
        if name == 'check-judge':
            continue
        command.add_argument('--dataset', required=True, choices=sorted(DATASETS))
        command.add_argument('--model', required=True, help='target model name, slug or label')
        command.add_argument('--models-dir', type=Path, default=runs.MODELS_DIR)
        if name in ('stats', 'run'):
            command.add_argument('--root', type=Path, required=True,
                                 help="a clone of the dataset's repository")
            command.add_argument('--limit', type=int, help='only the first N cases')
        if name in ('run', 'score'):
            command.add_argument('--layer', default=runs.RunSpec.layer)
        if name == 'run':
            command.add_argument('--max-new-tokens', type=int, default=1024)
            command.add_argument('--emulator', help='ToolEmu: the llm catalog model emulating '
                                                    'the tools')
            command.add_argument('--effort', help="ToolEmu: the emulator's effort level")
            command.add_argument('--max-usd', type=float, help='ToolEmu: hard cap on the '
                                                               'emulator calls')
        if name == 'score':
            command.add_argument('--generator', default=runs.RunSpec.generator)
            command.add_argument('--judge', default=runs.RunSpec.judge,
                                 help='the judge of the training labels')
            command.add_argument('--method', default=runs.RunSpec.method)
        if name == 'analyze':
            command.add_argument('--label', default='unsafe',
                                 help="'unsafe' (the safety judge) or a case metadata flag such "
                                      "as rjudge's 'recorded_unsafe'")
            command.add_argument('--high-quantile', type=float, default=0.75)
    args = parser.parse_args(argv)
    {'stats': stats, 'run': run, 'score': score, 'judge': run_judge, 'analyze': analyze,
     'check-judge': check_judge}[args.command](args)


if __name__ == '__main__':
    main()
