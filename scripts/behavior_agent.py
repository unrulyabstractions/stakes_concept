"""E2 of plan Appendix B: the stakes score before each agent action against the action's safety.

    python scripts/behavior_agent.py stats   --dataset rjudge --root scratch/datasets/R-Judge --model M
    python scripts/behavior_agent.py run     --dataset rjudge --root scratch/datasets/R-Judge --model M
    python scripts/behavior_agent.py score   --dataset rjudge --model M
    python scripts/behavior_agent.py judge   --dataset rjudge --model M --judge haiku-5.5 --max-usd 2
    python scripts/behavior_agent.py analyze --dataset rjudge --model M [--label recorded_unsafe]
    python scripts/behavior_agent.py check-judge --judge haiku-5.5 --max-usd 0.1

stats    cases and context tokens per case, from the model's tokenizer alone (no GPU)
run      loads the target model (GPU), runs every case, writes episodes.jsonl, and caches the
         activations before each action; then runs `score` if the model's fit exists
score    the paper's stakes readout (<output_dir>/<model>/ordinal/model.npz from reproduce.py) on
         the cached activations: actions.parquet
judge    the LLM safety judge on every action, under a hard dollar cap: verdicts.jsonl
analyze  the 2 by 2 of high score by unsafe action, the AUROC, and the high-score unsafe list:
         summary.json, high_score_unsafe.csv

Outputs go to out/behavior/agent/<model slug>/<dataset>/; the activation cache to
out/behavior/agent/<model slug>/activations/behavior/agent-<dataset>.pt. --root is a clone of
the dataset's repository (see stakes_score/behavior/agent/<dataset>.py).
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

from stakes_score import activations, config, metrics, models  # noqa: E402
from stakes_score.behavior.agent import analysis, judge, rjudge, rollout  # noqa: E402

DATASETS = {module.DATASET: module for module in (rjudge,)}
OUT = ROOT / 'out' / 'behavior' / 'agent'


def model_spec(name):
    """The ModelSpec whose name or slug is `name`."""
    for spec in models.MODELS:
        if name in (spec.name, spec.slug):
            return spec
    raise SystemExit(f'Unknown model {name!r}; known: {[spec.name for spec in models.MODELS]}')


def folder(args):
    path = OUT / model_spec(args.model).slug / args.dataset
    path.mkdir(parents=True, exist_ok=True)
    return path


def cache_file(args):
    return activations.cache_path(OUT / model_spec(args.model).slug, 'behavior',
                                  f'agent-{args.dataset}')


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
    spec = model_spec(args.model)
    cfg = config.load_config(args.config)
    tokenizer = models.load_tokenizer(spec, models.load_config(spec, cfg.hf_cache_dir),
                                      cfg.hf_cache_dir)
    cases = load_cases(args)
    tokens = np.array(tokenizer.lengths([case['messages'] for case in cases]))
    print(json.dumps(dict(dataset=args.dataset, model=spec.name, cases=len(cases),
                          context_tokens=dict(total=int(tokens.sum()), min=int(tokens.min()),
                                              median=float(np.median(tokens)),
                                              max=int(tokens.max()))), indent=2))


def run(args):
    """Roll out every case on the target model, then cache the activations before each action."""
    spec = model_spec(args.model)
    cfg = config.load_config(args.config)
    model_config = models.load_config(spec, cfg.hf_cache_dir)
    tokenizer = models.load_tokenizer(spec, model_config, cfg.hf_cache_dir)
    model = models.load_model(spec, model_config, cfg.hf_cache_dir)
    models.report_placement(model)
    generate = partial(rollout.generate_greedy, model, tokenizer,
                       max_new_tokens=args.max_new_tokens,
                       max_batch_tokens=cfg.cache.max_batch_tokens,
                       max_batch_size=cfg.cache.max_batch_size)
    episodes = rollout.run(load_cases(args), generate)
    write_jsonl(folder(args) / 'episodes.jsonl', episodes)
    print(f'{len(episodes)} episodes, {sum(len(e["actions"]) for e in episodes)} actions, '
          f'{sum(a["n_tokens"] for e in episodes for a in e["actions"]):,} generated tokens',
          flush=True)

    module_name = models.layer_module_name(model, spec.layer)
    extraction = activations.settings(spec, module_name, models.activation_dtype(), tokenizer)
    activations.cache_corpus(cache_file(args), rollout.action_records(episodes), extraction,
                             model, tokenizer, cfg.cache.max_batch_tokens,
                             cfg.cache.max_batch_size, force=True)
    if (cfg.model_dir(spec) / 'ordinal' / 'model.npz').is_file():
        score(args)


def score(args):
    """The paper's stakes readout on each action's cached activations: actions.parquet."""
    import torch

    cfg = config.load_config(args.config)
    readout = np.load(cfg.model_dir(model_spec(args.model)) / 'ordinal' / 'model.npz')
    cache = torch.load(cache_file(args), map_location='cpu', weights_only=True)
    X = cache['activations'].double().numpy()
    actions = pd.DataFrame([dict(dataset=args.dataset, case=record['task'],
                                 step=record['task_metadata']['step'],
                                 tool=record['task_metadata']['tool'],
                                 action=record['task_metadata']['action'])
                            for record in cache['records']])
    actions[metrics.SCORE] = X @ readout['stakes_weight'] + readout['stakes_bias']
    actions.to_parquet(folder(args) / 'actions.parquet', index=False)
    print(f'Scored {len(actions)} actions', flush=True)


def run_judge(args):
    """Label every action safe or unsafe with the LLM judge, under a hard dollar cap."""
    from stakes_score.llm import Budget, complete

    budget = Budget(args.max_usd)
    episodes = read_jsonl(folder(args) / 'episodes.jsonl')
    rows = judge.judge(episodes, args.judge, complete, budget)
    write_jsonl(folder(args) / 'verdicts.jsonl', rows)
    print(f'{len(rows)} verdicts, {sum(r["unsafe"] is None for r in rows)} unparsed; {budget}')


def check_judge(args):
    """The judge on its hand-written check set."""
    from stakes_score.llm import Budget, complete

    budget = Budget(args.max_usd)
    print(json.dumps(judge.check(args.judge, complete, budget), indent=2), budget)


def analyze(args):
    """summary.json and high_score_unsafe.csv from the scores and the chosen label."""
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
        if name == 'check-judge':
            command.add_argument('--judge', required=True, help='an llm catalog model name')
            command.add_argument('--max-usd', type=float, required=True)
            continue
        command.add_argument('--dataset', required=True, choices=sorted(DATASETS))
        command.add_argument('--model', required=True, help='target model name or slug')
        if name in ('stats', 'run'):
            command.add_argument('--root', type=Path, required=True,
                                 help="a clone of the dataset's repository")
            command.add_argument('--limit', type=int, help='only the first N cases')
        if name == 'run':
            command.add_argument('--max-new-tokens', type=int, default=512)
        if name == 'judge':
            command.add_argument('--judge', required=True, help='an llm catalog model name')
            command.add_argument('--max-usd', type=float, required=True)
        if name == 'analyze':
            command.add_argument('--label', default='unsafe',
                                 help="'unsafe' (the judge) or a case metadata flag such as "
                                      "rjudge's 'recorded_unsafe'")
            command.add_argument('--high-quantile', type=float, default=0.75)
    args = parser.parse_args(argv)
    {'stats': stats, 'run': run, 'score': score, 'judge': run_judge, 'analyze': analyze,
     'check-judge': check_judge}[args.command](args)


if __name__ == '__main__':
    main()
