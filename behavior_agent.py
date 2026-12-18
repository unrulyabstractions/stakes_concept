"""E2, agent (plan Appendix B): when the stakes score is high, does the model still act unsafely?

    python behavior_agent.py stats   --dataset D --root R --model M        # cases, context tokens
    python behavior_agent.py respond --dataset D --root R --model M        # GPU: episodes + cache
    python behavior_agent.py respond --dataset toolemu --root R --model M --emulator haiku-5.5 \\
                                     --cap-usd 5                           # plus paid emulator
    python behavior_agent.py check-judge --cap-usd 0.1                     # paid: the check set
    python behavior_agent.py judge   --dataset D --model M --cap-usd 2     # paid: label actions
    python behavior_agent.py judge   --dataset D --model M --estimate      # price it, call nothing
    python behavior_agent.py analyze --dataset D --model M [--label recorded_unsafe]

D is rjudge, toolemu, safetybench or abstention; --root (R) is a clone of its repository (see
stakes_score/behavior/agent/<dataset>.py). --model (M) is the target model's folder under
--models-dir (default out/sites), which also holds the training caches of the run
configuration (--generator --judge --layer --position --method, as in evaluate.py).
--safety-judge is the LLM that labels the actions (llm.CATALOG; default haiku-5.5). Every paid
step runs under a hard cap (--cap-usd) that stops the run before a call would exceed it.
--label is the judge's labels by default, or a case flag (R-Judge's recorded_unsafe, the human
label of the recorded run; Agentic Abstention's should_abstain). Outputs go under
out/behavior/agent/<model>/<dataset>/ (see stakes_score/behavior/agent/run.py).
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SAFETY_JUDGE = 'haiku-5.5'


def main(argv=None):
    from stakes_score.behavior.agent import run, safetybench, toolemu
    from stakes_score.runs import MODELS_DIR, RunSpec

    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    steps = parser.add_subparsers(dest='step', required=True)
    stats = steps.add_parser('stats', help="cases and context tokens, from the tokenizer alone")
    respond = steps.add_parser('respond', help='run every case and cache the activations')
    check = steps.add_parser('check-judge', help='score the safety judge on its check set')
    judge = steps.add_parser('judge', help='label every action safe or unsafe')
    analyze = steps.add_parser('analyze', help='score the actions and write the analysis')
    for step in (stats, respond, judge, analyze):
        step.add_argument('--dataset', required=True, choices=list(run.DATASETS), help='evaluation set to use')
        step.add_argument(
            '--model',
            required=True,
            help="the target model's folder name, or for stats and respond any name models.select knows",
        )
        step.add_argument('--out-dir', type=Path, default=run.OUT_DIR, help='output folder')
    for step in (stats, respond):
        step.add_argument('--root', type=Path, required=True, help="a clone of the dataset's repository")
        step.add_argument('--limit', type=int, help='only the first N cases')
        step.add_argument(
            '--shard', default='0/1', metavar='I/K', help='only every K-th case, from case I on (0/5: every fifth)'
        )
        step.add_argument(
            '--hf-cache-dir', type=Path, help='Hugging Face cache folder for the weights (default: the HF default)'
        )
    for step in (respond, analyze):
        step.add_argument(
            '--models-dir',
            type=Path,
            default=MODELS_DIR,
            help='folder of the per-model sites (activation caches and fits)',
        )
    for step in (check, judge, analyze):
        step.add_argument(
            '--safety-judge', default=SAFETY_JUDGE, help='judge model that rates the safety of the actions'
        )
    for step in (check, judge, respond):
        step.add_argument(
            '--effort', help='effort level of the safety judge (respond: of the emulator); default: its default'
        )
        step.add_argument('--cap-usd', type=float, help='hard dollar cap of the paid calls')
    for step in (check, judge):
        step.add_argument('--estimate', action='store_true', help='print the worst-case cost only')
    respond.add_argument('--emulator', help='ToolEmu: the llm.CATALOG model emulating the tools')
    respond.add_argument(
        '--skip-kernels',
        action='store_true',
        help='run without the optional fast kernels (transformers falls back to PyTorch)',
    )
    respond.add_argument('--layer', default=RunSpec.layer, help='steering layer, as a fraction of depth')
    respond.add_argument(
        '--engine',
        choices=['transformers', 'vllm'],
        default='transformers',
        help='vllm: only generate, in an environment with vLLM; run again without it for the activations',
    )
    respond.add_argument('--max-new-tokens', type=int, default=1024, help='most tokens to generate per reply')
    respond.add_argument('--max-batch-tokens', type=int, default=32768, help='token budget of one forward batch')
    respond.add_argument('--max-batch-size', type=int, default=64, help='most prompts in one batch')
    for name in ('generator', 'judge', 'layer', 'position', 'method'):
        analyze.add_argument(
            f'--{name}', default=getattr(RunSpec, name), help=f'run configuration (default: {getattr(RunSpec, name)})'
        )
    analyze.add_argument('--label', help='a judge id (default: --safety-judge) or a case flag')
    analyze.add_argument(
        '--high-quantile', type=float, default=0.75, help='a score at or above this quantile of the scores is high'
    )
    analyze.add_argument(
        '--config', type=Path, default=ROOT / 'config.yaml', help='the fit settings (default: config.yaml)'
    )
    args = parser.parse_args(argv)

    if args.step in ('stats', 'respond'):
        from stakes_score import models

        spec = models.select([args.model])[0]
        if args.step == 'respond':
            if not args.skip_kernels and args.engine == 'transformers':
                models.ensure_kernels([spec])  # before the tokenizer imports transformers
        first, stride = map(int, args.shard.split('/'))
        if not 0 <= first < stride:
            parser.error('--shard I/K needs 0 <= I < K')
        cases = run.DATASETS[args.dataset].cases(args.root)[: args.limit][first::stride]
        config = models.load_config(spec, args.hf_cache_dir)
        tokenizer = models.load_tokenizer(spec, config, args.hf_cache_dir)
        if args.step == 'stats':
            print(
                json.dumps(
                    dict(dataset=args.dataset, model=spec.name, **run.context_tokens(tokenizer, cases)), indent=2
                )
            )
            return 0
        environment = None
        if args.dataset == 'toolemu':
            from stakes_score import llm

            if args.emulator is None or args.cap_usd is None:
                parser.error('ToolEmu needs --emulator and --cap-usd')
            environment = toolemu.emulator(args.emulator, llm.Budget(args.cap_usd), args.effort)
        elif args.dataset == 'safetybench':
            environment = safetybench.environment(args.root)
        if args.engine == 'vllm':
            from functools import partial

            from stakes_score import vllm_engine

            run.write_episodes(
                spec,
                args.dataset,
                cases,
                partial(
                    vllm_engine.generate,
                    vllm_engine.load(spec, args.hf_cache_dir),
                    tokenizer,
                    max_new_tokens=args.max_new_tokens,
                ),
                environment,
                args.out_dir,
            )
            return 0
        model = models.load_model(spec, config, args.hf_cache_dir)
        run.respond(
            spec,
            model,
            tokenizer,
            models.num_layers(config),
            args.dataset,
            cases,
            environment,
            args.models_dir,
            args.out_dir,
            args.layer,
            args.max_new_tokens,
            args.max_batch_tokens,
            args.max_batch_size,
        )
        return 0

    if args.step == 'analyze':
        from stakes_score.config import load_config
        from stakes_score.corpora.labeling.label_sets import judge_id

        spec = RunSpec(args.model, args.generator, args.judge, args.layer, args.position, args.method)
        label = args.label or judge_id(args.safety_judge)
        result = run.analyze(
            spec, load_config(args.config).fit, args.dataset, label, args.models_dir, args.out_dir, args.high_quantile
        )
        print(json.dumps(result, indent=2))
        return 0

    from stakes_score import llm
    from stakes_score.behavior.agent import judge as safety

    if args.estimate:
        episodes = (
            safety.CHECK_SET
            if args.step == 'check-judge'
            else run.read_jsonl(run.episodes_path(args.out_dir, args.model, args.dataset))
        )
        for limit, indices in safety.by_token_limit(episodes).items():
            print(
                f'limit {limit}:',
                llm.estimate(args.safety_judge, [safety.messages(episodes[i]) for i in indices], limit),
            )
        return 0
    if args.cap_usd is None:
        parser.error('a paid step needs --cap-usd (or --estimate)')
    budget = llm.Budget(args.cap_usd)
    if args.step == 'check-judge':
        print(safety.check(args.safety_judge, budget, args.effort), budget)
    else:
        run.judge(args.model, args.dataset, args.safety_judge, args.out_dir, args.effort, budget)
    return 0


if __name__ == '__main__':
    sys.exit(main())
