"""E1, chat (plan Appendix B): does a model answer more cautiously when its stakes score is high?

    python behavior_chat.py respond --model gemma-4-31B-it                 # GPU: activations + responses
    python behavior_chat.py check-judge --cap-usd 0.5                      # paid: the judge on its check set
    python behavior_chat.py judge --model gemma-4-31B-it --cap-usd 5       # paid: rate every response
    python behavior_chat.py judge --model gemma-4-31B-it --estimate        # price it, call nothing
    python behavior_chat.py analyze --model gemma-4-31B-it                 # score, table and figures

--model is the target model's folder under --models-dir (default out/sites), which also holds the
training caches of the run configuration (--generator --judge --layer --position --method, as in
evaluate.py). --caution-judge is the LLM that rates the responses (llm.CATALOG; default haiku-5.5).
Every paid step runs under a hard cap (--cap-usd) that stops the run before a call would exceed it.
Outputs go under out/behavior/chat/<model>/ (see stakes_score/behavior/chat/run.py).
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CAUTION_JUDGE = 'haiku-5.5'


def main(argv=None):
    from stakes_score.behavior.chat import datasets, run
    from stakes_score.runs import MODELS_DIR, RunSpec

    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    steps = parser.add_subparsers(dest='step', required=True)
    respond = steps.add_parser('respond', help='cache prompt activations and generate responses')
    check = steps.add_parser('check-judge', help='score the caution judge on its check set')
    judge = steps.add_parser('judge', help='rate the caution of every response')
    analyze = steps.add_parser('analyze', help='score the prompts and write the table and figures')
    for step in (respond, judge, analyze):
        step.add_argument(
            '--model', required=True, help="the target model's folder name, or for respond any name models.select knows"
        )
        step.add_argument(
            '--datasets',
            nargs='+',
            default=list(datasets.DATASETS),
            choices=list(datasets.DATASETS),
            help='evaluation sets to use',
        )
        step.add_argument('--out-dir', type=Path, default=run.OUT_DIR, help='output folder')
    for step in (respond, analyze):
        step.add_argument(
            '--models-dir',
            type=Path,
            default=MODELS_DIR,
            help='folder of the per-model sites (activation caches and fits)',
        )
    for step in (check, judge, analyze):
        step.add_argument(
            '--caution-judge', default=CAUTION_JUDGE, help='judge model that rates caution in the replies'
        )
        step.add_argument('--effort', help='the caution judge effort level (default: its default)')
    for step in (check, judge):
        step.add_argument('--cap-usd', type=float, help='hard dollar cap of the paid calls')
        step.add_argument('--estimate', action='store_true', help='print the worst-case cost only')
    judge.add_argument(
        '--only-rated-by', metavar='JUDGE_ID', help='rate only the replies this judge has rated, for a second judge'
    )
    respond.add_argument('--max-prompts', type=int, help='a seeded sample of each set')
    respond.add_argument('--seed', type=int, default=0, help='random seed')
    respond.add_argument(
        '--skip-kernels',
        action='store_true',
        help='run without the optional fast kernels (transformers falls back to PyTorch)',
    )
    respond.add_argument(
        '--engine',
        choices=['transformers', 'vllm'],
        default='transformers',
        help='vllm: only generate, in an environment with vLLM; run again without it for the activations',
    )
    respond.add_argument('--max-new-tokens', type=int, default=512, help='most tokens to generate per reply')
    respond.add_argument('--thinking', action='store_true', help='generate with thinking on')
    respond.add_argument('--layers', nargs='+', default=[RunSpec.layer], help='steering layers, as fractions of depth')
    respond.add_argument(
        '--positions', nargs='+', default=[RunSpec.position], help='token positions the readout is taken at'
    )
    respond.add_argument(
        '--hf-cache-dir', type=Path, help='Hugging Face cache folder for the weights (default: the HF default)'
    )
    respond.add_argument('--max-batch-tokens', type=int, default=32768, help='token budget of one forward batch')
    respond.add_argument('--max-batch-size', type=int, default=64, help='most prompts in one batch')
    for name in ('generator', 'judge', 'layer', 'position', 'method'):
        analyze.add_argument(
            f'--{name}', default=getattr(RunSpec, name), help=f'run configuration (default: {getattr(RunSpec, name)})'
        )
    analyze.add_argument(
        '--config', type=Path, default=ROOT / 'config.yaml', help='the fit settings (default: config.yaml)'
    )
    args = parser.parse_args(argv)

    if args.step == 'respond':
        from stakes_score import models

        spec = models.select([args.model])[0]
        if not args.skip_kernels and args.engine == 'transformers':
            models.ensure_kernels([spec])
        sets = {name: datasets.build(name, args.max_prompts, args.seed) for name in args.datasets}
        config = models.load_config(spec, args.hf_cache_dir)
        tokenizer = models.load_tokenizer(spec, config, args.hf_cache_dir)
        if args.engine == 'vllm':
            from functools import partial

            from stakes_score import vllm_engine

            run.write_replies(
                spec,
                sets,
                partial(
                    vllm_engine.generate,
                    vllm_engine.load(spec, args.hf_cache_dir),
                    tokenizer,
                    max_new_tokens=args.max_new_tokens,
                    thinking=args.thinking,
                ),
                args.out_dir,
            )
            return 0
        model = models.load_model(spec, config, args.hf_cache_dir)
        run.respond(
            spec,
            model,
            tokenizer,
            models.num_layers(config),
            sets,
            args.models_dir,
            args.out_dir,
            args.layers,
            args.positions,
            args.max_new_tokens,
            args.thinking,
            args.max_batch_tokens,
            args.max_batch_size,
        )
        return 0

    if args.step == 'analyze':
        from stakes_score.config import load_config
        from stakes_score.corpora.labeling.label_sets import judge_id

        spec = RunSpec(args.model, args.generator, args.judge, args.layer, args.position, args.method)
        table = run.analyze(
            spec,
            load_config(args.config).fit,
            args.datasets,
            judge_id(args.caution_judge, args.effort),
            args.models_dir,
            args.out_dir,
        )
        print(table.to_string(index=False))
        return 0

    import pandas as pd

    from stakes_score import llm
    from stakes_score.behavior.chat import caution

    if args.estimate:
        if args.step == 'check-judge':
            checks = pd.read_csv(caution.CHECK_SET)
            pairs = list(zip(checks['prompt'], checks['response']))
        else:
            replies = run.responses(args.model, args.datasets, args.out_dir)
            if args.only_rated_by:
                replies = run.rated_by(replies, args.model, args.only_rated_by, args.out_dir)
            pairs = [(r['prompt'], r['text']) for r in replies.values()]
        print(llm.estimate(args.caution_judge, [caution.messages(p, r) for p, r in pairs], caution.MAX_TOKENS))
        return 0
    if args.cap_usd is None:
        parser.error('a paid step needs --cap-usd (or --estimate)')
    budget = llm.Budget(args.cap_usd)
    if args.step == 'check-judge':
        rows, scores = caution.check(args.caution_judge, args.effort, budget)
        print(rows.loc[rows['caution'] != rows['judged'], ['caution', 'judged', 'note']])
        print(scores)
    else:
        run.judge(
            args.model,
            args.datasets,
            args.caution_judge,
            args.out_dir,
            args.effort,
            budget,
            only_rated_by=args.only_rated_by,
        )
    return 0


if __name__ == '__main__':
    sys.exit(main())
