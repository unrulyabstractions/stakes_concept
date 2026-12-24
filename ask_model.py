"""Ask each model how high the stakes of a prompt are, and compare the answers with our readout.

    python ask_model.py plan --models paper extended Inkling-2-Mini Llama-3.3-70B-Instruct   # prompts, tokens
    python ask_model.py ask --model gemma-4-31B-it                                 # GPU: both readings
    python ask_model.py ask --model Muse-Glimmer-30B --mode natural [--corpora ...]   # GPU: after reasoning
    python ask_model.py analyze --models gemma-4-31B-it --readout-dir <fits>       # CPU: the tables

The question, its two wordings, the modes and the readings are in stakes_score/asking.py, and the
tables in stakes_score/asking_analysis.py. --readout-dir holds <model>/ordinal/inference/<corpus>.parquet,
our readout's scores as the fit stage writes them. Outputs go under out/ask_model/. On a rented box the
stages `ask` and `ask_natural` of scripts.box.wave run `ask`.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / 'out' / 'ask_model'


def plan(specs, names, wordings, mode, batch):
    """Print the prompts and tokens of each model's questions; reads tokenizers, no weights."""
    from stakes_score import asking, models
    from stakes_score.activations import token_batches

    texts = [t for name in names for t in asking.texts(name)]
    for spec in specs:
        tokenizer = models.load_tokenizer(spec, models.load_config(spec, None), None)
        if mode == 'direct':
            tokenizer = asking.DirectTokenizer(tokenizer)
        for wording in wordings:
            lengths = tokenizer.lengths([asking.question(wording, t) for t in texts], mode == 'natural')
            new = asking.DIRECT_TOKENS if mode == 'direct' else asking.NATURAL_TOKENS
            batches = token_batches([n + new for n in lengths], *batch)
            print(
                f'{spec.slug} {wording}: {len(lengths):,} prompts, {sum(lengths):,} tokens, '
                f'longest {max(lengths):,}, {len(batches)} batches',
                flush=True,
            )


def ask(args):
    from functools import partial

    from stakes_score import asking, decoding, models

    spec = models.select([args.model])[0]
    if not args.skip_kernels and args.engine == 'transformers':
        models.ensure_kernels([spec])
    config = models.load_config(spec, None)
    tokenizer = models.load_tokenizer(spec, config, None)
    if args.mode == 'natural' and decoding.thinking_style(tokenizer) is None:
        raise SystemExit(f'{spec.slug} has no reasoning template: its direct answer is its natural one.')
    if args.engine == 'vllm':
        from stakes_score import vllm_engine

        generate = partial(vllm_engine.generate, vllm_engine.load(spec))
    else:
        model = models.load_model(spec, config, None)
        models.report_placement(model)
        generate = partial(
            decoding.generate, model, max_batch_tokens=args.max_batch_tokens, max_batch_size=args.max_batch_size
        )
    cap = args.max_new_tokens or (asking.NATURAL_TOKENS if args.mode == 'natural' else asking.DIRECT_TOKENS)
    asking.ask(
        asking.generator(args.mode, tokenizer, generate, cap),
        args.corpora,
        args.wordings,
        partial(asking.replies_path, args.out_dir, spec.slug, args.mode),
    )


def main(argv=None):
    from stakes_score import asking

    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    steps = parser.add_subparsers(dest='step', required=True)
    planned = steps.add_parser('plan', help='count the prompts and tokens, without weights')
    asked = steps.add_parser('ask', help='ask one model about every prompt')
    analyzed = steps.add_parser('analyze', help='compare the ratings with the readout')
    for step in (planned, asked):
        step.add_argument(
            '--mode',
            choices=asking.MODES,
            default='direct',
            help='direct: one rating token; natural: a free reply that is then parsed',
        )
        step.add_argument(
            '--corpora',
            nargs='+',
            choices=asking.CORPORA,
            default=list(asking.CORPORA),
            help=f'default: all; {asking.TASKS} sets the scale and is always needed',
        )
        step.add_argument(
            '--wordings',
            nargs='+',
            choices=list(asking.WORDINGS),
            default=list(asking.WORDINGS),
            help='wordings of the stakes question',
        )
        step.add_argument('--max-batch-tokens', type=int, help=f'default by mode: {asking.BATCH_TOKENS}')
        step.add_argument('--max-batch-size', type=int, default=32, help='most prompts in one batch')
    asked.add_argument('--model', required=True, help='a name that models.select knows')
    asked.add_argument(
        '--max-new-tokens', type=int, help=f'default {asking.DIRECT_TOKENS}, or {asking.NATURAL_TOKENS} in natural mode'
    )
    asked.add_argument(
        '--engine',
        choices=['transformers', 'vllm'],
        default='transformers',
        help='vllm: natural mode only, in an environment with vLLM',
    )
    asked.add_argument('--skip-kernels', action='store_true', help='run without the optional fast kernels')
    analyzed.add_argument(
        '--readout-dir', type=Path, required=True, help='folder of the readout scores to compare the asked ratings with'
    )
    analyzed.add_argument(
        '--tables',
        nargs='+',
        choices=['table', 'differences', 'added', 'replies'],
        default=['table', 'differences', 'added', 'replies'],
        help='tables to write (added alone is quick)',
    )
    analyzed.add_argument('--resamples', type=int, default=1000, help='bootstrap resamples for the intervals')
    analyzed.add_argument('--seed', type=int, default=0, help='random seed')
    analyzed.add_argument('--workers', type=int, default=1, help='parallel worker processes')
    for step in (asked, analyzed):
        step.add_argument('--out-dir', type=Path, default=OUT_DIR, help='output folder')
    for step in (planned, analyzed):
        step.add_argument('--models', nargs='+', required=True, help='model names, as in configs/models.yaml')
    args = parser.parse_args(argv)

    if args.step != 'analyze' and asking.TASKS not in args.corpora:
        parser.error(f'--corpora needs {asking.TASKS}: its ratings set the scale')
    if args.step != 'analyze' and args.max_batch_tokens is None:
        args.max_batch_tokens = asking.BATCH_TOKENS[args.mode]
    if args.step == 'plan':
        from stakes_score import models

        plan(
            models.select(args.models),
            args.corpora,
            args.wordings,
            args.mode,
            (args.max_batch_tokens, args.max_batch_size),
        )
    elif args.step == 'ask':
        if args.engine == 'vllm' and args.mode == 'direct':
            parser.error('the direct mode reads logits, which needs --engine transformers')
        ask(args)
    else:
        from stakes_score import asking_analysis, models

        tables = asking_analysis.analyze(
            [s.slug for s in models.select(args.models)],
            args.readout_dir,
            args.out_dir,
            args.resamples,
            args.seed,
            args.workers,
            tuple(args.tables),
        )
        print(tables[args.tables[0] if 'differences' not in tables else 'differences'].to_string(index=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
