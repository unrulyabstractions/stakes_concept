"""The paper's prompts read after a WildChat excerpt of 0 to 8,000 tokens (stakes_score/prefix_context.py).

    python prefix_context.py build --wildchat out/prefix_context/wildchat/data/*.parquet   # local: the records
    python prefix_context.py plan --models Qwen3.8-27B Mistral-Small-3.2-24B-Instruct-2506 gemma-4-31B-it
    python prefix_context.py capture --model gemma-4-31B-it                                  # GPU: every bin's caches
    python prefix_context.py analyze --models ...                                            # local: tables

build writes <root>/records.jsonl.gz (WildChat text: keep it under out/, never commit it). plan prints each model's
prompt and token totals per bin from its own tokenizer, and the box hours and dollars at a prefill rate. capture
reads the records file (copied to the box), not WildChat.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_ROOT = ROOT / 'out' / 'prefix_context'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    steps = parser.add_subparsers(dest='step', required=True)
    build = steps.add_parser('build', help='assemble every bin\'s records from WildChat')
    build.add_argument('--wildchat', type=Path, nargs='+', required=True, help='WildChat parquet files')
    build.add_argument('--pool', type=int, default=None, help='conversations read from the files, at most')
    build.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    plan = steps.add_parser('plan', help='token totals and price per model')
    plan.add_argument('--models', nargs='+', required=True)
    plan.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    plan.add_argument('--tokens-per-second', type=float, nargs='+', default=[3000.0, 540.0])
    plan.add_argument('--dollars-per-hour', type=float, default=0.95)
    plan.add_argument('--setup-hours', type=float, default=0.4, help='per box: clone, venv, weights')
    capture = steps.add_parser('capture', help="cache every bin's activations for one model")
    capture.add_argument('--model', required=True)
    capture.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    capture.add_argument('--bins', type=int, nargs='+')
    capture.add_argument('--layer', default='0.7')
    capture.add_argument('--max-batch-tokens', type=int, default=32768)
    capture.add_argument('--max-batch-size', type=int, default=128)
    capture.add_argument('--hf-cache-dir', type=Path)
    capture.add_argument('--skip-kernels', action='store_true')
    analyze = steps.add_parser('analyze', help='tables of every model (stakes_score/prefix_context_analysis.py)')
    analyze.add_argument('--models', nargs='+', required=True)
    analyze.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    analyze.add_argument(
        '--fits-dir',
        type=Path,
        nargs='+',
        default=[ROOT / 'out' / 'paper_tables' / d for d in ('core', 'anchor', '.', 'llama')],
        help='folders searched in order for <model>/ordinal/model.npz',
    )
    analyze.add_argument('--config', type=Path, default=ROOT / 'config.yaml', help='its fit section is refitted')
    analyze.add_argument('--multi-turn-dir', type=Path, default=ROOT / 'out' / 'sites_multi_turn')
    analyze.add_argument('--agent-sites-dir', type=Path, default=ROOT / 'out' / 'sites_e1')
    analyze.add_argument('--behavior-dir', type=Path, default=ROOT / 'out' / 'behavior' / 'agent')
    analyze.add_argument('--out-dir', type=Path, default=DEFAULT_ROOT / 'analysis')
    analyze.add_argument('--bins', type=int, nargs='+', help="default: every bin that holds the model's caches")
    args = parser.parse_args(argv)

    from stakes_score import models, prefix_context as pc

    records_path = args.root / 'records.jsonl.gz'
    if args.step == 'build':
        pool = pc.wildchat_conversations(sorted(args.wildchat), args.pool)
        print(f'WildChat: {len(pool):,} conversations pass the filters', flush=True)
        built = pc.build(
            pc.prompt_sets(), pool, pc.reference_tokenizer(), lengths_cache=args.root / 'candidate_lengths.jsonl'
        )
        pc.write_records(records_path, built)
        for b, sets in built.items():
            print(f'bin {b}: {sum(map(len, sets.values())):,} prompts', flush=True)
        print(f'wrote {records_path} sha256 {pc.digest(records_path)}', flush=True)
        return 0
    if args.step == 'analyze':
        from stakes_score import multi_turn_analysis, prefix_context_analysis as pca_
        from stakes_score.config import load_config

        fit_config = load_config(args.config).fit
        for name in args.models:
            fits = multi_turn_analysis.find(args.fits_dir, name, 'ordinal', 'model.npz').parents[1]
            bins = tuple(
                args.bins or (b for b in pc.BINS if (pc.cache_dir(args.root, b, name) / 'activations').is_dir())
            )
            print(f'{name}: fit {fits}, bins {bins}', flush=True)
            pca_.run(
                name,
                args.root,
                fits.parent,
                fit_config,
                args.out_dir,
                args.multi_turn_dir,
                args.agent_sites_dir,
                args.behavior_dir,
                bins,
            )
        return 0
    built = pc.read_records(records_path)
    if args.step == 'plan':
        total = {}
        for name in args.models:
            spec = models.select([name])[0]
            tokenizer = models.load_tokenizer(spec, models.load_config(spec, None), None)
            totals = pc.token_totals(built, tokenizer)
            total[spec.slug] = sum(t for _, t in totals.values())
            for b, (n, t) in totals.items():
                print(f'{spec.slug}\tbin {b}\t{n:,} prompts\t{t:,} tokens\t{t / max(n, 1):,.0f} per prompt')
            print(f'{spec.slug}\tall\t{total[spec.slug]:,} tokens', flush=True)
        for rate in args.tokens_per_second:
            hours = {m: t / rate / 3600 + args.setup_hours for m, t in total.items()}
            print(
                f'at {rate:,.0f} tokens/s: '
                + ', '.join(f'{m} {h:.2f} h' for m, h in hours.items())
                + f'; total {sum(hours.values()):.2f} h = ${sum(hours.values()) * args.dollars_per_hour:.2f}'
                f' at ${args.dollars_per_hour}/h'
            )
        return 0

    spec = models.select([args.model])[0]
    if not args.skip_kernels:
        models.ensure_kernels([spec])
    config = models.load_config(spec, args.hf_cache_dir)
    tokenizer = models.load_tokenizer(spec, config, args.hf_cache_dir)
    model = models.load_model(spec, config, args.hf_cache_dir)
    pc.capture(
        spec,
        model,
        tokenizer,
        models.num_layers(config),
        args.root,
        built,
        args.bins or pc.BINS,
        args.layer,
        args.max_batch_tokens,
        args.max_batch_size,
    )
    return 0


if __name__ == '__main__':
    sys.exit(main())
