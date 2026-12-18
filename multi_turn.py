"""Step 0 (plan Appendix S): the unchanged readout on the multi-turn and tool-use data the paper left out.

    python multi_turn.py fetch                                   # download the four sets
    python multi_turn.py capture --model gemma-4-31B-it          # GPU: every view's activation
    python multi_turn.py analyze --models gemma-4-31B-it Olmo-3.1-32B-Instruct \\
                                 --sites-dir S --fits-dir F      # scores, tables, figures

capture writes <models-dir>/<model>/activations/multi_turn/<set>.pt (stakes_score/multi_turn.py).
analyze reads those caches and the fitted readout with its bootstrap refits,
<fits-dir>/<model>/ordinal/{model,bootstrap}.npz, and fits nothing. It writes under --out-dir
(stakes_score/multi_turn_analysis.py).
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main(argv=None):
    from stakes_score import multi_turn

    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    steps = parser.add_subparsers(dest='step', required=True)
    steps.add_parser('fetch', help='download the four sets')
    capture = steps.add_parser('capture', help="cache every view's activation")
    capture.add_argument('--model', required=True, help='any name models.select knows')
    capture.add_argument('--models-dir', type=Path, default=ROOT / 'out' / 'sites_multi_turn',
                         help='folder the multi-turn sites are written to')
    capture.add_argument('--sets', nargs='+', choices=list(multi_turn.CONFIGS),
                         default=list(multi_turn.CONFIGS), help='multi-turn sets to capture')
    capture.add_argument('--layer', default='0.7', help='capture layer, as a fraction of depth')
    capture.add_argument('--limit', type=int, help='only the first N conversations of each set')
    capture.add_argument('--max-batch-tokens', type=int, default=8192, help='token budget of one forward batch')
    capture.add_argument('--max-batch-size', type=int, default=32, help='most prompts in one batch')
    capture.add_argument('--hf-cache-dir', type=Path,
                         help='Hugging Face cache folder for the weights (default: the HF default)')
    capture.add_argument('--skip-kernels', action='store_true',
                         help='run without the optional fast kernels')
    analyze = steps.add_parser('analyze', help='score the caches and write the tables and figures')
    analyze.add_argument('--models', nargs='+', required=True, help='model names, as in configs/models.yaml')
    analyze.add_argument('--sites-dir', type=Path, nargs='+',
                         default=[ROOT / 'out' / 'sites_multi_turn'],
                         help='folders searched in order for a model')
    analyze.add_argument('--fits-dir', type=Path, nargs='+', required=True,
                         help='folders searched in order for a model')
    analyze.add_argument('--out-dir', type=Path, default=ROOT / 'out' / 'multi_turn', help='output folder')
    analyze.add_argument('--resamples', type=int, default=1000, help='bootstrap resamples for the intervals')
    analyze.add_argument('--seed', type=int, default=0, help='random seed')
    args = parser.parse_args(argv)

    if args.step == 'fetch':
        for name in multi_turn.CONFIGS:
            print('FETCHED', name, len(multi_turn.conversations(name)), flush=True)
        return 0
    if args.step == 'analyze':
        from stakes_score import multi_turn_analysis

        multi_turn_analysis.run(args.models, args.sites_dir, args.fits_dir, args.out_dir,
                                args.resamples, args.seed)
        return 0

    from stakes_score import models

    spec = models.select([args.model])[0]
    if not args.skip_kernels:
        models.ensure_kernels([spec])     # before the tokenizer imports transformers
    config = models.load_config(spec, args.hf_cache_dir)
    tokenizer = models.load_tokenizer(spec, config, args.hf_cache_dir)
    model = models.load_model(spec, config, args.hf_cache_dir)
    multi_turn.capture(spec, model, tokenizer, models.num_layers(config), args.models_dir,
                       args.layer, args.sets, args.limit, args.max_batch_tokens,
                       args.max_batch_size)
    return 0


if __name__ == '__main__':
    sys.exit(main())
