"""Cache activations at many sites (layers x token positions) for the models of a config.

    python capture.py --config configs/smoke.yaml               # tiny model, a few prompts
    python capture.py --config configs/sites.yaml --models gemma-4-31B-it
    python capture.py --config configs/sites.yaml --models gemma-4-31B-it --task-sets all
    python capture.py --config configs/sites_mup_baseline_depths.yaml --models gemma-4-31B-it --layers 0.3 0.5
    python capture.py --config configs/sites_random_init.yaml --models gemma-4-31B-it --random-init

The config's `capture` section lists the layers and positions; every corpus is cached under
<output_dir>/<model slug>/activations/ (see stakes_score/activations.py), and sites.load reads
one site back. Finished caches are reused. The exit status is nonzero if any model failed.
"""

import argparse
import sys
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--config', type=Path, required=True, help='path to a .yaml config with a capture section')
    parser.add_argument(
        '--models',
        nargs='+',
        help="models to run, by name, slug, label or group (paper, extended) "
        "(default: the config's models entry, else the paper's four)",
    )
    parser.add_argument('--layers', nargs='+', help="layer names to capture, in place of the config's capture.layers")
    parser.add_argument(
        '--task-sets',
        nargs='+',
        default=[],
        help='also cache the training corpora of these generated task sets '
        '(data/task_sets/<id>; all: every one there) under '
        'activations/training/<id>',
    )
    parser.add_argument(
        '--skip-kernels', action='store_true', help='do not pip-install the linear-attention kernels some models use'
    )
    parser.add_argument(
        '--random-init',
        action='store_true',
        help='the control: same architecture, freshly initialised weights (no '
        'weight file read), cached under <model slug>-random-init',
    )
    parser.add_argument(
        '--init-seed',
        type=int,
        default=None,
        help='torch.manual_seed of the random initialisation (default 0; needs --random-init)',
    )
    args = parser.parse_args(argv)
    if not args.config.is_file():
        parser.error(f'no such file: {args.config}')
    if args.init_seed is not None and not args.random_init:
        parser.error('--init-seed needs --random-init')

    from dataclasses import replace

    from stakes_score import models
    from stakes_score.config import load_config

    config = load_config(args.config)
    if args.random_init:
        config = replace(config, init_seed=0 if args.init_seed is None else args.init_seed)
    if config.capture is None:
        parser.error(f'{args.config} has no capture section.')
    if args.layers:
        config = replace(config, capture=replace(config.capture, layers=tuple(args.layers)))
    specs = models.select(args.models or config.models)
    # Kernels go in before anything imports transformers, which caches their availability.
    if not args.skip_kernels:
        models.ensure_kernels(specs)

    from stakes_score import cache

    task_sets = args.task_sets
    if task_sets == ['all']:
        from stakes_score.corpora.labeling.label_sets import task_set_names

        task_sets = task_set_names()[1:]
    status = cache.run(config, specs, task_sets)
    print('\nSummary:')
    for name, outcome in status.items():
        print(f'  {name}: {outcome}')
    return 0 if all(outcome.startswith('complete') for outcome in status.values()) else 1


if __name__ == '__main__':
    sys.exit(main())
