"""Ask each model which of two tasks has higher stakes, and to rate each task from 1 to 7.

    python stated_preference.py sample --models gemma-4-31B-it --fits-dir out/paper_tables   # CPU: the task sample
    python stated_preference.py plan                                    # prompts, tokens, box minutes, dollars
    python stated_preference.py ask --model gemma-4-31B-it              # GPU: one forward pass a prompt
    python stated_preference.py analyze --models gemma-4-31B-it         # CPU: scores, agreement, intervals

The prompts, readings and files are described in stakes_score/stated_preference/, and the settings are in
configs/stated_preference.yaml. `sample` writes data/stated_preference/<model>/, which must be in the commit before a
rented box runs `ask` (the stage `stated_preference` of scripts.box.wave).
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / 'configs' / 'stated_preference.yaml'
SAMPLE_DIR = ROOT / 'data' / 'stated_preference'
OUT_DIR = ROOT / 'out' / 'stated_preference'


def main(argv=None):
    from stakes_score.stated_preference import plan, run
    from stakes_score.stated_preference.config import load_settings

    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    steps = parser.add_subparsers(dest='step', required=True)
    sampled = steps.add_parser('sample', help="draw each model's task sample from its cross-fitted s_hat")
    planned = steps.add_parser('plan', help='count the prompts and tokens and price the boxes, without weights')
    asked = steps.add_parser('ask', help='ask one model every comparison and rating')
    analyzed = steps.add_parser('analyze', help='fit the Bradley-Terry scores and write the agreement')
    for step in (sampled, planned, analyzed):
        step.add_argument('--models', nargs='+', help="names that models.select knows (default: the paper's nine)")
    asked.add_argument('--model', required=True, help='a name that models.select knows')
    for step in (sampled, planned, asked, analyzed):
        step.add_argument('--config', type=Path, default=CONFIG, help='settings file')
        step.add_argument('--sample-dir', type=Path, default=SAMPLE_DIR, help='folder of the task samples')
    for step in (asked, analyzed):
        step.add_argument('--out-dir', type=Path, default=OUT_DIR, help='output folder')
    sampled.add_argument(
        '--fits-dir', type=Path, required=True, help='folder with one <model>/pca and <model>/ordinal per model'
    )
    planned.add_argument('--usd-per-gpu-hour', type=float, default=plan.USD_PER_GPU_HOUR, help='price of one card')
    asked.add_argument('--limit', type=int, help='smoke run: the first prompts of each variant, under <out-dir>/smoke')
    asked.add_argument('--hf-cache-dir', type=Path, help='Hugging Face cache folder (default: the HF default)')
    asked.add_argument('--skip-kernels', action='store_true', help='run without the optional fast kernels')
    analyzed.add_argument('--skip-bootstrap', action='store_true', help='no bootstrap refits, so no intervals')
    args = parser.parse_args(argv)

    from stakes_score import models

    settings = load_settings(args.config)
    if args.step == 'ask':
        spec = models.select([args.model])[0]
        if not args.skip_kernels:
            models.ensure_kernels([spec])
        out_dir = args.out_dir / 'smoke' if args.limit else args.out_dir
        run.ask(settings, spec, args.sample_dir, out_dir, args.hf_cache_dir, args.limit)
        return 0

    import pandas as pd

    slugs = [spec.slug for spec in models.select(args.models or plan.PAPER_MODELS)]
    if args.step == 'sample':
        from stakes_score.config import load_config

        fit = load_config(ROOT / 'config.yaml').fit
        for slug in slugs:
            run.sample(settings, fit, slug, args.fits_dir, args.sample_dir)
        return 0
    if args.step == 'plan':
        table = plan.plan(settings, args.models, args.sample_dir, args.usd_per_gpu_hour)
        print(table.to_string(index=False, float_format=lambda v: f'{v:.3f}' if v < 1 else f'{v:.1f}'))
        print(
            f'total {int(table["passes"].sum()):,} passes, {table["box_min"].sum() / 60:.1f} box hours, '
            f'${table["usd"].sum():.2f} at ${args.usd_per_gpu_hour}/h a card, {plan.SETUP_MINUTES} min of setup a box'
        )
        return 0
    if args.skip_bootstrap:
        settings = settings.without_bootstrap()
    table = pd.DataFrame([run.analyze(settings, slug, args.sample_dir, args.out_dir) for slug in slugs])
    table.to_csv(args.out_dir / 'table.csv', index=False)
    print(table.to_string(index=False, float_format=lambda v: f'{v:.3f}'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
