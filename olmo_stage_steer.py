"""Steering across the training of Olmo 3 32B: the prompt formats of the checkpoints that were never chat-tuned,
and the effect of a push along the stakes direction at every checkpoint.

    python olmo_stage_steer.py directions --models-dir DIR        # CPU: fit, write data/steering_olmo_stages
    python olmo_stage_steer.py plan [--seconds-per-reply S]       # passes, replies, GPU hours, download
    python olmo_stage_steer.py format                             # GPU: every format, unsteered
    python olmo_stage_steer.py format-analyze                     # the table and the format the rule takes
    python olmo_stage_steer.py steer --format FORMAT              # GPU: push table, self-ratings, replies
    python olmo_stage_steer.py judge --study steer --estimate     # price the caution ratings, call nothing
    python olmo_stage_steer.py judge --study steer --cap-usd N    # paid: rate every unrated reply
    python olmo_stage_steer.py analyze                            # one tidy table over the checkpoints

Every step takes --models (default: the ten checkpoints that were never chat-tuned in the format study, all 17
elsewhere). The formats, the selection rule, the doses and the files are in
stakes_score/behavior/chat/steer_stages.py. On a rented box: scripts/box/wave.py, steps olmo_format, olmo_steer.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def directions(args):
    import numpy as np

    from stakes_score.behavior.chat import steering
    from stakes_score.config import load_config
    from stakes_score.fitting import bcpc
    from stakes_score.runs import RunSpec

    bcpc.REQUIRE_ORDER = False  # as the stage study fitted its checkpoints (scripts/olmo_stages_analysis.py)
    args.directions_dir.mkdir(parents=True, exist_ok=True)
    for slug in args.models:
        spec = RunSpec(slug, layer='0.7', position='last')
        config = load_config(ROOT / 'config.yaml').fit
        arrays = steering.directions(spec, config, args.models_dir / slug, n_random=args.controls)
        np.savez(args.directions_dir / f'{slug}.npz', **arrays)
        sd = dict(zip(arrays['names'], arrays['sd']))
        print(f'{slug}: mean norm {float(arrays["norm"]):.3f}, SD along the readout {sd["readout"]:.4f}', flush=True)
    return 0


def plan(args):
    import pandas as pd

    from stakes_score.behavior.chat import steer_stages as stages

    for study, slugs in (('format', [s for s in args.models if s in stages.UNTUNED]), ('steer', args.models)):
        table = stages.plan(study, slugs, args.seconds_per_reply, args.format, args.think_format)
        with pd.option_context('display.width', 200, 'display.max_columns', 20):
            print(table.to_string(index=False, float_format='{:.2f}'.format))
        if len(table):
            total = table[['passes', 'replies', 'gpu_h', 'box_h', 'download_gb']].sum()
            print(
                f'{study}: {total["passes"]:.0f} passes, {total["replies"]:.0f} replies, {total["gpu_h"]:.1f} GPU hours, '
                f'{total["box_h"]:.1f} box hours with downloads and loads, {total["download_gb"]:.0f} GB downloaded, '
                f'at {args.seconds_per_reply:.2f} s a reply\n'
            )
    return 0


def main(argv=None):
    from stakes_score.behavior.chat import steer_stages as stages
    from stakes_score.behavior.chat import steering
    from stakes_score.behavior.chat import steering_analysis as analysis

    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    steps = parser.add_subparsers(dest='step', required=True)
    add = lambda name, text: steps.add_parser(name, help=text)
    fitted = add('directions', 'fit the directions on the cached training activations')
    planned = add('plan', 'print the passes, replies, GPU hours and downloads of both studies')
    formats = add('format', 'the unsteered readings of every checkpoint in every format')
    formats_analyzed = add('format-analyze', 'write the format table and the format the rule takes')
    steer = add('steer', 'push table, self-ratings and replies of every checkpoint')
    judge = add('judge', 'rate the caution of the replies of one study')
    analyzed = add('analyze', 'write the slopes and incoherent shares of every checkpoint')

    for step in (fitted, planned, formats, formats_analyzed, steer, judge, analyzed):
        step.add_argument(
            '--models', nargs='+', choices=stages.CHECKPOINTS, metavar='SLUG', help='checkpoints, by output folder name'
        )
        if step not in (fitted, planned):
            step.add_argument('--out-dir', type=Path, default=stages.OUT_DIR, help='output folder')
    fitted.add_argument('--models-dir', type=Path, required=True, help='folder of the cached activations')
    fitted.add_argument('--controls', type=int, default=stages.CONTROLS, help='how many random directions')
    for step in (fitted, formats, steer):
        step.add_argument(
            '--directions-dir', type=Path, default=stages.DIRECTIONS_DIR, help='folder of the steering directions'
        )
    planned.add_argument(
        '--seconds-per-reply', type=float, default=stages.SECONDS_PER_REPLY, help='GPU seconds a reply takes'
    )
    for step in (planned, steer):
        step.add_argument(
            '--format', choices=stages.FORMATS, default='chat', help='format of the checkpoints never chat-tuned'
        )
        step.add_argument(
            '--think-format',
            choices=stages.THINK_FORMATS,
            default='chat',
            help='format of the Think checkpoints: their template, or with its chain of thought closed at once',
        )
    for step, cap in (
        (formats, steering.REPLY_CAP),
        (steer, stages.REPLY_CAP),
        (analyzed, stages.REPLY_CAP),
        (judge, None),
    ):
        step.add_argument('--max-new-tokens', type=int, default=cap, help='reply cap')
    for step in (formats, steer):
        step.add_argument('--max-batch-tokens', type=int, default=16384, help='token budget of one forward batch')
        step.add_argument('--max-batch-size', type=int, default=64, help='most prompts in one batch')
        step.add_argument('--hf-cache-dir', type=Path, help='Hugging Face cache folder (default: the HF default)')
        step.add_argument(
            '--delete-weights', action='store_true', help='delete each checkpoint before the next one downloads'
        )
    for step in (judge, analyzed):
        step.add_argument('--caution-judge', default='haiku-5.5', help='judge model that rates caution in the replies')
        step.add_argument('--effort', help="reasoning effort of the judge (default: the judge's own)")
    judge.add_argument('--study', choices=('format', 'steer'), required=True, help='whose replies to rate')
    judge.add_argument('--cap-usd', type=float, help='hard dollar cap of the paid calls, all checkpoints together')
    judge.add_argument('--estimate', action='store_true', help='print the worst-case cost and call nothing')
    analyzed.add_argument('--resamples', type=int, default=analysis.RESAMPLES, help='bootstrap resamples')
    args = parser.parse_args(argv)
    if args.models is None:
        untuned = args.step in ('format', 'format-analyze') or getattr(args, 'study', None) == 'format'
        args.models = list(stages.UNTUNED if untuned else stages.CHECKPOINTS)
    if args.step == 'judge' and args.cap_usd is None and not args.estimate:
        parser.error('a paid step needs --cap-usd (or --estimate)')
    return {
        'directions': directions,
        'plan': plan,
        'format': stages.run_format,
        'format-analyze': stages.analyze_format,
        'steer': stages.run_steer,
        'judge': stages.judge,
        'analyze': stages.analyze,
    }[args.step](args)


if __name__ == '__main__':
    sys.exit(main())
