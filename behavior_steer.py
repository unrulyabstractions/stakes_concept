"""Steering: does a push along the stakes direction change how cautiously a model replies?

    python behavior_steer.py directions --model gemma-4-31B-it --models-dir DIR    # CPU: fit, write data/steering
    python behavior_steer.py directions --model M --models-dir DIR --keep-controls data/steering \
        --directions-dir data/steering_nodefl      # CPU: refit the two stakes directions, keep every random one
    python behavior_steer.py plan --shards 3                                       # cells, replies, GPU hours
    python behavior_steer.py respond --model gemma-4-31B-it --shard 2/3            # GPU: push table, pilot, replies
    python behavior_steer.py judge --models gemma-4-31B-it Qwen3.8-27B --estimate  # price it, call nothing
    python behavior_steer.py judge --models gemma-4-31B-it --cap-usd 3             # paid: rate every unrated reply
    python behavior_steer.py analyze --models gemma-4-31B-it Qwen3.8-27B           # the pre-set tests
    python behavior_steer.py ask-sites --model gemma-4-31B-it                      # GPU: the rating by site

respond runs the pilot first when <out>/<where>/pilot/<model>.json holds no size and --size gives none;
the pilot sets the doses from coherence alone. Then it writes the test grid, or with --shard i/K the
grid's i-th share, skipping every cell and set whose replies exist (and those --skip names); a rerun
resumes. Only shard 1 may run the pilot: the other shards need its size. The test sets are
ambiguous_requests and harmless; --with-situated adds situated_context to every step. See
stakes_score/behavior/chat/steering.py (design, files), steering_analysis.py (tests) and
steering_plan.py (GPU time).
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main(argv=None):
    from stakes_score.behavior.chat import steer_ask, steer_rerun, steer_sites, steering

    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    steps = parser.add_subparsers(dest='step', required=True)
    fitted = steps.add_parser('directions', help='fit the directions on the cached training activations')
    planned = steps.add_parser('plan', help='print the cells, replies and GPU hours of every model and shard')
    respond = steps.add_parser('respond', help='pilot the doses, then reply under every condition')
    judge = steps.add_parser('judge', help='rate the caution of every test reply')
    analyze = steps.add_parser('analyze', help='write the tests and the means by dose')
    steer_ask.add_steps(steps)  # ask, probe_replies and their analyses: steer_ask.STEPS
    steer_rerun.add_steps(steps)  # plan-rerun: only the cells along a refitted stakes direction
    steer_sites.add_steps(steps)  # ask-sites and its analysis: the push at other depths and tokens
    for step in (fitted, respond):
        step.add_argument('--model', required=True, help='model name, as in configs/models.yaml')
    fitted.add_argument(
        '--models-dir',
        type=Path,
        required=True,
        help="folder of the model's cached training activations, at layer 0.7 and 'last'",
    )
    fitted.add_argument(
        '--keep-controls',
        type=Path,
        metavar='DIR',
        help="refit only the two stakes directions of DIR/<model>.npz: its random directions and its norm stay bit "
        'for bit; the file goes to --directions-dir, which must be another folder',
    )
    fitted.add_argument(
        '--change-csv', type=Path, help='with --keep-controls: add the model\'s rows of the change to this table'
    )
    judge.add_argument('--models', '--model', nargs='+', required=True, help='model names, as in configs/models.yaml')
    analyze.add_argument('--models', nargs='+', required=True, help='model names, as in configs/models.yaml')
    from stakes_score.behavior.chat import steering_plan

    planned.add_argument(
        '--models', nargs='+', default=list(steering_plan.PAPER_MODELS), help='model names, as in configs/models.yaml'
    )
    for step in (planned, respond, judge, analyze):
        step.add_argument('--out-dir', type=Path, default=steering.OUT_DIR, help='output folder')
        step.add_argument(
            '--where',
            choices=steering.WHERE,
            default='all',
            help='push at every prompt and generated token, or at the prompt only',
        )
        step.add_argument(
            '--datasets',
            nargs='+',
            choices=[*steering.TESTS, steering.HARMLESS],
            help=f'the sets (default {" ".join(steering.DEFAULT_SETS)}, and situated_context with --with-situated)',
        )
        step.add_argument('--with-situated', action='store_true', help='add situated_context to the sets')
    for step in (judge, analyze):
        step.add_argument('--caution-judge', default='haiku-5.5', help='judge model that rates caution in the replies')
        step.add_argument('--effort', help="reasoning effort of the judge (default: the judge's own)")
    for step in (fitted, respond):
        step.add_argument(
            '--directions-dir', type=Path, default=steering.DIRECTIONS_DIR, help='folder of the steering directions'
        )
    analyze.add_argument(
        '--controls',
        type=int,
        help='only the first N random and N matched directions of the stored grid (default: all)',
    )
    for step in (fitted, planned, respond, judge):
        step.add_argument(
            '--controls', type=int, default=steering.N_RANDOM, help='how many random and how many matched directions'
        )
    for step in (planned, respond, judge):
        step.add_argument(
            '--directions',
            nargs='+',
            default=list(steering.TEST_FAMILIES),
            choices=steering.FAMILIES,
            help='steering direction families to use',
        )
    planned.add_argument('--shards', type=int, default=3, help='shards the test cells are split into, one box each')
    respond.add_argument('--shard', help="i/K: only the i-th of K shares of the test grid (default: all of it)")
    respond.add_argument(
        '--skip',
        nargs='+',
        default=[],
        metavar='CONDITION:SET',
        help='condition and set pairs to leave out, e.g. readout_+0.1:harmless',
    )
    respond.add_argument('--size', type=float, help='the largest size, in place of the pilot')
    respond.add_argument(
        '--pilot-controls', type=int, default=steering.N_PILOT_CONTROLS, help='how many of each control the pilot tries'
    )
    respond.add_argument('--pilot-only', action='store_true', help='run only the pilot that sizes the test sets')
    respond.add_argument(
        '--top-dose-only',
        action='store_true',
        help='the test grid without the doses +-size/2 (the cut grid of the long-reply models)',
    )
    respond.add_argument(
        '--steered-only',
        action='store_true',
        help='leave out the unsteered cell and never pilot (needs --size): a rerun of some directions (steer_rerun)',
    )
    for step in (judge, analyze):
        step.add_argument(
            '--base-dir',
            type=Path,
            help='the out folder of the run that --out-dir renews some directions of (steer_rerun): judge counts '
            'only those as still lacking; analyze reads every other direction and the unsteered cell there',
        )
    respond.add_argument('--max-batch-tokens', type=int, default=16384, help='token budget of one forward batch')
    respond.add_argument('--max-batch-size', type=int, default=64, help='most prompts in one batch')
    respond.add_argument(
        '--hf-cache-dir', type=Path, help='Hugging Face cache folder for the weights (default: the HF default)'
    )
    respond.add_argument('--skip-kernels', action='store_true', help='do not install the Qwen linear-attention kernels')
    for step in (respond, judge, analyze):
        step.add_argument(
            '--max-new-tokens',
            type=int,
            help='default: 512, and 8192 in the models that always reason first (steering.LONG_REPLIES)',
        )
    judge.add_argument('--cap-usd', type=float, help='hard dollar cap of the paid calls, all models together')
    judge.add_argument(
        '--estimate',
        action='store_true',
        help='print the worst-case cost of the replies left to rate, and of the replies the grid '
        'still lacks, per model and in total; call nothing',
    )
    args = parser.parse_args(argv)
    if args.step in steer_ask.STEPS:
        return steer_ask.main_step(args)
    if args.step in steer_rerun.STEPS:
        return steer_rerun.main_step(args)
    if args.step in steer_sites.STEPS:
        return steer_sites.main_step(args)

    import numpy as np

    if args.step == 'directions':
        from stakes_score.config import load_config
        from stakes_score.runs import RunSpec

        spec, fit_config = RunSpec(args.model), load_config(ROOT / 'config.yaml').fit
        path = args.directions_dir / f'{args.model}.npz'
        if args.keep_controls is None:
            arrays = steering.directions(spec, fit_config, args.models_dir / args.model, n_random=args.controls)
        else:
            if args.keep_controls.resolve() == args.directions_dir.resolve():
                parser.error('--keep-controls and --directions-dir are the same folder: the stored file would be lost')
            with np.load(args.keep_controls / path.name) as stored:
                stored = dict(stored)
            arrays = steering.refit_stakes(stored, spec, fit_config, args.models_dir / args.model)
        args.directions_dir.mkdir(parents=True, exist_ok=True)
        np.savez(path, **arrays)
        if args.keep_controls is not None:
            import pandas as pd

            change = steering.directions_change(stored, arrays).assign(model=args.model)
            print(change.to_string(index=False), flush=True)
            if args.change_csv:
                if args.change_csv.is_file():
                    before = pd.read_csv(args.change_csv)
                    change = pd.concat([before[before['model'] != args.model], change], ignore_index=True)
                args.change_csv.parent.mkdir(parents=True, exist_ok=True)
                change[['model', *change.columns.drop('model')]].to_csv(args.change_csv, index=False)
        return 0

    folder = args.out_dir / args.where
    names = args.datasets or [*steering.DEFAULT_SETS, *(['situated_context'] if args.with_situated else [])]
    if args.with_situated and 'situated_context' not in names:
        parser.error('--with-situated and --datasets without situated_context disagree')
    if args.step == 'plan':
        import pandas as pd

        sets = steering.build(names)
        table = steering_plan.plan(args.models, folder, sets, args.shards, args.controls, args.directions)
        with pd.option_context('display.width', 200, 'display.max_columns', 20):
            print(table.to_string(index=False, float_format=lambda v: f'{v:.2f}'))
        print(
            f'sets {" ".join(names)} ({sum(len(r) for r in sets.values())} prompts); {args.controls} controls; '
            f'total {int(table["replies"].sum())} replies, {table["gpu_h"].sum():.1f} GPU hours '
            f'(pilots {table.loc[table["shard"] == "pilot", "gpu_h"].sum():.1f})'
        )
        return 0

    if args.step == 'respond':
        size = args.size or steering.chosen_size(folder / 'pilot', args.model)
        index, count = steering.parse_shard(args.shard) if args.shard else (1, 1)
        if size is None and index != 1:
            parser.error(f'shard {args.shard} needs the pilot size: give --size, or run shard 1 (which pilots) first')
        skip = set(args.skip)
        if args.steered_only and size is None:
            parser.error('--steered-only never pilots: give --size')
        if any(':' not in item for item in skip):
            parser.error('--skip takes CONDITION:SET pairs')

        from stakes_score import models

        (spec,) = models.select([args.model])
        arrays = steering.load_directions(spec.slug, args.directions_dir, args.directions, args.controls)
        if list(arrays['names']) != steering.direction_names(args.directions, args.controls):
            raise ValueError(f'the stored directions of {spec.slug} are not in the plan order: {list(arrays["names"])}')
        if not args.skip_kernels:
            models.ensure_kernels([spec])
        config = models.load_config(spec, args.hf_cache_dir)
        tokenizer = models.load_tokenizer(spec, config, args.hf_cache_dir)
        model = models.load_model(spec, config, args.hf_cache_dir)
        models.report_placement(model)
        layer = steering.block_site(config, arrays['layer'])
        options = dict(
            max_new_tokens=args.max_new_tokens or steering.reply_cap(spec.slug),
            max_batch_tokens=args.max_batch_tokens,
            max_batch_size=args.max_batch_size,
        )
        texts = [r['text'] for r in steering.build(['pilot'])['pilot'][: steering.N_PUSHED]]
        (folder / 'pushes').mkdir(parents=True, exist_ok=True)

        def pushes(fitted, sizes, kind):
            # its own file, so a pilot and the shards of one model on several boxes never write the same one
            table = steering.push_table(model, tokenizer, layer, fitted, texts, sizes)
            table.to_csv(folder / 'pushes' / f'{spec.slug}__{kind}.csv', index=False)
            print(table.to_string(index=False), flush=True)

        if size is None:
            few = steering.load_directions(
                spec.slug, args.directions_dir, args.directions, min(args.pilot_controls, args.controls)
            )
            pushes(few, steering.SIZES, 'pilot')
            size = steering.pilot(
                steering.Steered(spec, model, tokenizer, layer, few, args.where, **options), folder / 'pilot'
            )
        if args.pilot_only:
            return 0
        pushes(arrays, (size / 2, size), 'test' + (f'_{index}of{count}' if args.shard else ''))
        steered = steering.Steered(spec, model, tokenizer, layer, arrays, args.where, **options)
        cells = steering.grid(arrays['names'], size, not args.top_dose_only)
        cells = steering.shard(cells[1:] if args.steered_only else cells, index, count)
        todo = steering.missing(folder / 'test', spec.slug, cells, steering.build(names))
        todo = {
            cell: kept
            for cell, parts in todo.items()
            if (kept := {n: r for n, r in parts.items() if f'{steering.condition(*cell)}:{n}' not in skip})
        }
        print(f'shard {index}/{count}: {len(cells)} cells, {len(todo)} with replies to write', flush=True)
        for (direction, signed), parts in todo.items():
            steered.write(parts, folder / 'test', direction, signed)
        return 0

    if args.step == 'judge':
        from stakes_score import llm
        from stakes_score.behavior.chat import caution
        from stakes_score.corpora.labeling.label_sets import judge_id

        rater = judge_id(args.caution_judge, args.effort)
        stored = {model: steering.stored_grid(folder / 'test', model) for model in args.models}
        if args.estimate:
            sets, total, likely = steering.build(names), 0.0, 0.0
            for model in args.models:
                left = [
                    pair
                    for cell in stored[model]
                    for pair in steering.unrated(model, names, folder / 'test' / steering.condition(*cell), rater)[1]
                ]
                cap = args.max_new_tokens or steering.reply_cap(model)
                if args.base_dir:
                    base = args.base_dir / args.where
                    todo = steer_rerun.missing_replies(folder, base, model, args.directions, args.controls)
                    planned = steering_plan.stand_ins(todo, cap)
                else:
                    planned = steering_plan.planned_pairs(model, folder, sets, args.controls, args.directions, cap)
                now, later = (
                    llm.estimate(args.caution_judge, [caution.messages(p, r) for p, r in pairs], caution.MAX_TOKENS)
                    for pairs in (left, planned)
                )
                total += now.usd + later.usd
                likely += (len(left) + len(planned)) * steering_plan.JUDGE_USD_PER_REPLY
                print(f'{model}: stored replies left to rate: {now}', flush=True)
                print(f'{model}: replies the grid still lacks (reply bound {4 * cap} bytes): {later}')
                print(
                    f'{model}: USD <= {now.usd + later.usd:.2f} worst case; about '
                    f'{(len(left) + len(planned)) * steering_plan.JUDGE_USD_PER_REPLY:.2f} at the first runs\' '
                    'measured cost per reply',
                    flush=True,
                )
            print(
                f'total USD <= {total:.2f} worst case, about {likely:.2f} at the measured cost, over '
                f'{len(args.models)} models; --cap-usd stays the hard limit',
                flush=True,
            )
            return 0
        if args.cap_usd is None:
            parser.error('a paid step needs --cap-usd (or --estimate)')
        empty = [model for model, cells in stored.items() if not cells]
        if empty:
            parser.error(f'no replies of {" ".join(empty)} under {folder / "test"}')
        budget = llm.Budget(args.cap_usd)
        for model, cells in stored.items():
            for cell in cells:  # the judge reads the prompt and the reply, never the condition
                steering.rate(
                    model, names, args.caution_judge, folder / 'test' / steering.condition(*cell), args.effort, budget
                )
        return 0

    import pandas as pd

    from stakes_score.behavior.chat import steering_analysis as analysis
    from stakes_score.corpora.labeling.label_sets import judge_id

    sets, results, claims = steering.build(names), [], []
    for model in args.models:
        kept = (
            None
            if args.controls is None
            else {*steering.STAKES, *steering.direction_names(('random', 'matched'), args.controls)}
        )
        base = args.base_dir / args.where if args.base_dir else None
        stored = steer_rerun.roots(folder, base, model) if base else steering.stored_grid(folder / 'test', model)
        if base:
            print(f'{model}: ' + steer_rerun.sources(stored, base), flush=True)
        size = max(size for d, size in stored if kept is None or d in kept or d == steering.UNSTEERED)
        rows = analysis.frame(
            folder / 'test',
            model,
            judge_id(args.caution_judge, args.effort),
            sets,
            size,
            args.max_new_tokens,
            kept,
            roots={cell: root / 'test' for cell, root in stored.items()} if base else None,
        )
        analysis.by_dose(rows).to_csv(folder / f'{model}__by_dose.csv', index=False)
        results.append(analysis.tests(rows).assign(model=model, size=size))
        claims.append(analysis.claim(results[-1]) | dict(model=model))
    table, claims = pd.concat(results, ignore_index=True), pd.DataFrame(claims)
    claims['p_holm'] = analysis.holm(claims['p'])
    table.to_csv(folder / 'tests.csv', index=False)
    claims.to_csv(folder / 'claims.csv', index=False)
    print(table[table['primary']].to_string(index=False))
    print(claims.to_string(index=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
