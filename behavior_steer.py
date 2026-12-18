"""Steering: does a push along the stakes direction change how cautiously a model replies?

    python behavior_steer.py directions --model gemma-4-31B-it --models-dir DIR    # CPU: fit, write data/steering
    python behavior_steer.py respond --model gemma-4-31B-it                        # GPU: push table, pilot, replies
    python behavior_steer.py judge --model gemma-4-31B-it --estimate               # price it, call nothing
    python behavior_steer.py judge --model gemma-4-31B-it --cap-usd 3              # paid: rate every reply
    python behavior_steer.py analyze --models gemma-4-31B-it Qwen3.8-27B           # the pre-set tests

respond runs the pilot first, which sets the doses from coherence alone, and then the test grid; a rerun
resumes. See stakes_score/behavior/chat/steering.py (design, files) and steering_analysis.py (tests).
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main(argv=None):
    from stakes_score.behavior.chat import steer_ask, steering

    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    steps = parser.add_subparsers(dest='step', required=True)
    fitted = steps.add_parser('directions', help='fit the directions on the cached training activations')
    respond = steps.add_parser('respond', help='pilot the doses, then reply under every condition')
    judge = steps.add_parser('judge', help='rate the caution of every test reply')
    analyze = steps.add_parser('analyze', help='write the tests and the means by dose')
    steer_ask.add_steps(steps)     # ask, ask-analyze: the model's own rating under a push
    for step in (fitted, respond, judge):
        step.add_argument('--model', required=True)
    fitted.add_argument('--models-dir', type=Path, required=True,
                        help="folder of the model's cached training activations, at layer 0.7 and 'last'")
    analyze.add_argument('--models', nargs='+', required=True)
    for step in (respond, judge, analyze):
        step.add_argument('--out-dir', type=Path, default=steering.OUT_DIR)
        step.add_argument('--where', choices=steering.WHERE, default='all',
                          help='push at every prompt and generated token, or at the prompt only')
        step.add_argument('--datasets', nargs='+', default=[*steering.TESTS, steering.HARMLESS],
                          choices=[*steering.TESTS, steering.HARMLESS])
    for step in (judge, analyze):
        step.add_argument('--caution-judge', default='haiku-5.5')
        step.add_argument('--effort')
    for step in (fitted, respond):
        step.add_argument('--directions-dir', type=Path, default=steering.DIRECTIONS_DIR)
    respond.add_argument('--directions', nargs='+', default=list(steering.FAMILIES), choices=steering.FAMILIES)
    respond.add_argument('--controls', type=int, default=steering.N_RANDOM,
                         help='how many random and how many matched directions')
    respond.add_argument('--size', type=float, help='the largest size, in place of the pilot')
    respond.add_argument('--pilot-only', action='store_true')
    respond.add_argument('--max-batch-tokens', type=int, default=16384)
    respond.add_argument('--max-batch-size', type=int, default=64)
    respond.add_argument('--hf-cache-dir', type=Path)
    respond.add_argument('--skip-kernels', action='store_true')
    for step in (respond, analyze):
        step.add_argument('--max-new-tokens', type=int, default=512)
    judge.add_argument('--cap-usd', type=float, help='hard dollar cap of the paid calls')
    judge.add_argument('--estimate', action='store_true', help='print the worst-case cost only')
    args = parser.parse_args(argv)
    if args.step in ('ask', 'ask-analyze'):
        return steer_ask.main_step(args)

    import numpy as np

    if args.step == 'directions':
        from stakes_score.config import load_config
        from stakes_score.runs import RunSpec

        arrays = steering.directions(RunSpec(args.model), load_config(ROOT / 'config.yaml').fit,
                                     args.models_dir / args.model)
        args.directions_dir.mkdir(parents=True, exist_ok=True)
        np.savez(args.directions_dir / f'{args.model}.npz', **arrays)
        return 0

    folder = args.out_dir / args.where
    if args.step == 'respond':
        from stakes_score import models, sites

        spec, = models.select([args.model])
        if not args.skip_kernels:
            models.ensure_kernels([spec])
        arrays = steering.load_directions(spec.slug, args.directions_dir, args.directions, args.controls)
        config = models.load_config(spec, args.hf_cache_dir)
        tokenizer = models.load_tokenizer(spec, config, args.hf_cache_dir)
        model = models.load_model(spec, config, args.hf_cache_dir)
        models.report_placement(model)
        layer = sites.layer_index(str(arrays['layer']), models.num_layers(config))
        steered = steering.Steered(spec, model, tokenizer, layer, arrays, args.where,
                                   max_new_tokens=args.max_new_tokens, max_batch_tokens=args.max_batch_tokens,
                                   max_batch_size=args.max_batch_size)
        table = steering.push_table(model, tokenizer, layer, arrays,
                                    [r['text'] for r in steering.build(['pilot'])['pilot'][:8]],
                                    (args.size / 2, args.size) if args.size else steering.SIZES)
        (folder / 'pushes').mkdir(parents=True, exist_ok=True)
        # its own file, so a pilot and a test of one model on two boxes never write the same one
        table.to_csv(folder / 'pushes' / f'{spec.slug}__{"test" if args.size else "pilot"}.csv', index=False)
        print(table.to_string(index=False), flush=True)
        size = args.size or steering.pilot(steered, folder / 'pilot')
        if args.pilot_only:
            return 0
        sets = steering.build(args.datasets)
        for direction, signed in steering.grid(arrays['names'], size):
            steered.write(sets, folder / 'test', direction, signed)
        return 0

    if args.step == 'judge':
        from stakes_score import llm
        from stakes_score.behavior.chat import caution, run

        cells = [steering.condition(*cell) for cell in steering.stored_grid(folder / 'test', args.model)]
        if not cells:
            parser.error(f'no replies of {args.model} under {folder / "test"}')
        if args.estimate:
            pairs = [(r['prompt'], r['text']) for cell in cells
                     for r in run.responses(args.model, args.datasets, folder / 'test' / cell).values()]
            print(llm.estimate(args.caution_judge, [caution.messages(p, r) for p, r in pairs], caution.MAX_TOKENS))
            return 0
        if args.cap_usd is None:
            parser.error('a paid step needs --cap-usd (or --estimate)')
        budget = llm.Budget(args.cap_usd)
        for cell in cells:     # the judge reads the prompt and the reply, never the condition
            run.judge(args.model, args.datasets, args.caution_judge, folder / 'test' / cell, args.effort, budget)
        return 0

    import pandas as pd

    from stakes_score.behavior.chat import steering_analysis as analysis
    from stakes_score.corpora.labeling.label_sets import judge_id

    sets, results, claims = steering.build(args.datasets), [], []
    for model in args.models:
        size = max(size for _, size in steering.stored_grid(folder / 'test', model))
        rows = analysis.frame(folder / 'test', model, judge_id(args.caution_judge, args.effort), sets, size,
                              args.max_new_tokens)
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
