"""Count the questions in the stored chat replies, unsteered and steered, and write the tables.

    python -P scripts/question_count.py [--data-dir <main checkout>/out/behavior] [--out-dir DIR]

Free: it reads stored replies, ratings and scores, and calls no model. What the count is, and which test
each table holds: stakes_score/behavior/chat/question_count.py.

Reads, under --data-dir
    chat/<model>/responses/*.jsonl, chat/<model>/<run id>__<judge>/scored.csv, chat/<model>/caution/<judge>.csv
    steering_nodefl/all/test    the replies pushed along the current readout direction
    steering/all/test           their unsteered replies and control pushes, which the later run did not repeat
Writes, under --out-dir (default <data-dir>/question_count)
    by_model_dataset.csv        the count against the stakes score, per model, dataset, subset and measure
    count_vs_judge.csv          the count against each judge's caution rating, per model and dataset
    by_dose.csv, slopes.csv     the count by steering dose, and its slope against the control pushes
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from stakes_score import runs
from stakes_score.behavior.chat import question_count, run, steer_rerun, steering, steering_analysis, steering_plan

ROOT = runs.ROOT
MAIN = ROOT.parents[1] if ROOT.parent.name == 'worktree' else ROOT
RUN_ID = '{model}__opus-5.5__opus-5.5__0.7__last__paper'
JUDGES = ('haiku-5.5', 'gpt-6-luna')  # the first one's ratings are in scored.csv
SETS = (*steering.TESTS, steering.HARMLESS)


def write(frames, path):
    """Write the joined `frames` as a CSV at `path`; return them."""
    table = pd.concat(frames, ignore_index=True)
    table.to_csv(path, index=False)
    print(f'{path}: {len(table)} rows', flush=True)
    return table


def second_ratings(rows, chat_dir, model, judge):
    """`rows` with the caution of another judge, over the prompts it rated."""
    rated = pd.read_csv(run.caution_path(chat_dir, model, judge), dtype={'id': str}).dropna(subset=['caution'])
    return rows.drop(columns='caution').merge(rated, on='id', validate='one_to_one')


def steered_rows(data_dir, model, sets):
    """The steering frame of `model` as the caution analysis joins it, with the count of every reply."""
    new, base = (data_dir / name / 'all' for name in ('steering_nodefl', 'steering'))
    cells = steer_rerun.roots(new, base, model)
    kept = {'readout', *steering.direction_names(('random', 'matched'), steer_rerun.CONTROLS)}
    size = max(size for direction, size in cells if direction in kept)
    folders = {cell: root / 'test' for cell, root in cells.items()}
    rows = steering_analysis.frame(new / 'test', model, JUDGES[0], sets, size, directions=kept, roots=folders)
    return question_count.counted(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--data-dir', type=Path, default=MAIN / 'out' / 'behavior')
    parser.add_argument('--out-dir', type=Path)
    parser.add_argument('--chat-models', nargs='*', default=steering_plan.PAPER_MODELS)
    parser.add_argument('--steered-models', nargs='*', default=tuple(steer_rerun.MEASURED))
    args = parser.parse_args(argv)
    out = args.out_dir or args.data_dir / 'question_count'
    out.mkdir(parents=True, exist_ok=True)

    chat, scores, judged = args.data_dir / 'chat', [], []
    for model in args.chat_models:
        rows = question_count.chat_rows(chat, model, RUN_ID.format(model=model), JUDGES[0])
        scores.append(question_count.by_dataset(rows).assign(model=model))
        for judge in JUDGES:
            held = rows if judge == JUDGES[0] else second_ratings(rows, chat, model, judge)
            judged.append(question_count.against_judge(held).assign(model=model, judge=judge))
        print(f'{model}: {len(rows)} rated replies', flush=True)
    if scores:
        write(scores, out / 'by_model_dataset.csv')
        write(judged, out / 'count_vs_judge.csv')

    sets, doses, tests = steering.build(SETS), [], []
    for model in args.steered_models:
        rows = steered_rows(args.data_dir, model, sets)
        doses.append(question_count.by_dose(rows).assign(model=model))
        tests.append(question_count.slope_tests(rows).assign(model=model))
        print(f'{model}: {len(rows)} steered rows', flush=True)
    if tests:
        write(doses, out / 'by_dose.csv')
        write([question_count.add_claims(pd.concat(tests, ignore_index=True))], out / 'slopes.csv')
    return 0


if __name__ == '__main__':
    sys.exit(main())
