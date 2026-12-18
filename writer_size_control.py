"""Do short task sets, or their writers, lower the readout? The original tasks, cut to the number of
tasks per stakes level that each short generated set holds, under the original labels.

    python writer_size_control.py --workers 4

Like confound_balance.py it reuses the label-free stages of permutation_control.py and refits the
ordinal probe; the PCA and the deflation keep all the tasks. Writes <out-dir>/fits.csv (one row per model, task set and draw); a rerun resumes.
"""

import argparse
import json
import multiprocessing
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

import confound_balance as cb

MAIN = cb.ROOT.parents[1] if cb.ROOT.parent.name == 'worktree' else cb.ROOT
FULL, FULL_TOP = 370, 20  # a complete set holds at least this many tasks, and catastrophic ones


def short_sets(folder):
    """{task set: tasks per level} of the generated sets that are not complete."""
    out = {}
    for path in sorted(folder.glob('*/manifest.json')):
        m = json.loads(path.read_text())
        counts = m['tasks_per_level']
        if not path.parent.name.startswith('agent-') and (m['tasks'] < FULL or counts['catastrophic'] < FULL_TOP):
            out[path.parent.name] = counts
    return out


def draw(levels, counts, rng):
    """Task names drawn without replacement: counts[level] of each level ({task: level})."""
    names = pd.Series(levels)
    return frozenset(
        np.concatenate(
            [
                rng.choice(np.sort(names.index[names == level]), min(n, (names == level).sum()), replace=False)
                for level, n in counts.items()
                if n
            ]
        )
    )


def fit_cut(job):
    """The ordinal probe refitted on the tasks `names`, scored as in confound_balance. Like the fit of a
    generated set (methods/paper.py), the number of classes is the highest level present."""
    from stakes_score.fit import classes, select_lambda

    kind, seed, names = job
    rows, D, fit = cb._P['rows'], cb._P['D'], cb._P['fit']
    if names is not None:
        keep = rows['task'].isin(names).to_numpy()
        rows, D = rows.loc[keep].reset_index(drop=True), D[keep]
    _, fits, lam = select_lambda(fit, rows, D, classes(rows))
    return dict(
        model=cb._P['model'],
        kind=kind,
        seed=seed,
        tasks=rows['task'].nunique(),
        lam=float(lam),
        converged=bool(fits[lam].converged),
        **cb.scores(fits[lam].score),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument(
        '--prep-dir',
        type=Path,
        default=MAIN / 'out/ablations/permutation',
        help='folder of the prepared fits shared with permutation_control.py',
    )
    parser.add_argument('--out-dir', type=Path, default=MAIN / 'out/ablations/writer_size', help='output folder')
    parser.add_argument('--draws', type=int, default=10, help='random writer subsets per size')
    parser.add_argument('--workers', type=int, default=4, help='parallel worker processes')
    args = parser.parse_args()
    from stakes_score.corpora.training.task_set import tasks

    preps = {p.parent.name: p for p in sorted(args.prep_dir.glob('*/prep.pkl'))}
    excluded = set(pickle.loads(next(iter(preps.values())).read_bytes())['fit'].ordinal_exclude_tasks)
    levels = {t: tasks[t]['stakes'] for t in tasks if t not in excluded}
    jobs = [('full', 0, None)] + [
        (name, seed, draw(levels, counts, np.random.default_rng([i, seed])))
        for i, (name, counts) in enumerate(short_sets(MAIN / 'data/task_sets').items())
        for seed in range(args.draws)
    ]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / 'fits.csv'
    for model, prep in preps.items():
        done = pd.read_csv(path) if path.is_file() else pd.DataFrame(columns=['model', 'kind', 'seed'])
        mine = done[done.model == model]
        have = set(zip(mine.kind, mine.seed))
        todo = [j for j in jobs if j[:2] not in have]
        if todo:
            with multiprocessing.get_context('spawn').Pool(args.workers, cb._init, (str(prep),)) as pool:
                new = pd.DataFrame(list(pool.imap_unordered(fit_cut, todo)))
            pd.concat([done, new]).to_csv(path, index=False)
        print(f'{model}: {len(todo)} fits', flush=True)


if __name__ == '__main__':
    main()
