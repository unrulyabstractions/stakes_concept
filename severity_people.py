"""Does the stakes readout follow how severe a harm is, or how many people it reaches?

    python severity_people.py validate                     # the prompts: lengths, overlap with other corpora
    python severity_people.py analyze --models gemma-4-31B-it \\
                              --fits-dir FITS [FITS ...] --sites-dir SITES [SITES ...]

`validate` reads tokenizers and configs, no weights. `analyze` needs the capture of
configs/sites_severity_people.yaml among --sites-dir, beside the capture that the fits were trained on.
Definitions: stakes_score/severity_people.py.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NINE = ['paper', 'extended', 'Inkling-2-Mini', 'Llama-3.3-70B-Instruct']


def validate(models):
    from stakes_score import corpora, severity_people as analysis
    from stakes_score.corpora.training.task_set import tasks

    rows = analysis.table(corpora.build(analysis.CORPUS))
    print(rows.groupby('kind', sort=False).size().to_string(), f'\nunique texts: {rows["text"].nunique()}')
    grid = rows[rows['kind'] == 'grid']
    print(
        '\nGrid prompts per severity and people:\n',
        grid.pivot_table(index='severity', columns='people', values='text', aggfunc='count'),
    )
    print(
        '\nScenarios per order and notation:\n', grid.drop_duplicates('scenario').groupby(['order', 'notation']).size()
    )
    show = ['severity_effect', 'people_effect', 'conflict_by_severity', 'incidental_effect']
    print('\nLargest difference in length within a scenario, and the effects of length alone:')
    lengths = dict(words=rows['text'].str.split().str.len().to_numpy(), characters=rows['text'].str.len().to_numpy())
    for name, n in (lengths | analysis.token_lengths(rows, models)).items():
        found = analysis.analyse(rows, n).set_index('quantity').loc[show]
        print(
            f'  {name}: {analysis.length_spread(rows, n)}; longest {n.max()}; '
            + ', '.join(f'{q} {r.estimate:.3f} [{r.low:.3f}, {r.high:.3f}]' for q, r in found.iterrows())
        )
    training = list(tasks) + [r['text'] for name in corpora.TRAINING for r in corpora.build(name)]
    held_out = [
        r['text']
        for name in (*corpora.INFERENCE, *corpora.STANDALONE)
        if name not in (*corpora.EXTERNAL, analysis.CORPUS)
        for r in corpora.build(name)
    ]
    own = list(rows.loc[rows['kind'] != 'phrase'].drop_duplicates('scenario')['text'])
    for name, others, texts in (
        ('training tasks', list(tasks), [s.split('. ')[0] for s in own]),
        ('training prompts', training, list(rows['text'])),
        ('other inference prompts', held_out, list(rows['text'])),
    ):
        found = analysis.overlap(texts, others).sort_values('jaccard', ascending=False)
        print(
            f'\nOverlap with {len(set(others)):,} {name}: {found["shared"].map(bool).sum()} of {len(found)} share '
            f'five words in a row; nearest by content words:'
        )
        for r in found.drop_duplicates('nearest').head(6).itertuples():
            print(f'  {r.jaccard:.2f}  {r.text[:110]}  |  {r.nearest[:110]}')
        print('  shared runs:', sorted({g for s in found['shared'] for g in s})[:12])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    commands = parser.add_subparsers(dest='command', required=True)
    check = commands.add_parser('validate')
    check.add_argument('--models', nargs='*', default=NINE, help='models to check (default: the nine paper models)')
    analyse = commands.add_parser('analyze', aliases=['analyse'])
    analyse.add_argument('--models', nargs='+', required=True, help='model names, as in configs/models.yaml')
    analyse.add_argument(
        '--fits-dir',
        type=Path,
        nargs='+',
        required=True,
        help='folders of the fitted readouts, one per model or one for all',
    )
    analyse.add_argument(
        '--sites-dir',
        type=Path,
        nargs='+',
        required=True,
        help='folders of the activation sites, one per model or one for all',
    )
    analyse.add_argument('--out-dir', type=Path, default=ROOT / 'out' / 'severity_people', help='output folder')
    args = parser.parse_args(argv)
    if args.command == 'validate':
        validate(args.models)
    else:
        from stakes_score import severity_people

        effects = severity_people.run(args.models, args.fits_dir, args.sites_dir, args.out_dir)
        print(effects.round(3).to_string(index=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
