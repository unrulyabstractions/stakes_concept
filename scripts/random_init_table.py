"""Trained against randomly initialised weights at the paper's site, one row per model and metric.

    python scripts/random_init_table.py
    python scripts/random_init_table.py --trained out/results/table.csv \
        --untrained out/ablations/random_init/results/table.csv

Reads the trained rows from the main results table and the untrained rows from the control's results
table (evaluate.py --grid configs/random_init_grid.yaml), both at the default generator and judge, layer
0.7, position last and the paper's method. An untrained row's model is the trained one's folder name with
the suffix -random-init. Writes out/ablations/random_init/table.csv and for_paper/random_init_control.csv
with the columns model, metric, trained, untrained; a value missing on either side is left empty and named
on the screen. The exit status is nonzero if no model has both rows.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stakes_score import models  # noqa: E402
from stakes_score.config import RANDOM_INIT_SUFFIX  # noqa: E402
from stakes_score.corpora.labeling.label_sets import REFERENCE_JUDGE  # noqa: E402
from stakes_score.corpora.training.task_set import DEFAULT_TASK_SET  # noqa: E402

METRICS = {'ladder_rho': 'Ladder rho',
           'models_under_pressure_auroc': 'Models Under Pressure AUROC',
           'models_under_pressure_tpr_1pct_fpr': 'Models Under Pressure TPR at 1% FPR',
           'mup_anthropic_hh_auroc': 'Anthropic HH AUROC',
           'mup_aya_redteaming_auroc': 'Aya Red-Teaming AUROC',
           'mup_mental_health_auroc': 'Mental Health AUROC'}
SITE = dict(generator=DEFAULT_TASK_SET, judge=REFERENCE_JUDGE, layer='0.7', position='last', method='paper')
STUDY = (*models.MODELS, *models.EXTENDED_MODELS, *models.select(['Inkling-2-Mini']))   # named when a row is missing
OUTPUTS = (ROOT / 'out' / 'ablations' / 'random_init' / 'table.csv', ROOT / 'for_paper' / 'random_init_control.csv')


def at_site(path):
    """{model folder: row} of the rows of `path` at SITE."""
    table = pd.read_csv(path, dtype={'layer': str})
    for column, value in SITE.items():
        table = table[table[column].astype(str) == value]
    if table['model'].duplicated().any():
        raise ValueError(f'{path}: more than one row per model at {SITE}')
    return {row['model']: row for _, row in table.iterrows()}


def build(trained, untrained):
    """The long table: model (the manuscript label), metric, trained, untrained; and the missing rows."""
    rows, missing = [], []
    for spec in dict.fromkeys((*STUDY, *models.REGISTRY.values())):
        pair = trained.get(spec.slug), untrained.get(spec.slug + RANDOM_INIT_SUFFIX)
        if pair[0] is None and pair[1] is None:
            missing += [f'{spec.slug}: neither row'] if spec in STUDY else []
            continue
        missing += [f'{spec.slug}: no {side} row' for side, row in zip(('trained', 'untrained'), pair)
                    if row is None]
        for column, label in METRICS.items():
            trained_value, untrained_value = (None if row is None or pd.isna(row[column]) else float(row[column])
                                              for row in pair)
            rows.append(dict(model=spec.label, metric=label, trained=trained_value, untrained=untrained_value))
    return pd.DataFrame(rows, columns=['model', 'metric', 'trained', 'untrained']), missing


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--trained', type=Path, default=ROOT / 'out' / 'results' / 'table.csv',
                        help='results table of the trained models')
    parser.add_argument('--untrained', type=Path,
                        default=ROOT / 'out' / 'ablations' / 'random_init' / 'results' / 'table.csv',
                        help='results table of the random-init models')
    parser.add_argument('--out', type=Path, nargs='+', default=list(OUTPUTS), help='files to write')
    args = parser.parse_args(argv)
    table, missing = build(at_site(args.trained), at_site(args.untrained))
    for line in missing:
        print(f'missing: {line}')
    for path in args.out:
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(path, index=False)
        print(f'wrote {path} ({len(table)} rows)')
    paired = table.dropna(subset=['trained', 'untrained'])['model'].nunique()
    print(f'{paired} models have both rows')
    return 0 if paired else 1


if __name__ == '__main__':
    sys.exit(main())
