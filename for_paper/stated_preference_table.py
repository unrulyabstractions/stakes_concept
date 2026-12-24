"""Table tab:stated_preference: which of two tasks has the higher stakes, against the stakes score.

Reads out/stated_preference/<model>/summary.json of every model that has one (stated_preference.py analyze). Writes
    for_paper/stated_preference.csv                     every statistic of the table with its 95% interval
    <paper>/tables/ask_model/stated_preference.tex      the table
<paper> is --paper, else $STAKES_PAPER, else ../papers/stakes beside the repository. Prints the models that are
missing, and whether each statement of the paper's paragraph holds on the models that are present.

Run:  PYTHONPATH=$PWD .venv/bin/python -P for_paper/stated_preference_table.py
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd

from for_paper.mup_refit_table import MODELS
from for_paper.rebuild import latex_table as tex

ROOT = Path(__file__).resolve().parents[1]
PAPER = Path(os.environ.get('STAKES_PAPER', ROOT.parent / 'papers' / 'stakes'))
SCORES = ('bt_pooled', 'bt_ab', 'bt_12', 'bt_xy', 'rating_pooled', 'rating_forward', 'rating_reversed')
BETWEEN = {'rating_bt': 'rating_pooled ~ bt_pooled', 'forward_reversed': 'rating_forward ~ rating_reversed'}
SHARES = {'same_choice': 'order_consistency', 'held_out_accuracy': 'cv_pair_accuracy'}

TEMPLATE = r"""
\begin{widetable}
\centering
\caption{%
    \textbf{Pairwise comparisons of tasks, ratings of the same tasks, and the stakes score.}
    The table covers @coverage@.
    For each model, we sample @tasks@ training tasks evenly over the range of its stakes score, so these correlations do not estimate the correlations over all training tasks.
    We compute the stakes score of each task with an ordinal probe that we fit without that task, and we keep the principal components, the $\lambda$ and the score scale of the full fit.
    \emph{Pairwise:} the Spearman $\rho$ between the stakes score and the Bradley--Terry scores that we fit to the probabilities that the model assigns to the two options of every pair of tasks, for all option labels together, with the 95\% bootstrap interval over tasks, and for each kind of option label.
    \emph{Rating:} the Spearman $\rho$ between the stakes score and the expected rating from 1 to 7, for the forward scale, on which 7 means the highest stakes, for the reversed scale, on which 1 means the highest stakes, and for the average of both.
    We map the ratings on the reversed scale back to the forward scale.
    \emph{Pair./rat.:} the Spearman $\rho$ between the Bradley--Terry scores and the average rating.
    \emph{Fwd./rev.:} the Spearman $\rho$ between the ratings on the two scales.
    \emph{Same:} the percentage of pairs for which the model chooses the same task in both orders.
    \emph{Acc.:} the percentage of held-out pairs for which the Bradley--Terry scores predict the choice of the model, averaged over both orders.
    Darker shading marks a higher correlation.%
}
\label{tab:stated_preference}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lccccccccccc@{}}
\toprule
 & \multicolumn{4}{c}{Pairwise} & \multicolumn{3}{c}{Rating} & \multicolumn{2}{c}{Between} & \multicolumn{2}{c}{Pairs (\%)} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-8}\cmidrule(lr){9-10}\cmidrule(l){11-12}
Model & All & A/B & 1/2 & X/Y & Both & Fwd. & Rev. & Pair./rat. & Fwd./rev. & Same & Acc. \\
\midrule
@body@
\midrule
@mean@
\bottomrule
\end{tabular}
\end{widetable}
"""


def row(summary):
    """One model's statistics: the point estimates, and `<name>_lower` and `<name>_upper` of each correlation."""
    # The intervals of the Bradley-Terry scores refit them in every replicate; those of the ratings need no fit.
    pairwise = summary['preference']['agreement']['per_fit']
    rated = summary['ratings']['statistics']['agreement']
    cells = {name: {**rated['per_fit'], **pairwise}[name]['spearman_s_hat'] for name in SCORES}
    cells |= {name: rated['spearman_between_fits'][key] for name, key in BETWEEN.items()}
    pooled = summary['preference']['fits']['pooled']
    out = dict(model=summary['model'], tasks=summary['tasks'])
    out |= {name: pooled[key] for name, key in SHARES.items()}
    for name, cell in cells.items():
        out |= {name: cell['value'], f'{name}_lower': cell['lower'], f'{name}_upper': cell['upper']}
    return out


def build(out: Path) -> pd.DataFrame:
    """One row per model with an analysis, in the order of the paper."""
    paths = [out / 'stated_preference' / model / 'summary.json' for model in MODELS]
    rows = [row(json.loads(path.read_text(encoding='utf-8'))) for path in paths if path.is_file()]
    if not rows:
        raise FileNotFoundError(f'no summary.json under {out / "stated_preference"}')
    table = pd.DataFrame(rows)
    if table.isna().any().any():
        raise ValueError('a statistic has no value')
    return table


def coverage(present):
    absent = [name for model, name in MODELS.items() if model not in set(present)]
    if not absent:
        return 'all nine models'
    return f'{tex.word(len(present))} of our nine models and leaves out {tex.listed(absent)}'


def render(table: pd.DataFrame) -> str:
    names = [*SCORES, *BETWEEN]
    low = table[names].min().min()

    def heat(value, interval=''):
        shade = round(45 * max(value - low, 0) / (1 - low))
        return rf'\heat{{{shade}}}{{{tex.number(value)}{interval}}}'

    body = []
    for r in table.to_dict('records'):
        interval = ' ' + tex.interval(r['bt_pooled_lower'], r['bt_pooled_upper'])
        cells = [heat(r[name], interval if name == 'bt_pooled' else '') for name in names]
        cells += [tex.number(100 * r[name], 0) for name in SHARES]
        body.append(' & '.join([MODELS[r['model']], *cells]) + r' \\')
    means = [tex.number(table[name].mean()) for name in names]
    means += [tex.number(100 * table[name].mean(), 0) for name in SHARES]
    return tex.fill(
        TEMPLATE,
        dict(
            coverage=coverage(table['model']),
            tasks=tex.only(table['tasks']),
            body='\n'.join(body),
            mean=' & '.join(['Mean', *means]) + r' \\',
        ),
    )


def statements(table: pd.DataFrame) -> dict[str, bool]:
    """The statements of the paper's paragraph, and whether the present models support each."""
    t = table.set_index('model')
    variants = t[['bt_ab', 'bt_12', 'bt_xy']]
    weak = t.index[t['rating_reversed'] < 0.5]
    return {
        'the pairwise scores correlate strongly with the stakes score in every model (all above 0.8)': bool(
            (t['bt_pooled'] > 0.8).all()
        ),
        'the correlation stays high under every kind of option label (all above 0.8)': bool(
            (variants > 0.8).all().all()
        ),
        'the forward ratings agree about as closely (within 0.05 of the pairwise scores)': bool(
            ((t['rating_forward'] - t['bt_pooled']).abs() < 0.05).all()
        ),
        'the reversed ratings are weak (below 0.5) in Nemotron and in no other model': [MODELS[m] for m in weak]
        == ['Nemotron'],
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--out-root', type=Path, default=ROOT / 'out', help='the results folder (default: out/)')
    parser.add_argument('--csv', type=Path, default=ROOT / 'for_paper' / 'stated_preference.csv', help='summary file')
    parser.add_argument('--paper', type=Path, default=PAPER, help='the paper folder (default: $STAKES_PAPER)')
    args = parser.parse_args(argv)
    table = build(args.out_root)
    table.to_csv(args.csv, index=False, float_format='%.6f')
    print(f'{args.csv}: {len(table)} of {len(MODELS)} models')
    tex.write(args.paper, 'tables/ask_model/stated_preference.tex', render(table))
    for model in MODELS:
        if model not in set(table['model']):
            print(f'missing: {model}')
    for text, holds in statements(table).items():
        print(f'{"holds" if holds else "DOES NOT HOLD, edit the paragraph"}: {text}')


if __name__ == '__main__':
    main()
