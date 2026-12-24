"""Table tab:mup_depths: the probes of Models Under Pressure and the stakes probe at three depths.

Builds the long table of mup_depths_table.py and averages the AUROC over the four test sets, for their probes on
normalized tokens (as in tab:mup_auroc_norm) and the stakes probe refitted at the same block. Writes
    for_paper/mup_baseline_depths.csv           the long table: every probe, position, input and test set
    for_paper/mup_depths_summary.csv            model, depth, probe, mean AUROC over the four sets
    <paper>/tables/mup_probes/depths.tex        the table, over the models with every probe at every depth
<paper> is --paper, else $STAKES_PAPER, else ../papers/stakes beside the repository. Prints the models that are
missing, and whether each statement of the paper's paragraph holds on the models that are present.

Run:  PYTHONPATH=$PWD .venv/bin/python -P for_paper/mup_depths_tex.py
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

from for_paper import mup_depths_table as long_table
from for_paper.mup_refit_table import MODELS, SETS
from for_paper.rebuild import latex_table as tex

ROOT = Path(__file__).resolve().parents[1]
PAPER = Path(os.environ.get('STAKES_PAPER', ROOT.parent / 'papers' / 'stakes'))
DEPTHS = tuple(float(d) for d in long_table.DEPTHS)
PROBES = {
    'attention': 'Att.',
    'softmax': 'Soft.',
    'max': 'Max',
    'rolling_max': 'Roll.',
    'mean': 'Mean',
    'last_token': 'Last',
    'stakes_probe': 'Ours',
}
NORMALIZED = ('input_normed_residual', 'unit_rms_residual', 'rms')

TEMPLATE = r"""
\begin{table}[!htbp]
\centering
\caption{%
    \textbf{Mean AUROC over the four test sets at three depths.}
    The table covers @coverage@.
    A depth of $d$ is block $\lfloor dL \rfloor$ of a model with $L$ blocks.
    The columns and the normalized inputs are the same as in Table~\ref{tab:mup_auroc_norm}.
    At each depth, we train their probes on the activations of that block, and we refit the stakes probe (Ours) on our prompts at the same block.
    We take Ours at all three depths from the extraction of the layer sweep (Appendix~\ref{app:layer_sweep}), so at depth 0.7 it can differ from Table~\ref{tab:mup_auroc_norm} in the third decimal.
    Each value for their probes is a mean over three seeds and over the four test sets, which include their main synthetic set.
    Bold marks the best probe of each model at each depth, and darker cells mark higher values.%
}
\label{tab:mup_depths}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lcccccc@{\hspace{6pt}}c@{}}
\toprule
Model & @header@ \\
\midrule
@body@
\bottomrule
\end{tabular}
\end{table}
"""


def summarize(table: pd.DataFrame) -> pd.DataFrame:
    """model, depth, probe, auroc: the mean over the four sets of every probe that the table of the paper shows."""
    ours = table['probe'] == 'stakes_probe'
    t = table[table['model'].notna() & (ours | table['input'].isin(NORMALIZED))]
    # Their last token is the last one before the generation prompt; it is 'last' where that prompt is empty.
    last = t['probe'] == 'last_token'
    before = set(t.loc[last & (t['position'] != 'last'), 'model'])
    t = t[~(last & (t['position'] == 'last') & t['model'].isin(before))]
    sets = {name for name, _ in SETS}
    rows = []
    for (model, depth, probe), g in t.groupby(['model', 'depth', 'probe']):
        if len(g) != len(sets) or set(g['test_set']) != sets:
            raise ValueError(f'{model}, depth {depth}, {probe}: one row per test set is needed, found {len(g)}')
        rows.append(dict(model=model, depth=depth, probe=probe, auroc=g['auroc'].mean()))
    return pd.DataFrame(rows)


def missing(summary: pd.DataFrame) -> dict[str, list[str]]:
    """{model: ['probe at depth', ...]} of the models without every probe at every depth."""
    done = set(zip(summary['model'], summary['depth'], summary['probe']))
    gaps = {m: [f'{p} at {d}' for d in DEPTHS for p in PROBES if (m, d, p) not in done] for m in MODELS}
    return {model: gap for model, gap in gaps.items() if gap}


def complete(summary: pd.DataFrame) -> pd.DataFrame:
    """(depth, model) x probe of the models with every probe at every depth, in the order of the paper."""
    models = [m for m in MODELS if m not in missing(summary)]
    if not models:
        raise ValueError('no model has every probe at every depth')
    wide = summary.pivot(index=['depth', 'model'], columns='probe', values='auroc')
    return wide.loc[[(d, m) for d in DEPTHS for m in models], list(PROBES)]


def render(wide: pd.DataFrame) -> str:
    models = list(dict.fromkeys(wide.index.get_level_values('model')))
    low, high = 0.7, 1.0  # the shades start at 0.7, so the weak max probe does not flatten the others

    def cells(values, shaded=True):
        printed = [tex.number(v, 3) for v in values]
        best = max(printed)
        out = [rf'\best{{{p}}}' if p == best else p for p in printed]
        if not shaded:
            return out
        shades = [round(45 * min(max((float(p) - low) / (high - low), 0), 1)) for p in printed]
        return [rf'\heat{{{s}}}{{{c}}}' for s, c in zip(shades, out)]

    blocks = []
    for depth in DEPTHS:
        lines = [rf'\tabband\multicolumn{{{len(PROBES) + 1}}}{{@{{}}l}}{{\emph{{Depth {depth}}}}} \\']
        for model in models:
            lines.append(' & '.join([rf'\quad {MODELS[model]}', *cells(wide.loc[(depth, model)])]) + r' \\')
        lines.append(' & '.join([r'\quad Mean', *cells(wide.loc[depth].mean(), shaded=False)]) + r' \\')
        blocks.append('\n'.join(lines))
    n, total = len(models), len(MODELS)
    absent = tex.listed([name for model, name in MODELS.items() if model not in models]) if n < total else ''
    some = f'{tex.word(n)} of our nine models and leaves out {absent}, on which we do not train their probes at all three depths'
    return tex.fill(
        TEMPLATE,
        dict(
            coverage='all nine models' if n == total else some,
            header=' & '.join(PROBES.values()),
            body='\n\\addlinespace\n'.join(blocks),
        ),
    )


def statements(wide: pd.DataFrame) -> dict[str, bool]:
    """The statements of the paper's paragraph, and whether the present models support each."""
    mean = wide.groupby(level='depth').mean()
    gap = mean['attention'] - mean['stakes_probe']
    return {
        'every probe has a higher mean AUROC at depth 0.5 than at depth 0.3': bool(
            (mean.loc[0.5] > mean.loc[0.3]).all()
        ),
        'the stakes probe changes little (by less than 0.01) between depths 0.5 and 0.7': bool(
            abs(mean.loc[0.7, 'stakes_probe'] - mean.loc[0.5, 'stakes_probe']) < 0.01
        ),
        'the attention probe does not increase from depth 0.5 to depth 0.7': bool(
            mean.loc[0.7, 'attention'] <= mean.loc[0.5, 'attention']
        ),
        'the attention probe has a higher mean AUROC than the stakes probe at every depth': bool((gap > 0).all()),
        'the difference between the two is largest at depth 0.3': gap.idxmax() == 0.3,
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--out-root', type=Path, default=ROOT / 'out', help='the results folder (default: out/)')
    parser.add_argument('--csv-dir', type=Path, default=ROOT / 'for_paper', help='folder of the two CSV files')
    parser.add_argument('--paper', type=Path, default=PAPER, help='the paper folder (default: $STAKES_PAPER)')
    args = parser.parse_args(argv)
    table = long_table.build(args.out_root)
    summary = summarize(table)
    wide = complete(summary)
    table.to_csv(args.csv_dir / 'mup_baseline_depths.csv', index=False, float_format='%.6f')
    summary.to_csv(args.csv_dir / 'mup_depths_summary.csv', index=False, float_format='%.6f')
    print(f'{args.csv_dir}: mup_baseline_depths.csv, {len(table)} rows; mup_depths_summary.csv, {len(summary)} rows')
    tex.write(args.paper, 'tables/mup_probes/depths.tex', render(wide))
    for model, gap in missing(summary).items():
        print(f'missing: {model} ({len(gap)} of {len(DEPTHS) * len(PROBES)} cells: {", ".join(gap)})')
    for text, holds in statements(wide).items():
        print(f'{"holds" if holds else "DOES NOT HOLD, edit the paragraph"}: {text}')


if __name__ == '__main__':
    main()
