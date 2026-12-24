"""Table tab:score_arc_agreement: the stakes score against the arc length on the training prompts.

Reads out/score_curve_agreement/agreement.csv (agreement.py in this folder writes
it to its scratch folder; copy it there). Within each column, the shade
grows linearly from the lowest printed value to the highest.
Writes <out>/tables/readout/score_arc_agreement.tex, where <out> is the first argument.
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

import pandas as pd

from for_paper.rebuild import latex_table as tex

AGREEMENT = REPO / 'out' / 'score_curve_agreement' / 'agreement.csv'
COLUMNS = (
    'pooled_rho',
    'within_class_rho_mean',
    'within_class_rho_min',
    'r2_score_from_bcpc',
    'level_kappa_quadratic',
    'level_exact_agree',
    'level_within_one',
)
TABLE = r'''
\begin{table}[!htbp]
\centering
\caption{%
    \textbf{Agreement between the stakes score and the arc length on the training prompts.}
    \emph{Pooled:} Spearman $\rho$ over all prompts. \emph{Within level:} mean and lowest Spearman $\rho$ among prompts of one stakes level.
    $R^2$: share of the variance of $\eta_i$ explained by a linear fit on the six between-class axes.
    This $R^2$ gives every training prompt the same weight, whereas the $R^2$ in Table~\ref{tab:curve_geometry_dimension} weights the prompts by the training weights of the probe.
    \emph{Levels:} agreement between the level that the probe assigns and the level of the nearest centroid along the curve, as quadratic-weighted Cohen's $\kappa$, exact agreement, and agreement within one level ($\pm$1).
    All values are in sample; the out-of-fold pooled $\rho$ is in Table~\ref{tab:dom_arc}. Within each column, darker shading marks higher values.%
}
\label{tab:score_arc_agreement}
\small
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lccccccc@{}}
\toprule
 & Pooled & \multicolumn{2}{c}{Within level} & & \multicolumn{3}{c}{Levels} \\
\cmidrule(lr){3-4} \cmidrule(lr){6-8}
Model & $\rho$ & mean & lowest & $R^2$ & $\kappa$ & exact & $\pm$1 \\
\midrule
@rows@
\bottomrule
\end{tabular}
\end{table}
'''


def main():
    out = Path(sys.argv[1])
    table = pd.read_csv(AGREEMENT).sort_values('model')
    cells = [table['model']]
    for column in COLUMNS:
        printed = [tex.number(v) for v in table[column]]
        cells.append([rf'\heat{{{shade}}}{{{text}}}' for shade, text in zip(tex.shades(printed), printed)])
    rows = '\n'.join(' & '.join(row) + r' \\' for row in zip(*cells))
    tex.write(out, 'tables/readout/score_arc_agreement.tex', tex.fill(TABLE, dict(rows=rows)))


if __name__ == '__main__':
    main()
