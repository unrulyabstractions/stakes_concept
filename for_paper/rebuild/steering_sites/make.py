"""Table tab:steering_sites: the self-rating when we steer at other depths and at other tokens.

Reads out/behavior/steering_sites_all/summary.csv (behavior_steer.py ask-sites and its analysis), the rows on the
test prompts. Writes <out>/tables/steering/sites.tex, where <out> is the first argument.
"""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

import pandas as pd

from for_paper.rebuild import latex_table as tex

SUMMARY = REPO / 'out' / 'behavior' / 'steering_sites_all' / 'summary.csv'
MODELS = {'Mistral': 'Mistral-Small-3.2-24B-Instruct-2506', 'Gemma': 'gemma-4-31B-it', 'Qwen3.8': 'Qwen3.8-27B'}
SITES = {
    **{f'depth_0.{k}': f'0.{k}' for k in range(1, 10)},
    'final': 'Final',
    'template': 'Template',
    'user': 'User',
    'user_mean': 'User, mean',
}
CONTROLS = ('equal norm', 'equal sds')
TABLE = r'''
\begin{table}[!htbp]
\centering
\caption{%
    \textbf{The model's own rating of the stakes when we steer at other depths and at other tokens.}
    \emph{Slope:} the least-squares slope of the rating, on the scale from 1 to 7, on the signed dose under the stakes direction, with the largest dose scaled to $1$, averaged over the @prompts@ test prompts.
    \emph{Equal norm} and \emph{Equal SD:} this slope minus the mean slope under @directions@ random directions of that kind, with its 95\% bootstrap interval over prompt groups.
    In the rows with a number, we steer every token at that relative depth along the direction of the probe that we refit at that block, and 0.7 is the block that our probe uses.
    In the other rows, we steer only some tokens at the block that our probe uses: the final token, the chat-template tokens before it, or the tokens of the user turn.
    In the row \emph{User, mean}, we steer along the direction of the probe that we refit on the mean activation over the tokens of the user's message.
    The chat template of Mistral places no token between the user turn and the final token.
    A lower bound shown as 0.00 lies below zero.
    The stakes direction is the variant of Appendix~\ref{app:steering_protocol}.%
}
\label{tab:steering_sites}
\footnotesize
\setlength{\tabcolsep}{1.3pt}
\begin{tabular}{@{}lccc@{}}
\toprule
Position & Slope & Equal norm & Equal SD \\
\midrule
@rows@
\bottomrule
\end{tabular}
\end{table}
'''


def rows(table):
    lines = []
    for short, slug in MODELS.items():
        model = table[table['model'] == slug]
        lines.append(rf'\tabband\multicolumn{{4}}{{@{{}}l}}{{\emph{{{short}}}}} \\')
        for site, name in SITES.items():
            at = model[model['site'] == site].set_index('control')
            if at.empty and (short, site) == ('Mistral', 'template'):  # no token between the user turn and the final one
                continue
            cells = [name, tex.number(tex.only(at['slope']))]
            for control in CONTROLS:
                r = at.loc[control]
                # the caption: a lower bound shown as 0.00 lies below zero
                if tex.number(r['low']) == '0.00' and not r['low'] < 0:
                    raise ValueError(f"{short}, {name}: the lower bound {r['low']} is shown as 0.00")
                cells.append(f"{tex.number(r['difference'])} {tex.interval(r['low'], r['high'])}")
            lines.append(' & '.join(cells) + r' \\')
        lines.append(r'\addlinespace')
    return '\n'.join(lines[:-1])


def main():
    out = Path(sys.argv[1])
    table = pd.read_csv(SUMMARY)
    table = table[table['dataset'] == 'tests']
    if not table['valid'].all() or set(table['site']) != set(SITES):
        raise ValueError(f'{SUMMARY}: an invalid cell or an unknown site.')
    values = dict(
        prompts=tex.only(table['prompts']),
        directions=tex.word(tex.only(len(json.loads(slopes)) for slopes in table['control_slopes'])),
        rows=rows(table),
    )
    tex.write(out, 'tables/steering/sites.tex', tex.fill(TABLE, values))


if __name__ == '__main__':
    main()
