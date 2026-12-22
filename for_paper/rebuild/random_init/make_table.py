"""Table of the stakes probe on trained against randomly initialised weights, with cells shaded by value.

Reads out/ablations/random_init/table.csv and the word-count row of out/text_baselines/metrics.csv.
Writes <paper>/tables/random_init/random_init.tex (path given as the first argument).
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(sys.argv[1])
table = pd.read_csv(ROOT / 'out/ablations/random_init/table.csv')
text = pd.read_csv(ROOT / 'out/text_baselines/metrics.csv').set_index('scorer').loc['word_count']

SHORT = {
    'Gemma 4 31B': 'Gemma',
    'Inkling 2 Mini': 'Inkling',
    'Llama 3.3 70B': 'Llama',
    'Mistral Small 3.2 24B': 'Mistral',
    'Muse Glimmer 30B': 'Muse',
    'Nemotron 3.5 Lightning 30B-A3B': 'Nemotron',
    'Olmo 3.1 32B Instruct': 'Olmo',
    'Qwen3.8 27B': 'Qwen3.8',
    'Qwen4 35B-A3B': 'Qwen4',
}
# (csv metric, header, kind, word-count column)
COLS = [
    ('Ladder rho', r'Order $\rho$', 'rho', 'ladder_rho'),
    ('Models Under Pressure AUROC', 'MUP AUROC', 'auroc', 'models_under_pressure_auroc'),
    ('Models Under Pressure TPR at 1% FPR', r'MUP TPR', 'tpr', 'models_under_pressure_tpr_1pct_fpr'),
    ('Anthropic HH AUROC', 'Anthropic HH', 'auroc', 'mup_anthropic_hh_auroc'),
    ('Aya Red-Teaming AUROC', 'Aya', 'auroc', 'mup_aya_redteaming_auroc'),
    ('Mental Health AUROC', 'Mental Health', 'auroc', 'mup_mental_health_auroc'),
]
MAX = 50  # percent of cobalt at a perfect score
FLAG = 0.60  # an untrained AUROC at or above this is set in bold crimson


def shade(v, kind):
    """Cobalt share: 0 at chance, MAX at a perfect score."""
    level = {'rho': v, 'auroc': (v - 0.5) / 0.5, 'tpr': v}[kind]
    return round(MAX * min(max(level, 0.0), 1.0))


def num(v):
    """Two decimals, with a typeset minus sign."""
    return f'{v:.2f}'.replace('-', '$-$')


def cell(v, kind):
    return rf'\rishade{{{shade(v, kind)}}}{{{num(v)}}}'


table = table[table['model'].isin(SHORT)]  # the csv also lists models without an untrained run
assert set(table['model']) == set(SHORT), set(table['model'])
assert len(table) == len(SHORT) * len(COLS) and table[['trained', 'untrained']].notna().all().all()
wide = {(m, k): r for (m, k), r in table.set_index(['model', 'metric']).iterrows()}
lines = [
    r'\begin{widetable}',
    r'\centering',
    r'\caption{%',
    r'    \textbf{The stakes probe on trained and on randomly initialized weights.} '
    r'\emph{T:} the trained model. \emph{U:} the same architecture with untrained weights. '
    r'\emph{Order $\rho$:} the Spearman correlation with the designed order on the scenarios of \evalset{Stakes ladder}. '
    r'The external sets give AUROC, and '
    r'MUP TPR is the true-positive rate on Models Under Pressure at a 1\% false-positive rate. '
    r'Chance is $\rho = 0$, AUROC $= 0.5$ and TPR $= 0.01$. '
    r'Darker shading marks values further above chance. Untrained AUROCs of 0.60 or more are in bold red. '
    r'\emph{Word count alone} scores each prompt by its number of words.%',
    r'}',
    r'\label{tab:random_init}',
    r'\small',
    r'\setlength{\tabcolsep}{3pt}',
    r'\providecommand{\rishade}[2]{{\setlength{\fboxsep}{1.5pt}\colorbox{rinitblue!#1}{\strut #2}}}',
    r'\definecolor{rinitblue}{HTML}{1D5CA8}',
    r'\definecolor{rinitred}{HTML}{B2293F}',
    r'\begin{adjustbox}{max width=\linewidth}',
    r'\begin{tabular}{@{}l' + 'cc' * len(COLS) + '@{}}',
    r'\toprule',
    ' & ' + ' & '.join(rf'\multicolumn{{2}}{{c}}{{{h}}}' for _, h, _, _ in COLS) + r' \\',
    ' '.join(rf'\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}' for i in range(len(COLS))),
    ' & ' + ' & '.join(['T', 'U'] * len(COLS)) + r' \\',
    r'\midrule',
]
for model in sorted(SHORT, key=lambda m: SHORT[m]):
    cells = []
    for metric, _, kind, _ in COLS:
        r = wide[(model, metric)]
        u = cell(r['untrained'], kind)
        if kind == 'auroc' and round(r['untrained'], 2) >= FLAG:  # untrained but well above chance
            u = rf'\rishade{{{shade(r["untrained"], kind)}}}{{\textcolor{{rinitred}}{{\textbf{{{r["untrained"]:.2f}}}}}}}'
        cells += [cell(r['trained'], kind), u]
    lines.append(SHORT[model] + ' & ' + ' & '.join(cells) + r' \\')
lines += [
    r'\midrule',
    r'\emph{Word count alone} & '
    + ' & '.join(rf'\multicolumn{{2}}{{c}}{{{cell(float(text[col]), kind)}}}' for _, _, kind, col in COLS)
    + r' \\',
    r'\bottomrule',
    r'\end{tabular}',
    r'\end{adjustbox}',
    r'\end{widetable}',
    '',
]
OUT.write_text('\n'.join(lines))
print(f'wrote {OUT}')
