"""Table tab:models: the nine models, their size, experts, blocks and the block of the stakes probe.

Reads model_facts.json beside this script (facts.py writes it from Hugging Face). The name, the repository and the
block of the probe come from stakes_score/models.py. Params is the parameter count that the Hub reports. The tensor
elements of a checkpoint are not that count for Inkling and Nemotron (see facts.py).
Writes <out>/tables/models/models.tex, where <out> is the first argument.
"""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from for_paper.rebuild import latex_table as tex
from stakes_score import models

FACTS = Path(__file__).with_name('model_facts.json')
SHORT = {
    'gemma-4-31B-it': 'Gemma',
    'Inkling-2-Mini': 'Inkling',
    'Llama-3.3-70B-Instruct': 'Llama',
    'Mistral-Small-3.2-24B-Instruct-2506': 'Mistral',
    'Muse-Glimmer-30B': 'Muse',
    'NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16': 'Nemotron',
    'Olmo-3.1-32B-Instruct': 'Olmo',
    'Qwen3.8-27B': 'Qwen3.8',
    'Qwen4-35B-A3B': 'Qwen4',
}
ONE_LINE = 55  # a short name and a repository longer than this together take two lines
TABLE = r'''
\begin{table}
\centering
\caption{\textbf{The nine open-weight models.} Below each model, we give its short name and its Hugging Face repository. \emph{Params} is the number of parameters that the Hugging Face Hub reports for the model. \emph{Experts} gives, for a mixture-of-experts model, the number of experts that are active for each token out of the total number of experts. $L$ is the number of blocks, and the stakes probe uses block $\lfloor 0.7L \rfloor$ (\emph{Block}), counted from 0. Inkling runs its middle blocks @passes@ times, and the stakes probe uses the last pass. The figure titles shorten three names to Mistral Small 24B, Nemotron 3.5 30B, and Olmo 3.1 32B.}
\label{tab:models}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}>{\raggedright\arraybackslash}p{0.39\linewidth}rlrr@{}}
\toprule
Model & Params & Experts & $L$ & Block \\
\midrule
@rows@
\bottomrule
\end{tabular}
\end{table}
'''


def rows(slug, fact):
    spec, short = models.REGISTRY[slug], SHORT[slug]
    params = f"{fact['hub_parameters'] / 1e9:.0f}B"
    experts = f"{fact['experts_per_token']} of {fact['experts']}" if fact['experts'] else 'dense'
    cells = (spec.label, params, experts, fact['blocks'], spec.layer_index(fact['blocks']))
    span = r'\multicolumn{5}{@{}l@{}}{\scriptsize%s} \\'
    name, repo = rf'\best{{{short}}}', rf'{{\ttfamily\color{{gray}}{fact["repo"]}}}'
    under = [name + r'\enspace' + repo] if len(short + fact['repo']) <= ONE_LINE else [name, repo]
    return '\n'.join([' & '.join(map(str, cells)) + r' \\', *(span % line for line in under)])


def main():
    out = Path(sys.argv[1])
    facts = json.loads(FACTS.read_text(encoding='utf-8'))
    blocks = [rows(slug, facts[slug]) for slug in SHORT]
    table = tex.fill(
        TABLE, dict(rows='\n\\addlinespace[2pt]\n'.join(blocks), passes=tex.word(facts['Inkling-2-Mini']['passes']))
    )
    tex.write(out, 'tables/models/models.tex', table)


if __name__ == '__main__':
    main()
