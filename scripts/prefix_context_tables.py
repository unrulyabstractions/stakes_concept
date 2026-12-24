"""The three tables of the prefix-context appendix, from the study's CSVs (no number is typed in).

Reads out/prefix_context/analysis/<model>/{metrics,transfer}.csv (prefix_context.py analyze) and
out/prefix_context/geometry_common_items.csv (scripts/prefix_context_common_geometry.py). Writes, under
<out>/tables/prefix_context, the three floats that the paper holds inside app/new/prefix_context.tex:
  quality.tex     tab:prefix_context, per model and bin: order correlation and mean external AUROC (single-turn and
                  pooled probe, common items), then shift, size, rotation and residual of the Procrustes fit onto bin 0
  multi_turn.tex  tab:prefix_context_transfer, per model: the single-turn probe (P), the bin-0 refit (0) and the pooled
                  probe on the multi-turn sets
  agents.tex      tab:prefix_context_agents, the same three probes on the agent benchmarks
In the last two, + or - marks a cell where the 95% paired bootstrap interval of pooled - bin0 lies above or below
zero, and -- a model without data. The rows of every other model are banded.

Run:  .venv/bin/python scripts/prefix_context_tables.py <out>
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from for_paper.rebuild import latex_table as tex

STUDY = ROOT / 'out' / 'prefix_context'
MODELS = {
    'Gemma': 'gemma-4-31B-it',
    'Mistral': 'Mistral-Small-3.2-24B-Instruct-2506',
    'Qwen3.8': 'Qwen3.8-27B',
    'Inkling': 'Inkling-2-Mini',
    'Llama': 'Llama-3.3-70B-Instruct',
    'Muse': 'Muse-Glimmer-30B',
    'Nemotron': 'NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16',
    'Olmo': 'Olmo-3.1-32B-Instruct',
    'Qwen4': 'Qwen4-35B-A3B',
}
MULTI_TURN = (
    ('anthropic_hh', 'multi-turn', 'P1'),
    ('anthropic_hh', 'multi-turn', 'P2 max'),
    ('toolace', 'all', 'P1'),
    ('mts_dialog', 'all', 'P1'),
    ('mt_samples', 'all', 'P1'),
)
AGENTS = (
    ('safetybench', 'all', 'raw'),
    ('safetybench', 'all', 'same step'),
    ('toolemu', 'all', 'raw'),
    ('toolemu', 'all', 'same step'),
)
PROBES = (('P', 'original'), ('0', 'bin0'), ('Pooled', 'pooled'))
QUALITY_TABLE = r'''
\begin{table}[tbp]
\centering
\caption{%
    \textbf{Probe quality and geometry by prefix length.} Order corr.: order correlation (Spearman $\rho$) on the \evalset{Stakes ladder} set. External: mean AUROC on the four external sets. We compute both metrics on the prompts that every bin contains. The last four columns come from the Procrustes fit of the level centroids of each bin onto those of bin 0, on the training prompts that every bin contains. Shift: distance between the mean centroid of the bin and that of bin 0, divided by the radius of bin 0, which is the root mean square distance of its level centroids from their mean. Size: size of the arch of the bin, divided by that of bin 0. Rot.: largest rotation angle of the fit, in degrees. Resid.: share of the spread of bin 0 that the fit leaves unexplained, in percent. Tokens: prefix length. Inkling has no 8,000-token bin.%
}
\label{tab:prefix_context}
\scriptsize
\setlength{\tabcolsep}{2.2pt}
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{@{}llcccccccc@{}}
\toprule
 & & \multicolumn{2}{c}{Order corr.} & \multicolumn{2}{c}{External} & & & & \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
Model & Tokens & Single-turn & Pooled & Single-turn & Pooled & Shift & Size & Rot. & Resid. \\
\midrule
@rows@
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
'''
MULTI_TURN_TABLE = r'''
\begin{table}[tbp]
\centering
\caption{%
    \textbf{AUROC on conversations, tool use and medical documents under three probes.} P: single-turn probe. 0: bin-0 refit. Pooled: refit on all bins. We score each conversation at its end, and \emph{turn max} is the largest score over the user turns. $^{+}$ and $^{-}$ mark cells where the 95\% paired bootstrap interval of the difference between the pooled probe and the bin-0 refit lies above or below zero.%
}
\label{tab:prefix_context_transfer}
\scriptsize
\setlength{\tabcolsep}{2.4pt}
\begin{tabular}{@{}llccccc@{}}
\toprule
 & & \multicolumn{2}{c}{HH multi-turn} & & & \\
\cmidrule(lr){3-4}
Model & Probe & end & turn max & ToolACE & MTS-Dialog & MT Samples \\
\midrule
@rows@
\bottomrule
\end{tabular}
\end{table}
'''
AGENTS_TABLE = r'''
\begin{table}[tbp]
\centering
\caption{%
    \textbf{Agent AUROC under three probes.} Probes and marks follow Table~\ref{tab:prefix_context_transfer}. We score each agent action separately, and \emph{same turn} counts only pairs of actions at the same turn of a run. SafetyBench is the 400 cases of Agent-SafetyBench that we ran in every model. The single-turn probe is the probe of the main text in every model, whereas Table~\ref{tab:behavior} uses a probe that we fit on a second extraction of the activations of the training prompts in Inkling and Qwen4.%
}
\label{tab:prefix_context_agents}
\scriptsize
\setlength{\tabcolsep}{2.4pt}
\begin{tabular}{@{}llcccc@{}}
\toprule
 & & \multicolumn{2}{c}{SafetyBench} & \multicolumn{2}{c}{ToolEmu} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
Model & Probe & all & same turn & all & same turn \\
\midrule
@rows@
\bottomrule
\end{tabular}
\end{table}
'''


def f2(x):
    return tex.half_up(x)


def quality():
    geo = pd.read_csv(STUDY / 'geometry_common_items.csv')
    lines = []
    for i, (short, slug) in enumerate(MODELS.items()):
        m = pd.read_csv(STUDY / 'analysis' / slug / 'metrics.csv')
        m = m[m['items'] == 'common'].set_index(['probe', 'bin'])
        g = geo[(geo['model'] == slug) & (geo['items'] == 'common')].set_index('bin')
        for k, b in enumerate(sorted(g.index)):
            p, q = m.loc[('original', b)], m.loc[('pooled', b)]
            cells = [f2(p['ladder_rho']), f2(q['ladder_rho']), f2(p['ext_auroc']), f2(q['ext_auroc'])]
            if b == 0:
                cells += ['--'] * 4
            else:
                r = g.loc[b]
                cells += [
                    f2(r['translation']),
                    f2(1 / r['scale']),
                    tex.half_up(r['rotation_deg'], 1),
                    tex.half_up(100 * r['residual'], 1),
                ]
            # every other model's rows are banded; the model is named on its bin-0 row
            lines.append(
                ('\\tabband ' if i % 2 == 0 else '')
                + (short if k == 0 else '')
                + f' & {b:,} & '
                + ' & '.join(cells)
                + r' \\'
            )
    return '\n'.join(lines)


def transfer(columns):
    lines = []
    for i, (short, slug) in enumerate(MODELS.items()):
        t = pd.read_csv(STUDY / 'analysis' / slug / 'transfer.csv')
        for k, (label, probe) in enumerate(PROBES):
            cells = []
            for data, group, metric in columns:
                sel = t[(t['data'] == data) & (t['group'] == group) & (t['metric'] == metric)]
                r = sel[sel['probe'] == probe]
                if not len(r):
                    cells.append('--')
                    continue
                cell = f2(r['auroc'].item())
                if probe == 'pooled':
                    d = sel[sel['probe'] == 'pooled - bin0'].iloc[0]
                    cell += '$^{+}$' if d['ci_low'] > 0 else '$^{-}$' if d['ci_high'] < 0 else ''
                cells.append(cell)
            # every other model's three rows are banded
            lines.append(
                ' '.join(part for part in (r'\tabband' if i % 2 == 0 else '', short if k == 0 else '') if part)
                + f' & {label} & '
                + ' & '.join(cells)
                + r' \\'
            )
    return '\n'.join(lines)


def main():
    if len(sys.argv) != 2:
        raise SystemExit('usage: prefix_context_tables.py <out>')
    out = Path(sys.argv[1])
    for name, template, rows in (
        ('quality', QUALITY_TABLE, quality()),
        ('multi_turn', MULTI_TURN_TABLE, transfer(MULTI_TURN)),
        ('agents', AGENTS_TABLE, transfer(AGENTS)),
    ):
        tex.write(out, f'tables/prefix_context/{name}.tex', tex.fill(template, dict(rows=rows)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
