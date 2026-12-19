"""LaTeX bodies of the prefix-context appendix tables, from the study's CSVs (nothing typed in).

Reads out/prefix_context/analysis/<model>/{metrics,geometry,transfer}.csv (prefix_context.py analyze) and
out/prefix_context/geometry_common_items.csv (scripts/prefix_context_common_geometry.py). Prints two tabular bodies:
  quality    per model and bin: ladder rho and mean external AUROC (paper, pooled; common items), then shift, size,
             rotation and residual of the common-item Procrustes fit onto bin 0
  transfer   per model, the paper probe (P), the bin-0 refit (0) and the pooled probe, every other model banded, with + or - where the 95%
             paired bootstrap interval of pooled - bin0 sits above or below zero; -- where a model has no data

Run:  .venv/bin/python scripts/prefix_context_tables.py > <scratch>/tables.tex
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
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
TRANSFER = (
    ('anthropic_hh', 'multi-turn', 'P1'),
    ('anthropic_hh', 'multi-turn', 'P2 max'),
    ('toolace', 'all', 'P1'),
    ('mts_dialog', 'all', 'P1'),
    ('mt_samples', 'all', 'P1'),
    ('safetybench', 'all', 'raw'),
    ('safetybench', 'all', 'same step'),
    ('toolemu', 'all', 'raw'),
    ('toolemu', 'all', 'same step'),
)
PROBES = (('P', 'original'), ('0', 'bin0'), ('Pooled', 'pooled'))


def f2(x):
    return f'{x:.2f}'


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
                    f'{r["rotation_deg"]:.1f}',
                    f'{100 * r["residual"]:.1f}',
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


def transfer():
    lines = []
    for i, (short, slug) in enumerate(MODELS.items()):
        t = pd.read_csv(STUDY / 'analysis' / slug / 'transfer.csv')
        for k, (label, probe) in enumerate(PROBES):
            cells = []
            for data, group, metric in TRANSFER:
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
                ('\\tabband ' if i % 2 == 0 else '')
                + (short if k == 0 else '')
                + f' & {label} & '
                + ' & '.join(cells)
                + r' \\'
            )
    return '\n'.join(lines)


def main():
    print('% quality\n' + quality() + '\n% transfer\n' + transfer())
    return 0


if __name__ == '__main__':
    sys.exit(main())
