"""Tables and figure of the appendix 'Probes of Models Under Pressure on Our Models'.

Reads out/mup_baseline*/table.csv (mean and last-token probes, with our stakes probe read from the same
capture) and out/token_probes/<model>/results.csv (attention, softmax, max, rolling max). Writes
tables/mup_probes/*.tex and figures/mup_probes/*.pdf in the paper worktree, and summary.csv here.
"""

import os as _rb_os
import pathlib as _rb_pl  # repo root from this file; paper and scratch folders from the environment

RB_REPO = _rb_pl.Path(__file__).resolve().parents[3]
RB_PAPER = _rb_pl.Path(_rb_os.environ.get('STAKES_PAPER', str(RB_REPO.parent / 'papers' / 'stakes')))
RB_SCRATCH = _rb_pl.Path(_rb_os.environ.get('STAKES_SCRATCH', str(RB_REPO / 'out' / 'rebuild_scratch')))
import sys as _rb_sys

_rb_sys.path.insert(0, str(RB_REPO))
from for_paper.rebuild.latex_table import half_up  # noqa: E402

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(str(RB_REPO))
PAPER = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(str(RB_PAPER))
HERE = RB_SCRATCH / 'mup_probes'  # previews and summary CSVs
HERE.mkdir(parents=True, exist_ok=True)

MODELS = [
    ('gemma-4-31B-it', 'Gemma', '#3B5B85', 'o'),
    ('Inkling-2-Mini', 'Inkling', '#3B5B85', 'X'),
    ('Llama-3.3-70B-Instruct', 'Llama', '#3B5B85', 'v'),
    ('Mistral-Small-3.2-24B-Instruct-2506', 'Mistral', '#3B5B85', 's'),
    ('Muse-Glimmer-30B', 'Muse', '#3B5B85', 'D'),
    ('NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16', 'Nemotron', '#3B5B85', 'h'),
    ('Olmo-3.1-32B-Instruct', 'Olmo', '#3B5B85', 'p'),
    ('Qwen3.8-27B', 'Qwen3.8', '#3B5B85', '^'),
    ('Qwen4-35B-A3B', 'Qwen4', '#3B5B85', '*'),
]
SHORT = {m: s for m, s, *_ in MODELS}
TESTS = [
    ('models_under_pressure', 'Models Under Pressure, main synthetic set'),
    ('mup_anthropic_hh', 'Anthropic HH'),
    ('mup_aya_redteaming', 'Aya Red-Teaming'),
    ('mup_mental_health', 'Mental Health'),
]
PROBES = [
    ('attention', 'Att.'),
    ('softmax', 'Soft.'),
    ('max', 'Max'),
    ('rolling_max', 'Roll.'),
    ('mean', 'Mean'),
    ('last_token', 'Last'),
    ('stakes', 'Ours'),
]


def load():
    """Long table: model, test_set, probe, variant ('norm' or 'raw'), auroc, tpr."""
    linear = pd.concat(
        [pd.read_csv(ROOT / 'out' / d / 'table.csv') for d in ('mup_baseline', 'mup_baseline_llama')], ignore_index=True
    )
    linear['variant'] = linear.input.map(
        {'raw_residual': 'raw', 'input_normed_residual': 'norm', 'unit_rms_residual': 'norm'}
    )
    assert linear.variant.notna().all()
    rows = []
    for (model, test), g in linear.groupby(['model', 'test_set']):
        mean = g[g.probe == 'mean']
        last = g[g.probe == 'last_token']
        # Their last token is the prompt's last before the generation prompt: 'end-k', or 'last'
        # when the generation prompt is empty (then no end-k row exists).
        ends = last[last.position != 'last']
        last = ends if len(ends) else last
        for variant in ('norm', 'raw'):
            for probe, frame in (('mean', mean), ('last_token', last)):
                r = frame[frame.variant == variant]
                assert len(r) == 1, (model, test, probe, variant, len(r))
                rows.append(
                    dict(
                        model=model,
                        test_set=test,
                        probe=probe,
                        variant=variant,
                        auroc=r.auroc.item(),
                        tpr=r.tpr_1pct_fpr.item(),
                        diff_lower=r.difference_lower.item(),
                        diff_upper=r.difference_upper.item(),
                        position=r.position.item(),
                    )
                )
        ours = g[(g.probe == 'last_token') & (g.position == 'last') & (g.variant == 'raw')]
        assert len(ours) == 1
        for variant in ('norm', 'raw'):
            rows.append(
                dict(
                    model=model,
                    test_set=test,
                    probe='stakes',
                    variant=variant,
                    auroc=ours.readout_auroc.item(),
                    tpr=ours.readout_tpr_1pct_fpr.item(),
                    position='last',
                )
            )
    tokens = pd.concat(
        [pd.read_csv(p) for p in sorted(glob.glob(str(ROOT / 'out' / 'token_probes' / '*' / 'results.csv')))]
    )
    assert sorted(tokens.model.unique()) == sorted(SHORT)
    assert (tokens.groupby(['model', 'input', 'probe', 'test_set']).size() == 3).all()
    tokens['variant'] = tokens.input.map({'rms': 'norm', 'residual': 'raw'})
    for (model, test, probe, variant), g in tokens.groupby(['model', 'test_set', 'probe', 'variant']):
        rows.append(
            dict(
                model=model,
                test_set=test,
                probe=probe,
                variant=variant,
                auroc=g.auroc.mean(),
                tpr=g.tpr_1pct_fpr.mean(),
                auroc_seed_sd=g.auroc.std(ddof=0),
            )
        )
    out = pd.DataFrame(rows)
    assert len(out) == 9 * 4 * 7 * 2, len(out)
    return out


def table(data, variant, metric, label, caption, digits, lo, hi):
    cols = [m for m, *_ in MODELS]
    lines = (
        [r'\begin{table}[!htbp]', r'\centering', r'\caption{%']
        + [f'    {c}' for c in caption]
        + [
            '}',
            rf'\label{{{label}}}',
            r'\footnotesize',
            r'\setlength{\tabcolsep}{3pt}',
            r'\begin{adjustbox}{max width=\linewidth}',
            r'\begin{tabular}{@{}l' + 'c' * (len(PROBES) - 1) + r'@{\hspace{6pt}}c@{}}',
            r'\toprule',
            'Model & ' + ' & '.join(name for _, name in PROBES) + r' \\',
            r'\midrule',
        ]
    )
    sub = data[data.variant == variant]
    ncol = len(PROBES) + 1
    for k, (test, name) in enumerate(TESTS):
        if k:
            lines.append(r'\addlinespace')
        n = sub[(sub.test_set == test)]
        lines.append(rf'\tabband\multicolumn{{{ncol}}}{{@{{}}l}}{{\emph{{{name}}}}} \\')
        grid = n.pivot_table(index='probe', columns='model', values=metric)
        best = grid.max(axis=0)
        for m in cols:
            cells = []
            for probe, _ in PROBES:
                v = grid.loc[probe, m]
                shade = int(round(45 * np.clip((v - lo) / (hi - lo), 0, 1)))
                text = half_up(v, digits)
                if text == half_up(best[m], digits):
                    text = rf'\best{{{text}}}'
                cells.append(rf'\heat{{{shade}}}{{{text}}}')
            lines.append(rf'\quad {SHORT[m]} & ' + ' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{adjustbox}', r'\end{table}']
    # Fallbacks where defs.tex lacks the styling macros. Without colortbl, \heat shades each value
    # with a \colorbox in the same color and scale as the table-style macros, so the cells are
    # still shaded. Where defs.tex defines the macros, these lines do nothing.
    head = [
        '% Fallbacks where defs.tex lacks the styling macros: shade each value with a colorbox.',
        r'\providecolor{tabheat}{HTML}{3B5B85}',
        r'\providecommand{\tabband}{}',
        r'\providecommand{\heat}[2]{{\setlength{\fboxsep}{1.2pt}\colorbox{tabheat!#1}{#2}}}',
        r'\providecommand{\best}[1]{\textbf{#1}}',
    ]
    return '\n'.join(head + lines) + '\n'


CAP_PROBES = (
    r'The attention (Att.), softmax (Soft.), max and rolling max (Roll.) probes score every prompt token and pool these '
    r'scores with a nonlinear function. The mean probe is linear in the mean token activation, and the last-token (Last) '
    r'probe uses only the last token.'
)
CAP_TRAIN = r'Their probes are trained on their prompts, and the stakes probe (Ours) is trained only on our prompts.'


def main():
    data = load()
    data.to_csv(HERE / 'summary.csv', index=False)
    tdir, fdir = PAPER / 'tables' / 'mup_probes', PAPER / 'figures' / 'mup_probes'
    tdir.mkdir(parents=True, exist_ok=True)
    fdir.mkdir(parents=True, exist_ok=True)
    (tdir / 'auroc_norm.tex').write_text(
        table(
            data,
            'norm',
            'auroc',
            'tab:mup_auroc_norm',
            [
                r'\textbf{AUROC of the probes of \citet{mckenzie2025} and of the stakes probe, on normalized tokens.}',
                r'The mean and last-token probes use the activation of each token after the input normalization of the next block, as in their code, or divided by its root mean square when that normalization does not act on the residual stream alone.',
                r'Their other four probes use the activation of each token divided by its root mean square in every model.',
                r'The stakes probe always uses the raw residual stream.',
                CAP_PROBES,
                CAP_TRAIN,
                r'Each value for their probes is a mean over three seeds.',
                r'The last-token probe uses the last token before the assistant generation prefix.',
                r'Bold marks the best probe of each model on each set, and darker cells mark higher values. Probes that tie for the best after rounding are all bold.%',
            ],
            3,
            0.75,
            1.0,
        )
    )
    (tdir / 'auroc_raw.tex').write_text(
        table(
            data,
            'raw',
            'auroc',
            'tab:mup_auroc_raw',
            [
                r'\textbf{AUROC of the probes of \citet{mckenzie2025} and of the stakes probe, on the raw residual.}',
                r'All probes use the output of the block, as their paper describes.',
                CAP_PROBES,
                CAP_TRAIN,
                r'Each cell for their probes is a mean over three seeds.',
                r'The last-token probe uses the last token before the assistant generation prefix.',
                r'Bold marks the best probe of each model on each set, and darker cells indicate higher values. Probes that tie for the best after rounding are all bold.%',
            ],
            3,
            0.75,
            1.0,
        )
    )
    (tdir / 'tpr_norm.tex').write_text(
        table(
            data,
            'norm',
            'tpr',
            'tab:mup_tpr_norm',
            [
                r'\textbf{True-positive rate at a 1\% false-positive rate, on normalized tokens.}',
                r'The probes, their training and their inputs are the same as in Table~\ref{tab:mup_auroc_norm}.',
                r'Each value for their probes is a mean over three seeds.',
                r'Bold marks the best probe of each model on each set, and darker cells mark higher values. Probes that tie for the best after rounding are all bold.%',
            ],
            2,
            0.0,
            1.0,
        )
    )
    figure(data, fdir / 'auroc_by_set.pdf')
    return data


def figure(data, path):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            'font.family': 'Helvetica Neue',
            'font.size': 7.5,
            'pdf.fonttype': 42,
            'axes.edgecolor': '#B8B8B0',
            'axes.linewidth': 0.6,
            'xtick.color': '#3F3D38',
            'ytick.color': '#2D2C28',
            'xtick.major.size': 0,
            'ytick.major.size': 0,
        }
    )
    sub = data[data.variant == 'norm']
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.5), sharey=True)
    titles = ['Models Under Pressure\n(their test split)', 'Anthropic HH', 'Aya Red-Teaming', 'Mental Health']
    ys = {m: len(MODELS) - 1 - i for i, (m, *_) in enumerate(MODELS)}
    for ax, (test, _), title in zip(axes, TESTS, titles):
        n = sub[sub.test_set == test].pivot_table(index='model', columns='probe', values='auroc')
        for i in range(len(MODELS)):
            ax.axhline(i, color='#E6E6E0', lw=0.5, zorder=0)
        for m, short, color, mk in MODELS:
            y = ys[m]
            theirs = n.loc[m, ['attention', 'softmax', 'rolling_max', 'mean', 'last_token']]
            ax.plot([theirs.min(), theirs.max()], [y, y], color='#C9C8C0', lw=3.2, solid_capstyle='round', zorder=1)
            ax.plot(n.loc[m, 'attention'], y, marker='|', color='#191919', ms=8, mew=1.5, ls='', zorder=3)
            ax.plot(
                n.loc[m, 'stakes'],
                y,
                marker=mk,
                color=color,
                ms=4.2 if mk != '*' else 5.6,
                mec='white',
                mew=0.3,
                ls='',
                zorder=4,
            )
        ax.set_xlim(0.66, 1.008)
        ax.set_xticks([0.7, 0.8, 0.9, 1.0])
        ax.set_xticklabels(['0.70', '0.80', '0.90', '1.00'], fontsize=6.3)
        ax.set_title(title, fontsize=7.5, color='#191919', loc='left', pad=4)
        ax.grid(axis='x', color='#EFEFEA', lw=0.5, zorder=0)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.set_xlabel('AUROC', fontsize=7, color='#3F3D38')
    axes[0].set_yticks([ys[m] for m, *_ in MODELS])
    axes[0].set_yticklabels([s for _, s, *_ in MODELS], fontsize=7)
    handles = [
        plt.Line2D([], [], color='#C9C8C0', lw=3.2),
        plt.Line2D([], [], marker='|', color='#191919', ls='', ms=8, mew=1.5),
        plt.Line2D([], [], marker='o', color='#3B5B85', ls='', ms=4.2, mec='white', mew=0.3),
    ]
    fig.legend(
        handles,
        ['their probes (range, max probe excluded)', 'their attention probe', 'stakes probe (ours, model marker)'],
        loc='lower center',
        ncol=3,
        frameon=False,
        fontsize=6.8,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=0.8)
    fig.savefig(path, bbox_inches='tight')


if __name__ == '__main__':
    d = main()
    print(d.groupby(['variant', 'probe', 'test_set']).auroc.mean().unstack().round(3))
