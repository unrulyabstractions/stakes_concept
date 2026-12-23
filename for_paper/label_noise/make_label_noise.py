"""Mean ladder order correlation of the refitted curve against the share of tasks relabelled.

Reads label_noise_summary.csv, which python -m stakes_score.stability writes, and refits nothing. Writes
label_noise.pdf and label_noise.png beside it. One panel per swap scheme: a thin line per model (the mean over the
label draws) and a bold line for the mean over the models.

    PYTHONPATH=$PWD uv run --no-project --python .venv/bin/python --with matplotlib --with pandas \\
        python -P for_paper/label_noise/make_label_noise.py
"""

import argparse
from pathlib import Path

import pandas as pd

from for_paper.design import theme
from stakes_score.stability import MEAN, SCHEMES

HERE = Path(__file__).resolve().parent
NAMED = {'Inkling-2-Mini': 'Inkling', 'Qwen4-35B-A3B': 'Qwen4'}  # the two lines that stand apart
TITLES = {'adjacent': 'Adjacent swaps', 'decaying': 'Distance-weighted swaps'}


def figure(summary, stem):
    """Write <stem>.pdf and <stem>.png."""
    from matplotlib.lines import Line2D

    theme.use()
    fig = theme.figure('col', 2.1)
    grid = fig.add_gridspec(1, 2, left=0.135, right=0.985, top=0.9, bottom=0.18, wspace=0.1)
    first = None
    for i, (scheme, letter) in enumerate(zip(SCHEMES, 'ab')):
        ax = fig.add_subplot(grid[i], sharey=first)
        first = first or ax
        theme.axes_style(ax)
        rows = summary[summary['scheme'] == scheme].sort_values('p')
        for model, line in rows.groupby('model'):
            if model != MEAN:
                ax.plot(100 * line['p'], line['rho_curve'], color=theme.CONTEXT, lw=theme.LW_CONTEXT, zorder=2)
            if model in NAMED:
                ax.annotate(
                    NAMED[model],
                    (0, line['rho_curve'].iloc[0]),
                    xytext=(0, 3),
                    textcoords='offset points',
                    size=theme.FS_NOTE,
                    color=theme.INK_2,
                )
        mean = rows[rows['model'] == MEAN]
        ax.plot(
            100 * mean['p'],
            mean['rho_curve'],
            color=theme.ACCENT,
            lw=theme.LW_DATA,
            marker='o',
            ms=theme.MS,
            mec=theme.SURFACE,
            mew=theme.RING,
            zorder=4,
        )
        ax.set_xlim(-2, 42)
        ax.set_xticks([0, 10, 20, 30, 40])
        ax.set_xlabel('Tasks relabelled (%)')
        theme.panel_title(ax, letter, TITLES[scheme])
    # room under the lowest line for the legend
    first.set_ylim(summary['rho_curve'].min() - 0.2, 1)
    first.set_ylabel('Order correlation')
    fig.axes[1].tick_params(labelleft=False)
    first.legend(
        handles=[
            Line2D([], [], color=theme.ACCENT, lw=theme.LW_DATA, marker='o', ms=theme.MS, mec=theme.SURFACE),
            Line2D([], [], color=theme.CONTEXT, lw=theme.LW_CONTEXT),
        ],
        labels=['Mean of models', 'One model'],
        loc='lower left',
        fontsize=theme.FS_NOTE,
        frameon=False,
        handlelength=1.6,
        borderaxespad=0.2,
    )
    fig.add_artist(Line2D([0.004, 0.996], [0.5, 0.5], lw=0, alpha=0))
    return theme.save(fig, str(stem), expect_width=theme.COL)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--data', type=Path, default=HERE / 'label_noise_summary.csv')
    parser.add_argument('--stem', type=Path, default=HERE / 'label_noise')
    args = parser.parse_args(argv)
    print(*figure(pd.read_csv(args.data), args.stem), sep='\n')


if __name__ == '__main__':
    main()
