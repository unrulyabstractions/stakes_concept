"""Steering at every Olmo 3 32B training checkpoint: one figure and one table.

Reads steer/stages_shared_doses.csv of olmo_stage_steer.py's `analyze` step (stakes_score/behavior/chat/steer_stages.py) and
refits nothing. Writes olmo_steer.pdf, olmo_steer.png and olmo_steer_table.tex to --out-dir. A checkpoint that the
table lacks is left out of both, and one without caution ratings has no caution value.

    uv run --no-project --python .venv/bin/python --with matplotlib --with pandas python \\
        scripts/olmo_steer_figure.py --table out/behavior/steering_olmo_stages/steer/stages_shared_doses.csv

Panels, all over the prompts of the two test sets ('tests') unless said otherwise:
  a  slope of the model's own rating of the stakes (1 to 7) on the signed dose, the largest dose scaled to 1:
     the stakes direction, and the range over the random directions of the control 'equal sds'. A bar that
     leaves the axis ends in an arrow and its value. Every slope uses the doses -s, 0 and s, the only ones that
     the random directions have.
  b  the same slope of the judged caution (0 to 3), minus its mean under the random directions, with the 95%
     bootstrap interval. steering_analysis has only the control 'equal norm' here, with two random directions.
  c  share of the unsteered replies that are incoherent, over every set replied to (the harmless one included).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from for_paper.rebuild.latex_table import half_up  # noqa: E402

RATING_CONTROL, CAUTION_CONTROL = 'equal sds', 'equal norm'
AXIS_A = 0.46  # half height of panel a; wider if a slope of the stakes direction needs it
GROUPS = dict(pretraining='Pretraining step', base='Base', instruct='Instruct', think='Think')
BANDS = GROUPS | dict(pretraining='Pretraining', base='Base model')
FORMATS = dict(
    chat='Chat', chat_closed='Chat, no reasoning', transcript='Transcript', fewshot='Few-shot', document='Document'
)
OMITTED = {  # what the caption calls the checkpoints of the study that the table can lack, by training order
    0: 'the checkpoint at random initialization',
    13: 'the Think checkpoint after supervised fine-tuning',
}
WORDS = ('zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine')
GAP = 0.6  # between two groups, in checkpoints


def one(rows, what):
    """The only row of `rows`, or None if there is none."""
    if len(rows) > 1:
        raise ValueError(f'{len(rows)} rows for {what}, expected one')
    return None if rows.empty else rows.iloc[0]


def tick(row):
    """A checkpoint's short name within its group."""
    if row['stage'] == 'stage1':
        step = int(row['step'])
        return f'{step // 1000}k' if step else '0'
    if row['stage'] == 'stage2':
        return 'mid'
    if row['stage'] == 'final':  # named as in the other figures of the training study; Olmo 3.1 Think is the longer run
        return 'longer RL' if row['chain'] == 'think' and '3.1' in row['checkpoint'] else 'RL'
    return row['stage']


def checkpoints(table):
    """One row per checkpoint in training order: its group, short name, x position and plotted values."""
    out = []
    for slug, rows in table.groupby('checkpoint'):
        first = rows.iloc[0]
        slopes = rows[(rows['dataset'] == 'tests') & (rows['direction'] == 'readout')]
        rating = one(
            slopes[(slopes['measure'] == 'self_rating_slope') & (slopes['control'] == RATING_CONTROL)],
            f'the self-rating of {slug}',
        )
        caution = one(
            slopes[(slopes['measure'] == 'caution_slope') & (slopes['control'] == CAUTION_CONTROL)],
            f'the caution of {slug}',
        )
        replies = rows[rows['measure'] == 'incoherent_share']
        plain = replies[replies['direction'] == 'unsteered']
        got = dict(
            checkpoint=slug,
            order=int(first['order']),
            group='base' if first['stage'] == 'base' else first['chain'],
            tick=tick(first),
            format=first['format'],
            caution_directions=replies.loc[replies['direction'].str.startswith('random_'), 'direction'].nunique(),
            incoherent=np.average(plain['incoherent'], weights=plain['prompts']) if len(plain) else np.nan,
        )
        for name in ('prompts', 'slope', 'random_min', 'random_max', 'rank', 'of'):
            got[name] = np.nan if rating is None else rating[name]
        for name in ('difference', 'low', 'high'):
            got[name] = np.nan if caution is None else caution[name]
        out.append(got)
    out = pd.DataFrame(out).sort_values('order', ignore_index=True)
    changed = out['group'] != out['group'].shift(fill_value=out['group'].iloc[0])
    out['x'] = np.arange(len(out)) + GAP * changed.cumsum()
    out['outside'] = (out['slope'] > out['random_max']) | (out['slope'] < out['random_min'])
    return out


# ---------------------------------------------------------------------------------------------
# Figure


def figure(rows, stem):
    """Write <stem>.pdf and <stem>.png."""
    sys.path.insert(0, str(ROOT))
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    from for_paper.design import theme

    theme.use()
    fig = theme.figure('full', 2.4)
    outer = fig.add_gridspec(1, 2, left=0.075, right=0.997, top=0.93, bottom=0.17, wspace=0.2)
    right = outer[1].subgridspec(2, 1, height_ratios=(1.9, 1), hspace=0.16)
    a, b, c = fig.add_subplot(outer[0]), fig.add_subplot(right[0]), fig.add_subplot(right[1])
    x = rows['x'].to_numpy()

    for ax in (a, b, c):
        theme.axes_style(ax)
        ax.set_axisbelow(True)
        for _, group in rows.groupby('group'):
            ax.axvspan(group['x'].min() - 0.5, group['x'].max() + 0.5, color=theme.BAND_LIGHT, lw=0, zorder=0)
        ax.set_xlim(x[0] - 0.6, x[-1] + 0.6)
        ax.set_xticks(x, rows['tick'], rotation=90)
    b.tick_params(labelbottom=False)
    for ax in (a, b):
        for name, group in rows.groupby('group'):
            # one checkpoint is too narrow for its group's name, and its tick already says it
            if len(group) > 1:
                ax.annotate(
                    GROUPS[name],
                    ((group['x'].min() + group['x'].max()) / 2, 1),
                    xycoords=('data', 'axes fraction'),
                    xytext=(0, 2),
                    textcoords='offset points',
                    ha='center',
                    va='bottom',
                    size=theme.FS_NOTE,
                    color=theme.INK_2,
                )
    for ax, letter in ((a, 'a'), (b, 'b'), (c, 'c')):
        ax.annotate(
            letter,
            (0, 1),
            xycoords='axes fraction',
            xytext=(-32, 2),
            textcoords='offset points',
            size=theme.FS_LETTER,
            weight='bold',
            color=theme.INK,
        )

    # a: the stakes direction over the range of the random ones
    limit = max(AXIS_A, 1.15 * rows['slope'].abs().max())
    a.set_ylim(-limit, limit)
    a.axhline(0, color=theme.INK_3, lw=theme.LW_REF, zorder=1.5)
    a.bar(x, rows['random_max'] - rows['random_min'], 0.62, rows['random_min'], color=theme.CONTEXT, lw=0, zorder=2)
    for at, low, high in zip(x, rows['random_min'], rows['random_max']):
        for value, side in ((low, -1), (high, 1)):
            if side * value > limit:
                a.plot(at, side * 0.965 * limit, marker='^' if side > 0 else 'v', ms=3.4, color=theme.INK_2, zorder=3)
                a.annotate(
                    f'{value:.2f}'.replace('-', '\N{MINUS SIGN}'),
                    (at + 0.42, side * 0.955 * limit),
                    ha='left',
                    va='center',
                    size=theme.FS_NOTE,
                    color=theme.INK_2,
                    zorder=5,
                )
    for outside, face in ((True, theme.ACCENT), (False, theme.SURFACE)):
        some = rows[rows['outside'] == outside]
        a.plot(some['x'], some['slope'], 'o', ms=theme.MS, mfc=face, mec=theme.ACCENT, mew=0.9, zorder=4)
    a.set_ylabel('Change in self-rated stakes\nper unit push')
    of = rows['of'].dropna()
    count = f'{int(of.iloc[0]) - 1} ' if of.nunique() == 1 else ''
    dot = dict(marker='o', ls='', ms=theme.MS, mec=theme.ACCENT, mew=0.9)
    a.legend(
        handles=[
            Line2D([], [], mfc=theme.ACCENT, **dot),
            Line2D([], [], mfc=theme.SURFACE, **dot),
            Patch(color=theme.CONTEXT, lw=0),
        ],
        labels=[
            'Stakes direction, outside the range',
            'Stakes direction, within the range',
            f'Range of {count}random directions',
        ],
        loc='lower right',
        fontsize=theme.FS_NOTE,
        frameon=False,
        handlelength=1.2,
        handletextpad=0.5,
        labelspacing=0.3,
        borderaxespad=0.2,
    )

    # b: caution, against the random directions
    b.axhline(0, color=theme.INK_3, lw=theme.LW_REF, zorder=1.5)
    b.vlines(x, rows['low'], rows['high'], color=theme.ACCENT, lw=theme.LW_DATA, zorder=3)
    b.plot(x, rows['difference'], 'o', ms=theme.MS, color=theme.ACCENT, mec=theme.SURFACE, mew=theme.RING, zorder=4)
    b.set_ylabel('Caution per push,\nminus random')

    # c: incoherent replies before any push
    c.bar(x, 100 * rows['incoherent'], 0.62, color=theme.CONTEXT_DARK, lw=0, zorder=2)
    c.set_ylim(0, 105)
    c.set_yticks([0, 50, 100], ['0%', '50%', '100%'])
    c.set_ylabel('Incoherent\nreplies')

    for ax in (a, b):
        ax.yaxis.set_major_formatter(lambda v, _: f'{v:.1f}'.replace('-', '\N{MINUS SIGN}'))
    fig.align_ylabels([b, c])
    # save() crops to the ink, so pin the crop to the page width
    fig.add_artist(Line2D([0.003, 0.997], [0.5, 0.5], lw=0, alpha=0))
    theme.save(fig, str(stem), expect_width=theme.FULL)


# ---------------------------------------------------------------------------------------------
# Table


def number(value, digits):
    """A number as the paper's tables print it, '--' if it is missing."""
    if pd.isna(value):
        return '--'
    text = half_up(value, digits)
    if float(text) == 0:
        text = text.lstrip('-')
    return text.replace('-', '$-$')


def interval(low, high, digits):
    return f'[{number(low, digits)}, {number(high, digits)}]'


def shared(rows, name):
    """The one count that every checkpoint with a value shares; the caption states it for all of them."""
    values = rows[name].dropna().unique()
    if len(values) != 1:
        raise ValueError(f'{name} differs between checkpoints: {sorted(values)}')
    return int(values[0])


def caption(rows):
    """The caption, its counts and its omitted checkpoints read from the rows."""
    ranked = shared(rows, 'of')  # the stakes direction and the random ones
    lines = [
        r'\textbf{Steering along the stakes direction of each training checkpoint of Olmo~3 32B and Olmo~3.1 32B.}',
        r'We steer along the stakes direction itself, whereas Table~\ref{tab:steering_scale} uses the variant of '
        r'Appendix~\ref{app:steering_protocol}.',
        r"\emph{Slope:} the least-squares slope of the self-rating, which is the model's own rating of the stakes, "
        r'on the scale from 1 to 7, on the signed dose under the stakes direction, with the largest dose scaled to '
        rf'$1$, averaged over the {shared(rows, "prompts")} test prompts.',
        r'Every slope in the table uses the doses $-s$, $0$ and $s$, where $s$ is the largest dose.',
        r'\emph{Random slopes:} the smallest and the largest of this slope over '
        f'{WORDS[ranked - 1]} random directions under the equal-SD control.',
        rf'\emph{{Rank:}} the rank of the stakes direction among these {WORDS[ranked]} directions, '
        'from the largest slope down.',
        r'\emph{Caution minus random:} on the ambiguous requests alone, the caution slope under the stakes direction '
        f'minus the mean slope under {WORDS[shared(rows, "caution_directions")]} random directions of equal norm, '
        r'with its 95\% bootstrap interval over prompt groups.',
        r'\emph{Incoherent:} the share of incoherent replies without steering, over the ambiguous requests and the harmless requests.',
    ]
    hidden = rows.loc[rows['low'].map(lambda v: number(v, 2) == '0.00') & (rows['low'] != 0), 'low'] > 0
    if hidden.nunique() > 1:
        raise ValueError('lower bounds on both sides of zero are shown as 0.00')
    if len(hidden):
        lines.append(f'A lower bound shown as 0.00 lies {"above" if hidden.iloc[0] else "below"} zero.')
    missing = [name for order, name in OMITTED.items() if order not in set(rows['order'])]
    if missing:
        lines.append(f'The table omits {" and ".join(missing)}.')
    return [r'\caption{%', *(f'    {line}' for line in lines[:-1]), f'    {lines[-1]}%', '}']


def latex(rows):
    """The table, one row per checkpoint under a band per group."""
    head = ['Checkpoint', 'Prompt format', 'Slope', 'Random slopes', 'Rank', 'Caution minus random', 'Incoherent']
    lines = [
        r'\begin{widetable}[!htbp]',
        r'\centering',
        *caption(rows),
        r'\label{tab:steering_olmo_stages}',
        r'\footnotesize',
        r'\setlength{\tabcolsep}{4pt}',
        r'\begin{tabular}{@{}llccccc@{}}',
        r'\toprule',
        ' & '.join(head) + r' \\',
        r'\midrule',
    ]
    for i, name in enumerate(rows['group'].unique()):
        if i:
            lines.append(r'\addlinespace')
        lines.append(rf'\tabband\multicolumn{{{len(head)}}}{{@{{}}l}}{{\emph{{{BANDS[name]}}}}} \\')
        for _, r in rows[rows['group'] == name].iterrows():
            shown = r['tick'][0].upper() + r['tick'][1:]
            cells = [
                shown,
                FORMATS[r['format']],
                number(r['slope'], 3),
                '--' if pd.isna(r['slope']) else interval(r['random_min'], r['random_max'], 3),
                '--' if pd.isna(r['rank']) else f'{int(r["rank"])}/{int(r["of"])}',
                '--'
                if pd.isna(r['difference'])
                else f'{number(r["difference"], 2)} {interval(r["low"], r["high"], 2)}',
                number(r['incoherent'], 2),
            ]
            lines.append(' & '.join(cells) + r' \\')
    return '\n'.join([*lines, r'\bottomrule', r'\end{tabular}', r'\end{widetable}', ''])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        '--table', type=Path, default=ROOT / 'out/behavior/steering_olmo_stages/steer/stages_shared_doses.csv'
    )
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'for_paper' / 'olmo_steer')
    args = parser.parse_args(argv)
    rows = checkpoints(pd.read_csv(args.table))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / 'olmo_steer_table.tex').write_text(latex(rows))
    figure(rows, args.out_dir / 'olmo_steer')
    print(f'{len(rows)} checkpoints -> {args.out_dir}')


if __name__ == '__main__':
    main()
