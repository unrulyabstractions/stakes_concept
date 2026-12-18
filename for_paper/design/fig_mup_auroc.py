"""Fig. fig:mup_auroc in the paper's visual language: the stakes probe against the probes of
McKenzie et al. (2025) on four test sets, nine models as rows.

Reads the same inputs as out/mup_probes/paper/make.py (out/mup_baseline*/table.csv and
out/token_probes/*/results.csv) with the same loader, and plots the same values: per set and
model, the range of their attention, softmax, rolling max, mean and last-token probes on
normalized inputs, their attention probe, and the stakes probe.

Run:  PYTHONPATH=$PWD uv run -q --no-project --with matplotlib --with numpy --with pandas \
          --with scipy python for_paper/design/fig_mup_auroc.py [out_stem]
"""

from __future__ import annotations

import glob
import os
import sys
import tempfile
from pathlib import Path

import matplotlib.transforms as mtrans
import pandas as pd
from matplotlib.lines import Line2D

from for_paper.design import theme as T

ROOT = Path(__file__).resolve().parents[2]
OUT = os.path.join(
    os.environ.get("DESIGN_FIGS", os.path.join(tempfile.gettempdir(), "stakes_design", "figs")), 'mup_auroc'
)

# Fixed model order (theme.MODELS) and the run names behind each short name.
RUN = {
    'Gemma': 'gemma-4-31B-it',
    'Inkling': 'Inkling-2-Mini',
    'Llama': 'Llama-3.3-70B-Instruct',
    'Mistral': 'Mistral-Small-3.2-24B-Instruct-2506',
    'Muse': 'Muse-Glimmer-30B',
    'Nemotron': 'NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16',
    'Olmo': 'Olmo-3.1-32B-Instruct',
    'Qwen3.8': 'Qwen3.8-27B',
    'Qwen4': 'Qwen4-35B-A3B',
}
TESTS = [
    ('models_under_pressure', 'Models Under Pressure'),
    ('mup_anthropic_hh', 'Anthropic HH'),
    ('mup_aya_redteaming', 'Aya Red-Teaming'),
    ('mup_mental_health', 'Mental Health'),
]
THEIRS = ['attention', 'softmax', 'rolling_max', 'mean', 'last_token']  # max probe left out


def load() -> pd.DataFrame:
    """Same long table as make.load(): model, test_set, probe, variant, auroc."""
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
        ends = last[last.position != 'last']
        last = ends if len(ends) else last
        for variant in ('norm', 'raw'):
            for probe, frame in (('mean', mean), ('last_token', last)):
                r = frame[frame.variant == variant]
                assert len(r) == 1, (model, test, probe, variant, len(r))
                rows.append(dict(model=model, test_set=test, probe=probe, variant=variant, auroc=r.auroc.item()))
        ours = g[(g.probe == 'last_token') & (g.position == 'last') & (g.variant == 'raw')]
        assert len(ours) == 1
        for variant in ('norm', 'raw'):
            rows.append(
                dict(model=model, test_set=test, probe='stakes', variant=variant, auroc=ours.readout_auroc.item())
            )
    tokens = pd.concat(
        [pd.read_csv(p) for p in sorted(glob.glob(str(ROOT / 'out' / 'token_probes' / '*' / 'results.csv')))]
    )
    assert sorted(tokens.model.unique()) == sorted(RUN.values())
    assert (tokens.groupby(['model', 'input', 'probe', 'test_set']).size() == 3).all()
    tokens['variant'] = tokens.input.map({'rms': 'norm', 'residual': 'raw'})
    for (model, test, probe, variant), g in tokens.groupby(['model', 'test_set', 'probe', 'variant']):
        rows.append(dict(model=model, test_set=test, probe=probe, variant=variant, auroc=g.auroc.mean()))
    out = pd.DataFrame(rows)
    assert len(out) == 9 * 4 * 7 * 2, len(out)
    return out


def plotted(data: pd.DataFrame) -> pd.DataFrame:
    """Every plotted value: one row per (set, model) with lo, hi, attention, stakes."""
    sub = data[data.variant == 'norm']
    rows = []
    for test, _ in TESTS:
        n = sub[sub.test_set == test].pivot_table(index='model', columns='probe', values='auroc')
        for short in T.MODELS:
            m = RUN[short]
            theirs = n.loc[m, THEIRS]
            rows.append(
                dict(
                    test_set=test,
                    model=short,
                    lo=theirs.min(),
                    hi=theirs.max(),
                    attention=n.loc[m, 'attention'],
                    stakes=n.loc[m, 'stakes'],
                )
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figure
XLIM = (0.675, 1.012)  # panels a to c share this scale
XLIM_D = (0.888, 1.004)  # panel d is zoomed: every mark sits above 0.90 (one range is cut)
TIE = 0.01  # |gap| at or below this counts as a tie, in the notes and in the gap colour
W_RANGE = 2.4  # pt, range bar: present but quiet
RANGE = '#D3CFC6'  # range bar: light warm grey, well apart in value from both gap colours
MS_OURS = 5.4  # pt, the focal mark
MS_TICK, LW_TICK = 7.0, 0.9  # their attention probe: a thin ink tick, drawn over our dot
LW_GAP = 1.3  # pt, gap line from their attention probe to ours
AHEAD = T.GAIN  # ours ahead by more than TIE (accent blue)
BEHIND = T.LOSS  # ours behind by more than TIE (oxblood); the pair passes the CVD validator
FS_HEAD = 8.5  # group headline, bold; the panel titles under it are regular weight
INK_HEAD = T.INK
ROW = '#F7F6F3'  # row band: half way from BAND_LIGHT to white
RULE = T.BASELINE  # headline rule: a hairline
LW_RULE = 0.4


def state(stakes: float, ref: float) -> str:
    d = stakes - ref
    return 'ahead' if d > TIE else 'behind' if d < -TIE else 'tied'


def counts(v: pd.DataFrame, ref: str = 'attention') -> tuple[int, int, int]:
    """Models where ours is ahead of, tied with, or behind `ref` (tie: |gap| <= TIE).
    ref='attention' is their attention probe; ref='hi' is the best of their five probes."""
    d = v.stakes - v[ref]
    return int((d > TIE).sum()), int((d.abs() <= TIE).sum()), int((d < -TIE).sum())


def _key(fig, x0: float, y: float, W: float, H: float) -> float:
    """One-row key (figure inches) naming the marks; returns its right end in inches."""
    entries = [
        ('ours', 'Stakes probe (ours)'),
        ('tick', 'Their attention probe'),
        ('ahead', 'Ours ahead'),
        ('tied', 'Tied (within 0.01)'),
        ('behind', 'Ours behind'),
        ('range', 'Range of their other probes (max excluded)'),
    ]
    x = x0
    for kind, text in entries:
        if kind == 'ours':
            fig.add_artist(
                Line2D(
                    [(x + 0.04) / W], [y / H], marker='o', ms=MS_OURS, color=T.ACCENT, mec='white', mew=T.RING, ls=''
                )
            )
            w = 0.11
        elif kind == 'tick':
            fig.add_artist(
                Line2D([(x + 0.03) / W], [y / H], marker='|', ms=MS_TICK, mew=LW_TICK, color=T.INK, mec=T.INK, ls='')
            )
            w = 0.08
        elif kind == 'tied':
            fig.add_artist(
                Line2D(
                    [(x + 0.04) / W], [y / H], marker='o', ms=MS_OURS, color=T.ACCENT, mec='white', mew=T.RING, ls=''
                )
            )
            fig.add_artist(
                Line2D([(x + 0.04) / W], [y / H], marker='|', ms=MS_TICK, mew=LW_TICK, color=T.INK, mec=T.INK, ls='')
            )
            w = 0.11
        elif kind in ('ahead', 'behind'):
            c = AHEAD if kind == 'ahead' else BEHIND
            fig.add_artist(Line2D([x / W, (x + 0.16) / W], [y / H, y / H], color=c, lw=LW_GAP, solid_capstyle='butt'))
            w = 0.20
        else:
            fig.add_artist(
                Line2D([x / W, (x + 0.16) / W], [y / H, y / H], color=RANGE, lw=W_RANGE, solid_capstyle='round')
            )
            w = 0.20
        t = fig.text((x + w) / W, y / H, text, ha='left', va='center', size=T.FS_NOTE, color=T.INK_2)
        fig.canvas.draw()
        bb = t.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
        x = bb.x1 + 0.14
    return x - 0.14


def _title(ax, letter: str, text: str, pad_pt: float) -> None:
    """Bold panel letter, then the set name in regular weight (the headline above carries bold)."""
    from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea

    box = HPacker(
        children=[
            TextArea(letter, textprops=dict(size=T.FS_LETTER, weight='bold', color=T.INK)),
            TextArea(text, textprops=dict(size=T.FS_TITLE, color=T.INK)),
        ],
        align='baseline',
        pad=0,
        sep=4,
    )
    anchor = mtrans.offset_copy(ax.transAxes, fig=ax.figure, y=pad_pt, units='points')
    ab = AnchoredOffsetbox(
        loc='lower left', child=box, pad=0, borderpad=0, frameon=False, bbox_to_anchor=(0, 1), bbox_transform=anchor
    )
    ab.set_clip_on(False)
    ax.add_artist(ab)


def build(vals: pd.DataFrame, stem: str = OUT):
    T.use()
    import matplotlib.pyplot as plt

    plt.rcParams['figure.constrained_layout.use'] = False

    W, H = T.FULL, 3.0
    fig = plt.figure(figsize=(W, H))
    left, right, gap, gap_ab = 0.58, 0.06, 0.10, 0.28  # inches; a stands apart from b to d
    top_band, bottom = 0.60, 0.70  # headlines, titles, notes; ticks, axis titles, key
    pw = (W - left - right - 2 * gap - gap_ab) / 4
    ph = H - top_band - bottom
    x0s = [left, left + pw + gap_ab, left + 2 * pw + gap_ab + gap, left + 3 * pw + gap_ab + 2 * gap]
    axes = [fig.add_axes([x / W, bottom / H, pw / W, ph / H]) for x in x0s]

    n = len(T.MODELS)
    ys = {m: n - 1 - i for i, m in enumerate(T.MODELS)}
    for i, (ax, (test, name)) in enumerate(zip(axes, TESTS)):
        T.axes_style(ax, grid='x')
        ax.tick_params(colors=T.INK_2)
        # faint bands on every other row, so a model can be followed across the four panels
        for k in range(0, n, 2):
            ax.axhspan(ys[T.MODELS[k]] - 0.5, ys[T.MODELS[k]] + 0.5, color=ROW, lw=0, zorder=0)
        v = vals[vals.test_set == test].set_index('model')
        zoom = i == 3
        lim = XLIM_D if zoom else XLIM
        for m in T.MODELS:
            y, r = ys[m], v.loc[m]
            lo = max(r.lo, lim[0])
            ax.plot(
                [lo, r.hi], [y, y], color=RANGE, lw=W_RANGE, solid_capstyle='butt' if lo > r.lo else 'round', zorder=2
            )
            if lo > r.lo:  # range cut by the zoomed axis: an open arrow and the true end
                ax.plot(lim[0], y, marker='<', ms=3.6, color=T.INK_3, mec='none', ls='', clip_on=False, zorder=2)
                ax.annotate(
                    f'{r.lo:.2f}',
                    (lim[0], y),
                    xytext=(0, 3.2),
                    textcoords='offset points',
                    ha='left',
                    va='bottom',
                    size=T.FS_NOTE,
                    color=T.INK_3,
                )
            s = state(r.stakes, r.attention)
            if s != 'tied':
                ax.plot(
                    [r.attention, r.stakes],
                    [y, y],
                    color=AHEAD if s == 'ahead' else BEHIND,
                    lw=LW_GAP,
                    solid_capstyle='butt',
                    zorder=3,
                )
            ax.plot(r.stakes, y, 'o', ms=MS_OURS, color=T.ACCENT, mec='white', mew=T.RING, zorder=4)
            # the tick sits over the dot, so a tie shows as a dot cut by the tick
            ax.plot(r.attention, y, marker='|', ms=MS_TICK, mew=LW_TICK, color=T.INK, mec=T.INK, ls='', zorder=5)
        ax.set_xlim(*lim)
        ax.set_ylim(-0.5, n - 0.5)
        if zoom:
            ax.set_xticks([0.9, 0.95, 1.0], ['0.90', '0.95', '1.00'])
            # break mark on the baseline: this axis does not start where the others do
            for dx in (0.0, 0.006):
                ax.plot(
                    [lim[0] + 0.004 + dx - 0.002, lim[0] + 0.004 + dx + 0.002],
                    [-0.5 - 0.17, -0.5 + 0.17],
                    color=T.INK_2,
                    lw=0.6,
                    clip_on=False,
                    zorder=6,
                    solid_capstyle='butt',
                )
        else:
            ax.set_xticks([0.7, 0.8, 0.9, 1.0], ['0.7', '0.8', '0.9', '1.0'])
        ax.set_xlabel('AUROC, zoomed' if zoom else 'AUROC', size=T.FS_LABEL, color=T.INK_2, labelpad=2)
        ax.set_yticks(range(n))
        if i == 0:
            ax.set_yticklabels([T.MODELS[n - 1 - k] for k in range(n)], size=T.FS_LABEL, color=T.INK)
            assert (v.stakes < v.lo).all()  # panel a: behind all five of theirs, every model
        else:
            ax.set_yticklabels([])
        _title(ax, 'abcd'[i], name, pad_pt=11)
        # one line of counts per panel: ahead / tied / behind, against attention and against their best
        a1, t1, b1 = counts(v, 'attention')
        a2, t2, b2 = counts(v, 'hi')
        ax.annotate(
            f'attention {a1}/{t1}/{b1}  \u00b7  best {a2}/{t2}/{b2}',
            (0, 1),
            xycoords='axes fraction',
            xytext=(0, 2.5),
            textcoords='offset points',
            ha='left',
            va='bottom',
            size=T.FS_NOTE,
            color=T.INK_2,
        )

    # key under the panels, centred, so the headlines are the first thing read
    probe = plt.figure(figsize=(W, H))
    kw = _key(probe, 0, 0.5, W, H)
    plt.close(probe)
    _key(fig, (W - kw) / 2, 0.22, W, H)
    fig.text(
        W / 2 / W,
        0.08 / H,
        'Counts over each panel: models where ours is ahead/tied/behind, '
        'against their attention probe and against their best other probe',
        ha='center',
        va='center',
        size=T.FS_NOTE,
        color=T.INK_3,
    )

    # group headlines: one takeaway over the in-distribution set, one over the three others
    yh = (H - 0.19) / H
    yr = (H - 0.22) / H
    for xa, xb, text in [
        (x0s[0], x0s[0] + pw, 'Their own set: theirs win'),
        (x0s[1], W - right, 'Three other sets: ours roughly ties theirs'),
    ]:
        fig.add_artist(Line2D([xa / W, xb / W], [yr, yr], color=RULE, lw=LW_RULE))
        fig.text(xa / W, yh, text, ha='left', va='bottom', size=FS_HEAD, weight='bold', color=INK_HEAD)
    # invisible frame over the whole canvas, so the tight crop keeps the set margins (the model
    # names would otherwise sit 0.02 in from the edge)
    fig.add_artist(Line2D([0.02 / W, 1 - 0.02 / W], [0.02 / H, 1 - 0.02 / H], color='none', lw=0))
    return T.save(fig, stem, expect_width=T.FULL)


def main():
    vals = plotted(load())
    stem = sys.argv[1] if len(sys.argv) > 1 else OUT
    pdf, png = build(vals, stem)
    print(pdf, png)
    return vals


if __name__ == '__main__':
    main()
