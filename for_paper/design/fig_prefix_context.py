"""Appendix figures of the prefix-context study: the paper's prompts read after a WildChat excerpt.

Data (all opened here, nothing typed in), under out/prefix_context/analysis/<model>/ (prefix_context.py analyze):
  metrics.csv     ladder rho and the mean external AUROC per probe and bin, on the items every bin holds
  centroids.csv   every bin's level centroids in the paper's BCPC1-6 coordinates
  transfer.csv    multi-turn and agent AUROC per probe

Figures (PDF + 200 dpi PNG), one column each, in ../papers/stakes/figures/new (relative to the repo root):
  prefix_context_metrics    ladder rho and external AUROC by prefix length, paper probe against pooled probe
  prefix_context_arch       the level centroids in the BCPC1-2 plane, one polyline per bin
  prefix_context_transfer   multi-turn (end of conversation) and agent (per action) AUROC, paper against pooled
Each figure is a 3 x 3 grid, one panel per model. A model without a bin (Inkling has no 8k bin) has no point there.

The plotted rows are written to out/prefix_context/figure_*.csv.
Plane scaling follows fig_arch_spread: both axes over the RMS of bin 0's BCPC1 centroids, BCPC2 sign flipped.

Run:  PYTHONPATH=$PWD python -m for_paper.design.fig_prefix_context
"""

from __future__ import annotations

import os
import pathlib

import numpy as np
import pandas as pd

from for_paper.design import theme as T

ROOT = pathlib.Path(__file__).resolve().parents[2]
STUDY = pathlib.Path(os.environ.get('PREFIX_CONTEXT_DIR', ROOT / 'out' / 'prefix_context'))
OUT = pathlib.Path(os.environ.get('PREFIX_CONTEXT_FIGS', ROOT.parent / 'papers' / 'stakes' / 'figures' / 'new'))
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
GRID_SHAPE = (3, 3)  # one panel per model, in MODELS order
MISSING = {('Llama', 'safetybench'), ('Llama', 'toolemu')}
METRIC_STYLE = {'ladder_rho': '-', 'ext_auroc': (0, (2.2, 1.4))}
BINS = (0, 250, 1000, 4000, 8000)
BIN_LABEL = ('0', '250', '1k', '4k', '8k')
PROBES = {'original': ('Paper', T.CONTEXT_DARK), 'pooled': ('Pooled', T.ACCENT)}
SIGN2 = -1.0
TRANSFER_ROWS = (
    ('anthropic_hh', 'multi-turn', 'P1', 'HH multi-turn'),
    ('toolace', 'all', 'P1', 'ToolACE'),
    ('mts_dialog', 'all', 'P1', 'MTS-Dialog'),
    ('mt_samples', 'all', 'P1', 'MT Samples'),
    ('safetybench', 'all', 'raw', 'SafetyBench'),
    ('toolemu', 'all', 'raw', 'ToolEmu'),
)


def table(name: str) -> pd.DataFrame:
    return pd.concat(
        [pd.read_csv(STUDY / 'analysis' / slug / f'{name}.csv').assign(model=short) for short, slug in MODELS.items()],
        ignore_index=True,
    )


def grid(height, **kw):
    fig = T.figure('col', height)
    axes = fig.subplots(*GRID_SHAPE, **kw)
    return fig, dict(zip(MODELS, axes.ravel())), axes


def metrics_figure():
    m = table('metrics')
    m = m[(m['items'] == 'common') & m['probe'].isin(PROBES)]
    # a model may lack a bin (Inkling has no 8k bin); every bin it has carries both probes
    assert m.groupby(['model', 'bin']).size().eq(len(PROBES)).all()
    assert set(m['model']) == set(MODELS)
    m[['model', 'probe', 'bin', 'ladder_rho', 'ext_auroc']].to_csv(STUDY / 'figure_metrics.csv', index=False)
    fig, panel, axes = grid(2.9, sharex=True, sharey=True, gridspec_kw=dict(hspace=0.32, wspace=0.12))
    for model, ax in panel.items():
        T.axes_style(ax)
        for col, ls in METRIC_STYLE.items():
            for probe, (_, color) in PROBES.items():
                g = m[(m['model'] == model) & (m['probe'] == probe)].set_index('bin').sort_index()
                x = [BINS.index(b) for b in g.index]
                ax.plot(
                    x,
                    g[col],
                    color=color,
                    lw=T.LW_DATA,
                    ls=ls,
                    marker='o' if ls == '-' else None,
                    ms=T.MS_SMALL,
                    mec=T.SURFACE,
                    zorder=3 if probe == 'pooled' else 2,
                )
        ax.set_title(model, loc='left', size=T.FS_LABEL, weight='bold', pad=2)
    axes[0, 0].set_ylim(0.15, 1.02)
    axes[0, 0].set_yticks([0.25, 0.5, 0.75, 1.0], ['0.25', '0.5', '0.75', '1'])
    for ax in axes[-1]:
        ax.set_xticks(range(len(BINS)), BIN_LABEL)
        ax.set_xlim(-0.35, len(BINS) - 0.65)
        ax.tick_params(axis='x', labelsize=T.FS_MIN)
    axes[-1, 1].set_xlabel('Prefix tokens')
    handles = [T.Line2D([], [], color=c, lw=T.LW_DATA) for _, c in PROBES.values()]
    handles += [T.Line2D([], [], color=T.INK_2, lw=T.LW_DATA, ls=ls) for ls in METRIC_STYLE.values()]
    fig.legend(
        handles,
        [n for n, _ in PROBES.values()] + [r'Ladder $\rho$', 'External AUROC'],
        loc='lower center',
        ncol=4,
        bbox_to_anchor=(0.5, -0.07),
        handlelength=1.8,
        columnspacing=1.0,
    )
    return fig


def arch_figure():
    c = table('centroids')
    cols = ['BCPC1', 'BCPC2']
    c.to_csv(STUDY / 'figure_arch.csv', index=False)
    fig, panel, _ = grid(3.25, gridspec_kw=dict(wspace=0.08, hspace=0.18))
    shades = dict(zip(BINS, (T.INK, T.tint(T.ACCENT, 0.35), T.tint(T.ACCENT, 0.55), T.tint(T.ACCENT, 0.8), T.ACCENT)))
    for model, ax in panel.items():
        g = c[c['model'] == model]
        b0 = g[g['bin'] == 0].set_index('level').loc[list(T.LEVEL_KEYS), cols].to_numpy()
        s = float(np.sqrt((b0[:, 0] ** 2).mean()))
        for b in [b for b in BINS[::-1] if b in set(g['bin'])]:
            P = g[g['bin'] == b].set_index('level').loc[list(T.LEVEL_KEYS), cols].to_numpy() * [1, SIGN2] / s
            ax.plot(
                P[:, 0],
                P[:, 1],
                color=shades[b],
                lw=T.LW_DATA if b == 0 else T.LW_CONTEXT + 0.2,
                zorder=4 if b == 0 else 3,
            )
            if b == 0:
                ax.scatter(P[:, 0], P[:, 1], s=7, c=list(T.LEVELS), edgecolors=T.SURFACE, linewidths=0.4, zorder=5)
        ax.set_aspect('equal', adjustable='datalim')
        ax.set_xticks([])
        ax.set_yticks([])
        for s_ in ax.spines.values():
            s_.set_visible(False)
        ax.margins(0.12)
        ax.set_title(model, loc='left', size=T.FS_LABEL, weight='bold', pad=1)
    handles = [T.Line2D([], [], color=shades[b], lw=T.LW_DATA) for b in BINS]
    fig.legend(
        handles,
        BIN_LABEL,
        loc='lower center',
        ncol=5,
        bbox_to_anchor=(0.5, -0.07),
        handlelength=1.2,
        columnspacing=0.9,
        title='Prefix tokens',
        title_fontsize=T.FS_NOTE,
    )
    return fig


def transfer_figure():
    t = table('transfer')
    keep = []
    for data, group, metric, label in TRANSFER_ROWS:
        for model in MODELS:
            for probe in (*PROBES, 'pooled - original', 'pooled - bin0'):
                r = t[
                    (t['data'] == data)
                    & (t['group'] == group)
                    & (t['metric'] == metric)
                    & (t['probe'] == probe)
                    & (t['model'] == model)
                ]
                # Llama has no agent caches (out/sites_e1): its agent rows are missing, every other row is there
                assert len(r) == 1 or (len(r) == 0 and (model, data) in MISSING), (data, group, metric, probe, model)
                keep.append(r.assign(label=label))
    t = pd.concat(keep, ignore_index=True)
    t.to_csv(STUDY / 'figure_transfer.csv', index=False)
    fig, panel, axes = grid(3.5, sharey=True, sharex=True, gridspec_kw=dict(wspace=0.1, hspace=0.22))
    y = np.arange(len(TRANSFER_ROWS))[::-1]
    for model, ax in panel.items():
        T.axes_style(ax, grid='x')
        g = t[t['model'] == model]
        val = {
            p: np.array(
                [
                    (lambda r: r.item() if len(r) else np.nan)(g[(g['label'] == lab) & (g['probe'] == p)]['auroc'])
                    for *_, lab in TRANSFER_ROWS
                ]
            )
            for p in PROBES
        }
        for k in range(len(y)):
            ax.plot(
                [val['original'][k], val['pooled'][k]],
                [y[k], y[k]],
                color=T.BAND,
                lw=1.6,
                zorder=1,
                solid_capstyle='round',
            )
        for p, (_, color) in PROBES.items():
            ax.scatter(val[p], y, s=T.MS_SMALL**2, color=color, edgecolors=T.SURFACE, linewidths=T.RING, zorder=3)
        ax.axvline(0.5, color=T.INK_3, lw=T.LW_REF, ls=T.DASH_REF, zorder=0)
        ax.axhline(1.5, color=T.GRID, lw=T.LW_GRID)
        ax.set_xlim(0.3, 1.0)
        ax.set_xticks([0.5, 0.75, 1.0], ['0.5', '0.75', '1'])
        ax.set_title(model, loc='left', size=T.FS_LABEL, weight='bold', pad=2)
        if any(m == model for m, _ in MISSING):
            ax.text(
                0.65,
                0.5,
                'no agent data',
                ha='center',
                va='center',
                size=T.FS_NOTE,
                color=T.INK_3,
                bbox=dict(fc=T.SURFACE, ec='none', pad=0.6),
                zorder=4,
            )
    for ax in axes[:, 0]:
        ax.set_yticks(y, [lab for *_, lab in TRANSFER_ROWS])
        ax.tick_params(axis='y', labelcolor=T.INK_2, labelsize=T.FS_TICK)
    axes[-1, 1].set_xlabel('AUROC')
    handles = [T.Line2D([], [], ls='', marker='o', ms=T.MS, color=c, mec=T.SURFACE) for _, c in PROBES.values()]
    fig.legend(
        handles,
        [n for n, _ in PROBES.values()],
        loc='lower center',
        ncol=2,
        bbox_to_anchor=(0.5, -0.06),
        handletextpad=0.2,
    )
    return fig


def main():
    T.use()
    out = []
    for stem, build in (
        ('prefix_context_metrics', metrics_figure),
        ('prefix_context_arch', arch_figure),
        ('prefix_context_transfer', transfer_figure),
    ):
        out.append(T.save(build(), str(OUT / stem), expect_width=T.COL))
    for pdf, png in out:
        print(pdf, png)


if __name__ == '__main__':
    main()
