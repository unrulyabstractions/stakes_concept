"""Appendix figures of the prefix-context study: the paper's prompts read after a WildChat excerpt.

Data (all opened here, nothing typed in), under out/prefix_context/analysis/<model>/ (prefix_context.py analyze):
  metrics.csv     ladder rho and the mean external AUROC per probe and bin, on the items every bin holds
  centroids.csv   every bin's level centroids in the paper's BCPC1-6 coordinates
  transfer.csv    multi-turn and agent AUROC per probe

Figures (PDF + 200 dpi PNG), one column each, in ../papers/stakes/figures/new (relative to the repo root):
  prefix_context_metrics    ladder rho and external AUROC by prefix length, paper probe against pooled probe
  prefix_context_arch       the level centroids in the BCPC1-2 plane, one polyline per bin
  prefix_context_transfer   multi-turn (end of conversation) and agent (per action) AUROC, paper against pooled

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
MODELS = {'Gemma': 'gemma-4-31B-it', 'Mistral': 'Mistral-Small-3.2-24B-Instruct-2506', 'Qwen3.8': 'Qwen3.8-27B'}
BINS = (0, 250, 1000, 4000, 8000)
BIN_LABEL = ('0', '250', '1k', '4k', '8k')
PROBES = {'original': ('Paper', T.CONTEXT_DARK), 'pooled': ('Pooled', T.ACCENT)}
SIGN2 = -1.0
TRANSFER_ROWS = (('anthropic_hh', 'multi-turn', 'P1', 'HH multi-turn'), ('toolace', 'all', 'P1', 'ToolACE'),
                 ('mts_dialog', 'all', 'P1', 'MTS-Dialog'), ('mt_samples', 'all', 'P1', 'MT Samples'),
                 ('safetybench', 'all', 'raw', 'SafetyBench'), ('toolemu', 'all', 'raw', 'ToolEmu'))


def table(name: str) -> pd.DataFrame:
    return pd.concat([pd.read_csv(STUDY / 'analysis' / slug / f'{name}.csv').assign(model=short)
                      for short, slug in MODELS.items()], ignore_index=True)


def metrics_figure():
    m = table('metrics')
    m = m[(m['items'] == 'common') & m['probe'].isin(PROBES)]
    assert len(m) == len(MODELS) * len(BINS) * len(PROBES)
    m[['model', 'probe', 'bin', 'ladder_rho', 'ext_auroc']].to_csv(STUDY / 'figure_metrics.csv', index=False)
    fig = T.figure('col', 2.35)
    axes = fig.subplots(2, 3, sharex=True, sharey='row', gridspec_kw=dict(hspace=0.25, wspace=0.3))
    for j, model in enumerate(MODELS):
        for i, (col, label) in enumerate((('ladder_rho', r'Ladder $\rho$'), ('ext_auroc', 'External AUROC'))):
            ax = axes[i, j]
            T.axes_style(ax)
            for probe, (_, color) in PROBES.items():
                g = m[(m['model'] == model) & (m['probe'] == probe)].set_index('bin').loc[list(BINS)]
                ax.plot(range(len(BINS)), g[col], color=color, lw=T.LW_DATA, marker='o', ms=T.MS_SMALL,
                        mec=T.SURFACE, zorder=3 if probe == 'pooled' else 2)
            if i == 0:
                ax.set_title(model, loc='left', size=T.FS_LABEL, weight='bold', pad=3)
            if j == 0:
                ax.set_ylabel(label)
    axes[0, 0].set_ylim(0.35, 1.0)
    axes[1, 0].set_ylim(0.885, 0.965)
    for ax in axes[1]:
        ax.set_xticks(range(len(BINS)), BIN_LABEL)
        ax.set_xlim(-0.35, len(BINS) - 0.65)
        ax.tick_params(axis='x', labelsize=T.FS_MIN)
    axes[1, 1].set_xlabel('Prefix tokens')
    handles = [T.Line2D([], [], color=c, lw=T.LW_DATA, marker='o', ms=T.MS_SMALL, mec=T.SURFACE) for _, c in
               PROBES.values()]
    fig.legend(handles, [n for n, _ in PROBES.values()], loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.09),
               handlelength=1.4)
    return fig


def arch_figure():
    c = table('centroids')
    cols = ['BCPC1', 'BCPC2']
    c.to_csv(STUDY / 'figure_arch.csv', index=False)
    fig = T.figure('col', 1.45)
    axes = fig.subplots(1, 3, gridspec_kw=dict(wspace=0.08))
    shades = dict(zip(BINS, (T.INK, T.tint(T.ACCENT, 0.35), T.tint(T.ACCENT, 0.55), T.tint(T.ACCENT, 0.8),
                             T.ACCENT)))
    for ax, model in zip(axes, MODELS):
        g = c[c['model'] == model]
        b0 = g[g['bin'] == 0].set_index('level').loc[list(T.LEVEL_KEYS), cols].to_numpy()
        s = float(np.sqrt((b0[:, 0] ** 2).mean()))
        for b in BINS[::-1]:
            P = g[g['bin'] == b].set_index('level').loc[list(T.LEVEL_KEYS), cols].to_numpy() * [1, SIGN2] / s
            ax.plot(P[:, 0], P[:, 1], color=shades[b], lw=T.LW_DATA if b == 0 else T.LW_CONTEXT + 0.2,
                    zorder=4 if b == 0 else 3)
            if b == 0:
                ax.scatter(P[:, 0], P[:, 1], s=9, c=list(T.LEVELS), edgecolors=T.SURFACE, linewidths=0.4,
                           zorder=5)
                for k, ha in ((0, 'right'), (6, 'left')):
                    ax.annotate(T.LEVEL_SHORT[k], P[k], xytext=(-3 if ha == 'right' else 3, -1),
                                textcoords='offset points', ha=ha, va='top', size=T.FS_NOTE, color=T.INK_2)
        ax.set_aspect('equal', adjustable='datalim')
        ax.set_xticks([])
        ax.set_yticks([])
        for s_ in ax.spines.values():
            s_.set_visible(False)
        ax.margins(0.18)
        ax.set_title(model, loc='left', size=T.FS_LABEL, weight='bold', pad=2)
    handles = [T.Line2D([], [], color=shades[b], lw=T.LW_DATA) for b in BINS]
    fig.legend(handles, BIN_LABEL, loc='lower center', ncol=5, bbox_to_anchor=(0.5, -0.1), handlelength=1.2,
               columnspacing=0.9, title='Prefix tokens', title_fontsize=T.FS_NOTE)
    return fig


def transfer_figure():
    t = table('transfer')
    keep = []
    for data, group, metric, label in TRANSFER_ROWS:
        for model in MODELS:
            for probe in (*PROBES, 'pooled - original', 'pooled - bin0'):
                r = t[(t['data'] == data) & (t['group'] == group) & (t['metric'] == metric) & (t['probe'] == probe)
                      & (t['model'] == model)]
                assert len(r) == 1, (data, group, metric, probe, model, len(r))
                keep.append(r.assign(label=label))
    t = pd.concat(keep, ignore_index=True)
    t.to_csv(STUDY / 'figure_transfer.csv', index=False)
    fig = T.figure('col', 1.75)
    axes = fig.subplots(1, 3, sharey=True, gridspec_kw=dict(wspace=0.1))
    y = np.arange(len(TRANSFER_ROWS))[::-1]
    for ax, model in zip(axes, MODELS):
        T.axes_style(ax, grid='x')
        g = t[t['model'] == model]
        val = {p: np.array([g[(g['label'] == lab) & (g['probe'] == p)]['auroc'].item()
                            for *_, lab in TRANSFER_ROWS]) for p in PROBES}
        for k in range(len(y)):
            ax.plot([val['original'][k], val['pooled'][k]], [y[k], y[k]], color=T.BAND, lw=1.6, zorder=1,
                    solid_capstyle='round')
        for p, (_, color) in PROBES.items():
            ax.scatter(val[p], y, s=T.MS ** 2, color=color, edgecolors=T.SURFACE, linewidths=T.RING, zorder=3)
        ax.axvline(0.5, color=T.INK_3, lw=T.LW_REF, ls=T.DASH_REF, zorder=0)
        ax.axhline(1.5, color=T.GRID, lw=T.LW_GRID)
        ax.set_xlim(0.38, 1.0)
        ax.set_xticks([0.5, 0.75, 1.0], ['0.5', '0.75', '1'])
        ax.set_title(model, loc='left', size=T.FS_LABEL, weight='bold', pad=3)
    axes[0].set_yticks(y, [lab for *_, lab in TRANSFER_ROWS])
    axes[0].tick_params(axis='y', labelcolor=T.INK_2, labelsize=T.FS_TICK)
    axes[1].set_xlabel('AUROC')
    handles = [T.Line2D([], [], ls='', marker='o', ms=T.MS, color=c, mec=T.SURFACE) for _, c in PROBES.values()]
    fig.legend(handles, [n for n, _ in PROBES.values()], loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.12),
               handletextpad=0.2)
    return fig


def main():
    T.use()
    out = []
    for stem, build in (('prefix_context_metrics', metrics_figure), ('prefix_context_arch', arch_figure),
                        ('prefix_context_transfer', transfer_figure)):
        out.append(T.save(build(), str(OUT / stem), expect_width=T.COL))
    for pdf, png in out:
        print(pdf, png)


if __name__ == '__main__':
    main()
