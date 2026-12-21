"""Shared helper of the notebooks: where the result files are, how to read them, and a few plot forms.

Every notebook starts with

    from _common import *
    %matplotlib inline

Result files are named by their path in the repository, such as 'out/triage/curves.csv'. The folder that
stands for 'out/' is $STAKES_OUT when that is set, else <repo>/out, else the out/ of the main checkout when
the notebook runs inside a git worktree. Nothing here writes a file.
"""

import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from for_paper.design import theme  # noqa: E402
from for_paper.main_plots._common import COLOR, LONG, ORDER  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402  (after the scripts above, which select a file backend)
from matplotlib.lines import Line2D  # noqa: E402

__all__ = [
    'np', 'pd', 'plt', 'Line2D', 'json', 'REPO', 'OUT', 'MODELS', 'COLOR', 'MARKER', 'LONG', 'LEVEL_KEYS',
    'LEVEL_NAMES', 'LEVEL_SHORT', 'LEVEL_COLORS', 'EXTERNAL', 'ORIGINAL', 'GREY', 'ACCENT', 'OCHRE', 'locate', 'read',
    'read_models', 'fit_dir', 'fit_dirs', 'fit_files', 'short', 'model_lines', 'model_dots', 'forest', 'model_handles',
    'model_legend', 'model_grid', 'bottom_label', 'level_axis', 'mean_auroc',
]  # fmt: skip


# ---------------------------------------------------------------- where the data is
def _main_checkout():
    """The main checkout when this copy is a git worktree (its .git is a file that names it), else this copy."""
    git = REPO / '.git'
    if git.is_file():
        return pathlib.Path(git.read_text().split('gitdir:', 1)[1].strip()).parents[2]
    return REPO


def _find_out():
    if os.environ.get('STAKES_OUT'):
        out = pathlib.Path(os.environ['STAKES_OUT']).expanduser().resolve()
        if not out.is_dir():
            raise FileNotFoundError(f'STAKES_OUT is {out}, which is not a folder.')
        return out
    for root in (REPO, _main_checkout()):
        if (root / 'out').is_dir():
            return root / 'out'
    raise FileNotFoundError('No out/ folder. Set STAKES_OUT, or run scripts/pull_figure_data.py (see README.md).')


OUT = _find_out()


def locate(name):
    """The file or folder behind a repository path. 'out/...' is under OUT; other paths are looked up in the
    checkout that holds OUT, then in this one, then in the main one."""
    name = str(name)
    if name.startswith('out/'):
        places = [OUT / name[4:]]
    else:
        places = [root / name for root in (OUT.parent, REPO, _main_checkout())]
    for p in places:
        if p.exists():
            return p
    raise FileNotFoundError(f'{name} is not at {places[0]}. See notebooks/README.md for how to pull it.')


def _load(path, **kw):
    if path.suffix == '.csv':
        return pd.read_csv(path, **{'low_memory': False, **kw})
    if path.suffix == '.parquet':
        return pd.read_parquet(path, **kw)
    if path.suffix == '.json':
        return json.loads(path.read_text())
    if path.suffix == '.npz':
        return dict(np.load(path))
    raise ValueError(f'No reader for {path.name}.')


def read(name, **kw):
    """Read one result file and print its repository path."""
    data = _load(locate(name), **kw)
    print('read', name)
    return data


def short(names):
    """Short model names for a column of run names; a name that is not one of the nine models becomes NaN."""
    return names.map({long: s for s, long in LONG.items()})


def read_models(pattern, **kw):
    """One table over the nine models: '{model}' in the pattern is each run name. Adds the short name as `model`."""
    parts, missing = [], []
    for m in MODELS:
        try:
            parts.append(_load(locate(pattern.format(model=LONG[m])), **kw).assign(model=m))
        except FileNotFoundError:
            missing.append(m)
    if not parts:
        raise FileNotFoundError(f'{pattern}: no file for any model. See notebooks/README.md.')
    print(f'read {pattern} for {len(parts)} models' + (f' (no file for {", ".join(missing)})' if missing else ''))
    return pd.concat(parts, ignore_index=True)


def fit_dir(model):
    """The folder of a model's saved fit (bcpc/, ordinal/): under out/paper_tables/, else for_paper/cache/."""
    slug = LONG.get(model, model)
    for sub in ('', 'core/', 'anchor/', 'llama/'):
        d = OUT / 'paper_tables' / f'{sub}{slug}'
        if (d / 'bcpc' / 'model.npz').exists():
            return d
    return locate(f'for_paper/cache/{slug}')


def fit_files(what):
    """{short name: path} of one file of the saved fits, such as 'ordinal/inference/context.parquet', for the nine
    models. A file that out/paper_tables/ lacks is taken from for_paper/cache/. Prints how many came from each."""
    files = {}
    for m in MODELS:
        p = fit_dir(m) / what
        files[m] = p if p.exists() else locate(f'for_paper/cache/{LONG[m]}/{what}')
    cached = sum('cache' in p.parts for p in files.values())
    print(f'read {what} for {len(files)} models: {len(files) - cached} from out/paper_tables, {cached} from for_paper/cache')
    return files


def fit_dirs(what):
    """{short name: fit folder} for the nine models; prints which file of each folder the cell reads."""
    dirs = {m: fit_dir(m) for m in MODELS}
    print(f'read {what} in the fit folder of each model:')
    for d in dirs.values():
        print('  ', d.relative_to(OUT.parent) if d.is_relative_to(OUT.parent) else d.relative_to(REPO))
    return dirs


# ---------------------------------------------------------------- names and colors
MODELS = list(ORDER)
MARKER = dict(zip(MODELS, ('o', 's', '^', 'D', 'v', 'P', 'X', '<', '>')))
LEVEL_KEYS, LEVEL_NAMES = list(theme.LEVEL_KEYS), list(theme.LEVEL_NAMES)
LEVEL_SHORT, LEVEL_COLORS = list(theme.LEVEL_SHORT), list(theme.LEVELS)
ACCENT, OCHRE, GREY = theme.ACCENT, theme.SERIES[2], theme.CONTEXT_DARK
ORIGINAL = 'opus-5.5'  # run name of the original task set and of its labels, the reference of every ablation
EXTERNAL = {
    'models_under_pressure': 'Models Under Pressure',
    'mup_anthropic_hh': 'Anthropic HH',
    'mup_aya_redteaming': 'Aya Red-Teaming',
    'mup_mental_health': 'Mental Health',
}


def mean_auroc(table):
    """Mean AUROC over the four external sets, from the four <set>_auroc columns."""
    return table[[f'{s}_auroc' for s in EXTERNAL]].astype(float).mean(axis=1)


plt.rcdefaults()
plt.rcParams.update(
    {
        'figure.dpi': 110,
        'savefig.dpi': 110,
        'figure.constrained_layout.use': True,
        'font.size': 10,
        'axes.titlesize': 11,
        'axes.titlelocation': 'left',
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.edgecolor': '#8F8C83',
        'axes.grid': True,
        'axes.axisbelow': True,
        'grid.color': theme.GRID,
        'grid.linewidth': 0.7,
        'legend.frameon': False,
        'legend.fontsize': 9,
        'lines.linewidth': 1.5,
    }
)


# ---------------------------------------------------------------- plot forms
def model_handles(models=None, line=True):
    return [
        Line2D([], [], color=COLOR[m], marker=MARKER[m], ms=5, ls='-' if line else 'none', label=m)
        for m in (models or MODELS)
    ]


def model_legend(fig, models=None, line=True, extra=(), ncol=5):
    """The key of the nine models (and any extra handles) under the figure."""
    fig.legend(handles=[*model_handles(models, line), *extra], loc='outside lower center', ncol=ncol)


def model_lines(ax, table, x, y, median=False, ms=5, **kw):
    """One line per model from a long table, in the model's color and marker."""
    for m in MODELS:
        g = table[table['model'] == m].sort_values(x)
        if len(g):
            ax.plot(g[x], g[y], color=COLOR[m], marker=MARKER[m] if ms else None, ms=ms, **kw)
    if median:
        mid = table.groupby(x)[y].median()
        ax.plot(mid.index, mid.values, color='black', lw=2.5, zorder=5)


def model_dots(ax, table, row, value, rows, spread=0.6):
    """A row of nine dots per category, with a black tick at the median. `rows` maps a key to its label."""
    keys = list(rows)
    offset = dict(zip(MODELS, np.linspace(spread / 2, -spread / 2, len(MODELS))))
    for i, key in enumerate(keys):
        g = table[table[row] == key]
        for m, v in zip(g['model'], g[value].astype(float)):
            ax.plot(v, -i + offset[m], MARKER[m], color=COLOR[m], ms=5, zorder=3)
        if len(g):
            mid = g[value].astype(float).median()
            ax.plot([mid, mid], [-i - 0.4, -i + 0.4], color='black', lw=2, zorder=4)
    ax.set_yticks([-i for i in range(len(keys))], [rows[k] for k in keys])
    ax.set_ylim(-len(keys) + 0.4, 0.6)
    ax.grid(False, axis='y')
    for i in range(len(keys) - 1):
        ax.axhline(-i - 0.5, color=theme.GRID, lw=0.7, zorder=0)


def forest(ax, table, value, low, high, shift=0.0, color=ACCENT, marker='o', filled=None, clip=None, models=None):
    """One row per model: an estimate with its interval. `filled` names a boolean column; an open marker is False.
    With `clip` (a pair) an interval that leaves the range ends in an arrow at the edge."""
    models = models or MODELS
    for i, m in enumerate(models):
        for _, r in table[table['model'] == m].iterrows():
            v, lo, hi = float(r[value]), float(r[low]), float(r[high])
            y = -i + shift
            if clip:
                for beyond, edge, mark in ((lo < clip[0], clip[0], '<'), (hi > clip[1], clip[1], '>')):
                    if beyond:
                        ax.plot(edge, y, mark, color=color, ms=5, zorder=3)
                lo, hi = max(lo, clip[0]), min(hi, clip[1])
            ax.plot([lo, hi], [y, y], color=color, lw=1.4, zorder=2)
            face = color if filled is None or bool(r[filled]) else 'white'
            if not clip or clip[0] <= v <= clip[1]:
                ax.plot(v, y, marker, ms=6, mfc=face, mec=color, zorder=3)
    ax.set_yticks([-i for i in range(len(models))], models)
    ax.set_ylim(-len(models) + 0.4, 0.6)
    ax.grid(False, axis='y')


def model_grid(width=9.5, height=8.5, **kw):
    """A 3 x 3 figure, one titled panel per model. Returns the figure, the axes array and {model: axes}."""
    fig, axes = plt.subplots(3, 3, figsize=(width, height), **kw)
    panels = dict(zip(MODELS, axes.flat))
    for m, ax in panels.items():
        ax.set_title(m)
    return fig, axes, panels


def level_axis(ax, names=False):
    """The seven stakes levels as x ticks at 0 to 6."""
    ax.set_xticks(range(7), LEVEL_NAMES if names else LEVEL_SHORT, rotation=30 if names else 0)


def bottom_label(axes, text):
    """One x label under a grid of panels, on the middle panel or on every bottom panel when their number is even.

    Unlike `fig.supxlabel`, it keeps clear of a legend placed outside the panels.
    """
    row = np.atleast_2d(axes)[-1]
    for ax in [row[len(row) // 2]] if len(row) % 2 else row:
        ax.set_xlabel(text)
