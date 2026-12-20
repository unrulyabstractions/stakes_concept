"""Shared helpers for the one-column main-text plots that summarize the results tables.

Each plot script parses its numbers from the table .tex it summarizes (parse_table), asserts them,
cross-checks them against the out/ data the table came from, and writes a PDF to
<paper>/figures/main_plots/, where <paper> is $STAKES_PAPER (default: ../papers/stakes beside this repo).
"""

import os
import re

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PAPER = os.environ.get('STAKES_PAPER', os.path.join(os.path.dirname(ROOT), 'papers', 'stakes'))
TABLES = f'{PAPER}/tables/results'
OUTDIR = f'{PAPER}/figures/main_plots'
PNGDIR = os.environ.get('STAKES_PNG_DIR', os.path.join(ROOT, 'out', 'main_plots_png'))

ORDER = ['Gemma', 'Inkling', 'Llama', 'Mistral', 'Muse', 'Nemotron', 'Olmo', 'Qwen3.8', 'Qwen4']
COLOR = {
    'Gemma': '#1D5CA8',
    'Inkling': '#52687C',
    'Llama': '#C75B8E',
    'Mistral': '#B2293F',
    'Muse': '#247A4C',
    'Nemotron': '#2A8682',
    'Olmo': '#9B5828',
    'Qwen3.8': '#D98722',
    'Qwen4': '#7A4988',
}
LONG = {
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
SLATE, INK, GREY, GRID, SPINE, BAND = '#3B5B85', '#2D2C28', '#8E8D86', '#E6E6E0', '#B8B8B0', '#F1F1EF'
CRIMSON, COBALT, CONTROL = '#B2293F', '#1D5CA8', '#748A9E'

FS = 6.5  # smallest text in every plot, in points

for p in ['/System/Library/Fonts/HelveticaNeue.ttc']:
    if os.path.exists(p):
        fm.fontManager.addfont(p)
plt.rcParams.update(
    {
        'font.family': ['Helvetica Neue', 'Arial Unicode MS'],  # fallback only for arrows
        'font.size': 7,
        'axes.titlesize': 7,
        'axes.labelsize': FS,
        'xtick.labelsize': FS,
        'ytick.labelsize': FS,
        'legend.fontsize': FS,
        'pdf.fonttype': 42,
        'axes.edgecolor': SPINE,
        'axes.linewidth': 0.6,
    }
)


def _cell(s):
    """'\\heatneg{5}{$-$0.013}' -> dict(value=-0.013, star=False, dagger=False, bold=False); '--' -> value None."""
    s = s.strip()
    m = re.fullmatch(r'\\heat(?:neg)?\{\d+\}\{(.*)\}', s)
    if m:
        s = m.group(1)
    m = re.fullmatch(r'\\textbf\{(.*)\}', s)
    bold = bool(m)
    if m:
        s = m.group(1)
    star = '$^{*}$' in s
    dagger = '$^{\\dagger}$' in s
    s = s.replace('$^{*}$', '').replace('$^{\\dagger}$', '')
    s = s.replace('$-$', '-').replace('$+$', '+').strip()
    if s in ('--', ''):
        return dict(value=None, star=star, dagger=dagger, bold=bold, text=s)
    return dict(value=float(s), star=star, dagger=dagger, bold=bold, text=s)


def parse_table(name):
    """Rows of tables/results/<name>.tex as (band, label, [cells]); band is the current \\tabband title."""
    tex = open(f'{TABLES}/{name}.tex').read()
    body = tex.split('\\midrule', 1)[1].split('\\bottomrule', 1)[0]
    rows, band = [], None
    for line in body.splitlines():
        line = line.strip()
        if not line or line.startswith('\\addlinespace'):
            continue
        if line.startswith('\\tabband'):
            band = re.search(r'\\emph\{(.*)\}\}', line).group(1)
            continue
        line = line.rstrip('\\').strip()
        parts = [p.strip() for p in line.split('&')]
        label = parts[0].replace('\\quad', '').strip()
        rows.append((band, label, [_cell(c) for c in parts[1:]]))
    return rows


def row(rows, band, label):
    hits = [c for b, l, c in rows if b == band and l == label]
    assert len(hits) == 1, (band, label, len(hits))
    return hits[0]


def header_models(name):
    tex = open(f'{TABLES}/{name}.tex').read()
    head = tex.split('\\toprule', 1)[1].split('\\midrule', 1)[0]
    return [h.strip().rstrip('\\').strip() for h in head.split('&')[1:]]


def close(a, b, tol, what):
    assert abs(a - b) <= tol, f'{what}: table {a} vs data {b}'


def open_axes(ax, grid_axis='x'):
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(SPINE)
    ax.spines['bottom'].set_linewidth(0.6)
    ax.tick_params(length=0, pad=2, colors=INK)
    ax.tick_params(axis='x', labelcolor=GREY)
    ax.grid(axis=grid_axis, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def save(fig, stem):
    os.makedirs(OUTDIR, exist_ok=True)
    os.makedirs(PNGDIR, exist_ok=True)
    pdf = f'{OUTDIR}/{stem}.pdf'
    # the PDF is placed at \linewidth (3.25 in), so its tight width must be close to that, or text shrinks
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    w, h = bb.width + 0.04, bb.height + 0.04
    print(f'{stem}: printed size {w:.2f} x {h:.2f} in')
    assert 3.1 <= w <= 3.32, f'{stem} is {w:.2f} in wide; must print at about 3.25 in'
    fig.savefig(pdf, bbox_inches='tight', pad_inches=0.02)
    fig.savefig(f'{PNGDIR}/{stem}.png', dpi=200, bbox_inches='tight', pad_inches=0.02)
    print('wrote', pdf)
