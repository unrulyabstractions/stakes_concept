"""Compare the files rebuild_figures.py wrote with the paper's own copies, one line per manifest entry.

  SAME            byte-identical
  VISUALLY SAME   a PDF whose pages render to identical 80 dpi rasters (the bytes differ only in PDF metadata)
  NUMBERS SAME    a table with the same numbers in the same order; its styling or wording differs. Entries marked
                  paper_edited in the manifest were restyled by hand in the paper, so this is their expected result.
  DIFFERENT       anything else: the detail says what differs
  NOT BUILT       the rebuild wrote no file for this entry (skipped, manual, orphan or failed)

It never writes into the paper. Rendering needs pdftoppm (poppler) and Pillow:
  uv run --no-project --python .venv/bin/python --with pillow python scripts/compare_rebuild.py \\
      --out /tmp/figs --paper-dir ../papers/stakes [--figure fig:robustness ...]
Exit status 1 when any built entry is DIFFERENT, or is NUMBERS SAME without being marked paper_edited.
"""

from __future__ import annotations

import argparse
import filecmp
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_manifest import MANIFEST, REPO, load_manifest, select_entries  # noqa: E402

NUM = re.compile(r'-?\d+(?:\.\d+)?')
# Styling a table may add these without touching a cell: colour hex values and shading percentages.
STYLE = [
    re.compile(p)
    for p in (
        r'\{HTML\}\{[0-9A-Fa-f]{6}\}',
        r'\\heat(?:neg)?\{\d+\}',
        r'\\rowcolor(?:\[[^\]]*\])?\{[^}]*\}',
        r'\\cellcolor(?:\[[^\]]*\])?\{[^}]*\}',
        r'!\d+',
    )
]
COMMENT = re.compile(r'(?<!\\)%.*$', re.M)
# Lines that only define macros or colours for the table hold no cell.
DEFINITION = ('\\def', '\\definecolor', '\\providecolor', '\\colorlet', '\\newcommand', '\\renewcommand')


def table_numbers(text: str) -> list[str]:
    text = COMMENT.sub('', text)
    text = '\n'.join(line for line in text.splitlines() if not line.lstrip().startswith(DEFINITION))
    for pat in STYLE:
        text = pat.sub('', text)
    text = re.sub(r'\$-\s*(\d[\d.]*)\$', r'-\1', text).replace('$-$', '-')  # the two ways a table prints a minus sign
    return NUM.findall(text)


def render(pdf: Path, folder: str) -> list[Path]:
    subprocess.run(['pdftoppm', '-r', '80', '-png', str(pdf), f'{folder}/p'], check=True, capture_output=True)
    return sorted(Path(folder).glob('p*.png'))


def compare_pdf(new: Path, old: Path) -> tuple[str, str]:
    import numpy as np
    from PIL import Image

    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        pa, pb = render(new, a), render(old, b)
        if len(pa) != len(pb):
            return 'DIFFERENT', f'{len(pa)} pages against {len(pb)}'
        worst, share = 0, 0.0
        for x, y in zip(pa, pb):
            X = np.asarray(Image.open(x).convert('RGB'), dtype=int)
            Y = np.asarray(Image.open(y).convert('RGB'), dtype=int)
            if X.shape != Y.shape:
                return 'DIFFERENT', f'page size {X.shape[1]}x{X.shape[0]} px against {Y.shape[1]}x{Y.shape[0]} px'
            d = np.abs(X - Y).max(axis=2)
            worst, share = max(worst, int(d.max())), max(share, float((d > 0).mean()))
    if worst == 0:
        return 'VISUALLY SAME', ''
    return 'DIFFERENT', f'max pixel difference {worst}, {share:.2%} of pixels differ'


def compare(new: Path, old: Path) -> tuple[str, str]:
    if not old.is_file():
        return 'DIFFERENT', f'no paper copy at {old}'
    if filecmp.cmp(new, old, shallow=False):
        return 'SAME', ''
    if new.suffix == '.pdf':
        return compare_pdf(new, old)
    a, b = new.read_text(errors='replace'), old.read_text(errors='replace')
    if a.split() == b.split():
        return 'VISUALLY SAME', 'whitespace only'
    na, nb = table_numbers(a), table_numbers(b)
    if na == nb:
        return 'NUMBERS SAME', 'styling or wording differs'
    first = next((i for i, (x, y) in enumerate(zip(na, nb)) if x != y), min(len(na), len(nb)))
    return 'DIFFERENT', f'{len(na)} numbers against {len(nb)}; first difference at number {first + 1}'


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, required=True, help='the --out folder of rebuild_figures.py')
    ap.add_argument(
        '--paper-dir',
        type=Path,
        default=REPO.parent / 'papers' / 'stakes',
        help='the paper checkout (default: ../papers/stakes beside this repo)',
    )
    ap.add_argument(
        '--figure', action='append', default=[], metavar='LABEL', help='a LaTeX label, e.g. fig:robustness (repeatable)'
    )
    ap.add_argument(
        '--paper-file',
        action='append',
        default=[],
        metavar='PATH',
        help='a paper file path, e.g. figures/main_plots/robustness.pdf (repeatable)',
    )
    ap.add_argument('--manifest', type=Path, default=MANIFEST, help='figure manifest')
    a = ap.parse_args(argv)
    entries = select_entries(load_manifest(a.manifest), a.figure, a.paper_file)
    counts: dict[str, int] = {}
    bad = 0
    for e in entries:
        new = a.out / 'paper' / e['paper_file']
        if not new.is_file():
            status = 'NOT BUILT'
            detail = (
                'needs restricted data'
                if e.get('needs_restricted_data')
                else e['status']
                if e['status'] != 'script'
                else 'see the rebuild log'
            )
        else:
            status, detail = compare(new, a.paper_dir / e['paper_file'])
            if status == 'NUMBERS SAME' and e.get('paper_edited'):
                detail = 'paper copy restyled by hand (paper_edited)'
            bad += status == 'DIFFERENT' or (status == 'NUMBERS SAME' and not e.get('paper_edited'))
        counts[status] = counts.get(status, 0) + 1
        print(f'{status:<14} {e["label"]}  {e["paper_file"]}' + (f'  ({detail})' if detail else ''))
    print('; '.join(f'{k}: {v}' for k, v in sorted(counts.items())))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
