"""Write docs/FIGURES.md, the table of every paper figure and table, from paper_data/MANIFEST.json.

    .venv/bin/python scripts/figures_doc.py            # rewrite docs/FIGURES.md
    .venv/bin/python scripts/figures_doc.py --check    # exit 1 when docs/FIGURES.md is out of step

Run it after every `figure_manifest.py build`. The table gives, per entry, the paper file, the status, the script,
the number and size of its inputs on the Hub, and whether it needs data that is never shared.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MANIFEST = REPO / 'paper_data' / 'MANIFEST.json'
DOC = REPO / 'docs' / 'FIGURES.md'

PARTS = [('main', 'Main text'), ('app1', 'Appendix, first half'), ('app2', 'Appendix, second half')]

HEADER = """# Paper figures and tables

This file is written by `scripts/figures_doc.py` from `paper_data/MANIFEST.json`. Do not edit it by hand.

Each row is one figure or table of the paper.
The label is its LaTeX label, which `scripts/pull_figure_data.py --figure` and `scripts/rebuild_figures.py --figure` take.
The paper file is its path in the paper repository.
The status says how it is made (see `paper_data/README.md`): `script` runs, `drawn` is an SVG export,
`manual` fills cells of an existing table, and `orphan` was typed by hand.
`paper edited` means the paper copy was restyled by hand after the script ran: a rebuild has the same numbers,
and `scripts/compare_rebuild.py` reports it as NUMBERS SAME.
The inputs are the number and size of the files a pull fetches for it, code included.
An entry marked restricted reads a file that is never shared, so it cannot be rebuilt from the Hub alone.
"""


def mb(n: int) -> str:
    return f'{n / 1e6:.1f} MB' if n >= 100_000 else f'{n / 1e3:.0f} kB'


def render(manifest: dict) -> str:
    entries = manifest['entries']
    totals = manifest['totals']
    lines = [HEADER]
    lines.append(
        f"The manifest lists {totals['entries']} entries and {totals['files']} files "
        f"({mb(totals['bytes'])}) in the folder `{manifest.get('hf_subdir', '.')}/` of the dataset `{manifest['hf_dataset']}`.\n"
    )
    for part, title in PARTS:
        rows = [e for e in entries if e.get('part') == part]
        if not rows:
            continue
        lines.append(f'## {title}\n')
        lines.append('| Label | Paper file | Status | Script | Inputs | Restricted |')
        lines.append('|---|---|---|---|---|---|')
        for e in rows:
            pulled = {p for p in (e.get('inputs') or []) + (e.get('code') or []) if p in manifest['files']}
            nbytes = sum(manifest['files'][p]['bytes'] for p in pulled)
            inputs = f'{len(pulled)} ({mb(nbytes)})' if pulled else ''
            script = f"`{e['script']}`" if e.get('script') else ''
            restricted = 'yes' if e.get('needs_restricted_data') else ''
            label = e['label'].replace('|', '/')
            status = e['status'] + (', paper edited' if e.get('paper_edited') else '')
            lines.append(f"| `{label}` | `{e['paper_file']}` | {status} | {script} | {inputs} | {restricted} |")
        lines.append('')
    other = [e for e in entries if e.get('part') not in dict(PARTS)]
    if other:
        lines.append('## Other\n')
        for e in other:
            lines.append(f"- `{e['label']}`: `{e['paper_file']}`")
        lines.append('')
    return '\n'.join(lines).rstrip('\n') + '\n'


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--manifest', type=Path, default=MANIFEST, help='figure manifest')
    ap.add_argument('--out', type=Path, default=DOC, help='Markdown file to write')
    ap.add_argument('--check', action='store_true', help='compare only; exit 1 when the file differs')
    args = ap.parse_args(argv)
    text = render(json.loads(args.manifest.read_text()))
    if args.check:
        same = args.out.exists() and args.out.read_text() == text
        print(f"{args.out}: {'in step' if same else 'out of step; rerun scripts/figures_doc.py'}")
        return 0 if same else 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    print(f"wrote {args.out}: {len(json.loads(args.manifest.read_text())['entries'])} entries")
    return 0


if __name__ == '__main__':
    sys.exit(main())
