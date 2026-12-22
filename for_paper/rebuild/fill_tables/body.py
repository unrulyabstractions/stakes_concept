"""Put the value cells of a freshly built table into the paper's table, which keeps its caption, labels and layout.

    python body.py BUILT.tex PAPER.tex [--split N ...]

Both tables must hold the same rows in the same order. The cells are copied with the shading and the bold of the
builder, so this fits the tables whose builder writes the paper's shading (text baselines, rubric variants, random
initialization, Models Under Pressure probes). `--split 8 4` puts a built row of 12 cells into two stacked halves of
8 and 4 cells. A row whose label differs from the built one is printed, and the paper's label stays.
"""

import re
import sys
from pathlib import Path

END = re.compile(r'\s*\\\\(\[-?[\d.]+pt\])?\s*$')


def rows(text):
    """[(line number, label, cells)] of the value rows, which lie between a midrule and the next bottomrule."""
    out, inside = [], False
    for k, line in enumerate(text.split('\n')):
        if line.strip() == r'\midrule':
            inside = True
        elif line.strip() == r'\bottomrule':
            inside = False
        elif inside and ' & ' in line and END.search(line):
            label, *cells = END.sub('', line).split(' & ')
            out.append((k, label.strip(), [c.strip() for c in cells]))
    return out


def fill(built, paper, split=None):
    """The paper's text with the cells of `built`, and the number of cells whose printed value changed."""
    new = [(label, cells) for _, label, cells in rows(built)]
    if split:
        assert all(len(c) == sum(split) for _, c in new), 'the built rows do not have the widths of --split'
        starts = [sum(split[:i]) for i in range(len(split))]
        new = [(label, c[a : a + n]) for a, n in zip(starts, split) for label, c in new]
    have = rows(paper)
    assert len(new) == len(have), (len(new), len(have))
    lines, changed = paper.split('\n'), 0
    printed = lambda c: re.sub(r'\\(heat|heatneg|rishade)\{\d+\}', '', c)
    for (k, label, old), (built_label, cells) in zip(have, new):
        assert len(old) == len(cells), (label, len(old), len(cells))
        if label != built_label:
            print(f'  label kept: {label!r}, built {built_label!r}')
        changed += sum(printed(a) != printed(b) for a, b in zip(old, cells))
        lead = lines[k][: len(lines[k]) - len(lines[k].lstrip())]
        lines[k] = lead + ' & '.join([label, *cells]) + ' ' + END.search(lines[k])[0].strip()
    return '\n'.join(lines), changed, sum(len(c) for _, _, c in have)


if __name__ == '__main__':
    args = sys.argv[1:]
    split = None
    if '--split' in args:
        at = args.index('--split')
        args, split = args[:at], [int(n) for n in args[at + 1 :]]
    built, paper = map(Path, args)
    text, changed, total = fill(built.read_text(), paper.read_text(), split)
    paper.write_text(text)
    print(f'{paper.name}: {changed} of {total} cells changed')
