"""Put the cells of freshly built tables (make_tables.py OUT) into the paper's tables, which keep their captions,
labels, layout and shading rules (fill_tables/reshade.py).

    python refresh.py BUILT_FOLDER PAPER_FOLDER NAME ...      NAME is a file name such as behavior
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'fill_tables'))
import reshade


def rows(text):
    return [[c[2] for c in cs] for _, _, cs in reshade.parse(text)[1]]


def same_text(old, new):
    """The old spelling of a cell whose number did not change ('$-0.02$' or '$-$0.02')."""
    plain = lambda x: x.replace('$', '')
    return old if plain(old) == plain(new) else new


if __name__ == '__main__':
    built, paper = Path(sys.argv[1]), Path(sys.argv[2]) / 'tables' / 'results'
    for name in sys.argv[3:]:
        was = (paper / f'{name}.tex').read_text()
        new = rows((built / f'{name}.tex').read_text())
        have = rows(was)
        assert [len(r) for r in new] == [len(r) for r in have], name
        new = [[same_text(a, b) for a, b in zip(x, y)] for x, y in zip(have, new)]
        text, _ = reshade.refill(was, new)
        (paper / f'{name}.tex').write_text(text)
        n = sum(a != b for x, y in zip(have, new) for a, b in zip(x, y))
        print(name, n, 'of', sum(map(len, have)), 'cells changed')
