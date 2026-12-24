"""Cell formatting and writing shared by the table scripts of this folder whose whole .tex is written from results."""

import re
from decimal import ROUND_HALF_UP, Decimal


def number(x, digits=2):
    """`x` to `digits` decimals, rounded by `half_up`, with a math minus and no negative zero."""
    text = half_up(x, digits)
    if float(text) == 0:
        text = text.lstrip('-')
    return text.replace('-', '$-$')


def half_up(x, digits=2):
    """`x` to `digits` decimals, with ties rounded away from zero: 0.185 gives 0.19 and 0.425 gives 0.43.

    The f-string format rounds the binary value, so a tie can go either way and equal results can print differently
    in two tables. This is the rule of fill_tables/tables.py.
    """
    return str(Decimal(repr(round(float(x), 9))).quantize(Decimal(1).scaleb(-digits), ROUND_HALF_UP))


def interval(low, high, digits=2):
    return f'[{number(low, digits)}, {number(high, digits)}]'


def thousands(n):
    """8192 as 8{,}192, which TeX sets without a space after the comma."""
    return f'{n:,}'.replace(',', '{,}')


WORDS = ('zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten')


def word(n):
    """A count for a caption: a word up to ten, a numeral above."""
    return WORDS[n] if n < len(WORDS) else str(n)


def listed(names):
    """'A, B and C'."""
    *first, last = names
    return f"{', '.join(first)} and {last}" if first else last


def only(values):
    """The one value that all of `values` share."""
    found = set(values)
    if len(found) != 1:
        raise ValueError(f'expected one value, found {sorted(found)}')
    return found.pop()


def shades(cells, top=45):
    """The shade of each printed two-decimal cell of a column: 0 at its lowest value and `top` at its highest.

    The values are counted in whole hundredths, so equal cells get equal shades and no float error enters v - low.
    """
    values = [round(100 * float(cell)) for cell in cells]
    low, high = min(values), max(values)
    return [round((v - low) / (high - low) * top) for v in values]


def fill(template, values):
    """`template` with every @name@ replaced by values[name]; both must name the same fields."""
    names = set(re.findall(r'@(\w+)@', template))
    if names != set(values):
        raise ValueError(f'fields without a value or a place: {sorted(names ^ set(values))}')
    return re.sub(r'@(\w+)@', lambda m: str(values[m[1]]), template)


def write(out, path, text):
    """Write `text` to <out>/<path>, with one newline at the end."""
    target = out / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text.strip('\n') + '\n', encoding='utf-8')
    print(f'wrote {target}')
