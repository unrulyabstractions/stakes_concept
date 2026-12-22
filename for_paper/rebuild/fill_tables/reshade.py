"""Put new values into a paper table without touching its captions, labels or layout, and shade them again.

The shading rule of each row, column or block is not written in the table. `rules` therefore finds, for every shaded
cell, the largest scope (table, block, group of columns, row) and the rule that reproduce every shade the table has
now from the values it has now. `refill` then writes the new values and applies the same rules to them. A shaded
cell that no rule explains stops the refill, so a table is never shaded by a guess.
"""

import math
import re

CELL = re.compile(r'^\\(heat|heatneg)\{(\d+)\}\{(.*)\}$')
END = re.compile(r'\s*\\\\(\[-?[\d.]+pt\])?\s*$')
TOP = 45


def value(s):
    """The first number of a cell: '$-0.02$', '$-$0.02', '12/16', '8\\% (0.29)', '\\textbf{0.86}'; None without one."""
    s = re.sub(r'\\(best|textbf)\{', '', s).replace('$-$', '-').replace('$+$', '').replace('$', '').strip()
    m = re.match(r'^(\d+)/(\d+)$', s)
    if m:
        return int(m[1]) / int(m[2])
    m = re.match(r'^-?\d[\d,]*(?:\.\d+)?', s)
    return float(m[0].replace(',', '')) if m else None


def parse(text):
    """[(line number, block, cells)] of the body, with the cells as (kind, shade, inner text)."""
    lines = text.split('\n')
    i, j = lines.index(r'\midrule'), max(k for k, x in enumerate(lines) if x == r'\bottomrule')
    rows, block = [], 0
    for k in range(i + 1, j):
        x = lines[k]
        if ' & ' in x and END.search(x) and r'\multicolumn' not in x and r'\scriptsize' not in x:
            if not END.sub('', x).partition('&')[2].replace('&', '').strip():
                continue  # a line that only names the rows under it
            cells = []
            for c in END.sub('', x).split(' & ')[1:]:
                m = CELL.match(c.strip())
                cells.append((m[1], int(m[2]), m[3]) if m else (None, None, c.strip()))
            rows.append((k, block, cells))
        elif r'\tabband' in x or r'\addlinespace' in x:
            block += 1
    return lines, rows


def _hi(v, vs):
    lo, hi = min(vs), max(vs)
    return ('heat', TOP * (v - lo) / (hi - lo)) if hi > lo else ('heat', TOP if v >= 1 else TOP // 2)


def _lo(v, vs):
    lo, hi = min(vs), max(vs)
    return ('heat', TOP * (1 - (v - lo) / (hi - lo))) if hi > lo else ('heat', TOP // 2)


def _around(center):
    def rule(v, vs):
        m = max(abs(x - center) for x in vs)
        return 'heat' if v >= center else 'heatneg', TOP * abs(v - center) / m

    return rule


def _around_floor(v, vs):
    m = max(vs)
    return ('heat', TOP * v / m) if v >= 0 else ('heatneg', 10)


def _positive_red(v, vs):
    return 'heatneg', TOP * max(0, v) / max(vs)


def _negative_red(v, vs):
    return 'heatneg', TOP * max(0, -v) / max(-x for x in vs)


def _kept(v, vs):
    lo = min(min(x, 100) for x in vs)
    return 'heat', TOP * (min(v, 100) - lo) / (100 - lo)


def _above_one(v, vs):
    return ('heatneg', 5 + 35 * math.log(v) / math.log(max(vs))) if v > 1 else (None, None)


def _p_value(v, vs):
    return 'heat', TOP * math.log10(v) / -3


RULES = {
    'high is dark': _hi,
    'low is dark': _lo,
    'signed': _around(0),
    'signed around 0.5': _around(0.5),
    'share of the maximum, negative at 10': _around_floor,
    'positive is red': _positive_red,
    'negative is red': _negative_red,
    'share kept up to 100': _kept,
    'red above 1': _above_one,
    'p value': _p_value,
}


def _same(want, have):
    """Whether the exact shade rounds to the printed one; a tie may round either way."""
    if want[0] != have[0]:
        return False
    return want[1] is None or abs(want[1] - have[1]) <= 0.5 + 1e-6


def scopes(rows):
    """Every scope as a set of (row index, column index), widest first."""
    n = range(len(rows))
    width = max(len(c) for _, _, c in rows)
    out = [('table', [(r, c) for r in n for c in range(len(rows[r][2]))])]
    for b in sorted({b for _, b, _ in rows}):
        out.append((f'block {b}', [(r, c) for r in n if rows[r][1] == b for c in range(len(rows[r][2]))]))
    for size in range(width - 1, 0, -1):
        for a in range(width - size + 1):
            out.append((f'columns {a}-{a + size - 1}', [(r, c) for r in n for c in range(a, a + size) if c < len(rows[r][2])]))
    for size in (2, 1):  # two groups of columns that share a scale, with other columns between them
        for a in range(width - 2 * size):
            for b in range(a + size + 1, width - size + 1):
                cs = [*range(a, a + size), *range(b, b + size)]
                out.append((f'columns {cs}', [(r, c) for r in n for c in cs if c < len(rows[r][2])]))
    return out


def rules(rows, labels):
    """{(row, column): (rule name, [cells of its scope])}; the shaded cells no rule explains raise."""
    found = {}
    shaded = {(r, c) for r, (_, _, cs) in enumerate(rows) for c, x in enumerate(cs) if x[0]}
    todo = set(shaded)
    by_label = {}
    for r in range(len(rows)):
        by_label.setdefault(labels[r], []).append(r)
    row_scopes = [(f'rows {a}', [(r, c) for r in rs for c in range(len(rows[r][2]))]) for a, rs in by_label.items()]
    row_scopes += [(f'row {r}', [(r, c) for c in range(len(rows[r][2]))]) for r in range(len(rows))]
    names = list(by_label)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            pair = [(r, c) for r in by_label[a] + by_label[b] for c in range(len(rows[r][2]))]
            row_scopes.append((f'rows {a} and {b}', pair))
    runs = []  # neighbouring rows of one block that share a scale
    for a in range(len(rows)):
        for b in range(len(rows), a + 1, -1):
            if rows[a][1] == rows[b - 1][1]:
                runs.append((f'rows {a}-{b - 1}', [(r, c) for r in range(a, b) for c in range(len(rows[r][2]))]))
    for name, scope in sorted(scopes(rows) + row_scopes + runs, key=lambda s: -len(s[1])):
        scope = [q for q in scope if q[1] < len(rows[q[0]][2])]
        live = [q for q in scope if q in todo]
        if not live or len(live) < len([q for q in scope if q in shaded]):
            continue
        cells = [q for q in scope if value(rows[q[0]][2][q[1]][2]) is not None]
        vs = [value(rows[r][2][c][2]) for r, c in cells]
        for rule, f in RULES.items():
            if rule == 'red above 1' and min(vs) > 1:
                continue
            use = cells if rule == 'red above 1' else [q for q in cells if q in shaded]
            if rule not in ('red above 1', 'p value') and len({value(rows[r][2][c][2]) for r, c in use}) < 3:
                if name.split()[0] != 'row' and not name.startswith('rows \\'):
                    continue
            u = [value(rows[r][2][c][2]) for r, c in use]
            try:
                ok = all(_same(f(v, u), rows[r][2][c][:2]) for v, (r, c) in zip(u, use))
            except (ZeroDivisionError, ValueError):
                ok = False
            if ok:
                found.update({q: (rule, use, name) for q in use})
                todo -= set(use)
                break
    if todo:
        raise ValueError(f'no rule explains {len(todo)} shaded cells: {sorted(todo)[:12]}')
    return found


def refill(text, new, override=None):
    """The table with the cells `new` ([[cell, ...], ...], one list per value row), shaded by its own rules."""
    lines, rows = parse(text)
    labels = [lines[k].split(' & ')[0].strip() for k, _, _ in rows]
    assert len(new) == len(rows), (len(new), len(rows))
    how = rules(rows, labels)
    for r, (k, _, cells) in enumerate(rows):
        assert len(new[r]) == len(cells), (labels[r], len(new[r]), len(cells))
        out = []
        for c, x in enumerate(new[r]):
            if (r, c) not in how:
                out.append(x)
                continue
            rule, use, _ = how[r, c]
            vs = [value(new[a][b]) for a, b in use]
            kind, shade = RULES[rule](value(x), vs)
            out.append(f'\\{kind}{{{round(shade)}}}{{{x}}}' if kind else x)
        end = END.search(lines[k])[0].strip()
        lines[k] = lines[k].split(' & ')[0] + ' & ' + ' & '.join(out) + ' ' + end
    return '\n'.join(lines), how
