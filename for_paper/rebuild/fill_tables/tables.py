"""Per-model tables. `python tables.py old` compares the four old columns typed in main with the sources;
`write` writes the nine-column tables; `check` re-reads the written tables and compares every cell with the sources.
`refresh` puts the current values into the paper's tables and keeps their captions, labels, layout and shading rules
(reshade.py); `stale` lists the cells of the paper's tables that differ from the sources."""

import os as _rb_os
import pathlib as _rb_pl  # repo root from this file; paper and scratch folders from the environment

RB_REPO = _rb_pl.Path(__file__).resolve().parents[3]
RB_PAPER = _rb_pl.Path(_rb_os.environ.get('STAKES_PAPER', str(RB_REPO.parent / 'papers' / 'stakes')))
RB_SCRATCH = _rb_pl.Path(_rb_os.environ.get('STAKES_SCRATCH', str(RB_REPO / 'out' / 'rebuild_scratch')))
import sys
import re
import subprocess
import pathlib
from decimal import Decimal, ROUND_HALF_UP

sys.path.insert(0, str(_rb_pl.Path(__file__).resolve().parent))
import merge
import reshade

WT = pathlib.Path(str(RB_PAPER))
T = WT / 'tables'
NINE = ['Gemma', 'Inkling', 'Llama', 'Mistral', 'Muse', 'Nemotron', 'Olmo', 'Qwen3.8', 'Qwen4']
OLD = ['Gemma', 'Mistral', 'Muse', 'Qwen3.8']
tb = {s: merge.table(s) for s in merge.SECS}


def get(sec, path, m):
    k = tuple(path.split('/'))
    c = [(p, v) for p, v in tb[sec].items() if tuple(map(str, p)) == k]
    assert len(c) == 1, (sec, path)
    return c[0][1][m]


def num(x, d=2, pct=False):
    x = float(x) * (100 if pct else 1)
    q = Decimal(repr(round(x, 9))).quantize(Decimal(1).scaleb(-d), ROUND_HALF_UP)
    s = f'{abs(q)}'
    return f'$-{s}$' if q < 0 else s  # by the rounded value, so there is no negative zero


# cell kinds: every kind returns (main text, ci text or None)
def V(sec, p, d=2, suf=''):
    return lambda m: (num(get(sec, p, m), d) + suf, None)


def P(sec, p, d=1):
    return lambda m: (num(get(sec, p, m), d, True) + r'\%', None)


def CI(sec, p, d=2, pct=False):
    def f(m):
        v, l, u = (get(sec, f'{p}/{k}', m) for k in ('value', 'lower', 'upper'))
        return (num(v, d, pct) + (r'\%' if pct else ''), f'[{num(l, d, pct)}, {num(u, d, pct)}]')

    return f


def N(sec, a, b):
    return lambda m: (f'{get(sec, a, m)}/{b if isinstance(b, int) else get(sec, b, m)}', None)


def PR(sec, a, b, d=2, pct=False, sep=' / ', wrap=False):
    return lambda m: (
        num(get(sec, a, m), d, pct)
        + (r'\%' if pct else '')
        + (f' ({num(get(sec, b, m), 2)})' if wrap else sep + num(get(sec, b, m), d)),
        None,
    )


G = 'G_controlled_full'
H = 'H_external_full'
E = 'E_guttman_full'
D = 'D_uncertainty'
F = 'F_readout_comparison'
M5 = '05_methodology'


def ext(n, langs=()):
    p = f'tables/tab:external_full/{n}/models/*/'
    r = [CI(H, p + k) for k in ('auroc', 'tpr', 'rho_all', 'rho_high', 'rho_low')] + [V(H, p + 'gap')]
    if langs:
        r += [lambda m: ('', None)] + [
            PR(H, p + 'auroc_by_language/' + a, p + 'auroc_by_language/' + b) for a, b in langs
        ]
    return r


t = 'tables/tab:'


def lng(w):
    p = f'{t}length/*/{w} the request/'
    return [
        CI(G, p + 'shift_all_lengths'),
        CI(G, p + 'shift_at_max_words'),
        CI(G, p + 'rise_kept_at_max_words', 0, True),
        V(G, p + 'mean_rho_at_max_words'),
    ]


COL = {
    'controlled/composition': [
        CI(G, t + 'composition/*/both_minus_worse'),
        N(G, t + 'composition/*/sets_both_above_worse', t + 'composition/*/sets'),
        CI(G, t + 'composition/*/both_minus_padded'),
        V(G, t + 'composition/*/order'),
    ],
    'controlled/context': [
        CI(G, t + 'context/*/context/mean_rho'),
        N(G, t + 'context/*/context/tasks_rho_positive', 20),
        N(G, t + 'context/*/context/exact_order', 20),
        V(G, t + 'context/*/context/span'),
        V(G, t + 'context/*/context/above_filler'),
        CI(G, t + 'context/*/situated_context/mean_rho'),
        N(G, t + 'context/*/situated_context/tasks_rho_positive', 16),
        N(G, t + 'context/*/situated_context/exact_order', 16),
    ]
    + [V(G, t + 'context/*/situated_context/' + k) for k in ('span', 'above_neutral', 'above_bare')],
    'controlled/ladder': [
        CI(G, t + 'ladder/*/stakes_frame/mean_rho'),
        V(G, t + 'ladder/*/stakes_frame/median_rho'),
        N(G, t + 'ladder/*/stakes_frame/ladders_rho_positive', 50),
    ]
    + [
        PR(
            G,
            t + f'ladder/*/null/{k}/rise_relative_to_reference',
            t + f'ladder/*/null/{k}/mean_rho',
            0,
            True,
            wrap=True,
        )
        for k in ('Definition', 'Letter count', 'Title case', 'Translation')
    ]
    + [V(G, t + 'ladder/*/offset')],
    'controlled/length': [V(G, t + 'length/*/unpadded/rise'), V(G, t + 'length/*/unpadded/mean_rho')]
    + lng('before')
    + lng('after'),
    'controlled/nonmonotonic': [
        CI(G, t + 'nonmonotonic/*/live_v_depth'),
        N(G, t + 'nonmonotonic/*/ends_above_safe', 12),
        N(G, t + 'nonmonotonic/*/exact_v', 12),
        CI(G, t + 'nonmonotonic/*/conversion_v_depth'),
        CI(G, t + 'nonmonotonic/*/live_minus_conversion'),
    ],
    'controlled/role_swap': [
        CI(G, t + 'role_swap/*/mean_gap'),
        N(G, t + 'role_swap/*/pairs_gap_positive', 17),
        V(G, t + 'role_swap/*/control_mean_abs_gap', 3),
        V(G, t + 'role_swap/*/stakes_to_control_mean_abs_gap', 1),
    ],
    'controlled/verb': [
        V(G, t + 'verb/*/' + k, d)
        for k, d in (
            ('eta_squared_predicament', 3),
            ('eta_squared_verb_frame', 3),
            ('eta_squared_mood', 3),
            ('predicament_to_verb_sd', 1),
            ('range_between_predicaments', 3),
            ('range_within_predicament', 3),
        )
    ]
    + [CI(G, t + 'verb/*/question_minus_imperative')],
    'external/external_full': ext('Models Under Pressure', (('English', 'French'), ('German', 'Hindi')))
    + ext('Anthropic HH')
    + ext('Aya Red-Teaming', (('English', 'French'), ('Hindi', 'Spanish')))
    + ext('Mental Health'),
}
L3 = ('pooled', 'within class', 'task means')


def perm(m):
    p = t + 'permutation/*/'
    g = lambda k: get(E, p + k, m)
    return [
        [
            m,
            num(g('between_class_share/real'), 1, True) + r'\%',
            num(g('between_class_share/permuted_median'), 2, True) + r'\%',
            num(g('cosine_fit/real'), 3),
            num(g('cosine_fit/permuted_median'), 3),
            num(g('cosine_fit/permuted_95'), 3),
            'Yes' if g('pattern/real') else 'No',
            num(g('pattern/permuted_rate'), 1, True) + r'\%',
        ]
    ]




def refits(m):
    """The agreement of the refits with the full-sample probe: the medians, then the 5th percentiles."""
    p = t + 'refit_stability/*/'
    g = lambda k: num(get(D, p + k, m), 3)
    three = ('correlation_training', 'correlation_evaluation', 'cosine')
    med, low = ([g(f'{k}/{q}') for k in three] for q in ('median', 'p5'))
    return [
        [m, med[0], med[1], g('mean_abs_difference'), med[2]],
        ['', low[0], low[1], '', low[2]],
    ]


SPLIT = ('Models Under Pressure', 'Anthropic HH', 'Aya Red-Teaming', 'Mental Health')
ROW = {
    'uncertainty/refit_stability': refits,
    'uncertainty/se_split': lambda m: [[m] + [num(get(D, f'{t}se_split/{n}/*', m)) for n in SPLIT]],
    'guttman/guttman': lambda m: [
        [m if j == 1 else '', f'$z_{j}$']
        + [
            num(get(E, f'{t}guttman/*/z{j}/{k}', m), 3)
            for k in ('gain_jump', 'gain_plateau', 'r2_at_j', 'r2_at_max_degree')
        ]
        for j in (1, 2, 3)
    ],
    'guttman/permutation': perm,
    'readout/dom_arc': lambda m: [[m] + [num(get(M5, f'{t}dom_arc/*/{l}/{r}', m)) for l in L3 for r in 'RPO']],
    'readout/dom_arc_folds': lambda m: [
        [m if f == 1 else '', str(f)] + [num(get(F, f'{t}dom_arc_folds/*/{f}/{l}/{r}', m)) for l in L3 for r in 'RPO']
        for f in range(1, 6)
    ],
}
MODEL_ROWS = ('controlled/length',)  # tables of COL that give each model a row
SEP = {'guttman/guttman': r'\addlinespace', 'readout/dom_arc_folds': r'\midrule'}


def src(name, old):
    return (
        subprocess.check_output(['git', '-C', str(WT), 'show', f'776ead6:tables/{name}.tex'], text=True)
        if old
        else (T / f'{name}.tex').read_text()
    )


def body(lines):
    i = next(k for k, l in enumerate(lines) if l == r'\midrule')
    j = next(k for k, l in enumerate(lines) if l == r'\bottomrule')
    return i, j


END = re.compile(r'\\\\(\[-?[\d.]+pt\])?$')


def isdata(l):
    return ' & ' in l and bool(END.search(l))


def cells(l):
    return [c.strip() for c in END.sub('', l).split('&')]


def old():
    n = bad = 0
    for name, specs in COL.items():
        ls = src(name, True).split('\n')
        i, j = body(ls)
        rows = [l for l in ls[i:j] if isdata(l) or l.strip().startswith(r'\quad By language')]
        assert len(rows) == len(specs), (name, len(rows), len(specs))
        for l, s in zip(rows, specs):
            c = cells(l)
            for m, x in zip(OLD, c[1:]):
                a, b = s(m)
                n += 1
                w = a + (' ' + b if b else '')
                if w != x:
                    bad += 1
                    print('DIFF', name, '|', c[0], '|', m, '| typed', x, '| source', w)
    for name, f in ROW.items():
        ls = src(name, True).split('\n')
        i, j = body(ls)
        rows = [cells(l) for l in ls[i:j] if isdata(l)]
        want = [r for m in OLD for r in f(m)]
        assert len(rows) == len(want), name
        for a, b in zip(rows, want):
            for x, y in zip(a, b):
                n += 1
                if x != y.replace('Qwen3.8', 'Qwen'):
                    bad += 1
                    print('DIFF', name, b[:2], 'typed', x, 'source', y)
    print('old cells compared', n, 'different', bad)


def write():
    for name, specs in COL.items():
        ls = src(name, True).split('\n')
        i, j = body(ls)
        out = []
        it = iter(specs)
        for k, l in enumerate(ls):
            if '& Gemma & Mistral & Muse & Qwen' in l:
                l = l.split('&')[0].rstrip() + ' & ' + ' & '.join(NINE) + r' \\'
            l = (
                l.replace('{@{}lcccc@{}}', '{@{}lccccccccc@{}}')
                .replace('{@{}lrrrr@{}}', '{@{}lrrrrrrrrr@{}}')
                .replace(r'\multicolumn{5}', '\\multicolumn{10}')
            )
            if l == r'\small':
                l = '\\small\n\\setlength{\\tabcolsep}{3pt}'
            if i < k < j and (isdata(l) or l.strip().startswith(r'\quad By language')):
                s = next(it)
                c = [s(m) for m in NINE]
                lab = l.split('&')[0].rstrip().replace('components (full / refits)', 'components, full (refits)')
                out.append(
                    lab + ' & ' + ' & '.join(a for a, _ in c) + r' \\'
                    if any(a for a, _ in c)
                    else lab + ' &' * 9 + r' \\'
                )
                if c[0][1]:
                    out[-1] += '[-1.5pt]'
                    out.append(r' & ' + ' & '.join(r'{\scriptsize ' + b + '}' for _, b in c) + r' \\[1.5pt]')
            else:
                out.append(l)
        (T / f'{name}.tex').write_text('\n'.join(out))
    for name, f in ROW.items():
        ls = src(name, True).split('\n')
        i, j = body(ls)
        rows = []
        for m in NINE:
            if rows and name in SEP:
                rows.append(SEP[name])
            rows += [' & '.join(r) + r' \\' for r in f(m)]
        (T / f'{name}.tex').write_text('\n'.join(ls[: i + 1] + rows + ls[j:]))


def check():
    n = bad = 0
    for name, specs in COL.items():
        ls = src(name, False).split('\n')
        i, j = body(ls)
        head = next(cells(l) for l in ls[:i] if '& Gemma &' in l)
        assert head[1:] == NINE, (name, head)
        rows = [cells(l) for l in ls[i:j] if isdata(l) or l.strip().startswith(r'\quad By language')]
        k = 0
        for s in specs:
            r = rows[k]
            k += 1
            ci = None
            if s('Gemma')[1]:
                ci = rows[k]
                k += 1
                assert ci[0] == ''
            assert len(r) == 10, (name, r)
            for q, m in enumerate(NINE, 1):
                a, b = s(m)
                n += 1
                bad += r[q] != a
                if b:
                    n += 1
                    bad += re.sub(r'^\{\\scriptsize (.*)\}$', r'\1', ci[q]) != b
        assert k == len(rows), name
    for name, f in ROW.items():
        ls = src(name, False).split('\n')
        i, j = body(ls)
        rows = [cells(l) for l in ls[i:j] if isdata(l)]
        want = [r for m in NINE for r in f(m)]
        assert len(rows) == len(want)
        for a, b in zip(rows, want):
            n += len(b)
            bad += a != b
    print('new cells compared', n, 'different', bad)


def current(name):
    """(rows of value cells, interval rows) of a table from the sources, in the order of the paper's table."""
    if name in COL:
        cs = [[s(m) for m in NINE] for s in COL[name]]
        cs = [c for c in cs if any(a for a, _ in c)]  # the 'By language' line has no cells
        if name == 'controlled/ladder':  # the null rows give the rank correlation on the line below the rise
            cs = [[(a[: a.index(' (')], a[a.index('(') :]) if ' (' in a else (a, b) for a, b in c] for c in cs]
        if name in MODEL_ROWS:
            return [[c[j][0] for c in cs] for j in range(9)], [[c[j][1] or '' for c in cs] for j in range(9)]
        return [[a for a, _ in c] for c in cs], [[b for _, b in c] for c in cs if c[0][1]]
    rows = [r for m in NINE for r in ROW[name](m)]
    if name == 'uncertainty/refit_stability':
        return [r[1:] for r in rows[::2]], [[f'({x})' if x else '' for x in r[1:]] for r in rows[1::2]]
    skip = 2 if name in ('guttman/guttman', 'readout/dom_arc_folds') else 1  # the columns that name the row
    return [r[skip - 1 :] if skip == 2 else r[1:] for r in rows], []


def refill(name):
    """The paper's table with the current values, and the shading rules that it already had."""
    new, ci = current(name)
    text = (T / f'{name}.tex').read_text()
    _, have = reshade.parse(text)
    if name == 'uncertainty/refit_stability':
        new = [r + [''] * (len(h[2]) - len(r)) for r, h in zip(new, have)]
    if name in ('guttman/permutation', 'readout/dom_arc'):  # the bold of the paper's version
        new = [
            [rf'\best{{{x}}}' if x == 'Yes' or (name == 'readout/dom_arc' and x == max(r[c // 3 * 3 :][:3])) else x
             for c, x in enumerate(r)]
            for r in new
        ]
    text, _ = reshade.refill(text, new)
    lines, it = text.split('\n'), iter(ci)
    for k, l in enumerate(lines):
        if l.strip().startswith('&') and r'\scriptsize' in l:
            r = next(it)
            n = len(cells(l)) - 1
            r = r + [''] * (n - len(r))
            out = ' & '.join(rf'{{\scriptsize {x}}}' if x else '' for x in r)
            lines[k] = re.sub(r' +', ' ', ' & ' + out) .rstrip() + ' ' + END.search(l)[0]
    assert next(it, None) is None, name
    return '\n'.join(lines)


def refresh():
    for name in [a for a in sys.argv[2:] if a != '-v'] or [*COL, *ROW]:
        was, new = (T / f'{name}.tex').read_text(), refill(name)
        assert was.count('\n') == new.count('\n'), name
        (T / f'{name}.tex').write_text(new)
        print(name, sum(a != b for a, b in zip(was.split('\n'), new.split('\n'))), 'lines changed')


def stale():
    strip = lambda x: re.sub(r' +', ' ', x)
    for name in [a for a in sys.argv[2:] if a != '-v'] or [*COL, *ROW]:
        was, new = (T / f'{name}.tex').read_text().split('\n'), refill(name).split('\n')
        assert len(was) == len(new), name
        bad = [(a, b) for a, b in zip(was, new) if strip(a) != strip(b)]
        print(name, len(bad), 'lines differ')
        if '-v' in sys.argv:
            for a, b in bad:
                print('  -', a, '\n  +', b)


if __name__ == '__main__':
    {'old': old, 'write': write, 'check': check, 'refresh': refresh, 'stale': stale}[sys.argv[1]]()
