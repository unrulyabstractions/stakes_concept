"""Merge the values.json of the paper's four models and the five new ones, and print every per-model leaf."""

import os as _rb_os
import pathlib as _rb_pl  # repo root from this file; paper and scratch folders from the environment

RB_REPO = _rb_pl.Path(__file__).resolve().parents[3]
RB_PAPER = _rb_pl.Path(_rb_os.environ.get('STAKES_PAPER', str(RB_REPO.parent / 'papers' / 'stakes')))
RB_SCRATCH = _rb_pl.Path(_rb_os.environ.get('STAKES_SCRATCH', str(RB_REPO / 'out' / 'rebuild_scratch')))
import json
import pathlib

M = pathlib.Path(str(RB_REPO))
SRC = {
    'old': M / 'artifacts/manuscript',
    'new': M / 'out/paper_tables/manuscript',
    'llama': M / 'out/paper_tables/llama/manuscript',
}
ORDER = [
    'Gemma 4 31B',
    'Mistral Small 3.2 24B',
    'Muse Glimmer 30B',
    'Qwen3.8 27B',
    'Llama 3.3 70B',
    'Nemotron 3.5 Lightning 30B-A3B',
    'Olmo 3.1 32B Instruct',
    'Qwen4 35B-A3B',
    'Inkling 2 Mini',
]
SHORT = dict(zip(ORDER, ['Gemma', 'Mistral', 'Muse', 'Qwen3.8', 'Llama', 'Nemotron', 'Olmo', 'Qwen4', 'Inkling']))


def load(src, sec):
    if not (SRC[src] / sec / 'values.json').is_file():
        return {}
    return json.loads((SRC[src] / sec / 'values.json').read_text())['values']


def merge(a, b, path=()):
    """Both trees in one. A model that two sources hold must have the same values in both. The summaries over models
    differ between sources, because each covers its own models; the tables do not read them, and `a` keeps its own."""
    if isinstance(a, dict) and isinstance(b, dict):
        return {k: merge(a[k], b[k], path + (k,)) if k in a and k in b else a.get(k, b.get(k)) for k in {**a, **b}}
    if a != b and set(ORDER) & set(path):
        raise ValueError(f'two sources give {"/".join(map(str, path))} the values {a!r} and {b!r}')
    return a


SECS = sorted({p.name for src in SRC.values() for p in src.iterdir() if (p / 'values.json').is_file()})
V = {}
for s in SECS:
    V[s] = merge(merge(load('old', s), load('llama', s)), load('new', s))


def leaves(d, path=()):
    """yield (path, {model: value}) for every dict whose keys are models."""
    if isinstance(d, dict):
        if set(ORDER) & set(d):
            yield path, d
            # nested below models: regroup
        else:
            for k, v in d.items():
                yield from leaves(v, path + (k,))


def flat(x, p=()):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from flat(v, p + (k,))
    else:
        yield p, x


def table(sec):
    out = {}
    for path, d in leaves(V[sec]):
        for m in ORDER:
            if m in d:
                for p, v in flat(d[m]):
                    out.setdefault(path + ('*',) + p, {})[SHORT[m]] = v
    return out


if __name__ == '__main__':
    import sys

    for s in sys.argv[1:] or SECS:
        print('#####', s)
        for p, r in table(s).items():
            f = lambda v: f'{v:.4f}' if isinstance(v, float) else str(v)
            if p[-1] in ('se_fit', 'se_test'):
                continue
            print(' / '.join(map(str, p)), '|', ' '.join(f(r.get(x, '--')) for x in SHORT.values()))
