"""Write the manuscript's tables, as reproduce.py computed them, to CSV: one column per model.

    python scripts/paper_tables_csv.py --manuscript out/paper_tables/manuscript \
        --table19 for_paper/table19_external_new_models.csv --tables-dir for_paper/paper_tables_new_models

--table19 gets the layout of the paper's "Complete readout on the external datasets": one row
per set and metric (AUROC, TPR at 1% FPR, rho over all prompts and within the high and low
labels, gap, AUROC per language), intervals as "0.91 [0.87, 0.94]". A number below 0.01, and a p value
below 0.1, keeps up to four significant digits. --tables-dir gets one CSV per
other table of <manuscript>/<section>/values.json, flattened: one row per path inside the table,
one column per model; a value that names no model is repeated in every model's column.
A missing value is written as "missing", never as an empty cell, and reported.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

SETS = (  # (name in the values, the paper's heading)
    ('Models Under Pressure', 'Models Under Pressure, main synthetic set'),
    ('Anthropic HH', 'Anthropic HH'),
    ('Aya Red-Teaming', 'Aya Red-Teaming'),
    ('Mental Health', 'Mental Health'),
)
METRICS = (
    ('auroc', 'AUROC'),
    ('tpr', 'TPR at 1% FPR'),
    ('rho_all', 'rho, all'),
    ('rho_high', 'rho, high'),
    ('rho_low', 'rho, low'),
    ('gap', 'Gap'),
)
MISSING = 'missing'


def fmt(value, small=0.01):
    """'0.91 [0.87, 0.94]' for an interval, '0.25' for a number, the text of anything else. A number below
    `small` has four significant digits, since two decimals would hide its size or its sign."""
    if isinstance(value, dict) and 'value' in value:
        if value['value'] is None:
            return MISSING
        point = fmt(value['value'], small)
        if value.get('lower') is None or value.get('upper') is None:
            return point
        return f'{point} [{fmt(value["lower"], small)}, {fmt(value["upper"], small)}]'
    if isinstance(value, bool) or value is None:
        return MISSING if value is None else str(value)
    if isinstance(value, float):
        return f'{value:.4g}' if 0 < abs(value) < small else f'{value:.2f}'
    if isinstance(value, (list, tuple)):
        return '; '.join(fmt(v, small) for v in value)
    return str(value)


def is_p(path):
    """Whether the row `path` ('cosine_fit / p') holds p values."""
    name = path.rsplit(' / ', 1)[-1]
    return name in ('p', 'p_value') or name.startswith('p_')


def table19(values, models):
    table = values['values']['tables']['tab:external_full']
    rows = []
    for key, heading in SETS:
        entry = table[key]
        counts = f'{entry["high_stakes"]:,}/{entry["low_stakes"]:,}'
        label = f'{heading} ({counts})'
        for metric, name in METRICS:
            rows.append([label, name] + [fmt(entry['models'][m].get(metric)) for m in models])
        languages = sorted({lang for m in models for lang in (entry['models'][m].get('auroc_by_language') or {})})
        for lang in languages:
            rows.append(
                [label, f'AUROC, {lang}']
                + [fmt((entry['models'][m].get('auroc_by_language') or {}).get(lang)) for m in models]
            )
    return ['set', 'metric'] + list(models), rows


def flatten(node, models, path=(), model=None):
    """((path, model or None), value) leaves; an interval dict is one leaf."""
    if isinstance(node, dict) and not (
        'value' in node and set(node) <= {'value', 'lower', 'upper', 'se_fit', 'se_test'}
    ):
        for key, child in node.items():
            if key in models and model is None:
                yield from flatten(child, models, path, key)
            else:
                yield from flatten(child, models, path + (str(key),), model)
    else:
        yield (' / '.join(path) or 'value', model), node


def generic(table, models):
    cells, order = {}, []
    for (path, model), value in flatten(table, models):
        if path not in cells:
            cells[path] = {}
            order.append(path)
        for m in [model] if model else models:
            cells[path][m] = fmt(value, 0.1 if is_p(path) else 0.01)
    rows = [[path] + [cells[path].get(m, MISSING) for m in models] for path in order]
    return ['row'] + list(models), rows


def write(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    missing = sum(cell == MISSING for row in rows for cell in row)
    print(f'{path}: {len(rows)} rows x {len(header)} columns' + (f'; {missing} missing cells' if missing else ''))
    return missing


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--manuscript', type=Path, required=True, help='folder of <section>/values.json from reproduce.py')
    parser.add_argument('--table19', type=Path, required=True, help='CSV of the external-set table')
    parser.add_argument('--tables-dir', type=Path, required=True, help='folder the CSV tables are written to')
    args = parser.parse_args(argv)
    external = json.loads((args.manuscript / 'H_external_full' / 'values.json').read_text())
    models = external['models']
    missing = write(args.table19, *table19(external, models))
    for path in sorted(args.manuscript.glob('*/values.json')):
        values = json.loads(path.read_text())
        tables = (values.get('values') or {}).get('tables') or {}
        for name, table in tables.items():
            if name == 'tab:external_full':
                continue
            out = args.tables_dir / f'{path.parent.name}__{name.replace(":", "_")}.csv'
            missing += write(out, *generic(table, values.get('models') or models))
    return 1 if missing else 0


if __name__ == '__main__':
    sys.exit(main())
