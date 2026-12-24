"""The scripts that write whole paper tables from result files rebuild the paper's own copies byte for byte.

A table is skipped when this machine lacks the paper repository or the result files. No network.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from for_paper.rebuild import latex_table as tex  # noqa: E402

PAPER = Path(os.environ.get('STAKES_PAPER', ROOT.parent / 'papers' / 'stakes'))
STEERING = 'out/behavior/steering/all'
STEERED = 'out/behavior/steering_nodefl/all'  # the cells along the stakes direction (for_paper/steering_runs.py)
SCRIPTS = {  # script -> (its result files, {file it writes: the paper file, or (paper file, label) of an inline table})
    'for_paper/rebuild/steering_sites/make.py': (
        ['out/behavior/steering_sites_all/summary.csv'],
        {'tables/steering/sites.tex': 'tables/steering/sites.tex'},
    ),
    'for_paper/rebuild/steering_tables/make.py': (
        [f'{STEERED}/{f}' for f in ('tests.csv', 'claims.csv', 'ask/tests.csv')]
        + [f'{STEERED}/pushes/{m}__test.csv' for m in ('Llama-3.3-70B-Instruct', 'Muse-Glimmer-30B')]  # the last two
        + [f'{STEERING}/pilot', f'{STEERING}/pushes'],
        {f'tables/steering/{name}.tex': f'tables/steering/{name}.tex' for name in ('protocol', 'tests', 'secondary')},
    ),
    'for_paper/rebuild/steering_ablation_scale/make.py': (
        [
            'out/behavior/ablation/report_prompt_groups.csv',
            'out/steer_scale/summary.csv',
            'out/steer_scale/by_dose.csv',
            'out/behavior/steering_scale/all/test',
        ],
        {f'tables/steering/{name}.tex': ('app/steering.tex', f'tab:steering_{name}') for name in ('ablation', 'scale')},
    ),
    'for_paper/rebuild/score_curve_agreement/make_table.py': (
        ['out/score_curve_agreement/agreement.csv'],
        {'tables/readout/score_arc_agreement.tex': 'tables/readout/score_arc_agreement.tex'},
    ),
    'for_paper/rebuild/dataset_tables/make.py': (
        [],
        {
            f: f
            for f in (
                'tables/controlled/eval_sets.tex',
                'tables/dataset/severity_counts.tex',
                'tables/templates/registers.tex',
            )
        },
    ),
    'for_paper/rebuild/models_table/make.py': ([], {'tables/models/models.tex': 'tables/models/models.tex'}),
    'scripts/prefix_context_tables.py': (
        ['out/prefix_context/analysis', 'out/prefix_context/geometry_common_items.csv'],
        {
            f'tables/prefix_context/{name}.tex': f'tables/prefix_context/{name}.tex'
            for name in ('quality', 'multi_turn', 'agents')
        },
    ),
}


ARGS = {'for_paper/rebuild/steering_tables/make.py': ['--without-probe']}


def paper_table(path, source):
    """The paper's copy of a table: its own file if the paper has one, else the float that carries the label."""
    if not isinstance(source, str) and (PAPER / path).exists():
        source = path
    if isinstance(source, str):
        return (PAPER / source).read_text(encoding='utf-8')
    file, label = source
    floats = re.findall(r'\\begin\{table\}.*?\\end\{table\}', (PAPER / file).read_text(encoding='utf-8'), re.S)
    (table,) = (t for t in floats if f'\\label{{{label}}}' in t)
    return table + '\n'


@pytest.mark.parametrize('script', SCRIPTS)
def test_script_rebuilds_the_paper_table(script, tmp_path):
    inputs, tables = SCRIPTS[script]
    files = [source if isinstance(source, str) else source[0] for source in tables.values()]
    absent = [p for p in (*(ROOT / i for i in inputs), *(PAPER / f for f in files)) if not p.exists()]
    if absent:
        pytest.skip(f'not on this machine: {absent[0]}')
    env = {**os.environ, 'PYTHONPATH': str(ROOT)}
    subprocess.run(
        [sys.executable, '-P', str(ROOT / script), str(tmp_path), *ARGS.get(script, [])],
        check=True,
        env=env,
        cwd=tmp_path,
    )
    written = {str(p.relative_to(tmp_path)) for p in tmp_path.rglob('*') if p.is_file()}
    assert written == set(tables)
    for path, source in tables.items():
        assert (tmp_path / path).read_text(encoding='utf-8') == paper_table(path, source), path


def test_number_has_a_math_minus_and_no_negative_zero():
    assert [tex.number(x) for x in (-0.004, -0.006, 1.234)] == ['0.00', '$-$0.01', '1.23']
    assert tex.thousands(8192) == '8{,}192'


def test_shades_span_the_column():
    assert tex.shades(['0.64', '0.85', '0.91', '0.94']) == [0, 31, 40, 45]


def test_fill_refuses_a_missing_or_an_unknown_field():
    assert tex.fill('@a@ of @b@', dict(a=1, b=2)) == '1 of 2'
    for values in (dict(a=1), dict(a=1, b=2, c=3)):
        with pytest.raises(ValueError):
            tex.fill('@a@ of @b@', values)


def test_caption_words_and_shared_values():
    assert [tex.word(n) for n in (2, 5, 9)] == ['two', 'five', 'nine']
    assert tex.listed(['Muse']) == 'Muse' and tex.listed(['Inkling', 'Llama', 'Muse']) == 'Inkling, Llama and Muse'
    assert tex.only([50, 50, 50]) == 50
    with pytest.raises(ValueError):
        tex.only([50, 49])
