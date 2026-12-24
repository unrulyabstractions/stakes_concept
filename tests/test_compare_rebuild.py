"""scripts/compare_rebuild.py: table styling is ignored, a changed number is not. No network, no rendering."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
import compare_rebuild as cr  # noqa: E402

SCRIPT = '\\providecolor{heatcolor}{HTML}{B2293F}%\nLabels & 16 & $-$0.013 & 0.250 \\\\\n'
STYLED = (
    '\\providecolor{heatcolor}{HTML}{B5473A}%\n\\tabband\n'
    'Labels & 16 & \\heatneg{5}{$-$0.013} & \\cellcolor{heatcolor!45}0.250 \\\\\n'
)


def test_styling_keeps_numbers_same(tmp_path):
    a, b = tmp_path / 'a.tex', tmp_path / 'b.tex'
    a.write_text(SCRIPT)
    b.write_text(STYLED)
    assert cr.compare(a, b)[0] == 'NUMBERS SAME'


def test_comments_and_macro_definitions_hold_no_cell():
    a = '\\def\\ish#1#2{\\colorbox{c!#1}{#2}}\nA & 0.5 \\\\ % 45 of 70\n'
    b = '% scaled to 45\n\\def\\ish#1#2{\\colorbox{c!\\the\\numexpr#1*45/70\\relax}{#2}}\nA & 0.5 \\\\\n'
    assert cr.table_numbers(a) == cr.table_numbers(b) == ['0.5']
    assert cr.table_numbers('5\\% of 10') == ['5', '10']


def test_a_changed_number_is_different(tmp_path):
    a, b = tmp_path / 'a.tex', tmp_path / 'b.tex'
    a.write_text(SCRIPT)
    b.write_text(STYLED.replace('0.250', '0.251'))
    assert cr.compare(a, b)[0] == 'DIFFERENT'


def test_identical_and_missing(tmp_path):
    a, b = tmp_path / 'a.tex', tmp_path / 'b.tex'
    a.write_text(SCRIPT)
    b.write_text(SCRIPT)
    assert cr.compare(a, b)[0] == 'SAME'
    assert cr.compare(a, tmp_path / 'none.tex')[0] == 'DIFFERENT'


def test_a_lost_minus_sign_is_different():
    assert cr.table_numbers('$-$0.19') == cr.table_numbers('$-0.19$') == ['-0.19'] != cr.table_numbers('0.19')
