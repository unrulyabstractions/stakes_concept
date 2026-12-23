"""The open log of the paper-input trace and how its lines become manifest paths. Runs no figure script."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
import trace_paper_inputs as tr  # noqa: E402


def test_hook_logs_reads_and_writes_inside_the_roots_only(tmp_path):
    root, other, log = tmp_path / 'root', tmp_path / 'other', tmp_path / 'log'
    root.mkdir()
    other.mkdir()
    (root / 'a.csv').write_text('1')
    (other / 'b.csv').write_text('1')
    code = f"open('{root}/a.csv').read(); open('{other}/b.csv').read(); open('{root}/c.csv', 'w').write('x')"
    env = {**os.environ, 'PYTHONPATH': str(tr.HERE / 'trace_hook')}
    env.update(PAPER_TRACE_LOG=str(log), PAPER_TRACE_ROOTS=str(root))
    subprocess.run([sys.executable, '-c', code], env=env, check=True)
    assert log.read_text().splitlines() == [f'R\t{root}/a.csv', f'W\t{root}/c.csv']


def test_hook_logs_parquet_that_pyarrow_opens_in_native_code(tmp_path):
    pd = pytest.importorskip('pandas')
    pytest.importorskip('pyarrow')
    f, log = tmp_path / 'a.parquet', tmp_path / 'log'
    pd.DataFrame({'x': [1]}).to_parquet(f)
    env = {**os.environ, 'PYTHONPATH': str(tr.HERE / 'trace_hook')}
    env.update(PAPER_TRACE_LOG=str(log), PAPER_TRACE_ROOTS=str(tmp_path))
    code = f"import pandas as pd; assert pd.read_parquet('{f}').x[0] == 1"
    subprocess.run([sys.executable, '-c', code], env=env, check=True)
    assert f'R\t{f}' in log.read_text().splitlines()


def test_logical_paths(tmp_path):
    work, paper = tmp_path / 'work', tmp_path / 'paper'
    for p, want in {
        f'{work}/code/for_paper/main_plots/x.csv': 'for_paper/main_plots/x.csv',
        f'{work}/paper/tables/t.tex': '{paper}/tables/t.tex',
        f'{work}/scratch/t.tex': '{out}/scratch/t.tex',
        f'{tr.MAIN}/out/a/b.csv': 'out/a/b.csv',
        f'{tr.MAIN}/stakes_score/__pycache__/metrics.cpython-312.pyc': 'stakes_score/metrics.py',
        f'{tr.MAIN}/.venv/lib/x.py': None,
        f'{paper}/tables/t.tex': 'out/paper_inputs/tables/t.tex',
        '/etc/hosts': None,
    }.items():
        assert tr.logical(p, work, paper) == want


def test_a_file_the_step_wrote_first_is_no_input(tmp_path):
    work, paper, log = tmp_path / 'work', tmp_path / 'paper', tmp_path / 'log'
    (paper / 'tables').mkdir(parents=True)
    (paper / 'tables/read.tex').write_text('x')
    log.write_text(
        f'R\t{work}/paper/tables/read.tex\nW\t{work}/paper/tables/made.tex\nR\t{work}/paper/tables/made.tex\n'
        f'R\t{tr.MAIN}/out/no_such_file.csv\n'
    )
    got = tr.read_log(log, work, paper, {'tables/read.tex', 'tables/made.tex'})
    assert got == {
        'out/paper_inputs/tables/read.tex': 'read',
        '{paper}/tables/made.tex': 'written',
        'out/no_such_file.csv': 'missing',
    }
