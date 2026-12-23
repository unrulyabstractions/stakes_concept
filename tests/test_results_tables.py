"""results_tables/make_tables.py writes the seven tables/results/*.tex of the paper byte for byte.

Skipped without the paper folder (STAKES_PAPER) or the result files the script reads.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / 'for_paper' / 'rebuild' / 'results_tables' / 'make_tables.py'
PAPER = Path(os.environ.get('STAKES_PAPER', REPO.parent / 'papers' / 'stakes')) / 'tables' / 'results'
NAMES = ('agent_sets', 'balance', 'behavior', 'chat_sets', 'multi_turn', 'robustness', 'shuffled')
INPUTS = [
    'for_paper/generator_ablation.csv',
    'for_paper/judge_ablation.csv',
    'for_paper/method_ablation.csv',
    'out/ablations/confound_balance/adjacent_pairs.csv',
    'out/ablations/confound_balance/conflict.csv',
    'out/ablations/confound_balance/fits.csv',
    'out/ablations/permutation/table.csv',
    'out/ablations/writer_size/fits.csv',
    'out/figures_check/behaviour/e1_chat.csv',
    'out/figures_check/behaviour/e2_agent.csv',
    'out/figures_check/behaviour/second_judge.csv',
    'out/multi_turn_9/matched.csv',
    'out/multi_turn_9/metrics.csv',
    'out/results',
    'out/shuffled_explained/random_directions.csv',
]
# The paper prints four small changes of this table without a shade, although cells with the same values are shaded
# elsewhere in it. The script shades every cell by one rule, so these rows may differ in shading and in nothing else.
UNSHADED = {
    'robustness': (
        'Stakes levels, 2--5',
        'Layer depth, 0.4--0.8',
        'Held-out register, domain, or nested folds',
    )
}


@pytest.fixture(scope='module')
def built(tmp_path_factory):
    missing = [p for p in INPUTS if not (REPO / p).exists()]
    if not PAPER.is_dir() or missing:
        pytest.skip(f'needs {PAPER} and the result files; missing: {missing}')
    pytest.importorskip('pandas')
    out = tmp_path_factory.mktemp('results_tables')
    run = subprocess.run([sys.executable, '-P', str(SCRIPT), str(out)], capture_output=True, text=True, cwd=REPO)
    assert run.returncode == 0, run.stderr[-2000:]
    return out


def plain(line):
    return re.sub(r'\\heat(?:neg)?\{\d+\}\{([^{}]*)\}', r'\1', line)


@pytest.mark.parametrize('name', NAMES)
def test_table_equals_the_paper(built, name):
    ours = (built / f'{name}.tex').read_bytes().decode().split('\n')
    paper = (PAPER / f'{name}.tex').read_bytes().decode().split('\n')
    assert len(ours) == len(paper)
    for a, b in zip(ours, paper):
        if a.split(' & ')[0] in UNSHADED.get(name, ()):
            a, b = plain(a), plain(b)
        assert a == b
