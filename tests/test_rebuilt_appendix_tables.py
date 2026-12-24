"""The appendix tables that their scripts write are the paper's files, byte for byte.

Each script runs into a temporary folder. A test skips where the paper or the script's inputs are absent.
"""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FONT = Path('/System/Library/Fonts/HelveticaNeue.ttc')  # the figure theme's
STAGES = 'out/behavior/steering_olmo_stages/steer/stages_shared_doses.csv'
# script: (arguments, inputs, {file under the output folder: file under the paper's tables/}, draws a figure too)
RUNS = {
    'for_paper/rebuild/text_baselines/make.py': (
        ['{out}'],
        [f'out/text_baselines/{name}.csv' for name in ('metrics', 'differences', 'length_matched')],
        {f'tables/text_baselines/{name}.tex': f'text_baselines/{name}.tex' for name in ('external', 'summary', 'wins')},
        True,
    ),
    'for_paper/mup_refit_table.py': (
        ['{out}/refit.tex'],
        [f'out/mup_train/refit_mapped/{name}.csv' for name in ('summary', 'vs_probes')]
        + ['out/token_probes', 'out/results'],
        {'refit.tex': 'mup_probes/refit.tex'},
        False,
    ),
    'for_paper/mup_depths_tex.py': (
        ['--paper', '{out}', '--csv-dir', '{out}'],
        ['out/mup_baseline', 'out/mup_baseline_llama', 'out/mup_baseline_depths', 'out/token_probes', 'out/sweeps']
        + ['out/text_baselines/metrics.csv'],
        {'tables/mup_probes/depths.tex': 'mup_probes/depths.tex'},
        False,
    ),
    'for_paper/stated_preference_table.py': (
        ['--paper', '{out}', '--csv', '{out}/stated_preference.csv'],
        ['out/stated_preference'],
        {'tables/ask_model/stated_preference.tex': 'ask_model/stated_preference.tex'},
        False,
    ),
    'for_paper/rebuild/mup_probes/make.py': (
        ['{out}'],
        ['out/mup_baseline/table.csv', 'out/mup_baseline_llama/table.csv', 'out/token_probes'],
        {f'tables/mup_probes/{name}.tex': f'mup_probes/{name}.tex' for name in ('auroc_norm', 'auroc_raw', 'tpr_norm')},
        True,
    ),
    'for_paper/rebuild/curve_geometry/make.py': (
        ['{out}'],
        [f'out/curve_dimension/{name}' for name in ('fictional_decomposition', 'full_space_curve', 'score_dimension')],
        {'tables/curve_geometry/dimension.tex': 'curve_geometry/dimension.tex'},
        True,
    ),
    'scripts/olmo_steer_figure.py': (
        ['--table', f'{ROOT}/{STAGES}', '--out-dir', '{out}'],
        [STAGES],
        {'olmo_steer_table.tex': 'steering/olmo_stages.tex'},
        True,
    ),
    'scripts/rubric_variants_tables.py': (
        ['--data', f'{ROOT}/out/rubric_variants', '--tables', '{out}'],
        ['out/rubric_variants/label_sets.csv', 'out/rubric_variants/plan.json']
        + [f'out/rubric_variants/stats/{name}.csv' for name in ('agreement', 'cells', 'probe_differences')],
        {f'{name}.tex': f'rubric_variants/{name}.tex' for name in ('levels', 'agreement', 'probe', 'cells')},
        False,
    ),
}


def paper():
    """The paper folder: STAKES_PAPER, or papers/stakes beside the main checkout, also from a worktree."""
    if os.environ.get('STAKES_PAPER'):
        return Path(os.environ['STAKES_PAPER'])
    command = ['git', 'rev-parse', '--path-format=absolute', '--git-common-dir']
    git = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    main = Path(git.stdout.strip()).parent if git.returncode == 0 else ROOT
    return main.parent / 'papers' / 'stakes'


@pytest.mark.parametrize('script', RUNS)
def test_the_script_writes_the_paper_tables(script, tmp_path):
    arguments, inputs, tables, draws = RUNS[script]
    if draws and (importlib.util.find_spec('matplotlib') is None or not FONT.exists()):
        pytest.skip('matplotlib or the font of the figure theme is not installed')
    needed = [ROOT / name for name in inputs] + [paper() / 'tables' / name for name in tables.values()]
    missing = [str(path) for path in needed if not path.exists()]
    if missing:
        pytest.skip(f'not here: {", ".join(missing)}')
    # STAKES_PAPER points into the temporary folder, so no default of a script can reach the paper
    env = os.environ | dict(STAKES_PAPER=str(tmp_path), STAKES_SCRATCH=str(tmp_path / 'scratch'), PYTHONPATH=str(ROOT))
    command = [sys.executable, '-P', str(ROOT / script), *(a.format(out=tmp_path) for a in arguments)]
    run = subprocess.run(command, env=env, cwd=tmp_path, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    for built, printed in tables.items():
        assert (tmp_path / built).read_text() == (paper() / 'tables' / printed).read_text(), printed
