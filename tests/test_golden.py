"""Golden numbers of the paper's fit and evaluation on the fake caches.

Every refactor of the fit or the evaluation must reproduce them. To re-pin after a deliberate
change of the math: UPDATE_GOLDEN=1 pytest tests/test_golden.py
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from stakes_score import corpora
from stakes_score.evaluation.corpora import score_corpora
from stakes_score.evaluation.uncertainty import _leaves, load_frames
from stakes_score.metrics import SCORE

GOLDEN = Path(__file__).with_name('golden') / 'synthetic_paper.json'
RTOL, ATOL = 1e-9, 1e-12


def golden_values(model_dir):
    """{name: number} of the fitted readout and every evaluation metric of one model folder."""
    model = np.load(model_dir / 'ordinal' / 'model.npz')
    out = {
        f'ordinal/{key}': float(model[key])
        for key in ('lam', 'deflated', 'bias', 'stakes_bias', 'scale_low', 'scale_high', 'intercept')
    }
    out['ordinal/weight_norm'] = float(np.linalg.norm(model['weight']))
    training = pd.read_parquet(model_dir / 'ordinal' / 'training.parquet')
    out['training/eta_sum'] = float(training['eta'].sum())
    frames = load_frames(model_dir)
    for name in corpora.INFERENCE:
        out[f'{name}/score_sum'] = float(frames[name][SCORE].sum())
    results, errors = score_corpora(frames)
    assert not errors
    out |= {'/'.join(map(str, path)): value for path, value in _leaves(results)}
    return out


def test_paper_fit_and_evaluation_match_golden(synthetic_fit):
    values = golden_values(synthetic_fit)
    if os.environ.get('UPDATE_GOLDEN'):
        GOLDEN.parent.mkdir(exist_ok=True)
        GOLDEN.write_text(json.dumps(values, indent=1, sort_keys=True) + '\n', encoding='utf-8')
    golden = json.loads(GOLDEN.read_text(encoding='utf-8'))
    assert sorted(values) == sorted(golden)
    mismatched = {
        k: (values[k], golden[k]) for k in golden if not np.isclose(values[k], golden[k], rtol=RTOL, atol=ATOL)
    }
    assert not mismatched, mismatched
