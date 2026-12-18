import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'qwen_sizes_analysis.py'


def _module():
    spec = importlib.util.spec_from_file_location('qwen_sizes_analysis', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write(directory, n, observed_rho=0.9, observed_auc=0.95):
    directory.mkdir(parents=True)
    auc = {f'{e}_auroc': observed_auc for e in _module().EXTERNAL}
    directory.joinpath('observed.json').write_text(json.dumps(dict(
        cv_rho=observed_rho, ladder_rho=0.8,
        guttman_cosine_fit=0.9, guttman_sign_changes='1-2-3', **auc)))
    rng = np.random.default_rng(0)
    null = pd.DataFrame(dict(permutation=np.arange(1, n + 1), cv_rho=rng.uniform(-0.2, 0.2, n),
                             guttman_pattern=np.r_[1.0, np.zeros(n - 1)],
                             guttman_cosine_fit=rng.uniform(0.3, 0.6, n),
                             **{k: rng.uniform(0.5, 0.8, n) for k in auc}))
    null.loc[0, 'cv_rho'] = 0.95                    # one shuffle beats the observed rho
    null.to_csv(directory / 'null.csv', index=False)


def test_shuffled_row_p_values(tmp_path):
    m = _module()
    _write(tmp_path / 'a', 19)
    r = m.shuffled_row(tmp_path / 'a', 19)
    assert r['permutations'] == 19
    assert r['cv_rho_p'] == pytest.approx(2 / 20)
    assert r['null_cv_rho_max'] == pytest.approx(0.95)
    assert r['mean_auroc_p'] == pytest.approx(1 / 20)
    assert r['null_pattern_rate'] == pytest.approx(1 / 19)


def test_shuffled_row_refuses_a_short_null(tmp_path):
    m = _module()
    _write(tmp_path / 'a', 10)
    with pytest.raises(ValueError):
        m.shuffled_row(tmp_path / 'a', 99)
