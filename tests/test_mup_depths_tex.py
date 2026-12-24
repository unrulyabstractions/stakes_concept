"""The LaTeX table of the probes at three depths, on a small fake long table."""

import pandas as pd
import pytest

from for_paper import mup_depths_tex as t

GEMMA, INKLING = list(t.MODELS)[:2]
TESTS = [name for name, _ in t.SETS]


def _rows(model, depth, probe, position, source, auroc):
    row = dict(model=model, depth=depth, probe=probe, position=position, input=source, tpr_1pct_fpr=0.1)
    return [row | dict(test_set=name, auroc=auroc) for name in TESTS]


def _long(model, depths):
    rows = [r for d in t.DEPTHS for r in _rows(model, d, 'stakes_probe', 'last', 'raw_residual', 0.8 + d / 10)]
    for d in depths:
        for probe in ('attention', 'softmax', 'max', 'rolling_max'):
            rows += _rows(model, d, probe, 'every token', 'rms', 0.88 + d / 10)
            rows += _rows(model, d, probe, 'every token', 'residual', 0.1)
        rows += _rows(model, d, 'mean', 'mean-end-2', 'input_normed_residual', 0.9)
        rows += _rows(model, d, 'last_token', 'last', 'input_normed_residual', 0.2)
        rows += _rows(model, d, 'last_token', 'end-2', 'input_normed_residual', 0.7)
    return rows


def test_only_complete_models_enter_the_table():
    summary = t.summarize(pd.DataFrame(_long(GEMMA, t.DEPTHS) + _long(INKLING, [0.7])))
    assert list(t.missing(summary)) == list(t.MODELS)[1:] and len(t.missing(summary)[INKLING]) == 12
    wide = t.complete(summary)
    assert set(wide.index.get_level_values('model')) == {GEMMA}
    assert wide['last_token'].round(6).eq(0.7).all()  # the token before the generation prompt
    assert wide.loc[(0.5, GEMMA), 'attention'] == pytest.approx(0.93)  # the normalized tokens
    text = t.render(wide)
    assert (
        'one of our nine models and leaves out Inkling, Llama' in text
        and 'Inkling &' not in text
        and r'\best{0.910}' in text
    )


def test_a_missing_test_set_is_an_error():
    table = pd.DataFrame(_long(GEMMA, t.DEPTHS))
    with pytest.raises(ValueError):
        t.summarize(table[table['test_set'] != TESTS[0]])
