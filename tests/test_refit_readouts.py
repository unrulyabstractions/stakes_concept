"""The copies of the stored tables differ from them only in the refitted readouts."""

import pandas as pd
import pytest

from scripts import refit_readouts_from_pca as refit

SETS = refit.EXTERNAL


def new_rows():
    rows = []
    for method, rho in (('paper', 0.1), ('linear', 0.2), ('ordinal-bcpc', 0.3)):
        row = dict(model='M', method=method, lam=1.0, converged=True, ladder_rho=rho)
        rows.append(row | {f'{n}_{end}': rho for n in SETS for end in ('auroc', 'tpr_1pct_fpr')})
    return pd.DataFrame(rows)


def test_a_long_table_changes_only_the_refitted_methods_of_the_model():
    table = pd.DataFrame(
        [(m, k, '0.90', '0.90') for m in ('M', 'N') for k in ('paper', 'linear', 'ordinal-bcpc')],
        columns=['model', 'method', 'ladder_rho', 'ext_auroc'],
    )
    got = refit.with_new_rows(table, new_rows()).set_index(['model', 'method'])
    assert (got.loc['N'] == '0.90').all().all() and (got.loc[('M', 'paper')] == '0.90').all()
    assert got.loc[('M', 'linear'), 'ladder_rho'] == '0.2'
    assert float(got.loc[('M', 'ordinal-bcpc'), 'ext_auroc']) == pytest.approx(0.3)


def test_a_wide_table_changes_only_the_columns_of_the_model():
    table = pd.DataFrame(
        [('paper', '0.9', '0.9'), ('linear', '0.9', '0.9')], columns=['method', 'M__ladder_rho', 'N__ladder_rho']
    )
    got = refit.with_new_rows(table, new_rows()).set_index('method')
    assert list(got['M__ladder_rho']) == ['0.9', '0.2'] and list(got['N__ladder_rho']) == ['0.9', '0.9']
