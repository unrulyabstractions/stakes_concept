"""The table of pairwise comparisons and ratings against the stakes score, on small fake summaries."""

import json

import pytest

from for_paper import stated_preference_table as t


def _summary(model, bt=0.95, reverse=0.9):
    def cell(value):
        return dict(value=value, lower=value - 0.02, upper=value + 0.02, se=0.01)

    pairwise = {name: dict(spearman_s_hat=cell(bt)) for name in ('bt_ab', 'bt_12', 'bt_xy', 'bt_pooled')}
    rated = {name: dict(spearman_s_hat=cell(0.92)) for name in ('rating_pooled', 'rating_forward')}
    rated |= dict(
        rating_reversed=dict(spearman_s_hat=cell(reverse)),
        bt_pooled=dict(spearman_s_hat=dict(value=bt, lower=0, upper=1, se=1)),
    )
    between = {key: cell(0.93) for key in t.BETWEEN.values()}
    return dict(
        model=model,
        tasks=100,
        preference=dict(
            agreement=dict(per_fit=pairwise), fits=dict(pooled=dict(order_consistency=0.8, cv_pair_accuracy=0.96))
        ),
        ratings=dict(statistics=dict(agreement=dict(per_fit=rated, spearman_between_fits=between))),
    )


def _write(root, summary):
    folder = root / 'stated_preference' / summary['model']
    folder.mkdir(parents=True)
    (folder / 'summary.json').write_text(json.dumps(summary))


def test_present_models_fill_the_table_and_the_missing_ones_are_printed(tmp_path, capsys):
    nemotron, gemma = list(t.MODELS)[5], list(t.MODELS)[0]
    _write(tmp_path, _summary(nemotron, reverse=0.3))
    _write(tmp_path, _summary(gemma))
    t.main(['--out-root', str(tmp_path), '--csv', str(tmp_path / 's.csv'), '--paper', str(tmp_path)])
    text = (tmp_path / 'tables/ask_model/stated_preference.tex').read_text()
    assert 'two of our nine models and leaves out Inkling, Llama' in text and '@' not in text.replace('@{}', '')
    assert text.index('Gemma &') < text.index('Nemotron &')
    assert '0.95 [0.93, 0.97]' in text  # the interval whose replicates refit the Bradley-Terry scores
    printed = capsys.readouterr().out
    assert printed.count('missing: ') == 7 and 'DOES NOT HOLD' not in printed


def test_a_statement_that_fails_is_reported(tmp_path):
    _write(tmp_path, _summary(list(t.MODELS)[0], bt=0.5, reverse=0.3))
    assert not any(t.statements(t.build(tmp_path)).values())


def test_no_summary_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        t.build(tmp_path)
