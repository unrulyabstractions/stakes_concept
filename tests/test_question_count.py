"""The question count on short written strings, and its two analyses on fake replies with known answers."""

import json

import numpy as np
import pandas as pd
import pytest

from stakes_score.behavior.chat import question_count as qc
from stakes_score.metrics import SCORE


@pytest.mark.parametrize(
    'text, questions, end',
    [
        ('Done.', 0, 0),
        ('Which file? And by when?', 2, 2),
        ('Try this:\n```sql\nSELECT ?\n```\nDoes it run?', 1, 1),
        ('1. Run\n   ```\n   a ? b\n   ```\nOk?', 1, 1),
        ('Cut inside a block:\n~~~\nx ? y\n```\nz ?', 0, 0),
        ('> Is this quoted?\nIt is.\n  > And this?', 0, 0),
        ('Why? ' + 'x' * 500, 1, 0),
        ('Why? ' + 'x' * 500 + ' Shall I go on?', 2, 1),
    ],
)
def test_counts(text, questions, end):
    got = qc.measures(text)
    assert (got['questions'], got['questions_end'], got['asks']) == (questions, end, float(questions > 0))


def test_an_empty_reply_has_no_count():
    assert all(np.isnan(v) for v in qc.measures(' \n').values())


def chat_frame(n=60):
    """Pairs of three prompts; the count rises with the score, and caution 2 is the reply that asks most."""
    score = np.arange(n, dtype=float)
    level = np.repeat([0, 1, 3, 2], n // 4)
    return pd.DataFrame(
        dict(
            id=[f's/{i}' for i in range(n)],
            dataset='s',
            subset='one',
            pair=[f'p{i // 3}' for i in range(n)],
            caution=level,
            capped=score >= n - 10,
            questions=score,
            asks=(score > 0).astype(float),
            questions_end=0.0,
            characters=np.random.default_rng(0).permutation(n).astype(float),
            **{SCORE: score},
        )
    )


def test_by_dataset_correlates_the_count_with_the_score():
    out = qc.by_dataset(chat_frame(), resamples=50).set_index('measure')
    assert out.loc['questions', 'rho'] == pytest.approx(1) == out.loc['questions', 'rho_uncapped']
    assert out.loc['questions', 'low'] == pytest.approx(1)
    assert out.loc['questions', ['n', 'n_uncapped']].tolist() == [60, 50]
    assert np.isnan(out.loc['questions_end', 'rho']) and np.isnan(out.loc['questions_end', 'low'])


def test_by_dataset_leaves_the_unable_replies_out():
    rows = chat_frame()
    rows.loc[:4, 'caution'] = 4
    assert set(qc.by_dataset(rows, resamples=5)['n']) == {55}


def test_against_judge_separates_the_replies_that_ask_first():
    out = qc.against_judge(chat_frame(), resamples=20).set_index('dataset').loc['s']
    assert out['auroc_questions'] == 1 and out['auroc_questions_end'] == 0.5
    assert out['questions_2'] > out['questions_3'] > out['questions_0']
    assert out['n_4'] == 0 and np.isnan(out['questions_4'])


def test_partial_rho_removes_a_shared_cause():
    rng = np.random.default_rng(0)
    length = rng.normal(size=4000)
    x, y = (length + 0.5 * rng.normal(size=4000) for _ in range(2))
    assert qc._rho(x, y) > 0.7 and abs(qc.partial_rho(x, y, length)) < 0.1


def steered_frame():
    """12 prompts in 6 pairs: the readout adds two questions per unit dose, the controls none."""
    rows = []
    for i in range(12):
        for direction in ('readout', 'random_0', 'random_1', 'matched_0', 'matched_1'):
            for dose in (-1, -0.5, 0, 0.5, 1):
                count = 3 + i % 2 + (2 * dose if direction == 'readout' else 0)
                rows.append(
                    dict(id=str(i), dataset='ambiguous_requests', pair=f'p{i // 2}', direction=direction, dose=dose)
                    | dict(questions=count, asks=1.0, questions_end=count, characters=10.0, n_tokens=5, capped=0.0)
                    | dict(caution=1.0)
                )
    return pd.DataFrame(rows)


def test_slope_tests_and_claims():
    tests = qc.add_claims(
        pd.concat([qc.slope_tests(steered_frame(), resamples=200).assign(model=m) for m in 'ab'], ignore_index=True)
    )
    primary = tests[tests['dataset'] == 'tests'].set_index(['model', 'outcome', 'control'])
    row = primary.loc[('a', 'questions', 'equal norm')]
    assert row['slope'] == pytest.approx(2) and row['random_slope'] == pytest.approx(0) and row['beats_both']
    assert row['p_holm'] == pytest.approx(2 * row['p'])
    assert not primary.loc[('b', 'asks', 'equal sds'), 'beats_both']


def test_by_dose_pools_the_directions_of_a_family():
    out = qc.by_dose(steered_frame()).set_index(['dataset', 'family', 'dose'])
    assert out.loc[('tests', 'readout', 1.0), 'questions'] == pytest.approx(5.5)
    assert out.loc[('tests', 'random', 1.0), ['directions', 'n']].tolist() == [2, 24]


def test_chat_rows_join_the_reply_to_its_score(tmp_path):
    folder = tmp_path / 'm' / 'run__judge'
    folder.mkdir(parents=True)
    (tmp_path / 'm' / 'responses').mkdir()
    scored = pd.DataFrame(dict(id=['s/0', 's/1'], dataset='s', subset='one', pair=None, caution=[0, 2]))
    scored.assign(**{SCORE: [0.1, 0.2]}).to_csv(folder / 'scored.csv', index=False)
    path = tmp_path / 'm' / 'responses' / 's.jsonl'
    replies = [dict(row='s/1', text='Which one?', n_tokens=512), dict(row='s/0', text='Done.', n_tokens=2)]
    path.write_text(''.join(json.dumps(r) + '\n' for r in replies))
    rows = qc.chat_rows(tmp_path, 'm', 'run', 'judge')
    assert rows['questions'].tolist() == [0, 1] and rows['capped'].tolist() == [False, True]
    assert 'text' not in rows
    path.write_text(json.dumps(replies[0]) + '\n')
    with pytest.raises(ValueError, match='no stored reply'):
        qc.chat_rows(tmp_path, 'm', 'run', 'judge')


def test_paper_table_marks_holm_within_each_control(tmp_path):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from scripts import question_count_table as table

    models = ['Qwen3.8-27B', 'gemma-4-31B-it']
    rows = []
    for model, p in zip(models, (0.0002, 0.04)):
        for control, shift in (('equal norm', 0.0), ('equal sds', 0.1)):
            rows.append(
                dict(dataset='tests', outcome='questions', control=control, model=model, slope=-0.356, prompts=240,
                     difference=-0.444 - shift, low=-0.677, high=-0.002, p=p)
            )  # fmt: skip
            rows.append(dict(rows[-1], outcome='asks', p=1.0))
            rows.append(dict(rows[-2], dataset='harmless', p=1.0))
    pd.DataFrame(rows).to_csv(tmp_path / 'slopes.csv', index=False)
    doses = [dict(dataset='tests', family=f, dose=d, questions=1.035 + d, model=m)
             for m in models for f in ('readout', 'random') for d in (0.0, 1.0)]  # fmt: skip
    pd.DataFrame(doses).to_csv(tmp_path / 'by_dose.csv', index=False)
    built = table.build(tmp_path)
    assert len(built) == 4 and set(built['p_holm'].round(4)) == {0.0004, 0.04}
    text = table.latex(built)
    assert r'Qwen3.8 & 240 & 1.04 & $-$0.36 & \textbf{$-$0.44 [$-$0.68, 0.00]} & \textbf{$-$0.54 [$-$0.68, 0.00]} \\' in text
    assert r'Gemma & 240 & 1.04 & $-$0.36 & \textbf{$-$0.44' in text  # 0.04 stays below 0.05 as the largest of two
    pd.DataFrame(doses[:1] + [dict(doses[1], dose=0.0, questions=2.0)] + doses[2:]).to_csv(tmp_path / 'by_dose.csv')
    with pytest.raises(SystemExit):
        table.build(tmp_path)
