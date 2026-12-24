"""The steering tables and figures read the cells along the stakes direction from one root and the rest from the base."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from for_paper import steering_runs as runs  # noqa: E402
from for_paper.rebuild.steering_tables import make  # noqa: E402

SIZE = 0.2


@pytest.fixture
def study(tmp_path, monkeypatch):
    """Both roots with invented results: write(shorts) analyses those models."""
    steered, base = tmp_path / 'steered', tmp_path / 'base'
    monkeypatch.setattr(runs, 'STEERED', steered)
    monkeypatch.setattr(runs, 'BASE', base)
    for folder in (steered / 'pushes', steered / 'ask', base / 'pushes', base / 'pilot'):
        folder.mkdir(parents=True)

    def write(shorts, low=0.01, p=0.001):
        slugs = [make.MODELS[s] for s in shorts]
        columns = dict(prompts=230, slope=0.1, difference=0.1, low=low, high=0.2, direction='readout', dataset='tests')
        rows = [dict(columns, model=m, control=c) for m in slugs for c in make.CONTROLS]
        pd.DataFrame(rows).assign(primary=True).to_csv(steered / 'tests.csv', index=False)
        asked = pd.DataFrame(rows).assign(outcome='expected', prompts=240)
        asked.to_csv(steered / 'ask' / 'tests.csv', index=False)
        claims = pd.DataFrame(dict(model=slugs, readout_beats_both=low > 0, p=p, p_holm=0.01))
        claims.to_csv(steered / 'claims.csv', index=False)
        for m in slugs:
            (base / 'pilot' / f'{m}.json').write_text(json.dumps(dict(size=SIZE)))
            push = dict(size=SIZE, score_change=1.0, measured_score_change=1.0)
            pd.DataFrame([dict(push, direction='readout', sds=3.0)]).to_csv(
                steered / 'pushes' / f'{m}__test.csv', index=False
            )
            stored = [
                dict(push, direction=d, sds=v) for d, v in (('readout', 3.5), ('random_0', 2), ('matched_0', 3.5))
            ]
            pd.DataFrame(stored).to_csv(base / 'pushes' / f'{m}__test.csv', index=False)

    return write


def test_only_the_stakes_directions_come_from_the_steered_root():
    for cell in ('readout_+0.2', 'readout_-0.1', 'mean_difference_+0.2'):
        assert runs.cell_root(cell) == runs.STEERED, cell
    for cell in ('unsteered', 'random_0_+0.2', 'matched_1_-0.05'):
        assert runs.cell_root(cell) == runs.BASE, cell


def test_the_protocol_prints_the_control_at_the_length_it_was_run_at(study):
    study(['Olmo'])
    assert 'Olmo & 0.2 & 3.0 & 3.5 & 1.00 & 1.00 & 512' in make.protocol(make.analysed(partial=True))


def test_controls_of_different_lengths_are_refused(study):
    study(['Olmo'])
    path = runs.BASE / 'pushes' / f"{make.MODELS['Olmo']}__test.csv"
    table = pd.read_csv(path)
    extra = pd.DataFrame([dict(direction='matched_1', size=SIZE, sds=4.0)])
    pd.concat([table, extra]).to_csv(path, index=False)
    with pytest.raises(ValueError, match='no common length'):
        runs.control_sds(make.MODELS['Olmo'], SIZE)


def test_a_missing_model_is_an_error_unless_partial(study, capsys):
    study(['Olmo', 'Qwen4'])
    with pytest.raises(ValueError, match='other models'):
        make.analysed(partial=False)
    assert list(make.analysed(partial=True)) == ['Olmo', 'Qwen4']
    assert 'not for the paper' in capsys.readouterr().err
    study(list(make.MODELS))
    assert make.analysed(partial=False) == make.MODELS


def test_the_caption_notes_follow_the_values(study):
    study(['Olmo'])
    text = make.primary(make.analysed(partial=True))
    assert 'shown as 0.000' not in text and 'smallest value' not in text
    study(['Olmo'], low=0.0002, p=2 / 10001)
    text = make.primary(make.analysed(partial=True))
    assert 'shown as 0.000 lies just above zero' in text and 'value of 0.0002 is the smallest value' in text
    study(['Olmo'], low=-0.0002)
    with pytest.raises(ValueError, match='caption is wrong'):
        make.primary(make.analysed(partial=True))


def test_the_probe_is_left_out_only_when_asked(study):
    study(['Olmo'])
    models = make.analysed(partial=True)
    with pytest.raises(FileNotFoundError):
        make.secondary(models)
    text = make.secondary(models, with_probe=False)
    assert 'robe' not in text and 'Olmo & 0.10 & 0.10 [0.01, 0.20] & 0.10 [0.01, 0.20]' in text


def test_rescaling_divides_only_the_equal_sd_slopes():
    from for_paper.rebuild.steering_tables.control_length import rescaled

    table = pd.DataFrame(dict(readout=[1.0], random_0=[0.5], matched_0=[0.6]))
    assert rescaled(table, 1.2).iloc[0].round(12).to_dict() == dict(readout=1.0, random_0=0.5, matched_0=0.5)
