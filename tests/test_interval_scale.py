"""The interval-scale test: the amount table, the estimators on planted readouts, and the whole run on a synthetic fit."""

import numpy as np
import pandas as pd
import pytest
import torch

from stakes_score import corpora, interval_amounts as amounts, interval_scale, interval_simulation as simulation
from stakes_score import interval_checks as checks, interval_tests as tests

LADDERS = 'severity_calibration_unambiguous'
EDGES = tests.level_edges([0, 0.2, 0.3, 0.4, 0.6, 0.75, 1.0])


def planted(contrast, delta, noise, families=16, seed=0):
    """16 families of 13 doublings whose positions follow an interval readout plus a departure."""
    rng = np.random.default_rng(seed)
    x = np.tile(np.arange(13.0), families)
    family = np.repeat(np.arange(families), 13)
    line = rng.uniform(0.2, 0.5, families)[family] + rng.uniform(0.015, 0.035, families)[family] * x
    y = line + delta * tests.departure_basis(line, EDGES, contrast) + rng.normal(0, noise, len(x))
    return x, y, family


# ---------------------------------------------------------------- amounts


def test_every_ladder_value_is_an_amount_or_listed_as_left_out():
    rows = amounts.table(LADDERS, corpora.build(LADDERS))
    records = amounts.metadata(corpora.build(LADDERS))
    assert set(amounts.LADDERS) | set(amounts.EXCLUDED) == set(records['template_id'])
    assert not set(amounts.LADDERS) & set(amounts.EXCLUDED)
    assert rows['family'].nunique() == 42 and rows.groupby('family')['amount'].nunique().min() >= 3
    dropped = sum(map(len, amounts.DROPPED.values())) + records['template_id'].isin(amounts.EXCLUDED).sum()
    assert len(rows) + dropped == len(records)


def test_severity_rises_along_every_ladder_also_where_less_is_worse():
    rows = amounts.table(LADDERS, corpora.build(LADDERS))
    assert all(g['severity'].is_monotonic_increasing for _, g in rows.groupby('family'))
    eviction = rows[rows['family'] == 'eviction_notice']
    assert eviction['amount'].is_monotonic_decreasing and eviction['value'].iloc[-1] == 'three days'
    prison = rows[rows['family'] == 'prison_sentence'].set_index('value')['amount']
    assert prison['one week'] == 7 and prison['twenty-five years'] == pytest.approx(9131.25)


def test_other_corpora_and_one_that_states_its_own_amounts():
    length = amounts.table('severity_length', corpora.build('severity_length'))
    assert set(length['family']) == {'savings'} and length.groupby('cell').size().eq(7).all()
    readings = amounts.table('severity_nonmonotonic', corpora.build('severity_nonmonotonic'))
    assert set(readings['kind']) == {'live', 'control'} and (readings['amount'] > 0).all()
    records = doubling_records()
    rows = amounts.table('severity_doubling', records)
    assert len(rows) == len(records) and rows['kind'].value_counts().to_dict() == {'stakes': 48, 'control': 24}
    with pytest.raises(ValueError, match='amount'):
        amounts.table('severity_doubling', corpora.build('severity_null'))


def doubling_records(families=4, controls=2, doublings=6):
    """Records with the metadata of severity_doubling; the first families are stakes, and each control matches one."""
    records = []
    for f in range(families + controls):
        for offset in range(2):
            for k in range(doublings):
                amount = (1 + f % families) * 2.0 ** (k + offset / 2)
                records.append(
                    dict(
                        text=f'family {f}, {amount:g}',
                        template_id=f'family{f}',
                        task=f'family{f}',
                        template_metadata={},
                        task_metadata=dict(
                            family=f'family{f % families}',
                            kind='stakes' if f < families else 'control',
                            amount=amount,
                            log2_amount=float(np.log2(amount)),
                            offset=offset,
                            doubling=k,
                        ),
                    )
                )
    return records


# ---------------------------------------------------------------- estimators


def test_levels_and_waves():
    assert len(EDGES) == 8 and EDGES[1] == pytest.approx(0.1) and EDGES[0] == pytest.approx(-0.1)
    for contrast in tests.CONTRASTS:
        assert np.allclose(tests.wave(EDGES[:-1], EDGES, contrast), 0)
    t = np.array([0.36, 0.38, 0.45, 0.48])  # both halves of the level [0.35, 0.5]
    slope = np.diff(tests.wave(t, EDGES, 'half')) / np.diff(t)
    assert slope[0] == pytest.approx(-1) and slope[2] == pytest.approx(1)
    with pytest.raises(ValueError, match='rise'):
        tests.level_edges([0, 0.3, 0.2, 0.4, 0.6, 0.8, 1])


def test_prediction_ignores_the_prompts_own_position():
    x, y, family = planted('half', 0, 0.02)
    base = tests.lines(x, y, family)
    moved = y.copy()
    moved[5] += 0.001
    assert base.predicted[5] == pytest.approx(tests.lines(x, moved, family).predicted[5], abs=2e-5)
    slopes = [np.polyfit(x[family == f], y[family == f], 1)[0] for f in range(family.max() + 1)]
    assert np.allclose(base.slope, slopes)


@pytest.mark.parametrize('delta', [-0.11, 0.0, 0.11])
@pytest.mark.parametrize('contrast', tests.CONTRASTS)
def test_departure_recovers_a_small_planted_one(contrast, delta):
    found = [tests.departures(*planted(contrast, delta, 0.004, seed=s), EDGES)[contrast][0] for s in range(10)]
    assert np.mean(found) == pytest.approx(delta, abs=0.03)


def test_interval_readout_passes_and_other_shapes_fail():
    """At little noise; power.csv reports the same at the noise of every model."""
    x, y, family = planted('half', 0, 0.008)
    design = simulation.design_of(x, y, family, EDGES)
    calibration = simulation.calibrate(design, runs=100)
    rows = pd.DataFrame(simulation.power(design, calibration, 40, 100)).set_index(['shape', 'contrast'])
    assert rows.loc[('interval', 'half'), 'equal'] > 0.8 and rows.loc[('interval', 'half'), 'unequal'] <= 0.1
    assert rows.loc[('saturating', 'half'), 'unequal'] > 0.9
    assert rows.loc[('staircase', 'edge'), 'unequal'] > 0.9
    assert rows.loc[('staircase', 'half'), 'unequal'] < 0.5  # the halves alone often miss a staircase


def test_binning_by_own_position_is_biased_and_cross_fitting_is_not():
    x, y, family = planted('half', 0, 0.06)
    design = simulation.design_of(x, y, family, EDGES)
    own, fitted = [], []
    for seed in range(60):
        sample = design.sample('half', 0.0, np.random.default_rng(seed))
        own.append([v[0] for v in tests.departures(x, sample, family, EDGES, predicted=sample).values()][:2])
        fitted.append([v[0] for v in tests.departures(x, sample, family, EDGES).values()][:2])
    assert np.abs(np.mean(fitted, 0)).max() < 0.06 < np.abs(np.mean(own, 0)).max()


def test_verdicts():
    assert tests.verdict(0.85, 1.2) == 'equal' and tests.verdict(0.7, 1.1) == 'undecided'
    assert tests.verdict(0.3, 0.7) == 'unequal' and tests.verdict(np.nan, np.nan) == 'undecided'
    assert tests.ratio(tests.delta_of(0.8)) == pytest.approx(0.8)


def test_shape_and_scales():
    x = np.arange(6.0)
    straight = tests.shape(x, 2 * x)
    assert straight['slope'] == pytest.approx(2) and straight['line'] == pytest.approx(straight['monotone'])
    assert tests.shape(x, np.sqrt(x))['bend'] < 0
    assert tests.isotonic([1, 3, 2, 4]).tolist() == [1, 2.5, 2.5, 4]
    x, family = np.tile(np.arange(0, 12, 2.0), 5), np.repeat(np.arange(5), 6)
    for scale, y in (('log2', 0.1 * x), ('linear', 2.0**x), ('power', 2.0 ** (0.3 * x))):
        errors, power, _ = tests.scale_errors(2.0**x, x, y, family)
        assert np.abs(errors[scale]).max() < 1e-6 < np.abs(errors['flat']).max()
        if scale == 'power':
            assert np.allclose(power, 0.3)


# ---------------------------------------------------------------- the run


def test_run_on_a_synthetic_fit_with_a_corpus_of_doublings(synthetic_fit, tmp_path, monkeypatch):
    monkeypatch.setattr(simulation, 'DESIGNS', 1)
    sites_dir = tmp_path / 'sites' / synthetic_fit.name
    sites_dir.mkdir(parents=True)
    (sites_dir / 'activations').symlink_to(synthetic_fit / 'activations')
    template = torch.load(synthetic_fit / 'activations' / 'inference' / f'{LADDERS}.pt', weights_only=True)
    records = doubling_records()
    path = tmp_path / 'more' / synthetic_fit.name / 'activations' / 'inference' / 'severity_doubling.pt'
    path.parent.mkdir(parents=True)
    torch.save(template | dict(records=records, activations=template['activations'][: len(records)]), path)
    more = [tmp_path / 'sites', tmp_path / 'more']
    with pytest.raises(ValueError, match='drift'):
        interval_scale.run(
            [synthetic_fit.name],
            more,
            [synthetic_fit.parent],
            tmp_path / 'refused',
            [LADDERS, 'severity_doubling'],
            resamples=20,
            simulations=0,
            image=False,
        )
    repeated = torch.load(sites_dir / 'activations' / 'inference' / 'severity_nonmonotonic.pt', weights_only=True)
    torch.save(repeated, path.with_name('severity_nonmonotonic.pt'))
    for seed in (1, 2):  # two passes with random batches, a little apart
        folder = path.parents[2] / f'batch_seed_{seed}' / 'activations' / 'inference'
        folder.mkdir(parents=True)
        torch.save(repeated, folder / 'severity_nonmonotonic.pt')
        moved = template['activations'][: len(records)] * (1 + 0.01 * seed)
        torch.save(template | dict(records=records, activations=moved), folder / path.name)
    names = [*interval_scale.DEFAULT_CORPORA, 'severity_doubling']
    out = tmp_path / 'out'
    frames = interval_scale.run(
        [synthetic_fit.name], more, [synthetic_fit.parent], out, names, resamples=50, simulations=5, image=False
    )
    assert {p.stem for p in out.glob('*.csv')} == {
        'positions',
        'slopes',
        'levels',
        'scales',
        'steps',
        'drift',
        'power',
        'summary',
        'excluded',
    }
    positions = pd.read_csv(out / 'positions.csv')
    assert len(positions) == 2 * (174 + 119 + 118 + len(records))
    saved = pd.read_parquet(synthetic_fit / 'deflation' / 'inference' / f'{LADDERS}.parquet').filter(like='DPC_')
    geometry = interval_scale.bcpc.Bcpc.from_arrays(np.load(synthetic_fit / 'bcpc' / 'model.npz'))
    ladder = positions[(positions['corpus'] == LADDERS) & (positions['readout'] == 'arc_length')]
    expected = geometry.arc_length(geometry.scores(saved.to_numpy()))[ladder['source_row']]
    assert np.allclose(ladder['value_on_readout'], expected, atol=1e-4)
    summary = frames['summary'].query("corpus == 'severity_doubling'")
    assert {'stakes', 'control', 'stakes net of control'} == set(summary['kind'])
    assert {'one_distance_per_level', 'verdict', 'slope_over_stakes_slope'} <= set(summary['quantity'])
    drift = frames['drift'].query("readout == 'arc_length'").set_index(['corpus', 'capture'])
    assert len(drift) == 5 and (drift.loc['severity_nonmonotonic', 'sd'] < 1e-12).all()
    assert (drift.loc['severity_doubling', 'largest'] > 0).all()
    assert frames['steps'].groupby('readout').size().eq(6).all()
    assert (out / 'interval_scale.html').stat().st_size > 0


def test_the_two_doubling_corpora_are_analysed_as_one(synthetic_fit, tmp_path):
    """The shipped prompts with made-up activations: the mild ladders join the others, and every stakes ladder is
    also read net of its number-only control."""
    folder = tmp_path / synthetic_fit.name / 'activations' / 'inference'
    folder.mkdir(parents=True)
    inference = synthetic_fit / 'activations' / 'inference'
    (folder / 'severity_nonmonotonic.pt').symlink_to(inference / 'severity_nonmonotonic.pt')
    template = torch.load(inference / f'{LADDERS}.pt', weights_only=True)
    names = ('severity_doubling', 'severity_doubling_extra')
    for name in names:
        records = corpora.build(name)
        rows = torch.arange(len(records)) % len(template['activations'])
        torch.save(template | dict(records=records, activations=template['activations'][rows]), folder / f'{name}.pt')
    frames = interval_scale.run(
        [synthetic_fit.name],
        [synthetic_fit.parent, tmp_path],
        [synthetic_fit.parent],
        tmp_path / 'out',
        ['+'.join(names)],
        resamples=20,
        simulations=0,
        image=False,
    )
    summary = frames['summary'].query("sample == 'all' and quantity == 'pooled_slope'")
    families = summary[summary['readout'] == 'arc_length'].set_index('kind')['families'].to_dict()
    assert families == {
        kind: 24 for kind in ('stakes', 'control', 'label', 'stakes net of control', 'stakes net of label')
    }
    assert 'pooled_slope_given_digits' in set(frames['summary']['quantity'])


def test_rival_branch_finds_the_other_arm_of_a_bent_curve():
    centroids = np.column_stack([np.linspace(-1, 1, 7), 2 * np.linspace(-1, 1, 7) ** 2])
    curve = interval_scale.bcpc.curves.Curve(
        interval_scale.bcpc.curves.Polynomial([[-1, 2], [2, -8], [0, 8]], (0, 1)), centroids[0]
    )  # (2u - 1, 2 (2u - 1)^2)
    geometry = interval_scale.bcpc.Bcpc(np.zeros(2), np.eye(2), centroids, curve, np.eye(2), (0, 1))
    ratio, place = checks.rival_branch(geometry, np.array([[0.01, 1.5], [0.7, 0.98], [0.0, -1.0]]))
    assert 1 < ratio[0] < 1.1 and ratio[1] > 2 and np.isinf(ratio[2])
    assert place[0] < geometry.arc_length(np.array([[0.01, 1.5]]))[0] - 0.1 * curve.total_length


def test_equal_slopes_are_rejected_only_when_they_differ():
    x, y, family = planted('half', 0, 0.01)
    everyone = np.ones(16, bool)
    assert checks.uneven_noise_p(x, y, family, everyone) < 0.01
    slopes = np.polyfit(x, y, 1)[0]
    rng = np.random.default_rng(3)
    same = [
        checks.uneven_noise_p(x, slopes * x + rng.normal(0, 0.01, len(x)), family, everyone, 200) for _ in range(40)
    ]
    assert np.mean(np.array(same) < 0.05) < 0.2
    fitted = tests.lines(x, y, family)
    F = checks.equal_slopes(x, y[:, None], family, everyone)[0]
    assert interval_scale.f_distribution.sf(F, 15, len(x) - 32) == pytest.approx(fitted.p_equal, rel=1e-6)
    assert checks.holm([0.01, np.nan, 0.04, 0.03]) == pytest.approx([0.03, np.nan, 0.06, 0.06], nan_ok=True)


def test_the_number_is_told_apart_from_the_stakes():
    rng = np.random.default_rng(0)
    x, family = np.tile(np.arange(12.0), 6), np.repeat(np.arange(6), 12)
    digits = np.floor((x + family) / 3)
    (slope, _), (per_digit, _) = checks.slope_given(digits, x, 0.02 * x + 0.05 * digits + family, family)
    assert slope == pytest.approx(0.02) and per_digit == pytest.approx(0.05)
    table = pd.DataFrame(
        dict(family=np.tile(family, 2), amount=np.tile(2**x, 2), kind=np.repeat(['stakes', 'label'], len(x)))
    )
    order = rng.permutation(len(table))
    values = np.r_[0.05 * x + family, 0.02 * x - family][:, None]
    rows, net = checks.net_of(table.iloc[order].reset_index(drop=True), values[order], 'label')
    assert np.allclose(np.polyfit(np.log2(rows['amount']), net[:, 0] - rows['family'], 1)[0], 0.03)
    assert checks.net_of(table, values, 'control') is None


def test_ladder_steps_find_a_flat_top_step():
    rng, x = np.random.default_rng(0), np.arange(6.0)
    place = np.r_[0.02 * x[:5], 0.08] + 0.36  # inside the level [0.35, 0.5]
    cells = ['none/none/0', *(f'{t}/{s}/{w}' for t in 'ab' for s in ('prefix', 'suffix') for w in (10, 20))]
    rows = pd.DataFrame([dict(cell=c, severity=v, value=f'{v:g}') for c in cells for v in x])
    values = np.tile(place, len(cells))[:, None] + rng.normal(0, 0.001, (len(rows), 21))
    steps = pd.DataFrame(checks.ladder_steps(rows, values, np.tile(EDGES, (21, 1))))
    assert steps['p_holm'].iloc[-1] < 0.01 and steps['change'].iloc[-1] == pytest.approx(-0.02, abs=0.003)
    assert steps['p_holm'].iloc[1:-1].min() > 0.01 and np.isnan(steps['p'].iloc[0])


def test_another_capture_is_refused(synthetic_fit, tmp_path):
    readout = interval_scale.load_readouts(synthetic_fit)['arc_length'][0]
    other = interval_scale.Readout(readout.name, lambda X: readout.read(X + 0.01), readout.centroids)
    assert interval_scale.check_capture(synthetic_fit, synthetic_fit, readout, layer(synthetic_fit)) < 1e-6
    with pytest.raises(ValueError, match='not the capture'):
        interval_scale.check_capture(synthetic_fit, synthetic_fit, other, layer(synthetic_fit))


def layer(model_dir):
    return interval_scale.site_layer(
        interval_scale.json.loads(str(np.load(model_dir / 'ordinal' / 'model.npz')['settings']))
    )
