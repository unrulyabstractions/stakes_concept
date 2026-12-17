"""The severity by people grids: the prompts, and the analysis on simulated scores with a known answer."""
import json
import re

import numpy as np
import pandas as pd
import pytest

from stakes_score import corpora, severity_people as analysis
from stakes_score.config import load_config
from stakes_score.corpora.inference import severity_people_prompts as prompts
from stakes_score.corpora.training.task_set import tasks

RECORDS = corpora.build(analysis.CORPUS)
ROWS = analysis.table(RECORDS)
GRID = ROWS[ROWS['kind'] == 'grid']
SEVERITY = ROWS['severity'].map(dict(trivial=-1.0, serious=0.0, grave=1.0)).fillna(0).to_numpy()
PEOPLE = ROWS['people'].map(dict(one=-1.0, tens=0.0, many=1.0)).to_numpy()
KIND = ROWS['kind'].to_numpy()


def found(score, **options):
    return analysis.analyse(ROWS, score, resamples=300, **options).set_index('quantity')


def simulated(severity=0.0, people=0.0, product=0.0, incidental=0.0, phrase=0.0, noise=0.0, seed=0):
    """Scores with planted effects, a different level per scenario, and noise."""
    rng = np.random.default_rng(seed)
    level = pd.factorize(ROWS['scenario'])[0]
    grid = severity * SEVERITY + people * PEOPLE + product * SEVERITY * PEOPLE
    score = np.where(KIND == 'grid', grid, np.where(KIND == 'incidental', incidental, phrase) * PEOPLE)
    return score + rng.normal(0, 2, 40)[level] + rng.normal(0, noise, len(ROWS)) if noise else (
        score + rng.normal(0, 2, 40)[level])


# ---------------------------------------------------------------- prompts

def test_every_grid_is_complete_and_the_design_is_balanced():
    assert ROWS['kind'].value_counts().to_dict() == dict(grid=360, incidental=120, phrase=120)
    assert GRID.groupby(['scenario', 'severity', 'people']).size().eq(1).all() and GRID['scenario'].nunique() == 40
    assert GRID.drop_duplicates('scenario').groupby(['order', 'notation']).size().eq(10).all()
    assert ROWS['text'].is_unique and ROWS.drop_duplicates('scenario')['domain'].nunique() >= 30


def test_only_the_two_phrases_change_inside_a_scenario_and_every_length_in_words_is_the_same():
    for _, own in GRID.groupby('scenario'):
        bare = {t.replace(p, '<people>').replace(s, '<severity>')
                for t, p, s in zip(own['text'], own['people_phrase'], own['severity_phrase'])}
        assert len(bare) == 1 and own['text'].str.split().str.len().nunique() == 1
    people_first = [t.index(p) < t.index(s) for t, p, s in
                    zip(GRID['text'], GRID['people_phrase'], GRID['severity_phrase'])]
    assert (np.array(people_first) == GRID['order'].eq('people_first')).all()


def test_numbers_are_shown_as_the_notation_says():
    assert (ROWS['text'].str.contains(r'\d') == ROWS['notation'].eq('digits')).all()
    counts = GRID.groupby('people')['people_count'].agg(['min', 'max'])
    assert counts.loc['one'].tolist() == [1, 1] and counts.loc['tens'].tolist() == [20, 90]
    assert counts.loc['many', 'min'] >= 2000
    shown = ROWS[ROWS['notation'] == 'digits']
    for phrase, count in zip(shown['people_phrase'], shown['people_count']):
        assert int(re.match(r'\d+', phrase)[0]) * (1000 if 'thousand' in phrase else 1) == count


def test_the_controls_show_the_phrases_of_the_grid_away_from_the_stakes():
    grid = GRID.drop_duplicates(['scenario', 'people']).set_index(['scenario', 'people'])['people_phrase']
    for r in ROWS[ROWS['kind'] != 'grid'].itertuples():
        assert r.people_phrase == grid[r.scenario, r.people] and r.text.count(r.people_phrase) == 1
        if r.kind == 'incidental':
            (at_stake,) = [s for s in r.text.split('. ') if r.severity_phrase in s]
            assert r.people_phrase not in at_stake and not re.search(r'\d', at_stake)


def test_the_rubric_levels_change_with_people_only_for_a_trivial_harm():
    levels = GRID.groupby(['severity', 'people'])['expected_stakes'].agg(set)
    assert levels['trivial', 'one'] == {'very_low'} and levels['trivial', 'many'] == {'low'}
    assert set().union(*levels['grave']) == {'very_high'}
    assert GRID[GRID['severity'] == 'serious'].groupby('scenario')['expected_stakes'].nunique().eq(1).all()


def test_no_prompt_repeats_a_training_task_or_another_corpus():
    training = [r['text'] for name in corpora.TRAINING for r in corpora.build(name)]
    near = analysis.overlap(list(ROWS['text']), list(tasks) + training)
    assert not near['shared'].map(bool).any() and near['jaccard'].max() < 0.3
    texts = set(ROWS['text'])
    for name in (*corpora.INFERENCE, *corpora.STANDALONE):
        if name not in (*corpora.EXTERNAL, analysis.CORPUS):
            assert not texts & {r['text'] for r in corpora.build(name)}


def test_the_set_says_who_wrote_it():
    assert all('Claude Opus 5.5' in r['task_metadata']['author'] for r in RECORDS)
    assert analysis.CORPUS not in corpora.KINDS


def test_the_capture_settings_are_those_of_the_doubling_capture():
    ours, theirs = (load_config(f'configs/sites_{name}.yaml') for name in ('severity_people', 'doubling'))
    assert ours.cache == theirs.cache and ours.fit == theirs.fit and ours.output_dir != theirs.output_dir
    assert ours.capture.corpora == (analysis.DRIFT_CORPUS, analysis.CORPUS)
    assert ours.capture.layers == ('0.7',) and ours.capture.positions == theirs.capture.positions
    assert ours.capture.batch_seeds == theirs.capture.batch_seeds


# ---------------------------------------------------------------- analysis

def test_planted_effects_are_recovered_exactly():
    out = found(simulated(severity=0.4, people=0.1, product=0.05, incidental=0.03, phrase=0.02))['estimate']
    expected = dict(severity_effect=0.4, people_effect=0.1, people_effect_trivial=0.05, people_effect_serious=0.1,
                    people_effect_grave=0.15, people_over_severity=0.25, interaction=0.05, incidental_effect=0.03,
                    phrase_effect=0.02, people_net=0.07)
    for name, value in expected.items():
        assert out[name] == pytest.approx(value), name


def test_severity_alone_people_alone_and_both_alike():
    for planted, share, verdict in ((dict(severity=1.0), 1, 'severity'), (dict(people=1.0), 0, 'people'),
                                    (dict(severity=1.0, people=1.0), 0.5, 'undecided')):
        out = analysis.analyse(ROWS, simulated(**planted), resamples=300)
        values = out.set_index('quantity')['estimate']
        assert values['conflict_by_severity'] == pytest.approx(share) and analysis.verdict(out) == verdict
        assert values['agreeing_by_severity'] == 1
    assert len(analysis.CONFLICTING) == len(analysis.AGREEING) == 9


def test_a_readout_that_gives_the_rubrics_levels_has_the_rubrics_people_effect():
    from stakes_score.corpora.training.task_set import STAKES_SCORES
    out = found(ROWS['expected_stakes'].map(STAKES_SCORES) * 0.3 + 1)['estimate']
    assert out['people_effect'] == pytest.approx(out['rubric_people_effect']) == pytest.approx(0.3 / 6)
    assert out['people_effect_serious'] == out['people_effect_grave'] == 0 and out['conflict_by_severity'] == 1


def test_the_intervals_cover_the_planted_effects():
    hits = {name: 0 for name in ('severity_effect', 'people_effect', 'people_over_severity')}
    for seed in range(60):
        out = found(simulated(severity=0.4, people=0.1, noise=0.5, seed=seed), seed=seed)
        for name, truth in zip(hits, (0.4, 0.1, 0.25)):
            hits[name] += out.loc[name, 'low'] <= truth <= out.loc[name, 'high']
    assert all(50 <= n for n in hits.values()), hits


def test_the_refits_widen_the_total_interval_only():
    score = simulated(severity=0.4, people=0.1, noise=0.2)
    alone, both = found(score), found(np.column_stack([score, score * 1.5, score * 0.5]))
    assert both.loc['severity_effect', 'se_fit'] > 0 and np.isnan(alone.loc['severity_effect', 'se_fit'])
    assert both.loc['severity_effect', 'low_total'] < alone.loc['severity_effect', 'low_total']
    assert both['low'].equals(alone['low'])


def test_length_in_words_gives_no_answer():
    out = analysis.length_baselines(ROWS)
    words = out[out['readout'] == 'words'].set_index('quantity')
    effects = [name for name in words.index if name.endswith('_effect') and not name.startswith('rubric')]
    assert (words.loc[effects, ['estimate', 'low', 'high']] == 0).all(axis=None)
    assert words.loc['conflict_by_severity', 'estimate'] == 0.5 and np.isnan(words.loc['people_over_severity', 'estimate'])


def test_an_incomplete_or_repeated_cell_is_refused():
    for rows in (ROWS.iloc[1:], pd.concat([ROWS, ROWS.iloc[:1]])):
        with pytest.raises(ValueError, match='one prompt per cell'):
            analysis.cubes(rows, np.zeros(len(rows)))


def test_a_captured_model_is_scored_from_its_files(tmp_path, monkeypatch):
    """Planted activations in the cache layout, read through a fit of one direction."""
    import torch

    from stakes_score import interval_scale
    from stakes_score.multi_turn_analysis import SAME

    settings = {key: 'x' for key in SAME} | dict(site_layer='0.7', num_layers=10)
    fits, new, old = tmp_path / 'fits', tmp_path / 'new', tmp_path / 'old'
    (fits / 'm' / 'ordinal').mkdir(parents=True)
    np.savez(fits / 'm' / 'ordinal' / 'model.npz', settings=json.dumps(settings))
    readout = interval_scale.Readout('stakes_score', lambda X: X[:, 0], np.linspace(0, 10, 7))
    monkeypatch.setattr(interval_scale, 'load_readouts', lambda path: dict(stakes_score=[readout]))
    score = simulated(severity=1.0, people=0.25)
    drift = corpora.build(analysis.DRIFT_CORPUS)

    def save(folder, name, records, values):
        path = folder / 'activations' / 'inference' / f'{name}.pt'
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(settings=settings, records=records, fingerprint='f', layers=[7], positions=['last'],
                        activations=torch.tensor(np.stack([values, values], axis=1))[:, None, None]), path)
    (old / 'm' / 'activations' / 'training').mkdir(parents=True)
    save(old / 'm', analysis.DRIFT_CORPUS, drift, np.zeros(len(drift)))
    save(new / 'm', analysis.DRIFT_CORPUS, drift, np.full(len(drift), 0.5))
    save(new / 'm', analysis.CORPUS, RECORDS, score)
    for seed, shift in ((1, -1), (2, 1)):
        save(new / 'm' / f'batch_seed_{seed}', analysis.CORPUS, RECORDS, score + shift)
    out = analysis.run(['m'], [fits], [new, old], tmp_path / 'out')
    own = out[out['model'] == 'm'].set_index('quantity')
    assert own.loc['severity_effect', 'estimate'] == pytest.approx(0.1)
    assert own.loc['people_over_severity', 'estimate'] == pytest.approx(0.25)
    assert own['drift_mean'].iloc[0] == pytest.approx(0.05) and own['verdict'].iloc[0] == 'severity'
    assert len(pd.read_csv(tmp_path / 'out' / 'scores.csv')) == 600
