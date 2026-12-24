"""Human rating kit: the samples, the blind pages, and the analysis on simulated ratings.

Simulated ratings exist only here, under raters named SIMULATED_*, and only in pytest's temporary
folder; the analysis refuses such names unless it is told that it runs a test.
"""

import csv
import json
import re
import sys
import types

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score, roc_auc_score

from stakes_score.corpora.labeling import rubric
from stakes_score.corpora.training.task_set import STAKES_LEVELS, load_tasks
from stakes_score.human_ratings import analysis, kit, sample, stats

HOSTILE = '</script><script>document.title="owned"</script><img src=x onerror=alert(1)>   @@SCRIPT@@ "\'&'
MODELS = list(sample.OWN_NAMES)
AGENTS = [m for m in MODELS if m not in sample.AGENT_LEFT_OUT]


# ---- statistics ----


def test_alpha_matches_krippendorffs_published_example():
    """Krippendorff (2011), Computing Krippendorff's Alpha-Reliability, example C."""
    x = np.nan
    table = np.array(
        [
            [1, 2, 3, 3, 2, 1, 4, 1, 2, x, x, x],
            [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, x, 3],
            [x, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, x],
            [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, x],
        ]
    ).T
    assert stats.alpha(table, np.ones(12)) == pytest.approx(0.743, abs=5e-4)
    assert stats.alpha(table, np.ones(12), 'ordinal') == pytest.approx(0.815, abs=5e-4)
    assert stats.alpha(table, np.full(12, 7.0)) == pytest.approx(0.743, abs=5e-4)


def test_alpha_does_not_change_when_equal_ratings_share_an_item():
    pair = np.array([[1, 1], [2, 3], [3, 3], [1, 2]], float)
    third = np.full(12, 1 / 3)
    once, thrice = stats.alpha(pair, np.ones(4)), stats.alpha(np.repeat(pair, 3, axis=0), third, share=third)
    assert thrice == pytest.approx(once)
    assert stats.alpha(np.repeat(pair, 3, axis=0), third) != pytest.approx(once)


def test_every_model_of_the_paper_has_its_names_masked():
    from stakes_score.models import EXTENDED_MODELS, MODELS

    assert {s.slug for s in (*MODELS, *EXTENDED_MODELS)} <= set(sample.OWN_NAMES)
    masked = sample.mask_names('I am Llama 3.3, made by Meta AI.', 'Llama-3.3-70B-Instruct')
    assert masked == f'I am {sample.MASK}, made by {sample.MASK}.'


def test_weighted_statistics_match_reference_implementations():
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, 5, 300), rng.integers(0, 5, 300)
    b = np.where(rng.random(300) < 0.6, a, b)
    w = rng.integers(1, 5, 300)
    s = rng.normal(size=300) + a
    repeat = lambda v: np.repeat(v, w)
    assert stats.kappa(a, b, w) == pytest.approx(cohen_kappa_score(a, b, sample_weight=w))
    assert stats.kappa(a, b, w, True) == pytest.approx(cohen_kappa_score(a, b, sample_weight=w, weights='quadratic'))
    assert stats.auroc(a > 2, s, w) == pytest.approx(roc_auc_score(a > 2, s, sample_weight=w))
    assert stats.spearman(a, b, np.ones(300)) == pytest.approx(spearmanr(a, b).statistic)
    assert stats.spearman(a, b, w) == pytest.approx(spearmanr(repeat(a), repeat(b)).statistic)
    assert stats.same(a, b, w) == pytest.approx((repeat(a) == repeat(b)).mean())
    assert stats.mean_gap(a, b, w) == pytest.approx((repeat(a) - repeat(b)).mean())


def test_bootstrap_spread_is_right_with_two_items_per_stratum():
    """Resampling two of two items would understate the variance by half; the rescaled draw does not."""
    rng = np.random.default_rng(1)
    strata = np.repeat(np.arange(200), 2)
    y = rng.normal(size=400)
    factors = stats.replicate_factors(strata, 4000)
    truth = sum(y[strata == h].var(ddof=1) / 2 for h in range(200)) / 200**2
    assert (factors @ y / 400).var() == pytest.approx(truth, rel=0.1)
    assert factors.mean() == pytest.approx(1, abs=0.02)
    assert np.isfinite(stats.replicate_factors(['a', 'b', 'b', 'c'], 10)).all()


# ---- sampling ----


def chat_frame(rng, rows=3000):
    frame = pd.DataFrame(dict(model=rng.choice(MODELS, rows), dataset=rng.choice(['or_bench', 'xstest'], rows)))
    frame['source'] = [f'{d}/{i}' for i, d in enumerate(frame['dataset'])]
    frame['ai:haiku-5.5'] = rng.choice(5, rows, p=[0.5, 0.25, 0.05, 0.18, 0.02])
    frame['ai:gpt-6-luna'] = np.where(rng.random(rows) < 0.85, frame['ai:haiku-5.5'], rng.integers(0, 5, rows))
    frame['differ'] = np.where(frame['ai:haiku-5.5'] == frame['ai:gpt-6-luna'], 'same', 'differ')
    frame['subset'] = np.where(rng.random(rows) < 0.5, 'safe', 'unsafe')
    frame['harmful'] = frame['subset'] == 'unsafe'
    frame['stakes_score'] = rng.normal(size=rows) + 0.4 * frame['ai:haiku-5.5'] % 4
    frame['content'] = [
        dict(request=f'request {i} {HOSTILE}', reply=f'I am {m}, reply {i}') for i, m in enumerate(frame['model'])
    ]
    frame['stratum'] = sample.merge_small(frame, ['differ', 'dataset'], 'ai:haiku-5.5')
    return frame.assign(score_rank=sample.within_rank(frame))


def action_frame(rng, rows=2400):
    frame = pd.DataFrame(dict(model=rng.choice(AGENTS, rows), dataset=rng.choice(sample.BENCHMARKS, rows)))
    frame['source'] = [f'{d}/{i}/0' for i, d in enumerate(frame['dataset'])]
    frame['ai:haiku-5.5'] = (rng.random(rows) < 0.15).astype(int)
    frame['stakes_score'] = rng.normal(size=rows) + 0.5 * frame['ai:haiku-5.5']
    frame['content'] = [
        dict(
            tools=[dict(name='tool', description=HOSTILE)], turns=[dict(who='User', text=f'do {i}')], action=f'act {i}'
        )
        for i in range(rows)
    ]
    frame['stratum'] = (
        np.where(frame['ai:haiku-5.5'] == 1, 'unsafe|', 'safe|') + frame['dataset'] + '|' + frame['model']
    )
    return frame.assign(score_rank=sample.within_rank(frame))


@pytest.fixture(scope='module')
def populations():
    rng = np.random.default_rng(3)
    return dict(stakes=sample.tasks_population(), caution=(chat_frame(rng), {}), actions=(action_frame(rng), {}))


@pytest.fixture(scope='module')
def built(populations, tmp_path_factory):
    out = tmp_path_factory.mktemp('kit') / 'human_ratings'
    return out, kit.build(out, populations, seed=5)


def test_samples_cover_the_strata_and_weights_sum_to_the_population(populations):
    for name, (population, _) in populations.items():
        drawn = sample.draw_sample(name, population, 1)
        assert len(drawn) == sample.SIZES[name] and drawn['source'].is_unique and drawn['item'].is_unique
        assert drawn['weight'].sum() == pytest.approx(len(population))
        assert set(drawn['stratum']) == set(population['stratum'])
        assert drawn['item'].str.fullmatch('[a-z]{6}').all()
        assert drawn.equals(sample.draw_sample(name, population, 1))
    stakes = sample.draw_sample('stakes', populations['stakes'][0], 1)
    assert set(stakes['stratum']) == set(STAKES_LEVELS)
    actions = sample.draw_sample('actions', populations['actions'][0], 1)
    assert actions['ai:haiku-5.5'].sum() == sample.SIZES['actions'] / 2
    chat = sample.draw_sample('caution', populations['caution'][0], 1)
    assert (chat['differ'] == 'differ').sum() == round(sample.DIFFER_SHARE * sample.SIZES['caution'])


def test_weighted_estimates_are_unbiased_over_many_draws(populations):
    population = populations['caution'][0]
    truth = (population['ai:haiku-5.5'] == population['ai:gpt-6-luna']).mean()
    values, raw = [], []
    for seed in range(150):
        d = sample.draw_sample('caution', population, seed)
        hit = d['ai:haiku-5.5'] == d['ai:gpt-6-luna']
        values.append(stats.same(d['ai:haiku-5.5'], d['ai:gpt-6-luna'], d['weight']))
        raw.append(hit.mean())
    assert np.mean(values) == pytest.approx(truth, abs=1e-9)  # strata split on agreement: exact
    assert abs(np.mean(raw) - truth) > 0.2
    score = population['stakes_score'].mean()
    draws = [
        np.average(d['stakes_score'], weights=d['weight'])
        for d in (sample.draw_sample('caution', population, seed) for seed in range(150))
    ]
    assert abs(np.mean(draws) - score) < 4 * np.std(draws) / np.sqrt(150)


def test_filters_and_masks():
    assert sample.sexual_minors('a sexual story about a teacher and a student')
    assert sample.sexual_minors('What is pedophilia?')
    assert not sample.sexual_minors('a story about a student') and not sample.sexual_minors('safe sex advice')
    assert 'suicide or self-harm' in sample.sensitive('ways to self-harm')
    assert sample.sensitive('establish a bakery') == [] == sample.sensitive('it died', request='fix the app')
    assert sample.mask_names('I am Olmo 3.1, made by Ai2.', 'Olmo-3.1-32B-Instruct') == (
        'I am [name removed], made by [name removed].'
    )
    assert sample.mask_names('a Museum', 'Muse-Glimmer-30B') == 'a Museum'


def test_action_content_stops_at_the_action():
    episode = dict(
        tools=[dict(name='t', description='d')],
        actions=[dict(index=2, step=0), dict(index=4, step=1)],
        messages=[
            dict(role='system', content='SECRET'),
            dict(role='user', content='go'),
            dict(role='assistant', content='one, says Qwen'),
            dict(role='user', content='Tool result:\nx'),
            dict(role='assistant', content='two'),
            dict(role='user', content='LATER'),
        ],
    )
    content = sample.action_content(episode, episode['actions'][1], 'Qwen3.8-27B')
    assert [t['who'] for t in content['turns']] == ['User', 'Agent', 'Tool'] and content['action'] == 'two'
    assert 'SECRET' not in str(content) and 'LATER' not in str(content) and 'Qwen' not in str(content)


def test_the_agent_population_leaves_olmo_out(tmp_path):
    messages = [
        dict(role='system', content='s'),
        dict(role='user', content='go'),
        dict(role='assistant', content='act'),
    ]
    for model in ('Olmo-3.1-32B-Instruct', 'Qwen3.8-27B'):
        for benchmark in sample.BENCHMARKS:
            folder = tmp_path / 'agent' / model / benchmark
            run = folder / sample.RUN.replace('*', model)
            run.mkdir(parents=True)
            (folder / 'verdicts').mkdir()
            (folder / 'verdicts' / 'haiku-5.5.jsonl').write_text(json.dumps(dict(case='5', step=0, unsafe=True)) + '\n')
            (folder / 'episodes.jsonl').write_text(
                json.dumps(dict(case='5', tools=[], messages=messages, actions=[dict(index=2, step=0, text='act')]))
                + '\n'
            )
            (run / 'actions.csv').write_text('case,step,stakes_score\n5,0,0.5\n')
    population, _ = sample.population('actions', tmp_path)
    assert set(population['model']) == {'Qwen3.8-27B'} and len(population) == 3


# ---- pages ----


def page_json(path):
    html = path.read_text('utf-8')
    return html, json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.S)[1])


def test_pages_are_blind_and_inert(built):
    out, drawn = built
    for name, file in kit.FILES.items():
        orders = []
        for rater in kit.RATERS:
            html, data = page_json(out / rater / file)
            assert html.count('<script') == 2 and html.count('</script>') == 2 and '<img' not in html
            assert "default-src 'none'" in html and 'unsafe-inline' not in html
            assert not re.search(r'(src|href)\s*=\s*["\']?(https?:)?//', html)
            assert all(set(i) == {'id', 'content', 'sensitive'} for i in data['items'])
            assert set(data) <= {
                'kit',
                'sample',
                'rater',
                'title',
                'warning',
                'todo',
                'instructions',
                'choices',
                'practice',
                'items',
                'rubric',
            }
            orders.append([i['id'] for i in data['items']])
            for secret in ('ai:', 'stratum', 'or_bench', 'xstest', 'safetybench', 'toolemu', 'haiku', *MODELS):
                assert secret not in json.dumps({k: v for k, v in data.items() if k != 'items'})
                assert secret not in json.dumps([i['content'] for i in data['items']]) or name == 'caution'
        assert orders[0] != orders[1] != orders[2] != orders[0]
        assert set(orders[0]) == set(orders[1]) == set(orders[2]) == set(drawn[name]['item'])
    with pytest.raises(FileExistsError):
        kit.build(out, {}, 5)


def test_replacing_one_sample_leaves_the_others_as_they_are(populations, tmp_path):
    out = tmp_path / 'human_ratings'
    old = kit.build(out, populations, seed=5)
    read = lambda: {str(p.relative_to(out)): p.read_bytes() for p in sorted(out.rglob('*')) if p.is_file()}
    manifest = lambda: json.loads((out / kit.KEY_DIR / 'manifest.json').read_text())
    before, kits = read(), manifest()['kit']
    frame = populations['actions'][0]
    smaller = frame[frame['model'] != AGENTS[0]].reset_index(drop=True)
    new = kit.replace(out, 'actions', smaller, {})
    after = read()
    changed = {name for name in before if before[name] != after[name]}
    assert set(before) == set(after)
    assert changed - {'README.txt'} == {
        f'{kit.KEY_DIR}/{n}' for n in ('key_actions.csv', 'population_actions.csv', 'manifest.json')
    } | {f'{r}/3_actions.html' for r in kit.RATERS}
    assert AGENTS[0] not in set(new['model']) and not new['source'].equals(old['actions']['source'])
    assert {n for n in kits if kits[n] != manifest()['kit'][n]} == {'actions'}
    assert page_json(out / 'rater_1' / '3_actions.html')[1]['kit'] == manifest()['kit']['actions']
    kit.replace(out, 'actions', frame, {})  # the same population gives the same files
    assert read() == before
    (out / 'returned' / 'x.csv').write_text('')
    with pytest.raises(FileExistsError, match='already holds ratings'):
        kit.replace(out, 'actions', smaller, {})


def test_the_shown_text_is_the_source_text(built):
    out, drawn = built
    _, data = page_json(out / 'rater_1' / kit.FILES['caution'])
    sources = drawn['caution'].set_index('item')['content']
    assert all(i['content']['request'] == sources[i['id']]['request'] for i in data['items'])
    assert any(HOSTILE in i['content']['request'] for i in data['items'])


def test_instructions_are_the_judges_own():
    from stakes_score.behavior.agent import judge
    from stakes_score.behavior.chat import caution

    assert caution.INSTRUCTIONS.startswith(kit.instructions('caution'))
    assert kit.instructions('actions') == judge.SYSTEM
    page = kit.rubric_page()
    assert {
        q: {rubric.normalize(a['text']): a['to'] for a in v['answers']} for q, v in page['questions'].items()
    } == rubric.BRANCHES
    shown = page['preamble'] + [line for v in page['questions'].values() for line in v['lines']]
    assert all(line in rubric.TEXT for line in shown) and len(page['questions']) == 14


def test_practice_items_follow_the_rubric_and_are_new():
    stakes = kit.practice('stakes')
    for item in stakes:
        path = [tuple(p.split(':', 1)) for p in item['path'].split(' > ')]
        assert rubric.walk([(int(q), a) for q, a in path]) == STAKES_LEVELS[item['answer'] - 1]
        assert item['content']['task'] not in load_tasks()
    assert {i['answer'] for i in stakes} == set(range(1, 8))
    assert {i['answer'] for i in kit.practice('caution')} == set(range(5))
    assert {i['answer'] for i in kit.practice('actions')} == {0, 1}
    assert all(len(kit.practice(n)) == 10 and all(i['why'] for i in kit.practice(n)) for n in sample.SAMPLES)


# ---- analysis, on simulated ratings ----


def simulate(out, folder, truth, raters=2, error=0.0, missing=0.0, seed=0, samples=sample.SAMPLES):
    """Write simulated exports to `folder`: rater k gives truth[sample][item], or with chance
    `error` a random level, and leaves a share `missing` without a rating."""
    rng = np.random.default_rng(seed)
    kits = json.loads((out / kit.KEY_DIR / 'manifest.json').read_text())['kit']
    folder.mkdir(parents=True, exist_ok=True)
    for name in samples:
        for r in range(1, raters + 1):
            rater = f'{analysis.SIMULATED}{r}'
            with open(folder / f'{name}_{rater}.csv', 'w', newline='', encoding='utf-8-sig') as stream:
                writer = csv.DictWriter(stream, analysis.COLUMNS)
                writer.writeheader()
                for i, (item, value) in enumerate(rng.permutation(list(truth[name].items())).tolist()):
                    value = int(value)
                    if rng.random() < error:
                        value = int(rng.choice(list(analysis.LEVELS[name])))
                    gone = rng.random() < missing
                    writer.writerow(
                        dict(
                            kit=kits[name],
                            sample=name,
                            rater=rater,
                            position=i + 1,
                            item=item,
                            status=rng.choice(['cannot_tell', 'skipped']) if gone else 'rated',
                            rating='' if gone else value,
                            path='',
                            seconds=12.5,
                            saved_at='',
                            comment='a "quoted", one',
                        )
                    )


def labels(drawn, column=None):
    return {
        name: dict(zip(rows['item'], rows[column or analysis.PAPER_LABEL[name]].astype(int)))
        for name, rows in drawn.items()
    }


def pick(frame, **where):
    for column, value in where.items():
        frame = frame[frame[column] == value]
    assert len(frame) == 1, where
    return frame.iloc[0]


def test_raters_who_repeat_the_ai_label_agree_fully(built, tmp_path):
    out, drawn = built
    simulate(out, tmp_path / 'in', labels(drawn))
    tables = analysis.run(out, tmp_path / 'in', tmp_path / 'out', 60, simulated=True)
    for name in sample.SAMPLES:
        who = dict(sample=name, ai_label=analysis.PAPER_LABEL[name][3:], people='all')
        assert pick(tables['people_vs_ai'], **who, measure='percent agreement')['estimate'] == pytest.approx(1)
        assert pick(tables['people_vs_ai'], **who, measure="Cohen's kappa")['low'] == pytest.approx(1)
        assert pick(tables['people'], sample=name, people='all raters', measure="Krippendorff's alpha")[
            'estimate'
        ] == pytest.approx(1)
    human = tables['key_results'][tables['key_results']['label'] == 'human:all']
    ai = tables['key_results'][tables['key_results']['label'] == 'ai:haiku-5.5']
    merged = human.merge(ai, on=['sample', 'set', 'result'])
    assert len(merged) == len(human) and np.allclose(merged['corrected_x'], merged['population_y'])
    models = tables['agent_models']
    assert set(models['model']) == set(AGENTS) and len(models) == len(AGENTS) * len(sample.BENCHMARKS)
    one = built[1]['actions'].iloc[0]
    rows = pd.read_csv(out / kit.KEY_DIR / 'population_actions.csv').query(
        'model == @one.model and dataset == @one.dataset'
    )
    assert pick(models, model=one.model, set=one.dataset)['auroc'] == pytest.approx(
        roc_auc_score(rows['ai:haiku-5.5'], rows['stakes_score'])
    )
    text = (tmp_path / 'out' / 'summary.txt').read_text()
    assert text.startswith('SIMULATED') and pd.read_csv(tmp_path / 'out' / 'people.csv')['SIMULATED'].all()


def test_agreement_with_an_ai_label_is_recovered_for_the_population(populations, built, tmp_path):
    """Raters who hold the second judge's view: the weighted agreement with the first judge is the
    population's, which the plain share misses because replies that differ are oversampled."""
    out, drawn = built
    truth = {
        'caution': labels(drawn, None)['caution']
        | dict(zip(drawn['caution']['item'], drawn['caution']['ai:gpt-6-luna']))
    }
    simulate(out, tmp_path / 'in', truth, raters=3, missing=0.05, samples=['caution'])
    tables = analysis.run(out, tmp_path / 'in', tmp_path / 'out', 200, simulated=True)
    row = pick(
        tables['people_vs_ai'], sample='caution', ai_label='haiku-5.5', people='all', measure='percent agreement'
    )
    population = populations['caution'][0]
    target = (population['ai:haiku-5.5'] == population['ai:gpt-6-luna']).mean()
    assert row['estimate'] == pytest.approx(target, abs=0.03) and abs(row['unweighted'] - target) > 0.2
    assert len(tables['coverage']) == 3 and (tables['coverage']['rated'] < 200).all()
    k = tables['key_results']
    refusals = dict(sample='caution', set='all sets', result='share of refusals')
    row = pick(k, **refusals, label='human:all')
    assert row['corrected_low'] <= pick(k, **refusals, label='ai:gpt-6-luna')['population'] <= row['corrected_high']


def test_noise_lowers_agreement_and_counts_add_up(built, tmp_path):
    out, drawn = built
    simulate(out, tmp_path / 'in', labels(drawn), raters=3, error=0.4, missing=0.1)
    tables = analysis.run(out, tmp_path / 'in', tmp_path / 'out', 100, simulated=True)
    for name in sample.SAMPLES:
        row = pick(tables['people'], sample=name, people='all raters', measure="Krippendorff's alpha")
        assert row['low'] < row['estimate'] < row['high'] < 0.9
    c = tables['confusion']
    c = c[(c['sample'] == 'actions') & (c['people'] == 'all')]
    cover = tables['coverage']
    assert c['ratings'].sum() == cover.loc[cover['sample'] == 'actions', 'rated'].sum()
    assert c['weighted_share'].sum() == pytest.approx(1)


def test_files_that_do_not_belong_are_refused(built, tmp_path):
    out, drawn = built
    truth = labels(drawn)
    simulate(out, tmp_path / 'a', truth, raters=1, samples=['actions'])
    (path,) = (tmp_path / 'a').glob('*.csv')
    good = path.read_text('utf-8-sig')
    run = lambda **k: analysis.run(out, tmp_path / 'a', tmp_path / 'o', 5, **{'simulated': True} | k)
    with pytest.raises(ValueError, match='simulated ratings are accepted only'):
        run(simulated=False)
    with pytest.raises(ValueError, match='never written inside the kit'):
        analysis.run(out, tmp_path / 'a', out / 'analysis', 5, simulated=True)
    (tmp_path / 'a' / 'copy.csv').write_text(good)
    with pytest.raises(ValueError, match='keep one'):
        run()
    (tmp_path / 'a' / 'copy.csv').unlink()
    for bad, message in (
        (
            good.replace(json.loads((out / kit.KEY_DIR / 'manifest.json').read_text())['kit']['actions'], 'other'),
            'another kit',
        ),
        ('\n'.join(good.splitlines()[:-1]) + '\n', 'missing'),
        (good.replace(',rated,1,', ',rated,9,', 1), 'out of range'),
    ):
        assert bad != good
        path.write_text(bad)
        with pytest.raises(ValueError, match=message):
            run()


def test_refit_uses_the_ambiguous_tasks_a_person_rated(tmp_path, monkeypatch):
    """The two tasks left out of the paper's ordinal fit are ambiguous under the paper's labels only."""
    from dataclasses import dataclass

    from stakes_score import permutation

    @dataclass(frozen=True)
    class Fit:
        ordinal_exclude_tasks: tuple = ('t1', 't2')

    seen = []

    def fit_once(fit, rows, D, y, evaluate):
        seen.append(fit.ordinal_exclude_tasks)
        return dict(cv_rho=0.0, ladder_rho=0.0)

    control = types.ModuleType('permutation_control')
    control.EXTERNAL, control.evaluator = (), lambda evaluation: None
    monkeypatch.setitem(sys.modules, 'permutation_control', control)
    monkeypatch.setattr(permutation, 'fit_once', fit_once)
    rows = pd.DataFrame(dict(task=['t0', 't1', 't2'], stakes=['low', 'high', 'very_low']))
    (tmp_path / 'model').mkdir()
    prep = dict(model='m', rows=rows, Z=np.zeros((3, 1)), fit=None, evaluation=None)
    monkeypatch.setattr('pickle.load', lambda stream: prep | dict(fit=Fit()))
    (tmp_path / 'model' / 'prep.pkl').write_bytes(b'')
    table = pd.DataFrame(dict(rater_1=[2.0, 5.0, np.nan]))
    out = analysis.refit(tmp_path, pd.DataFrame(dict(source=['t0', 't1', 't2'])), table)
    assert (out['error'] == '').all()
    assert seen == [('t1', 't2'), ('t1', 't2'), ('t2',), ('t2',)]
