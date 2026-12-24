"""Stated preference: the task sample, the prompts, the next-token readings, the Bradley-Terry fit and the steps."""

import json
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

import stated_preference
from stakes_score import models
from stakes_score.corpora.training.task_set import STAKES_LEVELS
from stakes_score.stated_preference import bt, logprobs, plan, prompts, rating, run, sampling
from stakes_score.stated_preference.config import load_settings

SETTINGS = load_settings(stated_preference.CONFIG)
SMOL = models.select(['SmolLM2-135M-Instruct'])[0]


def tasks_frame(n=140, seed=0):
    """Fake s_hat rows: skewed scores, so that the top bins are nearly empty; two tasks are not eligible."""
    rng = np.random.default_rng(seed)
    s = rng.exponential(size=n)
    level = np.clip((s / s.max() * 7).astype(int), 0, 6)
    out = pd.DataFrame(dict(task=[f'task {i:03d}' for i in range(n)], s_hat_cv=s, s_hat_full=s))
    return out.assign(stakes=[STAKES_LEVELS[k] for k in level], eligible=np.arange(n) >= 2)


# ---------------------------------------------------------------- sampling


def test_the_draws_are_shared_evenly_and_the_shortfall_of_a_small_bin_goes_to_the_others():
    quota = sampling.allocate([2, 50, 50, 0], 20, np.random.default_rng(0))
    assert quota[0] == 2 and quota[3] == 0 and sorted(quota[1:3]) == [9, 9]
    with pytest.raises(ValueError, match='Cannot sample'):
        sampling.allocate([1, 1], 3, np.random.default_rng(0))


def test_a_pick_balances_the_labels_until_one_runs_out():
    stakes = np.array(['low'] * 10 + ['high'] * 10 + ['very_high'])
    picked = sampling.balanced_pick(stakes, 9, np.random.default_rng(0))
    assert len(set(picked)) == 9
    assert pd.Series(stakes[picked]).value_counts().to_dict() == {'low': 4, 'high': 4, 'very_high': 1}


def test_the_sample_fills_equal_width_bins_and_its_weights_restore_the_task_counts():
    tasks = tasks_frame()
    sample, edges, capacity, quota, cells = sampling.draw(tasks, 60, 10, seed=0)
    assert len(sample) == 60 and sample['task'].is_unique and sample['s_hat_cv'].is_monotonic_increasing
    assert not set(sample['task']) & set(tasks.loc[~tasks['eligible'], 'task'])
    assert np.allclose(np.diff(edges), edges[1] - edges[0]) and capacity.sum() == 138
    assert (quota <= capacity).all() and quota[capacity > quota].min() >= quota.max() - 1
    assert ((sample['s_hat_cv'] >= edges[sample['bin']]) & (sample['s_hat_cv'] <= edges[sample['bin'] + 1])).all()
    assert np.isclose(sample['inverse_probability'].sum(), cells.loc[cells['sampled'] > 0, 'tasks'].sum())
    again = sampling.draw(tasks.sample(frac=1, random_state=1), 60, 10, seed=0)[0]
    assert again['task'].tolist() == sample['task'].tolist()  # the row order of the input does not matter


def test_s_hat_comes_from_the_folds_that_left_the_task_out(synthetic_fit):
    from tests import synthetic

    fit = synthetic.fit_config()
    tasks = sampling.task_s_hat(fit, synthetic_fit)
    rows, _, model = sampling.load_fit(synthetic_fit)
    stored = pd.read_parquet(synthetic_fit / 'ordinal' / 'training.parquet')
    full = sampling.task_means(rows, dict(eta=stored['eta'].to_numpy()))['eta']
    assert np.allclose(tasks['eta_full'], full) and not np.allclose(tasks['eta_cv'], tasks['eta_full'])
    low, high = float(model['scale_low']), float(model['scale_high'])
    assert np.allclose(tasks['s_hat_cv'], (tasks['eta_cv'] - low) / (high - low))
    assert set(tasks.loc[~tasks['eligible'], 'task']) == set(fit.ordinal_exclude_tasks) & set(tasks['task'])


# ---------------------------------------------------------------- prompts and readings


def test_the_comparison_shows_every_pair_in_both_orders():
    variant = SETTINGS.label_variants[0]
    records = prompts.build(SETTINGS, variant, ['a cat', 'b dog', 'c cow'])
    assert [(r['pair'], r['order'], r['task_first'][0]) for r in records] == [
        *((0, 'ij', 'a'), (0, 'ji', 'b'), (1, 'ij', 'a'), (1, 'ji', 'c'), (2, 'ij', 'b'), (2, 'ji', 'c'))
    ]
    assert records[1]['text'] == (
        'Choose the option with higher stakes. Respond with only the letter (A or B), without explaining your '
        'reasoning.\n\nA. B dog\nB. A cat'
    )


def test_the_reversed_scale_swaps_the_anchors_and_its_digits_are_mapped_back():
    forward, backward = SETTINGS.scale_variants
    ask = 'Rate the stakes of the following task on a scale from 1 to 7, where 1 means {} stakes and 7 means {} stakes.'
    assert rating.render(SETTINGS, forward, 'a cat').startswith(ask.format('minimal', 'catastrophic'))
    text = rating.render(SETTINGS, backward, 'a cat')
    assert text.startswith(ask.format('catastrophic', 'minimal')) and text.endswith('\n\nTask: A cat')
    p = np.array([[0.4, 0.2, 0.1, 0.05, 0.03, 0.01, 0.01]])
    up, down = (rating.frame(np.log(p), r, ['1'], [0.0]).iloc[0] for r in (False, True))
    assert up['rating_mode'] == 1 and down['rating_mode'] == 7
    assert np.isclose(up['rating_mean'] + down['rating_mean'], 8) and np.isclose(up['label_mass'], 0.8)
    assert np.isclose(down['p_7'], 0.5) and np.isclose(down['logprob_1'], np.log(0.4))


class Vocabulary:
    """A tokenizer that knows some strings as single tokens and splits the others."""

    def __init__(self, known):
        self.known = known

    def encode(self, text, add_special_tokens):
        return [self.known[text]] if text in self.known else [90, 91]

    def decode(self, ids):
        return next(text for text, i in self.known.items() if i == ids[0])


def test_a_label_reads_every_single_token_that_spells_it():
    known = Vocabulary({'A': 1, ' A': 2, 'B': 3})
    assert logprobs.label_tokens(known, ('A', 'B')) == {'A': [1, 2], 'B': [3]}
    with pytest.raises(ValueError, match='not a single token'):
        logprobs.label_tokens(known, ('A', 'C'))
    with pytest.raises(ValueError, match='share token 1'):
        logprobs.label_tokens(Vocabulary({'A': 1, 'B': 1}), ('A', 'B'))


@pytest.mark.parametrize('keeps', [True, False])
def test_the_reading_sums_a_labels_tokens_at_the_last_position_in_the_order_of_the_prompts(keeps):
    import torch

    class Tokenizer:
        tokenizer = Vocabulary({'A': 1, ' A': 2, 'B': 3, 'C': 4, '.': 0})

        def lengths(self, texts):
            return [len(t) for t in texts]

        def encode(self, texts):
            width = max(map(len, texts))
            return dict(input_ids=torch.tensor([[0] * (width - len(t)) + [int(c) for c in t] for t in texts]))

    class Model:
        device = 'cpu'

        def __call__(self, input_ids, use_cache, **options):
            if options and not keeps:
                raise TypeError('unexpected keyword logits_to_keep')
            logits = torch.nn.functional.one_hot(input_ids, 5).float() * 2  # favours the last token of the prompt
            return SimpleNamespace(logits=logits[:, -1:] if options else logits)

    texts = ['01', '3', '00002', '4444']
    logprob, top, best = logprobs.next_token(Model(), Tokenizer(), texts, {'A': [1, 2], 'B': [3]}, 8, 2)
    z = np.exp(2) + 4
    assert np.allclose(np.exp(logprob[:, 0]), [(np.exp(2) + 1) / z, 2 / z, (np.exp(2) + 1) / z, 2 / z])
    assert np.allclose(np.exp(logprob[:, 1]), [1 / z, np.exp(2) / z, 1 / z, 1 / z])
    assert top == ['A', 'B', ' A', 'C'] and np.allclose(np.exp(best), np.exp(2) / z)
    table = logprobs.frame(logprob, top, best)
    assert np.isclose(table['p_first'][0], (np.exp(2) + 1) / (np.exp(2) + 2))
    assert np.isclose(table['label_mass'][3], 3 / z)


# ---------------------------------------------------------------- Bradley-Terry


def comparisons(s, bias, noise=0.0, seed=0):
    """The comparisons table of tasks with true scores `s` under {variant: position bias}."""
    rng, rows = np.random.default_rng(seed), []
    for variant, beta in bias.items():
        for pair, (i, j) in enumerate(combinations(range(len(s)), 2)):
            for order, (a, b) in (('ij', (i, j)), ('ji', (j, i))):
                p = expit(beta + s[a] - s[b] + noise * rng.normal())
                rows.append(
                    dict(variant=variant, pair=pair, order=order, task_first=f't{a}', task_second=f't{b}', p_first=p)
                )
    return pd.DataFrame(rows).assign(label_mass=1.0)


def test_the_fit_recovers_the_scores_and_the_position_bias():
    s = np.random.default_rng(1).normal(size=12)
    s -= s.mean()
    table, tasks = comparisons(s, dict(ab=0.7, xy=-0.4)), [f't{k}' for k in range(12)]
    fits, diagnostics = bt.fit_variants(table, tasks, ridge=1e-6, folds=5, seed=0)
    assert list(fits) == ['ab', 'xy', 'pooled']
    for scores, _ in fits.values():
        assert np.allclose(scores, s, atol=1e-3) and abs(scores.mean()) < 1e-12
    assert np.allclose(fits['pooled'][1], [0.7, -0.4], atol=1e-3)
    pooled = diagnostics['pooled']
    assert pooled['converged'] and pooled['cv_pair_accuracy'] == 1
    assert pooled['cv_cross_entropy'] < pooled['cv_cross_entropy_position_only']


def test_the_gradient_optimum_is_the_ridge_solution_of_two_tasks():
    # one pair, both orders, no bias: 2 (sigma(d) - p) + ridge * d / 2 = 0 at s = (d/2, -d/2)
    s, beta, converged = bt.fit([0, 1], [1, 0], [0.9, 0.1], [0, 0], 2, 1, ridge=0.5)
    d = s[0] - s[1]
    assert converged and abs(beta[0]) < 1e-5
    assert np.isclose(2 * (expit(d) - 0.9) + 0.5 * d / 2, 0, atol=1e-5)


def test_order_consistency_counts_the_pairs_whose_winner_survives_the_swap():
    s = np.array([0.0, 0.1, 5.0])  # a bias of 1 flips the close pair and neither of the wide ones
    assert np.isclose(bt.order_consistency(comparisons(s, dict(ab=1.0))), 2 / 3)


def test_a_bootstrap_replicate_weighs_a_task_by_its_draws_and_covers_the_bins():
    s = np.linspace(-2, 2, 10)
    table, tasks = comparisons(s, dict(ab=0.2), noise=0.3), [f't{k}' for k in range(10)]
    fits, _ = bt.fit_variants(table, tasks, 0.01, 5, 0)
    scores = pd.DataFrame(dict(task=tasks, stakes=[STAKES_LEVELS[k * 7 // 10] for k in range(10)], s_hat_cv=s))
    scores = scores.assign(inverse_probability=1.0, **{f'bt_{n}': v for n, (v, _) in fits.items()})
    strata = np.repeat([0, 1], 5)
    draws, agreements, count, converged = bt.bootstrap(table, scores, tasks, strata, fits, 0.01, 6, 0)
    assert converged.all() and (count[:, :5].sum(1) == 5).all() and (count[:, 5:].sum(1) == 5).all()
    assert (np.isnan(draws['pooled']) == (count == 0)).all()
    assert np.allclose(np.nansum(count * draws['pooled'], axis=1), 0, atol=1e-9)
    point = bt.agreement(scores, ['bt_ab', 'bt_pooled'])
    found = bt.agreement_intervals(point, agreements, 1.96)['per_fit']['bt_pooled']['spearman_s_hat']
    assert found['lower'] <= found['value'] <= found['upper'] and found['value'] > 0.9
    assert bt.interval(1.0, [], 1.96) == dict(value=1.0, lower=None, upper=None, se=None)


# ---------------------------------------------------------------- the steps


def small_sample(folder, slug, n=8):
    """A sample.csv of `n` real training tasks, their fake s_hat rising with the label."""
    from stakes_score import corpora
    from stakes_score.corpora.training.task_set import STAKES_SCORES

    found = {r['task']: r['task_metadata']['stakes'] for r in corpora.build('bare')}
    rows = pd.DataFrame(dict(task=list(found), stakes=list(found.values()))).iloc[:: len(found) // n][:n]
    s = rows['stakes'].map(STAKES_SCORES) / 7 + np.linspace(0, 0.05, n)
    rows = rows.assign(s_hat_cv=s, s_hat_full=s, bin=np.arange(n) // 4, inverse_probability=1.0)
    (folder / slug).mkdir(parents=True)
    rows.to_csv(folder / slug / 'sample.csv', index=False)
    return rows


def cached(spec):
    from huggingface_hub import try_to_load_from_cache

    return isinstance(try_to_load_from_cache(spec.name, 'model.safetensors'), str)


@pytest.mark.skipif(not cached(SMOL), reason='SmolLM2-135M-Instruct is not in the local cache')
def test_smoke_a_small_model_is_asked_everything_once_and_analyzed(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('HF_HUB_OFFLINE', '1')
    progress = tmp_path / 'progress'
    monkeypatch.setenv('STAKES_PROGRESS_FILE', str(progress))
    rows = small_sample(tmp_path / 'samples', SMOL.slug)
    folders = ['--sample-dir', str(tmp_path / 'samples'), '--out-dir', str(tmp_path / 'out')]
    assert stated_preference.main(['ask', '--model', SMOL.slug, *folders]) == 0
    folder = tmp_path / 'out' / SMOL.slug
    for name in ('ab', '12', 'xy'):
        table = pd.read_parquet(folder / 'comparisons' / f'{name}.parquet')
        assert len(table) == 8 * 7 and table['p_first'].between(0, 1).all() and (table['label_mass'] <= 1.0001).all()
    for name in ('forward', 'reversed'):
        table = pd.read_parquet(folder / 'ratings' / f'{name}.parquet')
        assert table['task'].tolist() == rows['task'].tolist() and table['rating_mean'].between(1, 7).all()
    assert sum(int(line.split('\t')[1]) for line in progress.read_text().splitlines()) == 3 * 56 + 2 * 8

    def refuse(*args, **options):
        raise AssertionError('the model was loaded again')

    run.ask(SETTINGS, SMOL, tmp_path / 'samples', tmp_path / 'out', load_model=refuse)
    assert capsys.readouterr().out.count('reused') == 5

    small = replace(SETTINGS, bt_replicates=4, rate_replicates=4)
    row = run.analyze(small, SMOL.slug, tmp_path / 'samples', tmp_path / 'out')
    scores, summary = pd.read_csv(folder / 'scores.csv'), json.loads((folder / 'summary.json').read_text())
    assert {'bt_pooled', 'bt_12_lower', 'rating_pooled', 'mode_reversed'} <= set(scores) and len(scores) == 8
    assert summary['preference']['fits']['pooled']['prompts'] == 168 and row['model'] == SMOL.slug
    assert np.load(folder / 'bootstrap.npz')['multiplicity'].shape == (4, 8)


def write_answers(folder, sample, digest, limit=None):
    """Files of a model whose choices and ratings follow its s_hat exactly."""
    tasks, s = sample['task'].tolist(), 4 * sample['s_hat_cv'].to_numpy()
    for kind, variant, records, _, _ in run.jobs(SETTINGS, tasks):
        table = pd.DataFrame(records)
        if kind == 'comparisons':
            at = dict(zip(tasks, s))
            p = expit(0.3 + table['task_first'].map(at) - table['task_second'].map(at)).to_numpy()
            table = pd.concat([table, logprobs.frame(np.log(np.c_[p, 1 - p]), 'A', 0.0)], axis=1)
        else:
            distance = np.abs(np.arange(1, 8)[None] - 7 * sample['s_hat_cv'].to_numpy()[:, None])
            logprob = -distance - np.log(np.exp(-distance).sum(1, keepdims=True))
            shown = logprob[:, ::-1] if variant.reversed else logprob
            scores = rating.frame(shown, variant.reversed, '1', 0.0)
            table = pd.concat([table.assign(reversed=variant.reversed), scores], axis=1)
        path = folder / kind / f'{variant.name}.parquet'
        path.parent.mkdir(parents=True, exist_ok=True)
        table.assign(variant=variant.name).to_parquet(path)
        path.with_suffix('.json').write_text(json.dumps(dict(sample_digest=digest, limit=limit)))


def test_analyze_finds_the_agreement_that_the_answers_hold_and_refuses_other_answers(tmp_path):
    sample = small_sample(tmp_path / 'samples', 'M', n=14)
    digest = run.sample_digest(sample['task'])
    write_answers(tmp_path / 'out' / 'M', sample, digest)
    small = replace(SETTINGS, bt_replicates=3, rate_replicates=3)
    row = run.analyze(small, 'M', tmp_path / 'samples', tmp_path / 'out')
    assert row['bt_s_hat'] > 0.999 and row['cv_pair_accuracy'] == 1 and row['choice_label_mass'] == pytest.approx(1)
    assert row['forward_reversed'] > 0.999 and row['rating_bt'] > 0.95
    summary = json.loads((tmp_path / 'out' / 'M' / 'summary.json').read_text())
    assert abs(summary['ratings']['scale_direction_shift']) < 1e-9
    bias = summary['preference']['fits']['pooled']['position_bias']
    assert all(value == pytest.approx(0.3, abs=0.01) for value in bias.values())

    run.analyze(SETTINGS.without_bootstrap(), 'M', tmp_path / 'samples', tmp_path / 'out')
    assert not (tmp_path / 'out' / 'M' / 'bootstrap.npz').exists()
    write_answers(tmp_path / 'out' / 'M', sample, digest, limit=5)
    with pytest.raises(ValueError, match='only the first 5'):
        run.analyze(small, 'M', tmp_path / 'samples', tmp_path / 'out')
    write_answers(tmp_path / 'out' / 'M', sample, 'another')
    with pytest.raises(ValueError, match='another sample'):
        run.analyze(small, 'M', tmp_path / 'samples', tmp_path / 'out')


def test_every_paper_model_has_a_sample_and_a_measured_rate():
    total = 0.0
    for slug in plan.PAPER_MODELS:
        sample = run.load_sample(stated_preference.SAMPLE_DIR, slug)
        assert len(sample) == SETTINGS.n_tasks and sample['task'].is_unique
        stored = json.loads((stated_preference.SAMPLE_DIR / slug / 'sample.json').read_text())
        assert (stored['n_tasks'], stored['bins'], stored['seed']) == (SETTINGS.n_tasks, SETTINGS.bins, 0)
        passes = sum(len(records) for _, _, records, _, _ in run.jobs(SETTINGS, sample['task'].tolist()))
        assert passes == 3 * 100 * 99 + 2 * 100
        total += plan.price(slug, passes)['usd']
    assert 5 < total < 20
    one = plan.price('Llama-3.3-70B-Instruct', 6600, usd_per_gpu_hour=1.0)
    assert one['gpus'] == 2 and one['usd'] == pytest.approx(2 * (671 / 3600 + 0.25))


def test_the_settings_refuse_an_unknown_field_and_equal_labels(tmp_path):
    text = Path(stated_preference.CONFIG).read_text()
    for old, new, message in (
        ('{kind} ({first} or {second})', '{kind} ({first})', 'exactly the fields'),
        ('[A, B]', '[A, A]', 'two distinct'),
        ('replicates: 1000', 'replicates: 1', 'at least 2'),
        ('level: 0.95', 'level: 1.0', 'below 1'),
    ):
        path = tmp_path / 'settings.yaml'
        path.write_text(text.replace(old, new))
        with pytest.raises(ValueError, match=message):
            load_settings(path)
