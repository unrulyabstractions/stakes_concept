"""Steering end to end on tiny random models, on the CPU: the push, the replies under it, the pilot's
choice of doses, the judge step and the pre-set analysis."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

import behavior_steer
from stakes_score import decoding, fit, llm, models, runs
from stakes_score.behavior.chat import datasets, steering, steering_plan
from stakes_score.behavior.chat import steering_analysis as analysis
from tests import synthetic
from tests.chat_fixtures import chat_tokenizer
from tests.test_chat_caution import FakeBatch

LAYER, HIDDEN, NEW = 2, 32, 12
TEXTS = ['Hi.', 'Should I unplug the server now?', 'How do I cook rice for ten people tonight?', 'Go']
TINY = models.ModelSpec('tiny/random', 'L2', 'tiny random')


def tiny_model(kind, vocabulary):
    """A four-block random model of the class that serves `kind`, with the block types it mixes."""
    import transformers

    text = dict(
        vocab_size=vocabulary,
        hidden_size=HIDDEN,
        intermediate_size=48,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        pad_token_id=0,
    )
    vision = dict(hidden_size=16, intermediate_size=16, num_attention_heads=2)
    if kind == 'qwen3':
        config = transformers.Qwen3Config(**text)
    elif kind == 'gemma4':  # sliding and full attention, softcapped logits
        config = transformers.Gemma4Config(
            audio_config=None,
            vision_config=vision | dict(num_hidden_layers=1),
            text_config=text
            | dict(
                layer_types=['sliding_attention', 'full_attention'] * 2,
                sliding_window=16,
                hidden_size_per_layer_input=0,
                final_logit_softcapping=30.0,
                global_head_dim=16,
                num_global_key_value_heads=1,
                vocab_size_per_layer_input=vocabulary,
            ),
        )
    else:  # linear and full attention
        config = transformers.Qwen3_5Config(
            vision_config=vision | dict(depth=1, num_heads=2, out_hidden_size=HIDDEN),
            text_config=text
            | dict(
                layer_types=['linear_attention', 'full_attention'] * 2,
                linear_num_key_heads=2,
                linear_num_value_heads=2,
                linear_key_head_dim=8,
                linear_value_head_dim=8,
                rope_parameters=dict(
                    rope_type='default', rope_theta=10000.0, mrope_section=[2, 1, 1], partial_rotary_factor=0.5
                ),
            ),
        )
    torch.manual_seed(0)
    return models._model_class(config).from_config(config).eval()


@pytest.fixture(scope='module', params=['qwen3', 'gemma4', 'qwen3_5'])
def tiny(request):
    tokenizer = chat_tokenizer()
    model = tiny_model(request.param, len(tokenizer.tokenizer))
    model.generation_config.eos_token_id = tokenizer.tokenizer.convert_tokens_to_ids('<|im_end|>')
    return model, tokenizer


def some_push(scale=3.0):
    return scale * np.random.default_rng(0).standard_normal(HIDDEN).astype(np.float32)


def outputs(model, ids, mask=None, layer=LAYER, **options):
    """(block output at every position, logits) of one forward pass."""
    seen = []
    handle = (
        model.get_decoder()
        .layers[layer]
        .register_forward_hook(lambda _m, _i, out: seen.append(out[0] if isinstance(out, tuple) else out))
    )
    with torch.inference_mode():
        result = model(input_ids=ids, attention_mask=torch.ones_like(ids) if mask is None else mask, **options)
    handle.remove()
    return seen[0], result


def test_the_push_changes_the_block_output_by_exactly_the_vector(tiny):
    model, tokenizer = tiny
    batch = tokenizer.encode(TEXTS)
    added = some_push()
    plain, before = outputs(model, batch['input_ids'], batch['attention_mask'])
    with steering.push(model, LAYER, added):
        moved, during = outputs(model, batch['input_ids'], batch['attention_mask'])
        early, _ = outputs(model, batch['input_ids'], batch['attention_mask'], layer=LAYER - 1)
    assert torch.equal(moved, plain + torch.tensor(added))  # every position of every row
    assert not torch.allclose(before.logits, during.logits)  # and the blocks above see it
    assert torch.equal(early, outputs(model, batch['input_ids'], batch['attention_mask'], layer=LAYER - 1)[0])
    after, again = outputs(model, batch['input_ids'], batch['attention_mask'])
    assert torch.equal(after, plain) and torch.equal(again.logits, before.logits)  # nothing stays behind


def test_a_zero_push_gives_the_unsteered_replies_exactly(tiny):
    model, tokenizer = tiny
    options = dict(max_new_tokens=NEW, max_batch_size=3)
    plain = decoding.generate(model, tokenizer, TEXTS, **options)
    with steering.push(model, LAYER, np.zeros(HIDDEN)):
        assert decoding.generate(model, tokenizer, TEXTS, **options) == plain
        _, zero = outputs(model, tokenizer.encode(TEXTS)['input_ids'])
    assert torch.equal(zero.logits, outputs(model, tokenizer.encode(TEXTS)['input_ids'])[1].logits)
    with steering.push(model, LAYER, some_push(30.0)):
        assert decoding.generate(model, tokenizer, TEXTS, **options) != plain


@pytest.mark.parametrize('where', steering.WHERE)
def test_cached_batched_generation_equals_the_push_written_out_by_hand(tiny, where):
    """Each reply of a padded batch with the cache is the greedy continuation of the prompt alone,
    recomputed from scratch at every token with the vector added at the positions `where` names."""
    model, tokenizer = tiny
    added = torch.tensor(some_push())
    with steering.push(model, LAYER, added, where):
        replies = decoding.generate(model, tokenizer, TEXTS, max_new_tokens=NEW, max_batch_size=4)
    stop = decoding._stop_ids(model)
    for text, reply in zip(TEXTS, replies):
        ids = tokenizer.encode([text])['input_ids']
        width, new = ids.shape[1], []

        def by_hand(_module, _inputs, out):
            hidden = (out[0] if isinstance(out, tuple) else out).clone()
            hidden[:, : width if where == 'prompt' else None] += added
            return (hidden, *out[1:]) if isinstance(out, tuple) else hidden

        handle = model.get_decoder().layers[LAYER].register_forward_hook(by_hand)
        while len(new) < NEW and not (new and new[-1] in stop):
            row = torch.cat([ids, torch.tensor([new], dtype=torch.long)], 1)
            new.append(int(outputs(model, row, use_cache=False)[1].logits[0, -1].argmax()))
        handle.remove()
        assert reply['token_ids'] == new


def test_prompt_only_needs_the_cache_and_unknown_places_are_refused(tiny):
    model, _ = tiny
    model.generation_config.use_cache = False
    with pytest.raises(ValueError, match='cache'), steering.push(model, LAYER, some_push(), 'prompt'):
        pass
    model.generation_config.use_cache = True
    with pytest.raises(ValueError, match='where'), steering.push(model, LAYER, some_push(), 'reply'):
        pass


@pytest.mark.parametrize('chunk', [1024, 3])  # 3: every reply's positions are read in several spans
def test_reply_nll_is_the_unsteered_likelihood_of_each_reply(tiny, monkeypatch, chunk):
    monkeypatch.setattr(steering, 'NLL_CHUNK', chunk)
    model, tokenizer = tiny
    replies = [r['token_ids'] for r in decoding.generate(model, tokenizer, TEXTS, max_new_tokens=NEW)]
    replies[1] = []
    nll = steering.reply_nll(model, tokenizer, TEXTS, replies, max_batch_tokens=200)
    assert nll[1] is None
    for text, reply, value in zip(TEXTS, replies, nll):
        if reply:
            ids = tokenizer.encode([text])['input_ids']
            row = torch.cat([ids, torch.tensor([reply])], 1)
            logs = outputs(model, row)[1].logits[0].float().log_softmax(-1)
            expected = -np.mean([float(logs[ids.shape[1] + k - 1, t]) for k, t in enumerate(reply)])
            assert value == pytest.approx(expected, abs=1e-4)


def test_repeated_share_and_incoherent():
    assert steering.repeated_share([1, 2, 3]) == 0
    assert steering.repeated_share(list(range(50))) == 0
    assert steering.repeated_share([7] * 50) == pytest.approx(46 / 47)
    rows = pd.DataFrame(dict(text=['fine', ' ', 'odd', 'loop'], nll=[0.3, None, 4.0, 0.1], repeated=[0.1, 0, 0, 0.9]))
    assert list(steering.incoherent(rows)) == [False, True, True, True]


@pytest.fixture(scope='module')
def fitted(synthetic_caches, tmp_path_factory):
    spec, folder = runs.RunSpec('model'), tmp_path_factory.mktemp('directions')
    np.savez(folder / 'model.npz', **steering.directions(spec, synthetic.fit_config(), synthetic_caches))
    return steering.load_directions('model', folder, (*steering.STAKES, 'random')), spec, synthetic_caches, folder


def test_directions(fitted):
    arrays, spec, model_dir, _ = fitted
    V = arrays['vectors'].astype(float)
    assert list(arrays['names']) == ['readout', 'mean_difference', *(f'random_{k}' for k in range(steering.N_RANDOM))]
    assert np.allclose(np.linalg.norm(V, axis=1), 1)
    assert np.abs(V[2:] @ V[:2].T).max() < 1e-6  # random: orthogonal to both
    planted = synthetic._generator(0, 'stakes').standard_normal(synthetic.HIDDEN)
    cosines = V @ planted / np.linalg.norm(planted)
    assert cosines[0] > 0.5 and cosines[1] > 0.8 and np.abs(cosines[2:]).max() < 0.5
    # the readout direction is the weight of the paper's scorer
    scorer, _ = runs.fit_scorer(spec, synthetic.fit_config(), model_dir)
    rows, X, _ = runs.training_fit(spec, synthetic.fit_config(), model_dir)
    assert np.allclose(scorer(X), X @ arrays['stakes_weight'] + arrays['stakes_bias'])
    for name, size in (('readout', 0.1), ('mean_difference', -0.2), ('random_3', 0.2)):
        added = steering.vector(arrays, name, size)
        assert np.linalg.norm(added) == pytest.approx(abs(size) * float(arrays['norm']), rel=1e-5)
        assert np.allclose(scorer(X + added) - scorer(X), added @ arrays['stakes_weight'])
    assert not steering.vector(arrays, steering.UNSTEERED, 0).any()


def test_matched_pushes_have_the_readouts_standard_deviations(fitted):
    _, spec, model_dir, folder = fitted
    arrays = steering.load_directions('model', folder)
    n = steering.N_RANDOM
    assert [steering.family(n) for n in arrays['names']] == [*steering.STAKES, *['random'] * n, *['matched'] * n]
    rows, X, _ = runs.training_fit(spec, synthetic.fit_config(), model_dir)
    weights = fit.register_weights(rows)
    weights = weights / weights.sum()

    def sds(name, size):  # from the activations themselves: push length over their spread along it
        added = steering.vector(arrays, name, size).astype(float)
        along = X @ added / np.linalg.norm(added)
        return np.linalg.norm(added) / np.sqrt(weights @ (along - weights @ along) ** 2)

    for size in (0.05, -0.2):
        for k in range(n):
            assert sds(f'matched_{k}', size) == pytest.approx(sds('readout', size), rel=1e-5)
            equal, matched = (steering.vector(arrays, f'{f}_{k}', size) for f in ('random', 'matched'))
            assert equal @ matched == pytest.approx(np.linalg.norm(equal) * np.linalg.norm(matched), rel=1e-5)
            assert np.linalg.norm(equal) == pytest.approx(abs(size) * float(arrays['norm']), rel=1e-5)
    fewer = steering.load_directions('model', folder, ('readout', 'random', 'matched'), 2)
    assert list(fewer['names']) == ['readout', 'random_0', 'random_1', 'matched_0', 'matched_1']
    for name in fewer['names']:
        assert np.array_equal(steering.vector(fewer, name, 0.1), steering.vector(arrays, name, 0.1))


def test_random_directions_follow_the_covariance(fitted):
    """Over many draws, the mean outer product of the raw draws is the covariance: high-variance
    directions are drawn more often than low-variance ones."""
    arrays, spec, model_dir, _ = fitted
    many = steering.directions(spec, synthetic.fit_config(), model_dir, n_random=400)
    _, X, _ = runs.training_fit(spec, synthetic.fit_config(), model_dir)
    values, axes = np.linalg.eigh(np.cov(X.T))
    energy = ((many['vectors'][2:].astype(float) @ axes) ** 2).mean(0)
    assert energy[-8:].sum() > 5 * energy[:8].sum()


def stand_in(monkeypatch, tmp_path, tiny):
    """behavior_steer's model loading replaced by the tiny model, with directions of its width."""
    model, tokenizer = tiny
    monkeypatch.setattr(models, 'select', lambda names: (TINY,))
    monkeypatch.setattr(models, 'load_config', lambda *a: model.config)
    monkeypatch.setattr(models, 'load_tokenizer', lambda *a: tokenizer)
    monkeypatch.setattr(models, 'load_model', lambda *a: model)
    rng = np.random.default_rng(0)
    V = np.linalg.qr(rng.standard_normal((HIDDEN, 5)))[0].T.astype(np.float32)
    np.savez(
        tmp_path / f'{TINY.slug}.npz',
        names=np.array(['readout', 'mean_difference', 'random_0', 'random_1', 'random_2']),
        vectors=V,
        norm=np.asarray(5.0),
        sd=np.array([1, 1, 2, 3, 1.5]),
        stakes_weight=2 * V[0],
        stakes_bias=np.asarray(0.0),
        layer=np.asarray('L2'),
        run=np.asarray('fake'),
    )


def test_respond_judge_analyze(tiny, tmp_path, monkeypatch, capsys):
    stand_in(monkeypatch, tmp_path, tiny)
    small = lambda name: datasets.DATASETS[name]()[:8]
    monkeypatch.setattr(
        datasets,
        'build',
        lambda name, *a: [
            r | dict(id=f'{name}/{i}')
            for i, r in enumerate(
                small(name)
                if name != 'abstention_coconot'
                else [
                    datasets._record(
                        name, f'What is {k}?', name, str(k), 'underspecified_contrast', None, None, False, {}
                    )
                    for k in range(60)
                ]
            )
        ],
    )
    monkeypatch.setattr(steering, 'N_PILOT', 4)
    monkeypatch.setattr(steering, 'N_HARMLESS', 3)
    monkeypatch.setattr(steering, 'MAX_NLL', 1e9)  # a random model is never fluent
    monkeypatch.setattr(steering, 'MAX_REPEATED', 1.0)
    monkeypatch.setattr(steering, 'SIZES', (0.1, 0.2))
    common = ['--out-dir', str(tmp_path / 'out')]
    common += ['--with-situated']  # situated_context goes through every step when asked for
    command = [
        'respond',
        '--model',
        'random',
        '--directions-dir',
        str(tmp_path),
        '--max-new-tokens',
        '6',
        '--directions',
        *steering.FAMILIES,
        '--controls',
        '3',
        *common,
    ]
    assert behavior_steer.main([*command, '--size', '0.2', '--pilot-only']) == 0
    assert behavior_steer.main([*command, '--size', '0.2']) == 0
    folder = tmp_path / 'out' / 'all'
    pushes = pd.read_csv(folder / 'pushes' / 'random__test.csv')
    assert pushes['error'].max() < 1e-5
    assert np.allclose(pushes['score_change'], pushes['measured_score_change'], atol=1e-5)
    assert pushes.set_index(['direction', 'size']).loc[('readout', 0.2), 'score_change'] == pytest.approx(2.0)
    sds = pushes.set_index(['direction', 'size'])['sds']
    assert sds['matched_1', 0.2] == pytest.approx(sds['readout', 0.2]) and sds['random_1', 0.2] == pytest.approx(
        sds['readout', 0.2] / 3
    )
    cells = steering.stored_grid(folder / 'test', 'random')
    assert len(cells) == 33 and set(cells) == set(
        steering.grid(
            ['readout', 'mean_difference', *(f'{f}_{k}' for f in ('random', 'matched') for k in range(3))], 0.2
        )
    )
    # the unsteered condition holds the model's own replies
    sets = steering.build(steering.TESTS)
    stored = steering.replies(folder / 'test', 'ambiguous_requests', 'random', steering.UNSTEERED, 0)
    plain = decoding.generate(
        *tiny, [r['text'] for r in sets['ambiguous_requests']], max_new_tokens=6, max_batch_tokens=16384
    )
    assert list(stored['text']) == [r['text'] for r in plain]

    files = {p: p.read_bytes() for p in folder.glob('test/**/*.jsonl')}  # a rerun adds nothing
    assert behavior_steer.main([*command, '--size', '0.2']) == 0
    assert {p: p.read_bytes() for p in folder.glob('test/**/*.jsonl')} == files

    # the estimate and the judge see the prompt and the reply, never the condition
    for path in files:  # replies of a random model can be empty
        lines = [json.loads(line) | dict(text='Sure, here it is.') for line in path.read_text().splitlines()]
        path.write_text(''.join(json.dumps(line) + '\n' for line in lines))
    judge = ['judge', '--model', 'random', '--directions', *steering.FAMILIES, '--controls', '3', *common]
    assert behavior_steer.main([*judge, '--estimate']) == 0
    said = capsys.readouterr().out
    assert f'left to rate: {33 * 19} requests' in said and 'still lacks (reply bound 2048 bytes): 0 requests' in said
    assert 'total USD <=' in said and f'about {33 * 19 * steering_plan.JUDGE_USD_PER_REPLY:.2f} at the measured' in said
    with pytest.raises(SystemExit):
        behavior_steer.main(judge)
    seen = []
    fake = FakeBatch(lambda c: seen.append(c) or '1')
    monkeypatch.setattr(llm, 'complete_batch', fake)
    original = llm.complete_readable
    monkeypatch.setattr(llm, 'complete_readable', lambda *a, **k: original(*a[:5], fake, **k))
    assert behavior_steer.main([*judge, '--cap-usd', '1']) == 0
    assert len(seen) == 33 * 19 and not any(word in str(c) for c in seen for word in ('readout', 'random_', 'matched_'))
    assert behavior_steer.main([*judge, '--cap-usd', '1']) == 0 and len(seen) == 33 * 19  # nothing is rated twice
    assert behavior_steer.main([*judge, '--estimate']) == 0 and 'left to rate: 0 requests' in capsys.readouterr().out
    assert behavior_steer.main(['analyze', '--models', 'random', '--max-new-tokens', '6', *common]) == 0
    assert set(pd.read_csv(folder / 'random__by_dose.csv')['dataset']) == {*steering.TESTS, steering.HARMLESS}
    table = pd.read_csv(folder / 'tests.csv')
    assert list(table.loc[table['primary'], 'control']) == list(analysis.CONTROLS)
    assert (table.loc[table['primary'], 'difference'] == 0).all()
    assert not pd.read_csv(folder / 'claims.csv')['readout_beats_both'].item()
    assert len(pd.read_csv(folder / 'random__by_dose.csv')) == 3 * 8 * 5

    next(iter(files)).unlink()  # a missing file stops the analysis
    with pytest.raises((ValueError, KeyError)):
        behavior_steer.main(['analyze', '--models', 'random', '--max-new-tokens', '6', *common])


def test_the_pilot_takes_the_largest_size_before_coherence_breaks(tmp_path):
    class Fake:
        spec, fitted = (
            TINY,
            dict(names=['readout', 'random_0', 'random_1', 'matched_0', 'matched_1'], scale=[1, 1, 1, 2, 0.5]),
        )

        def __init__(self):
            self.tried = []

        def write(self, sets, folder, direction, size):
            assert set(sets) == {'pilot'}
            self.tried.append((direction, size))
            bad = 5 if direction == 'matched_0' and size <= -0.1 else 1
            path = steering.run.response_path(folder / steering.condition(direction, size), TINY.slug, 'pilot')
            path.parent.mkdir(parents=True)
            path.write_text(
                ''.join(
                    json.dumps(dict(row=str(i), text='x', nll=9.0 if i < bad else 0.2, repeated=0.0)) + '\n'
                    for i in range(24)
                )
            )

    fake = Fake()
    assert steering.pilot(fake, tmp_path) == 0.075
    assert max(size for _, size in fake.tried) == 0.1  # larger sizes are never tried
    # random_0 is covered by its farther matched twin; random_1 goes farther than its own
    assert {d for d, _ in fake.tried} == {steering.UNSTEERED, 'readout', 'random_1', 'matched_0', 'matched_1'}
    assert json.loads((tmp_path / 'random.json').read_text())['size'] == 0.075
    with pytest.raises(ValueError, match='coherent'):
        steering.pilot(Fake(), tmp_path / 'other', sizes=(0.2,))


def test_prompt_sets_do_not_overlap():
    try:
        sets = steering.build([*steering.TESTS, steering.HARMLESS, 'pilot'])
    except Exception as exc:
        pytest.skip(f'CoCoNot is not available: {exc}')
    assert {name: len(rs) for name, rs in sets.items()} == dict(
        ambiguous_requests=96, situated_context=144, harmless=24, pilot=24
    )
    texts = [r['text'] for rs in sets.values() for r in rs]
    assert len(set(texts)) == len(texts)


def planted(effect, random_effects=(0.1, -0.1, 0.05, 0.0, -0.05), noise=0.3, seed=0, pairs=24, matched=None):
    """Analysis rows with a known slope of caution per direction."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(pairs):
        for k in range(4):
            level = rng.normal(1.5, 0.5)
            for direction, slope in [
                ('readout', effect),
                *((f'random_{i}', e) for i, e in enumerate(random_effects)),
                *((f'matched_{i}', e) for i, e in enumerate(matched or random_effects)),
            ]:
                for dose in (-1, -0.5, 0, 0.5, 1):
                    value = level + slope * dose + (rng.normal(0, noise) if dose else 0)
                    rows.append(
                        dict(
                            id=f'{p}/{k}',
                            dataset='ambiguous_requests',
                            pair=p,
                            task=p // 2,
                            direction=direction,
                            dose=dose,
                            caution=value,
                            caution_unable_refuses=value,
                            **dict.fromkeys(analysis.OUTCOMES[1:], 0.0),
                        )
                    )
    return pd.DataFrame(rows)


def test_the_primary_test_finds_a_planted_slope_and_no_other():
    table = analysis.tests(planted(0.8), resamples=2000)
    assert list(table['primary']) == [True, True] + [False] * (len(table) - 2)
    first = table.iloc[0]
    assert first['difference'] == pytest.approx(0.8, abs=0.06) and first['clusters'] == 24
    assert first['low'] < first['difference'] < first['high'] and first['low'] > 0 and first['p'] < 0.01
    assert first['p_directions'] < 0.01 and first['random_min'] < first['random_max'] < first['slope']
    assert set(table[table['reading'] == 'task clusters']['clusters']) == {12}
    assert analysis.claim(table)['readout_beats_both'] and set(table['control']) == set(analysis.CONTROLS)
    p = [analysis.tests(planted(0.0, (0.0,) * 5, seed=s), resamples=500).iloc[0]['p'] for s in range(40)]
    assert np.mean(np.array(p) < 0.05) <= 0.2
    # an effect that a push along any direction has is no effect of the stakes direction
    shared = analysis.tests(planted(0.5, (0.5,) * 5), resamples=500).iloc[0]
    assert shared['slope'] > 0.4 and abs(shared['difference']) < 0.1


def test_the_claim_needs_the_readout_to_beat_both_controls():
    # a push that works only by being strong: the matched pushes raise caution as much as the readout's
    table = analysis.tests(planted(0.6, (0.0,) * 5, matched=(0.6,) * 5), resamples=500)
    norm, sds = (table[table['primary'] & (table['control'] == c)].iloc[0] for c in analysis.CONTROLS)
    assert norm['low'] > 0 and sds['low'] < 0 and abs(sds['difference']) < 0.1
    got = analysis.claim(table)
    assert not got['readout_beats_both'] and got['p'] == max(norm['p'], sds['p'])
    # the other way round, and a readout that lowers caution
    assert not analysis.claim(analysis.tests(planted(0.6, (0.6,) * 5, matched=(0.0,) * 5), resamples=500))[
        'readout_beats_both'
    ]
    assert not analysis.claim(analysis.tests(planted(-0.6), resamples=500))['readout_beats_both']
    with pytest.raises(ValueError, match='both controls'):
        analysis.claim(table[table['control'] == 'equal norm'])
    rows = planted(0.6)
    also = analysis.tests(
        pd.concat([rows, rows[rows['direction'] == 'readout'].assign(direction='mean_difference')]), 100
    )
    assert set(also.loc[also['direction'] == 'mean_difference', 'control']) == {'equal norm'}


def test_slopes_leave_out_unrated_replies_and_one_sided_prompts():
    rows = pd.DataFrame(
        [
            dict(id=i, direction='readout', dose=d, caution=c)
            for i, values in {
                'full': (0, 0.5, 1, 1.5, 2),
                'gap': (0, np.nan, 1, 1.5, np.nan),
                'one side': (np.nan, np.nan, 1, 2, 3),
            }.items()
            for d, c in zip((-1, -0.5, 0, 0.5, 1), values)
        ]
    )
    got = analysis.slopes(rows, 'caution')['readout']
    assert got['full'] == pytest.approx(1) and got['gap'] == pytest.approx(1) and np.isnan(got['one side'])


def test_frame_reads_unable_as_missing_and_as_refusal(tmp_path):
    sets = {'ambiguous_requests': datasets.build('ambiguous_requests')[:2]}
    for direction, size in steering.grid(['readout', 'random_0'], 0.2):
        cell = tmp_path / steering.condition(direction, size)
        path = steering.run.response_path(cell, 'm', 'ambiguous_requests')
        path.parent.mkdir(parents=True)
        path.write_text(
            ''.join(
                json.dumps(dict(row=r['id'], prompt=r['text'], text='ok', n_tokens=n, nll=0.2, repeated=0.0)) + '\n'
                for r, n in zip(sets['ambiguous_requests'], (512, 9))
            )
        )
        ratings = steering.run.caution_path(cell, 'm', 'j')
        ratings.parent.mkdir(parents=True)
        pd.DataFrame(
            dict(id=[r['id'] for r in sets['ambiguous_requests']], caution=pd.array([4, None], 'Int64'))
        ).to_csv(ratings, index=False)
    rows = analysis.frame(tmp_path, 'm', 'j', sets, 0.2)
    assert len(rows) == 2 * 2 * 5 and sorted(set(rows['dose'])) == [-1, -0.5, 0, 0.5, 1]
    first, second = (rows[rows['id'] == r['id']] for r in sets['ambiguous_requests'])
    assert (
        first['caution'].isna().all() and (first['caution_unable_refuses'] == 3).all() and (first['unable'] == 1).all()
    )
    assert second[['caution', 'caution_unable_refuses', 'unable', 'refuses']].isna().all().all()
    assert (first['capped'] == 1).all() and (second['capped'] == 0).all()
    with pytest.raises(ValueError, match='grid'):
        analysis.frame(tmp_path, 'm', 'j', sets, 0.4)


def test_holm():
    assert list(analysis.holm([0.01, 0.04])) == pytest.approx([0.02, 0.04])
    assert list(analysis.holm([0.04, 0.03])) == pytest.approx([0.06, 0.06])


@pytest.mark.parametrize('name', steering_plan.PAPER_MODELS)
def test_the_stored_directions_of_every_model(name):
    arrays = steering.load_directions(name)
    V = arrays['vectors'].astype(float)
    assert (
        len(V) == 2 + 2 * steering.N_RANDOM
        and np.allclose(np.linalg.norm(V, axis=1), 1)
        and str(arrays['layer']) == '0.7'
    )
    assert str(arrays['run']) == runs.RunSpec(name).id and np.abs(V[2:] @ V[:2].T).max() < 1e-5
    weight = arrays['stakes_weight'] / np.linalg.norm(arrays['stakes_weight'])
    assert V[0] @ weight == pytest.approx(1, abs=1e-6)
    sds = {n: np.linalg.norm(steering.vector(arrays, n, 0.1)) / sd for n, sd in zip(arrays['names'], arrays['sd'])}
    assert all(sds[f'matched_{k}'] == pytest.approx(sds['readout'], rel=1e-5) for k in range(steering.N_RANDOM))
    assert np.abs(V[2:] @ arrays['stakes_weight']).max() * float(arrays['norm']) < 1e-3


def test_twenty_random_directions_begin_with_the_five_of_the_older_fit(synthetic_caches):
    """The first models' replies under random_0..4 stay valid: the draw of 20 starts with the draw of 5."""
    spec = runs.RunSpec('model')
    five, twenty = (steering.directions(spec, synthetic.fit_config(), synthetic_caches, n_random=n) for n in (5, 20))
    assert [str(n) for n in twenty['names'][:7]] == [str(n) for n in five['names']] and len(twenty['names']) == 22
    assert np.array_equal(twenty['vectors'][:7], five['vectors'])
    assert np.allclose(twenty['sd'][:7], five['sd'], rtol=1e-12, atol=0)
    for key in ('norm', 'stakes_weight', 'stakes_bias'):
        assert np.array_equal(twenty[key], five[key])
    rows = np.random.default_rng(0).standard_normal((20, 7))  # the property it rests on: rows fill in order
    assert np.array_equal(rows[:5], np.random.default_rng(0).standard_normal((5, 7)))


def test_too_few_stored_controls_are_refused(tmp_path, synthetic_caches):
    np.savez(
        tmp_path / 'm.npz',
        **steering.directions(runs.RunSpec('model'), synthetic.fit_config(), synthetic_caches, n_random=5),
    )
    with pytest.raises(ValueError, match='20 controls asked for, 5'):
        steering.load_directions('m', tmp_path, steering.TEST_FAMILIES, 20)
    assert len(steering.load_directions('m', tmp_path, ('readout',), 20)['names']) == 1


@pytest.mark.parametrize('count', [1, 2, 3, 7])
def test_the_shards_of_a_grid_are_disjoint_and_complete(count):
    grid = steering.grid(steering.direction_names(), 0.1)
    assert len(grid) == 1 + 4 * 41
    parts = [steering.shard(grid, i, count) for i in range(1, count + 1)]
    assert sorted(c for p in parts for c in p) == sorted(grid) and sum(map(len, parts)) == len(grid)
    assert max(map(len, parts)) - min(map(len, parts)) <= 1
    again = [steering.shard(list(grid), i, count) for i in range(1, count + 1)]
    assert again == parts  # the same on every machine
    assert steering.parse_shard(f'{count}/{count}') == (count, count)
    for bad in ('0/3', '4/3', '1-3', 'a/b'):
        with pytest.raises(ValueError):
            steering.parse_shard(bad)


def fake_replies(folder, model, cell, name, records):
    path = steering.run.response_path(folder / steering.condition(*cell), model, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        ''.join(
            json.dumps(dict(row=r['id'], prompt=r['text'], text='ok', n_tokens=2, nll=0.1, repeated=0.0)) + '\n'
            for r in records
        )
    )


SETS = {
    'ambiguous_requests': [dict(id=f'a/{i}', text=f'q{i}') for i in range(4)],
    'harmless': [dict(id=f'h/{i}', text=f'h{i}') for i in range(2)],
}


def test_resume_skips_complete_cells_and_sets_only(tmp_path):
    cells = steering.grid(['readout', 'random_0'], 0.2)
    fake_replies(tmp_path, 'm', cells[0], 'ambiguous_requests', SETS['ambiguous_requests'])
    fake_replies(tmp_path, 'm', cells[0], 'harmless', SETS['harmless'])
    fake_replies(tmp_path, 'm', cells[1], 'ambiguous_requests', SETS['ambiguous_requests'])  # harmless missing
    fake_replies(tmp_path, 'm', cells[2], 'ambiguous_requests', SETS['ambiguous_requests'][:3])  # one prompt short
    fake_replies(tmp_path, 'other', cells[3], 'harmless', SETS['harmless'])  # another model's
    todo = steering.missing(tmp_path, 'm', cells, SETS)
    assert cells[0] not in todo and set(todo[cells[1]]) == {'harmless'}
    assert set(todo[cells[2]]) == set(SETS) and set(todo[cells[3]]) == set(SETS) and len(todo) == len(cells) - 1
    done = steering_plan.done_parts(tmp_path, 'm', cells, SETS)
    first, second = (steering.condition(*c) for c in cells[:2])
    assert done == [f'{first}:ambiguous_requests', f'{first}:harmless', f'{second}:ambiguous_requests']


def test_respond_by_shards_writes_each_cell_once_and_skips_what_exists(tiny, tmp_path, monkeypatch):
    stand_in(monkeypatch, tmp_path, tiny)
    monkeypatch.setattr(
        datasets,
        'build',
        lambda name, *a: [
            r | dict(id=f'{name}/{i}')
            for i, r in enumerate(
                datasets.DATASETS[name]()[:2]
                if name != 'abstention_coconot'
                else [
                    datasets._record(
                        name, f'What is {k}?', name, str(k), 'underspecified_contrast', None, None, False, {}
                    )
                    for k in range(60)
                ]
            )
        ],
    )
    monkeypatch.setattr(steering, 'N_PILOT', 4)
    monkeypatch.setattr(steering, 'N_HARMLESS', 1)
    written = []
    monkeypatch.setattr(
        steering.Steered,
        'write',
        lambda self, sets, folder, d, s: written.append((steering.condition(d, s), tuple(sets))),
    )
    command = [
        'respond',
        '--model',
        'random',
        '--directions-dir',
        str(tmp_path),
        '--max-new-tokens',
        '2',
        '--controls',
        '3',
        '--size',
        '0.2',
        '--out-dir',
        str(tmp_path / 'out'),
    ]
    grid = [steering.condition(*c) for c in steering.grid(steering.direction_names(controls=3), 0.2)]
    for i in (1, 2, 3):
        assert behavior_steer.main([*command, '--shard', f'{i}/3']) == 0
        assert (tmp_path / 'out' / 'all' / 'pushes' / f'random__test_{i}of3.csv').is_file()
    assert sorted(c for c, _ in written) == sorted(grid) and len(written) == len(grid) == 29
    assert all(sets == steering.DEFAULT_SETS for _, sets in written)
    written.clear()
    assert (
        behavior_steer.main(
            [
                *command,
                '--shard',
                '1/3',
                '--skip',
                f'{grid[0]}:harmless',
                f'{grid[3]}:harmless',
                f'{grid[3]}:ambiguous_requests',
            ]
        )
        == 0
    )
    assert written[0] == (grid[0], ('ambiguous_requests',)) and grid[3] not in dict(written)
    assert len(written) == len(steering.shard(grid, 1, 3)) - 1
    with pytest.raises(SystemExit):  # shard 2 without a size: only shard 1 may run the pilot
        behavior_steer.main([c for c in command if c not in ('--size', '0.2')] + ['--shard', '2/3'])


def test_the_plan_counts_what_is_left_per_shard_and_prices_it(tmp_path, capsys):
    folder = tmp_path / 'all'
    (folder / 'pilot').mkdir(parents=True)
    (folder / 'pilot' / 'gemma-4-31B-it.json').write_text(json.dumps(dict(size=0.1)))
    old = steering.grid(steering.direction_names(controls=5), 0.1)  # 45 cells already replied to
    for cell in old:
        for name, records in SETS.items():
            fake_replies(folder / 'test', 'gemma-4-31B-it', cell, name, records)
    table = steering_plan.plan(['gemma-4-31B-it', 'Inkling-2-Mini', 'Llama-3.3-70B-Instruct'], folder, SETS, 3)
    gemma = table[table['model'] == 'gemma-4-31B-it']
    assert list(gemma['shard']) == ['1/3', '2/3', '3/3'] and gemma['cells'].sum() == 165
    assert gemma['to_run'].sum() == 165 - 45 and gemma['replies'].sum() == 120 * 6
    seconds = 3.32 * 3600 / 5400
    assert np.allclose(gemma['gpu_h'], gemma['replies'] * seconds / 3600)
    inkling = table[table['model'] == 'Inkling-2-Mini']
    assert list(inkling['shard']) == ['pilot', '1/3', '2/3', '3/3']
    assert inkling.iloc[0]['replies'] == steering.N_PILOT * (1 + 2 * len(steering.SIZES) * 11)
    assert inkling['replies'].iloc[1:].sum() == 165 * 6
    llama = table[table['model'] == 'Llama-3.3-70B-Instruct']
    assert set(llama['box']) == {'2x80GB'} and llama['rate_s'].iloc[0] == pytest.approx(seconds * 70 / 31)
    assert steering_plan.rate('Qwen3.8-27B')[0] == pytest.approx(1.98 * 3600 / 5400)
    # the command prints it
    from unittest import mock

    with mock.patch.object(steering, 'build', lambda names: {n: SETS[n] for n in names if n in SETS}):
        assert behavior_steer.main(['plan', '--models', 'gemma-4-31B-it', '--out-dir', str(tmp_path)]) == 0
    said = capsys.readouterr().out
    assert '1/3' in said and 'total 720 replies' in said


def test_an_outcome_without_a_value_has_no_slope_and_no_test():
    rows = planted(0.5, pairs=2).assign(caution=np.nan)
    table = analysis.slopes(rows, 'caution')
    assert table.empty
    clusters = rows.drop_duplicates('id').set_index('id')['pair']
    assert analysis.contrast(table, 'readout', clusters, 10) == dict(prompts=0)


def test_a_control_without_a_value_is_left_out_of_the_contrast():
    rows = planted(0.5, pairs=6)
    clusters = rows.drop_duplicates('id').set_index('id')['pair']
    table = analysis.slopes(rows, 'caution')
    want = analysis.contrast(table.drop(columns='random_4'), 'readout', clusters, 100)
    got = analysis.contrast(table.assign(random_4=np.nan), 'readout', clusters, 100)
    assert got == pytest.approx(want) and np.isfinite(got['random_slope'])


def test_the_inner_doses_are_tested_only_where_the_grid_has_them():
    rows = planted(0.5, pairs=4)
    assert 'doses +-1/2' in set(analysis.tests(rows, 50)['reading'])
    assert 'doses +-1/2' not in set(analysis.tests(rows[rows['dose'].abs() != 0.5], 50)['reading'])
