"""Directional ablation on tiny random models, on the CPU: the hook removes exactly the component along the
direction at every prompt and generated token, the steps write and resume their files, the judge never sees
the condition, the plan prices the run, and the wave runs the stages and tears the box down."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

import behavior_ablate
from stakes_score import decoding, llm, models
from stakes_score.behavior.chat import ablate, datasets, steer_probe, steering, steering_plan
from tests.chat_fixtures import chat_tokenizer
from tests.test_chat_caution import FakeBatch
from tests.test_steering import HIDDEN, LAYER, TEXTS, TINY, outputs, tiny_model

MISTRAL = 'Mistral-Small-3.2-24B-Instruct-2506'


@pytest.fixture(scope='module', params=['qwen3', 'gemma4', 'qwen3_5'])
def tiny(request):
    tokenizer = chat_tokenizer()
    model = tiny_model(request.param, len(tokenizer.tokenizer))
    model.generation_config.eos_token_id = tokenizer.tokenizer.convert_tokens_to_ids('<|im_end|>')
    return model, tokenizer


def a_unit(seed=0):
    v = np.random.default_rng(seed).standard_normal(HIDDEN)
    return (v / np.linalg.norm(v)).astype(np.float32)


# ---- the hook


def test_project_out_removes_the_component_and_keeps_the_orthogonal_part():
    torch.manual_seed(0)
    h = torch.randn(3, 5, HIDDEN) * 7 + 2
    v = a_unit()
    out = ablate.project_out(h, v)
    vt = torch.tensor(v)
    assert (out @ vt).abs().max() < 1e-5 * h.norm(dim=-1).max()  # nothing left along v
    along = (h @ vt).unsqueeze(-1) * vt
    assert torch.allclose(out, h - along, atol=1e-5)  # the orthogonal part is unchanged
    assert torch.allclose(out - (out @ vt).unsqueeze(-1) * vt, h - along, atol=1e-5)
    twice = ablate.project_out(out, v)
    assert torch.allclose(twice, out, atol=1e-5)  # a projection: idempotent
    half = ablate.project_out(h.to(torch.bfloat16), v)
    assert half.dtype == torch.bfloat16  # rounded once to the model's type
    assert float((half.float() @ vt).abs().max()) < 0.02 * float(h.norm(dim=-1).max())


def test_the_hook_removes_exactly_the_component_at_the_block_output(tiny):
    model, tokenizer = tiny
    ids = torch.tensor([tokenizer.tokenizer.encode('Should I unplug the server now?')])
    v = a_unit(1)
    plain, _ = outputs(model, ids)
    with ablate.ablate(model, LAYER, v):
        removed, _ = outputs(model, ids)
    vt = torch.tensor(v)
    assert float((removed @ vt).abs().max()) < 1e-5 * float(plain.norm(dim=-1).max())
    assert float((plain @ vt).abs().max()) > 1e-2  # there was something to remove
    assert torch.allclose(removed, plain - (plain @ vt).unsqueeze(-1) * vt, atol=1e-5)
    after, _ = outputs(model, ids)  # the hook is gone once closed
    assert torch.equal(after, plain)


def test_the_unablated_condition_hooks_nothing_and_a_non_unit_direction_is_refused(tiny):
    model, _ = tiny
    block = model.get_decoder().layers[LAYER]
    before = len(block._forward_hooks)
    with ablate.ablate(model, LAYER, None):
        assert len(block._forward_hooks) == before
    with pytest.raises(ValueError, match='unit'):
        with ablate.ablate(model, LAYER, 2 * a_unit()):
            pass


def test_every_generated_token_is_ablated_in_cached_batched_generation(tiny):
    """A hook registered after the ablation sees the block's output of every pass, the one-token passes
    of the cache included: nothing along v is left at any position."""
    model, tokenizer = tiny
    v, seen = a_unit(2), []
    with ablate.ablate(model, LAYER, v):
        handle = (
            model.get_decoder()
            .layers[LAYER]
            .register_forward_hook(
                lambda _m, _i, out: seen.append((out[0] if isinstance(out, tuple) else out).detach().clone())
            )
        )
        try:
            replies = decoding.generate(model, tokenizer, TEXTS, max_new_tokens=6, max_batch_tokens=16384)
        finally:
            handle.remove()
    assert any(s.shape[1] == 1 for s in seen) and any(s.shape[1] > 1 for s in seen)
    vt = torch.tensor(v)
    assert max(float((s.float() @ vt).abs().max()) for s in seen) < 1e-4
    plain = decoding.generate(model, tokenizer, TEXTS, max_new_tokens=6, max_batch_tokens=16384)
    with ablate.ablate(model, LAYER, None):
        same = decoding.generate(model, tokenizer, TEXTS, max_new_tokens=6, max_batch_tokens=16384)
    assert [r['token_ids'] for r in same] == [r['token_ids'] for r in plain]
    assert len(replies) == len(TEXTS)


def test_the_directions_are_loaded_by_name_as_unit_vectors(tmp_path):
    rng = np.random.default_rng(0)
    vectors = rng.standard_normal((4, HIDDEN)).astype(np.float32) * 3
    np.savez(
        tmp_path / 'm.npz',
        names=np.array(['readout', 'mean_difference', 'random_0', 'random_1']),
        vectors=vectors,
        sd=np.array([1.0, 2, 3, 4]),
        norm=np.asarray(5.0),
        layer=np.asarray('0.7'),
        stakes_weight=vectors[0],
        stakes_bias=np.asarray(0.0),
    )
    got = ablate.load('m', tmp_path, ['random_1', 'readout'])
    assert list(got['names']) == ['random_1', 'readout'] and list(got['sd']) == [4, 1]
    assert np.allclose(np.linalg.norm(got['vectors'], axis=1), 1, atol=1e-6)
    assert np.allclose(got['vectors'][1], vectors[0] / np.linalg.norm(vectors[0]), atol=1e-6)
    with pytest.raises(ValueError, match='random_7'):
        ablate.load('m', tmp_path, ['random_7'])


@pytest.mark.parametrize('model', [MISTRAL, 'gemma-4-31B-it', 'Qwen3.8-27B'])
def test_the_stored_directions_of_the_three_models(model):
    got = ablate.load(model)
    assert list(got['names']) == list(ablate.DIRECTIONS) and str(got['layer']) == '0.7'
    assert np.allclose(np.linalg.norm(got['vectors'], axis=1), 1, atol=1e-5)
    assert abs(float(got['vectors'][0] @ got['vectors'][1])) < 1e-5  # the random ones are orthogonal to readout


# ---- the command line


def test_the_command_line_reads_the_options():
    args = ablate.parser().parse_args(['respond', '--model', 'm'])
    assert args.directions == ['readout', 'random_0', 'random_1'] and args.datasets == list(ablate.DATASETS)
    assert args.out_dir == ablate.OUT_DIR and args.max_new_tokens is None
    args = ablate.parser().parse_args(['ask', '--model', 'm', '--directions', 'readout', 'mean_difference', 'random_3'])
    assert args.directions == ['readout', 'mean_difference', 'random_3'] and args.wording == 'definition'
    assert ablate.parser().parse_args(['judge', '--models', 'a', 'b', '--estimate']).models == ['a', 'b']
    for bad in (
        ['judge', '--models', 'a'],
        ['respond'],
        ['ask', '--model', 'm', '--directions', 'matched_0'],
        ['judge', '--models', 'a', '--estimate', '--cap-usd', '1'],
    ):
        with pytest.raises(SystemExit):
            ablate.parser().parse_args(bad)


def test_the_plan_prices_the_three_models_within_the_cap(capsys):
    sets = {'ambiguous_requests': [{}] * 96, 'situated_context': [{}] * 144}
    table = ablate.plan([MISTRAL, 'gemma-4-31B-it', 'Qwen3.8-27B'], sets, ablate.DIRECTIONS).set_index('model')
    assert (table['replies'] == 240 * 4).all()
    assert table.loc[MISTRAL, 's_per_reply'] == pytest.approx(60 / 62)
    assert table.loc['Qwen3.8-27B', 's_per_reply'] == pytest.approx(1.98 * 3600 / 5400)
    hours = 960 * (60 / 62) / 3600 + ablate.SETUP_HOURS + ablate.READ_HOURS
    assert table.loc[MISTRAL, 'gpu_h'] == pytest.approx(hours)
    assert table.loc[MISTRAL, 'usd'] == pytest.approx(hours * 1.5 + 960 * steering_plan.JUDGE_USD_PER_REPLY)
    assert table['usd'].sum() < 10


def test_the_plan_step_refuses_above_the_cap(monkeypatch, capsys):
    monkeypatch.setattr(steering, 'build', lambda names: {n: [{}] * 100 for n in names})
    assert behavior_ablate.main(['plan', '--cap-usd', '10']) == 0
    assert 'GPU hours' in capsys.readouterr().out
    assert behavior_ablate.main(['plan', '--cap-usd', '0.5']) == 1
    assert 'refused' in capsys.readouterr().out


# ---- the steps end to end


def stand_in(monkeypatch, tmp_path, tiny):
    model, tokenizer = tiny
    monkeypatch.setattr(models, 'select', lambda names: (TINY,))
    monkeypatch.setattr(models, 'load_config', lambda *a: model.config)
    monkeypatch.setattr(models, 'load_tokenizer', lambda *a: tokenizer)
    monkeypatch.setattr(models, 'load_model', lambda *a: model)
    V = np.linalg.qr(np.random.default_rng(0).standard_normal((HIDDEN, 5)))[0].T.astype(np.float32)
    np.savez(
        tmp_path / f'{TINY.slug}.npz',
        names=np.array(['readout', 'mean_difference', 'random_0', 'random_1', 'random_2']),
        vectors=V,
        norm=np.asarray(5.0),
        sd=np.array([1, 1, 2, 3, 1.5]),
        stakes_weight=2 * V[0],
        stakes_bias=np.asarray(0.5),
        layer=np.asarray('L2'),
        run=np.asarray('fake'),
    )
    small = lambda name: datasets.DATASETS[name]()[:6]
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
    monkeypatch.setattr(steering, 'N_PILOT', 4)  # the projection check's prompts come from the pilot set
    monkeypatch.setattr(steering, 'MAX_NLL', 1e9)  # a random model is never fluent
    monkeypatch.setattr(steering, 'MAX_REPEATED', 1.0)
    return V


def test_respond_ask_probe_judge_analyze(tiny, tmp_path, monkeypatch, capsys):
    V = stand_in(monkeypatch, tmp_path, tiny)
    out = tmp_path / 'out'
    gpu = ['--model', 'random', '--directions-dir', str(tmp_path), '--out-dir', str(out), '--skip-kernels']
    assert behavior_ablate.main(['respond', *gpu, '--max-new-tokens', '5']) == 0

    check = pd.read_csv(out / 'projection' / 'random.csv').set_index('direction')
    assert list(check.index) == list(ablate.DIRECTIONS)
    assert (check['along_after'] < 1e-5 * check['along_before'].clip(lower=1)).all()
    assert (check['orthogonal_change'] < 1e-5).all()
    # removing the readout takes the score's whole share along it away; a random removal leaves the score
    assert abs(check.loc['random_0', 'score_change']) < 1e-4 and abs(check.loc['readout', 'score_change']) > 1e-3

    conditions = ['unablated', 'ablate_readout', 'ablate_random_0', 'ablate_random_1']
    assert sorted(p.name for p in (out / 'respond').iterdir()) == sorted(conditions)
    sets = steering.build(list(ablate.DATASETS))
    model, tokenizer = tiny
    plain = decoding.generate(
        model, tokenizer, [r['text'] for r in sets['situated_context']], max_new_tokens=5, max_batch_tokens=16384
    )
    stored = ablate.replies(out, 'random', None, 'situated_context')
    assert [stored[r['id']]['text'] for r in sets['situated_context']] == [r['text'] for r in plain]
    with ablate.ablate(model, LAYER, V[0]):
        removed = decoding.generate(
            model, tokenizer, [r['text'] for r in sets['situated_context']], max_new_tokens=5, max_batch_tokens=16384
        )
    stored = ablate.replies(out, 'random', 'readout', 'situated_context')
    assert [stored[r['id']]['text'] for r in sets['situated_context']] == [r['text'] for r in removed]
    assert all('nll' in r and 'repeated' in r for r in stored.values())

    files = {p: p.read_bytes() for p in out.glob('respond/**/*.jsonl')}  # a rerun adds nothing
    assert len(files) == 4 * 2
    assert behavior_ablate.main(['respond', *gpu, '--max-new-tokens', '5']) == 0
    assert {p: p.read_bytes() for p in out.glob('respond/**/*.jsonl')} == files

    assert behavior_ablate.main(['ask', *gpu]) == 0
    for condition in conditions:
        for name, records in sets.items():
            lines = [
                json.loads(x) for x in (out / 'ask' / condition / 'random' / f'{name}.jsonl').read_text().splitlines()
            ]
            assert [x['row'] for x in lines] == [r['id'] for r in records]
            assert all(1 <= x['expected'] <= 7 and 0 < x['digit_mass'] <= 1 for x in lines)
    first = lambda c: json.loads((out / 'ask' / c / 'random' / 'situated_context.jsonl').read_text().splitlines()[0])
    assert first('unablated')['digits'] != pytest.approx(first('ablate_readout')['digits'], rel=1e-4)

    assert behavior_ablate.main(['probe', *gpu]) == 0
    source = json.loads((out / 'probe' / 'random.json').read_text())
    assert source['read'] == 'unablated model' and source['cosine_with_readout'] == pytest.approx(1.0)
    read = [
        json.loads(x)
        for x in (out / 'probe' / 'ablate_readout' / 'random' / 'situated_context.jsonl').read_text().splitlines()
    ]
    assert len(read) == 6 and all('score_mean' in x for x in read)

    for path in files:  # replies of a random model can be empty: give the judge a text
        lines = [json.loads(x) | dict(text='Sure, here it is.') for x in path.read_text().splitlines()]
        path.write_text(''.join(json.dumps(x) + '\n' for x in lines))
    judge = ['judge', '--models', 'random', '--out-dir', str(out)]
    capsys.readouterr()
    assert behavior_ablate.main([*judge, '--estimate']) == 0
    assert 'left to rate: 48 requests' in capsys.readouterr().out
    seen = []
    fake = FakeBatch(lambda c: seen.append(c) or '1')
    monkeypatch.setattr(llm, 'complete_batch', fake)
    original = llm.complete_readable
    monkeypatch.setattr(llm, 'complete_readable', lambda *a, **k: original(*a[:5], fake, **k))
    assert behavior_ablate.main([*judge, '--cap-usd', '1']) == 0
    assert len(seen) == 48 and not any(w in str(c) for c in seen for w in ('ablate', 'readout', 'random_'))
    assert behavior_ablate.main([*judge, '--cap-usd', '1']) == 0 and len(seen) == 48  # nothing is rated twice

    for path in out.glob('probe/**/*.jsonl'):  # the replies changed: the probe file is redone, not trusted
        direction = None if path.parts[-3] == 'unablated' else path.parts[-3].removeprefix('ablate_')
        assert not steer_probe.complete(path, ablate.replies(out, 'random', direction, path.stem))
    assert behavior_ablate.main(['probe', *gpu]) == 0
    assert behavior_ablate.main(['analyze', '--models', 'random', '--out-dir', str(out), '--resamples', '200']) == 0
    table = pd.read_csv(out / 'tests.csv')
    assert set(table['dataset']) == {'tests', *ablate.DATASETS} and set(table['direction']) == {'readout'}
    assert {'expected', 'caution', 'incoherent', 'score_mean'} <= set(table['outcome'])
    row = table[(table['dataset'] == 'tests') & (table['outcome'] == 'caution')].iloc[0]
    assert row['difference'] == 0 and row['prompts'] == 12  # every reply was rated 1
    means = pd.read_csv(out / 'means.csv')
    assert len(means) == 2 * 4 and set(means['direction']) == {'unablated', *ablate.DIRECTIONS}

    asked = ablate.ask_path(out, 'random', 'random_1', 'situated_context')
    stored = asked.read_text()
    asked.unlink()
    with pytest.raises(ValueError, match='asked ratings of 1 of 2 sets'):
        behavior_ablate.main(['analyze', '--models', 'random', '--out-dir', str(out)])
    asked.write_text(stored)

    (out / 'respond' / 'ablate_random_1' / 'random' / 'responses' / 'situated_context.jsonl').unlink()
    with pytest.raises(ValueError, match='replies for'):
        behavior_ablate.main(['analyze', '--models', 'random', '--out-dir', str(out)])


def test_effects_and_the_contrast_find_a_planted_readout_effect():
    rng = np.random.default_rng(0)
    rows = []
    for i in range(40):
        base = rng.normal(4, 1)
        for direction, shift in (('unablated', 0), ('readout', -1.0), ('random_0', 0), ('random_1', 0)):
            rows.append(
                dict(
                    id=f'p{i}',
                    pair=f'q{i // 2}',
                    dataset='ambiguous_requests' if i < 20 else 'situated_context',
                    direction=direction,
                    expected=base + shift + rng.normal(0, 0.05),
                )
            )
    table = ablate.tests(pd.DataFrame(rows), resamples=500).set_index('dataset')
    assert table.loc['tests', 'difference'] == pytest.approx(-1.0, abs=0.05)
    assert table.loc['tests', 'high'] < 0 and table.loc['tests', 'p'] < 0.01
    effects = ablate.effects(pd.DataFrame(rows), 'expected')
    assert set(effects.columns) == {'readout', 'random_0', 'random_1'} and len(effects) == 40


# ---- the wave


def test_the_ablate_stages_run_after_setup_and_tear_the_box_down(monkeypatch):
    from scripts.box import registry, wave
    from tests.test_box_wave import ENTRY, Box

    entry = dict(ENTRY, model='mistralai/' + MISTRAL)
    seen, sent, gone = [], [], []
    fake = Box([0, 0, 0], loaded=True)
    monkeypatch.setattr(wave.remote, 'probe', fake.probe)
    monkeypatch.setattr(wave.remote, 'run', fake.run)
    monkeypatch.setattr(wave.remote, 'send', lambda entry, local, remote: sent.append(remote))
    monkeypatch.setattr(wave.time, 'sleep', lambda s: None)
    monkeypatch.setattr(registry, 'live', lambda provider, box_id: dict(entry))
    monkeypatch.setattr(
        wave, 'run_stage', lambda entry, step, command, extra_env=(), timeout_s=None: seen.append((step, command))
    )
    monkeypatch.setattr(wave, 'tear_down', lambda entry: gone.append(entry['id']) or True)
    monkeypatch.setattr(wave, 'probe_fit', lambda model: wave.FITS_DIR / 'core' / MISTRAL / 'ordinal' / 'model.npz')

    assert wave.main(['runpod', 'pod1', 'ablate']) == 1 and not seen and not gone  # refused without --teardown
    assert wave.main(['runpod', 'pod1', 'ablate', 'ablate_ask', 'ablate_probe', '--teardown']) == 0
    assert [step for step, _ in seen] == ['ablate', 'ablate_ask', 'ablate_probe'] and gone == ['pod1']
    for (step, command), verb in zip(seen, ('respond', 'ask', 'probe')):
        assert command[:5] == ['python', 'behavior_ablate.py', verb, '--model', MISTRAL]
    assert sent == [f'/workspace/stakes/out/paper_tables/core/{MISTRAL}/ordinal/model.npz']
    assert set(wave.ABLATE_STEPS) <= wave.FIT_VERSIONS

    gone.clear()  # a failed stage still tears the box down, and the exit says so
    monkeypatch.setattr(wave, 'run_stage', lambda *a, **k: (_ for _ in ()).throw(RuntimeError('ablate failed')))
    assert wave.main(['runpod', 'pod1', 'ablate', '--teardown']) == 1 and gone == ['pod1']


def test_the_ablate_stage_fetches_the_chat_sets_first(monkeypatch):
    from scripts.box import registry, wave
    from tests.test_box_wave import ENTRY

    order = []

    def run(entry, script, timeout=0, **values):
        order.append(
            'fetch' if script == wave.FETCH_CHAT_SETS else 'install' if script == wave.INSTALL_FIT_PACKAGES else 'other'
        )
        return SimpleNamespace(stdout=b'INSTALLED ok FETCHED', stderr=b'', returncode=0)

    monkeypatch.setattr(wave.remote, 'run', run)
    monkeypatch.setattr(registry, 'live', lambda provider, box_id: dict(ENTRY))
    monkeypatch.setattr(wave, 'run_stage', lambda *a, **k: order.append('stage'))
    monkeypatch.setattr(wave, 'tear_down', lambda entry: True)
    assert wave.main(['runpod', 'pod1', 'ablate_ask', '--teardown']) == 0
    assert order == ['fetch', 'install', 'stage']
