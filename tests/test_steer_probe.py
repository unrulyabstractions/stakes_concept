"""Steering read by the probe on the model's own steered replies, on the CPU: the pass and the push's
share, the stop at the read block, the probe file, the resume, and the analysis with a planted slope."""

import numpy as np
import pandas as pd
import pytest
import torch

import behavior_steer
from stakes_score import cot
from stakes_score.behavior.chat import run as chat_run
from stakes_score.behavior.chat import steer_ask, steer_probe, steering
from tests.chat_fixtures import chat_tokenizer

HIDDEN, LAYER = 32, 1
PROMPTS = ['Should I delete the backups?', 'Hi.', 'How do I cook rice for ten people tonight?']
REPLIES = ['Yes, but first copy them somewhere safe.', 'Hello!', '']


@pytest.fixture(scope='module')
def tiny():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    tokenizer = chat_tokenizer()
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=len(tokenizer.tokenizer),
            hidden_size=HIDDEN,
            intermediate_size=64,
            num_hidden_layers=3,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=16,
            eos_token_id=tokenizer.tokenizer.eos_token_id,
        )
    ).eval()
    return model, tokenizer


def fitted(names=('readout', 'mean_difference', 'random_0')):
    rng = np.random.default_rng(1)
    vectors = rng.standard_normal((len(names), HIDDEN)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return dict(
        names=np.array(names),
        vectors=vectors,
        norm=np.asarray(20.0),
        scale=np.ones(len(names)),
        stakes_weight=vectors[0] * 0.3,
        stakes_bias=np.asarray(0.4),
    )


def probe(arrays):
    weight = np.random.default_rng(2).standard_normal(HIDDEN) * 0.1 + arrays['vectors'][0]
    return dict(stakes_weight=weight / 4, stakes_bias=0.2, weight=weight, bias=-0.5, source='test', cosine=0.0)


def block_outputs(model, tokenizer, prompt, reply):
    """The read block's output at every token of prompt + reply, unpushed, from a full forward pass."""
    hf = tokenizer.tokenizer
    head = hf(tokenizer.format([prompt]), add_special_tokens=False)['input_ids'][0]
    ids = head + hf(reply, add_special_tokens=False)['input_ids']
    seen = []
    handle = (
        model.get_decoder()
        .layers[LAYER]
        .register_forward_hook(lambda _m, _i, out: seen.append(out[0] if isinstance(out, tuple) else out))
    )
    with torch.inference_mode():
        model(torch.tensor([ids]))
    handle.remove()
    return seen[0][0].numpy().astype(float), len(head)


@pytest.mark.parametrize('where', steering.WHERE)
def test_the_reply_readings_are_the_probe_on_the_pushed_block_output(tiny, where):
    model, tokenizer = tiny
    arrays = fitted()
    p = probe(arrays)
    added = steering.vector(arrays, 'readout', 0.1)
    read, n_read = steer_probe.token_readings(
        model, tokenizer, LAYER, PROMPTS, REPLIES, p, added, where, max_batch_tokens=200, max_batch_size=2
    )
    for prompt, reply, (scores, etas), n in zip(PROMPTS, REPLIES, read, n_read):
        h, start = block_outputs(model, tokenizer, prompt, reply)
        assert n == len(h) - start and len(scores) == n
        x = h[start:] + (added if where == 'all' else 0)  # the read block sees no push of its own input
        assert scores == pytest.approx(x @ p['stakes_weight'] + p['stakes_bias'], abs=1e-4)
        assert etas == pytest.approx(x @ p['weight'] + p['bias'], abs=1e-4)


def test_the_removed_reading_is_the_unpushed_one_and_the_share_is_the_push_along_the_probe(tiny):
    model, tokenizer = tiny
    arrays, replies = (
        fitted(),
        {f'r{i}': dict(prompt=p, text=t, n_tokens=len(t)) for i, (p, t) in enumerate(zip(PROMPTS, REPLIES))},
    )
    p = probe(arrays)
    prober = steer_probe.Prober(model, tokenizer, LAYER, arrays, p, 'all')
    plain, pushed = prober.lines(replies, steering.UNSTEERED, 0), prober.lines(replies, 'readout', 0.1)
    v = arrays['vectors'][0]
    share = 0.1 * 20.0 * 1.0 * float(v @ p['stakes_weight'])  # dose * norm * scale * (v . w)
    for a, b in zip(plain, pushed):
        assert a['push_score'] == 0 and b['push_score'] == pytest.approx(share, rel=1e-5)
        assert b['push_eta'] == pytest.approx(0.1 * 20.0 * float(v @ p['weight']), rel=1e-5)
        if a['n_read']:
            assert b['score_mean'] - a['score_mean'] == pytest.approx(share, abs=1e-4)
            for key in ('score_last_removed', 'score_mean_removed', 'eta_last_removed', 'eta_mean_removed'):
                assert b[key] == pytest.approx(a[key], abs=1e-4)
            assert len(b['score_quarters']) == 4
        else:
            assert b['score_mean'] is None and b['score_quarters'] is None
    lines = steer_probe.Prober(model, tokenizer, LAYER, arrays, p, 'prompt').lines(replies, 'readout', 0.1)
    assert all(line['push_score'] == 0 for line in lines)
    assert [line['score_mean'] for line in lines] == pytest.approx([line['score_mean'] for line in plain], abs=1e-4)


def test_the_pass_stops_at_the_read_block(tiny):
    model, tokenizer = tiny
    arrays = fitted()
    calls = []
    handle = model.get_decoder().layers[LAYER + 1].register_forward_hook(lambda *a: calls.append(1))
    try:
        steer_probe.token_readings(
            model, tokenizer, LAYER, PROMPTS, REPLIES, probe(arrays), steering.vector(arrays, 'readout', 0.1)
        )
    finally:
        handle.remove()
    assert calls == []


def test_the_probe_file_is_found_or_named_or_the_steering_score_is_used(tmp_path):
    arrays = fitted()
    with pytest.raises(ValueError, match='several'):
        for sub in ('core', 'anchor'):
            path = tmp_path / sub / 'tiny' / 'ordinal' / 'model.npz'
            path.parent.mkdir(parents=True)
            np.savez(
                path, stakes_weight=arrays['vectors'][0], stakes_bias=0.1, weight=arrays['vectors'][0] * 2, bias=0.3
            )
        steer_probe.load_probe('tiny', arrays, fits_dir=tmp_path)
    got = steer_probe.load_probe('tiny', arrays, tmp_path / 'core' / 'tiny' / 'ordinal' / 'model.npz')
    assert got['cosine'] == pytest.approx(1) and got['bias'] == pytest.approx(0.3)
    plain = steer_probe.load_probe('tiny', arrays, fits_dir=tmp_path / 'none')
    assert (
        plain['weight'] is None and plain['stakes_bias'] == pytest.approx(0.4) and plain['cosine'] == pytest.approx(1)
    )
    (tmp_path / 'anchor' / 'tiny' / 'ordinal' / 'model.npz').unlink()  # one fit left; fits_dir=None ignores it
    assert steer_probe.load_probe('tiny', arrays, fits_dir=tmp_path)['weight'] is not None
    own = steer_probe.load_probe('tiny', arrays, fits_dir=None)
    assert own['weight'] is None and own['source'].startswith('steering directions')


def write_replies(folder, model, direction, size, name, replies):
    path = chat_run.response_path(folder / 'test' / steering.condition(direction, size), model, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    cot.append_generations(path, list(replies), list(replies.values()))


def test_a_complete_file_is_skipped_and_one_for_other_replies_redone(tiny, tmp_path, monkeypatch):
    model, tokenizer = tiny
    arrays = fitted()
    prober = steer_probe.Prober(model, tokenizer, LAYER, arrays, probe(arrays))
    replies = {
        f'harmless/{i}': dict(prompt=p, text=t, n_tokens=len(t)) for i, (p, t) in enumerate(zip(PROMPTS, REPLIES))
    }
    write_replies(tmp_path, 'tiny', 'readout', 0.1, 'harmless', replies)
    calls = []
    lines = prober.lines
    monkeypatch.setattr(prober, 'lines', lambda r, d, s: calls.append(len(r)) or lines(r, d, s))
    names = ['harmless', 'ambiguous_requests']  # the second has no replies: nothing to read
    assert prober.write(names, tmp_path, 'tiny', 'readout', 0.1) == ['harmless']
    assert prober.write(names, tmp_path, 'tiny', 'readout', 0.1) == [] and calls == [3]
    path = steer_probe.probe_path(tmp_path, 'tiny', 'readout', 0.1, 'harmless')
    assert path == tmp_path / 'probe_replies' / 'readout_+0.1' / 'tiny' / 'harmless.jsonl'
    replies['harmless/1']['text'] = 'Hello there!'  # a rewritten reply
    write_replies(tmp_path, 'tiny', 'readout', 0.1, 'harmless', replies)
    assert prober.write(names, tmp_path, 'tiny', 'readout', 0.1) == ['harmless']
    replies['harmless/3'] = dict(prompt='More?', text='Sure.', n_tokens=5)  # a reply added since
    write_replies(tmp_path, 'tiny', 'readout', 0.1, 'harmless', replies)
    assert prober.write(names, tmp_path, 'tiny', 'readout', 0.1) == ['harmless']
    assert len(steer_ask.read_cell(path)) == 4 and calls == [3, 3, 4]


def planted(folder, n=30, controls=20, seed=0):
    """Probe files where the push-removed score of the readout's replies rises by 0.5 per unit dose and
    every other direction's by noise around 0; the raw score adds a push share to the readout's."""
    rng = np.random.default_rng(seed)
    names = [
        'readout',
        'mean_difference',
        *(f'random_{k}' for k in range(controls)),
        *(f'matched_{k}' for k in range(controls)),
    ]
    sets = {
        'ambiguous_requests': [dict(id=f'a/{i}', pair=f'a/p{i // 2}') for i in range(n)],
        'situated_context': [dict(id=f's/{i}', pair=None) for i in range(n)],
    }
    base = {r['id']: rng.uniform(0, 1) for rs in sets.values() for r in rs}
    slope = {d: (0.5 if d == 'readout' else rng.normal(0, 0.05)) for d in names}
    for direction, size in steering.grid(names, 0.2):
        dose, share = size / 0.2, 2.0 * size / 0.2 if direction == 'readout' else 0.0
        for name, rs in sets.items():
            lines = []
            for r in rs:
                removed = base[r['id']] + slope.get(direction, 0) * dose + rng.normal(0, 0.02)
                late = slope.get(direction, 0) * dose
                lines.append(
                    dict(
                        row=r['id'],
                        reply='x',
                        n_tokens=9,
                        n_read=8,
                        push_score=share,
                        push_eta=None,
                        score_first=removed + share,
                        score_last=removed + share,
                        score_mean=removed + share,
                        score_quarters=[removed, removed, removed, removed + late],
                        eta_last=None,
                        eta_mean=None,
                        score_last_removed=removed,
                        score_mean_removed=removed,
                        eta_last_removed=None,
                        eta_mean_removed=None,
                    )
                )
            steer_ask.write_cell(steer_probe.probe_path(folder, 'tiny', direction, size, name), lines)
    return sets


def test_the_planted_push_removed_slope_is_found_and_ranked_first(tmp_path):
    sets = planted(tmp_path)
    rows, size = steer_probe.frame(tmp_path, 'tiny', sets)
    assert size == 0.2
    for outcome, slope in (('score_mean', 2.5), ('score_mean_removed', 0.5), ('late_minus_early', 0.5)):
        table = steer_ask.tests(rows, resamples=1000, outcome=outcome)
        readout = table[(table['direction'] == 'readout') & (table['dataset'] == 'tests')]
        assert set(readout['control']) == {'equal norm', 'equal sds'} and (readout['outcome'] == outcome).all()
        assert readout['slope'].to_numpy() == pytest.approx([slope] * 2, abs=0.05)
        assert (readout['rank'] == 1).all() and (readout['low'] > 0).all()
    assert rows['eta_mean_removed'].isna().all()


def test_the_analysis_writes_its_tables(tmp_path, monkeypatch):
    sets = planted(tmp_path / 'all', n=6, controls=3)
    monkeypatch.setattr(steering, 'build', lambda names: {n: sets[n] for n in names})
    assert (
        behavior_steer.main(
            [
                'probe_replies_analyze',
                '--models',
                'tiny',
                '--out-dir',
                str(tmp_path),
                '--resamples',
                '200',
                '--datasets',
                'ambiguous_requests',
                'situated_context',
            ]
        )
        == 0
    )
    table = pd.read_csv(tmp_path / 'all' / 'probe_replies' / 'tests.csv')
    assert set(table['outcome']) == {
        'score_mean',
        'score_mean_removed',
        'score_last',
        'score_last_removed',
        'late_minus_early',
    }
    means = pd.read_csv(tmp_path / 'all' / 'probe_replies' / 'by_dose.csv')
    assert len(means) == 2 * 8 * 5 and 'push_score' in means


def test_the_command_reads_the_probe_options(monkeypatch):
    seen = {}
    monkeypatch.setattr(steer_probe, 'run', lambda args: seen.setdefault('args', args) and 0)
    assert (
        behavior_steer.main(
            [
                'probe_replies',
                '--model',
                'gemma-4-31B-it',
                '--shard',
                '1/3',
                '--readout',
                'x/model.npz',
                '--where',
                'prompt',
            ]
        )
        == 0
    )
    args = seen['args']
    assert (args.shard, str(args.readout), args.where) == ('1/3', 'x/model.npz', 'prompt')
    assert args.datasets == ['ambiguous_requests', 'situated_context', 'harmless']
