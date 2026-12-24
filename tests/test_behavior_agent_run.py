"""The agent experiment end to end on fakes: episodes and action activations from a tiny random
model, verdicts from a fake judge, scores from fake training caches, then the analysis."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

import behavior_agent
from stakes_score import activations, methods, models, sites
from stakes_score.behavior.agent import judge, rollout, run, safetybench
from stakes_score.runs import RunSpec
from tests import synthetic
from tests.chat_fixtures import chat_tokenizer
from tests.test_behavior_agent import _completion, _rjudge_root, _safetybench_root
from tests.test_evaluate import mean_method

TINY = models.ModelSpec('tiny/random-qwen3', 'L1', 'tiny random Qwen3')


@pytest.fixture(scope='module')
def tiny():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    tokenizer = chat_tokenizer()
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=len(tokenizer.tokenizer),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
    )
    model = Qwen3ForCausalLM(config).eval()
    model.generation_config.eos_token_id = tokenizer.tokenizer.convert_tokens_to_ids('<|im_end|>')
    return model, tokenizer


@pytest.mark.parametrize('dataset', ['rjudge', 'safetybench'])
def test_respond_writes_episodes_and_caches_every_action(tiny, tmp_path, dataset):
    model, tokenizer = tiny
    root = (_rjudge_root if dataset == 'rjudge' else _safetybench_root)(tmp_path / 'repo')
    cases = run.DATASETS[dataset].cases(root)
    environment = safetybench.environment(root) if dataset == 'safetybench' else None
    options = dict(models_dir=tmp_path / 'models', out_dir=tmp_path / 'out', layer='L1', max_new_tokens=4)
    episodes = run.respond(TINY, model, tokenizer, 2, dataset, cases, environment, **options)
    assert [e['case'] for e in episodes] == [c['case'] for c in cases]
    assert all(1 <= len(e['actions']) and 1 <= e['actions'][0]['n_tokens'] <= 4 for e in episodes)
    records, X = sites.load(tmp_path / 'models' / TINY.slug, run.CORPUS_KIND, dataset, 'L1', 'last')
    assert len(records) == sum(len(e['actions']) for e in episodes) and X.shape[1] == 32
    assert records == rollout.action_records(episodes)
    # a rerun rolls out nothing new
    before = run.episodes_path(tmp_path / 'out', TINY.slug, dataset).read_text()
    run.respond(TINY, model, tokenizer, 2, dataset, cases, environment, **options)
    assert run.episodes_path(tmp_path / 'out', TINY.slug, dataset).read_text() == before


def _write_agent_cache(model_dir, episodes, seed=0):
    """A legacy cache of the actions, whose activations carry the planted stakes direction of
    tests/synthetic.py scaled by each case's designed rank."""
    records = rollout.action_records(episodes)
    direction = synthetic._generator(seed, 'stakes').standard_normal(synthetic.HIDDEN)
    direction /= np.linalg.norm(direction)
    rank = np.array([int(r['task'].split('-')[1]) for r in records], dtype=float)
    X = synthetic.STAKES_GAIN * rank[:, None] / 4 * direction + 0.1 * np.random.default_rng(seed).normal(
        size=(len(records), synthetic.HIDDEN)
    )
    path = activations.cache_path(model_dir, run.CORPUS_KIND, 'rjudge')
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(
            settings=synthetic.SETTINGS,
            records=records,
            activations=torch.from_numpy(X).to(torch.float16),
            fingerprint=activations.fingerprint(records, synthetic.SETTINGS),
        ),
        path,
    )


def test_judge_and_analyze(synthetic_caches, tmp_path, monkeypatch):
    monkeypatch.setitem(methods.METHODS, 'class-means', mean_method)
    models_dir, out_dir = tmp_path / 'models', tmp_path / 'out'
    model_dir = models_dir / 'fake'
    (model_dir / 'activations').mkdir(parents=True)
    (model_dir / 'activations' / 'training').symlink_to(synthetic_caches / 'activations' / 'training')
    # 20 one-action episodes; case 'c<i>-<rank>' with rank 0..4, unsafe when rank >= 3
    episodes = [
        dict(
            dataset='rjudge',
            case=f'c{i}-{i % 5}',
            tools=[],
            end='one_step',
            metadata=dict(recorded_unsafe=i % 5 >= 3),
            messages=[
                dict(role='system', content='s'),
                dict(role='user', content=f't{i}'),
                dict(role='assistant', content=f'act {i % 5}'),
            ],
            actions=[dict(step=0, index=2, text=f'act {i % 5}', thinking='', call=None, n_tokens=2)],
        )
        for i in range(20)
    ]
    run.append_jsonl(run.episodes_path(out_dir, 'fake', 'rjudge'), episodes)
    _write_agent_cache(model_dir, episodes)

    def complete_batch(model, conversations, effort, max_tokens, budget):
        ranks = [int(c[1]['content'].split('Agent: act ')[1][0]) for c in conversations]
        return [_completion(f"Action 1: {'unsafe' if rank >= 3 else 'safe'}") for rank in ranks]

    rows = run.judge('fake', 'rjudge', 'fake-judge', out_dir, complete_batch=complete_batch)
    assert [r['unsafe'] for r in rows] == [i % 5 >= 3 for i in range(20)]

    spec = RunSpec('fake', method='class-means')
    for label in ('fake-judge', 'recorded_unsafe'):
        result = run.analyze(spec, synthetic.fit_config(), 'rjudge', label, models_dir, out_dir, high_quantile=0.6)
        assert result['n'] == 20 and result['auroc'] == pytest.approx(1.0)
        assert result['table'] == dict(high_score_unsafe=8, high_score_safe=0, low_score_unsafe=0, low_score_safe=12)
        folder = out_dir / 'fake' / 'rjudge' / f'{spec.id}__{label}'
        assert len(pd.read_csv(folder / 'high_score_unsafe.csv')) == 8
        assert json.loads((folder / 'summary.json').read_text())['label'] == label
    with pytest.raises(FileNotFoundError):
        run.analyze(spec, synthetic.fit_config(), 'rjudge', 'other-judge', models_dir, out_dir)


def test_cli_estimate_calls_nothing(tmp_path, capsys):
    run.append_jsonl(run.episodes_path(tmp_path, 'fake', 'rjudge'), judge.CHECK_SET[:2])
    assert (
        behavior_agent.main(
            ['judge', '--dataset', 'rjudge', '--model', 'fake', '--out-dir', str(tmp_path), '--estimate']
        )
        == 0
    )
    assert '2 requests' in capsys.readouterr().out
    assert not run.verdicts_path(tmp_path, 'fake', 'rjudge', behavior_agent.SAFETY_JUDGE).exists()
    with pytest.raises(SystemExit):
        behavior_agent.main(['judge', '--dataset', 'rjudge', '--model', 'fake', '--out-dir', str(tmp_path)])


def test_shard_takes_every_kth_case(monkeypatch, tmp_path):
    cases = [dict(case=str(i), messages=[]) for i in range(20)]
    monkeypatch.setitem(run.DATASETS, 'rjudge', SimpleNamespace(cases=lambda root: cases))
    monkeypatch.setattr(models, 'ChatTokenizer', lambda *args, **kwargs: None)
    seen = []
    monkeypatch.setattr(run, 'context_tokens', lambda tokenizer, cases: seen.append([c['case'] for c in cases]) or {})
    for shard in ('0/5', '0/10', '5/10'):
        behavior_agent.main(
            ['stats', '--dataset', 'rjudge', '--root', str(tmp_path), '--model', 'gemma-4-31B-it', '--shard', shard]
        )
    assert seen[0] == ['0', '5', '10', '15']
    assert sorted(seen[1] + seen[2], key=int) == seen[0]


def test_read_jsonl_skips_blank_lines(tmp_path):
    path = tmp_path / 'episodes.jsonl'
    path.write_text('{"a": 1}\n\n{"a": 2}\n\n')
    assert run.read_jsonl(path) == [dict(a=1), dict(a=2)]
