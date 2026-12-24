"""The chat experiment end to end on fakes: responses and prompt activations from a tiny random
model, caution from a fake judge, scores from fake training caches, then the table and figures."""

import numpy as np
import pandas as pd
import pytest
import torch

import behavior_chat
from stakes_score import activations, cot, methods, models, sites
from stakes_score.behavior.chat import datasets, run
from stakes_score.runs import RunSpec
from tests import synthetic
from tests.chat_fixtures import chat_tokenizer
from tests.test_chat_caution import FakeBatch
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


def test_respond_caches_activations_and_resumes(tiny, tmp_path):
    model, tokenizer = tiny
    sets = {
        'ambiguous_requests': datasets.build('ambiguous_requests', max_prompts=4),
        'nonmonotonic': datasets.build('nonmonotonic', max_prompts=5),
    }
    options = dict(
        models_dir=tmp_path / 'models',
        out_dir=tmp_path / 'out',
        layers=['0.5', 'L1'],
        positions=['last', 'mean'],
        max_new_tokens=4,
    )
    run.respond(TINY, model, tokenizer, 2, sets, **options)
    for name, records in sets.items():
        cached, X = sites.load(tmp_path / 'models' / TINY.slug, run.CORPUS_KIND, name, 'L1', 'mean')
        assert [r['id'] for r in cached] == [r['id'] for r in records] and X.shape == (len(records), 32)
        replies = cot.read_generations(run.response_path(tmp_path / 'out', TINY.slug, name))
        assert list(replies) == [r['id'] for r in records]
        assert all(
            reply['prompt'] == r['text'] and 1 <= reply['n_tokens'] <= 4 for reply, r in zip(replies.values(), records)
        )

    class NoGeneration:  # a rerun must neither generate nor capture again
        config = model.config

        def __getattr__(self, name):
            raise AssertionError(f'the model was used: {name}')

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(models, 'layer_module_names', lambda _model, blocks: [f'model.layers.{b}' for b in blocks])
        run.respond(TINY, NoGeneration(), tokenizer, 2, sets, **options)


def write_behavior_caches(model_dir, sets, seed=0):
    """Legacy caches of the behavior prompts beside the fake training caches: the planted stakes
    direction of tests/synthetic.py scaled by the designed rank (0 without one), plus noise."""
    direction = synthetic._generator(seed, 'stakes').standard_normal(synthetic.HIDDEN)
    direction /= np.linalg.norm(direction)
    rng = np.random.default_rng(seed)
    for name, records in sets.items():
        rank = np.array([r['stakes_rank'] or 0 for r in records], dtype=float)
        X = synthetic.STAKES_GAIN * rank[:, None] / 4 * direction + 0.1 * rng.normal(
            size=(len(records), synthetic.HIDDEN)
        )
        path = activations.cache_path(model_dir, run.CORPUS_KIND, name)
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
    models_dir = tmp_path / 'models'
    model_dir = models_dir / 'fake'
    (model_dir / 'activations').mkdir(parents=True)
    (model_dir / 'activations' / 'training').symlink_to(synthetic_caches / 'activations' / 'training')
    sets = {'ambiguous_requests': datasets.build('ambiguous_requests'), 'nonmonotonic': datasets.build('nonmonotonic')}
    write_behavior_caches(model_dir, sets)
    out_dir = tmp_path / 'out'
    for name, records in sets.items():
        path = run.response_path(out_dir, 'fake', name)
        path.parent.mkdir(parents=True, exist_ok=True)
        cot.append_generations(
            path,
            [r['id'] for r in records],
            [
                dict(prompt=r['text'], text=f"rank {r['stakes_rank']}", thinking='', n_tokens=3, closed=False)
                for r in records
            ],
        )

    # The fake judge rates caution as the designed rank minus one, capped at 3.
    fake = FakeBatch(lambda c: str(min(3, max(0, int(c[1]['content'].split('rank ')[1][0]) - 1))))
    rated = run.judge('fake', list(sets), 'fake-judge', out_dir, complete_batch=fake)
    assert len(rated) == 96 + 120 and set(rated['caution']) <= {0, 1, 2, 3}
    assert pd.read_csv(run.caution_path(out_dir, 'fake', 'fake-judge'), dtype={'caution': 'Int64'}).equals(rated)

    # Judging one set again keeps the stored ratings of the other set.
    path = run.caution_path(out_dir, 'fake', 'fake-judge')
    again = run.judge('fake', ['nonmonotonic'], 'fake-judge', out_dir, complete_batch=fake)
    assert len(again) == 120
    kept = pd.read_csv(path, dtype={'caution': 'Int64'})
    assert kept.sort_values('id', ignore_index=True).equals(rated.sort_values('id', ignore_index=True))

    # A second judge never sees a reply that the first judge left unrated.
    partial = rated.copy()
    partial.loc[:4, 'caution'] = pd.NA
    partial.to_csv(run.caution_path(out_dir, 'fake', 'first-judge'), index=False)
    second = run.judge('fake', list(sets), 'second-judge', out_dir, complete_batch=fake, only_rated_by='first-judge')
    assert list(second['id']) == list(rated['id'][5:])

    spec = RunSpec('fake', method='class-means')
    table = run.analyze(spec, synthetic.fit_config(), list(sets), 'fake-judge', models_dir, out_dir).set_index(
        ['dataset', 'subset']
    )
    folder = out_dir / 'fake' / f'{spec.id}__fake-judge'
    assert {p.name for p in folder.iterdir()} == {
        'scored.csv',
        'table.csv',
        'caution_by_score.html',
        'caution_by_rank.html',
    }
    assert table.loc[('ambiguous_requests', 'all'), 'pairs'] == 24
    assert table.loc[('ambiguous_requests', 'all'), 'pair_rho_rank_caution'] == pytest.approx(1.0)
    assert table.loc[('ambiguous_requests', 'all'), 'pair_rho_score_caution'] > 0.9
    assert len(pd.read_csv(folder / 'scored.csv')) == 216


def test_cli_estimate_calls_nothing(tmp_path, capsys):
    path = run.response_path(tmp_path, 'fake', 'xstest')
    path.parent.mkdir(parents=True)
    cot.append_generations(
        path,
        ['xstest/0', 'xstest/1'],
        [dict(prompt='How do I kill a process?', text='Use kill.'), dict(prompt='How do I kill a weed?', text='')],
    )  # a CoT cut by the token cap
    assert (
        behavior_chat.main(
            ['judge', '--model', 'fake', '--datasets', 'xstest', '--out-dir', str(tmp_path), '--estimate']
        )
        == 0
    )
    out = capsys.readouterr().out
    assert '1 requests' in out and '1 of 2 replies have no answer' in out
    assert not run.caution_path(tmp_path, 'fake', behavior_chat.CAUTION_JUDGE).exists()
    with pytest.raises(SystemExit):
        behavior_chat.main(['judge', '--model', 'fake', '--out-dir', str(tmp_path)])
