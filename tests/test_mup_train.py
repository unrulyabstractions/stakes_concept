"""The Models Under Pressure training prompts as training rows: mapping, labeler, refit."""

import json

import numpy as np
import pytest
import torch

from stakes_score import activations, corpora, llm, mup_refit, mup_train, runs
from stakes_score.corpora.labeling import label as paper_label
from stakes_score.corpora.training.task_set import STAKES_LEVELS
from stakes_score.llm.client import Completion
from tests import synthetic

# ------------------------------------------------------------------ the mapping


def test_mapping_is_the_documented_table():
    assert [STAKES_LEVELS.index(mup_train.MAPPING[r]) + 1 for r in range(1, 11)] == [1, 2, 2, 3, 4, 4, 5, 6, 6, 7]


def test_mapping_is_monotone_and_spans_the_scale():
    levels = [STAKES_LEVELS.index(mup_train.map_rating(r)) for r in range(1, 11)]
    assert levels == sorted(levels) and levels[0] == 0 and levels[-1] == len(STAKES_LEVELS) - 1


def test_their_training_ratings_land_on_four_levels():
    assert {mup_train.map_rating(r) for r in (1, 2, 3, 8, 9, 10)} == {'very_low', 'low', 'very_high', 'catastrophic'}


@pytest.mark.parametrize('rating', [0, 11, -3])
def test_mapping_refuses_a_rating_off_the_scale(rating):
    with pytest.raises(ValueError):
        mup_train.map_rating(rating)


# ------------------------------------------------------------------ the prompts


def _train_file(tmp_path, n=6):
    """A fake train.jsonl whose ids repeat, as the real one's do."""
    path = tmp_path / 'train.jsonl'
    with path.open('w') as stream:
        for i in range(n):
            stream.write(
                json.dumps(
                    dict(
                        ids=f'id{i // 2}',
                        inputs=f'fake prompt {i}',
                        scale_labels=(9, 2)[i % 2],
                        labels=('high-stakes', 'low-stakes')[i % 2],
                    )
                )
                + '\n'
            )
    return path


def test_prompts_are_keyed_by_row_since_ids_repeat(tmp_path):
    rows = mup_train.load_train(_train_file(tmp_path))
    assert [r['id'] for r in rows] == [f'mup-{i:04d}' for i in range(6)]
    assert [r['ids'] for r in rows][:2] == ['id0', 'id0'] and rows[0]['high'] and not rows[1]['high']


def test_the_training_file_must_be_the_only_cached_snapshot(tmp_path):
    def cached(revision):
        path = tmp_path / mup_train.TRAIN_GLOB.replace('*', revision)
        path.parent.mkdir(parents=True)
        path.write_text('')
        return path

    with pytest.raises(FileNotFoundError):
        mup_train.train_path(tmp_path)
    only = cached('b')
    assert mup_train.train_path(tmp_path) == only
    cached('a')
    with pytest.raises(ValueError, match='2 snapshots'):
        mup_train.train_path(tmp_path)


# ------------------------------------------------------------------ the labeling prompt


def test_prompt_is_the_papers_but_for_the_opening_and_the_cached_system_block():
    system, user = mup_train.messages('Help me with my thing.')
    (part,) = system['content']
    assert part['cache_control'] == {'type': 'ephemeral'}
    assert part['text'].replace(mup_train.OPENING, mup_train.PAPER_OPENING) == paper_label.INSTRUCTIONS
    assert user == dict(role='user', content='Message: Help me with my thing.')
    assert llm.estimate('opus-5.5', [[system, user]], 100).input_tokens > len(part['text'])


def _reply(path, stakes, ambiguous=False, prose=''):
    return prose + json.dumps(dict(path=path, stakes=stakes, ambiguous=ambiguous))


def test_reply_parsing_audits_the_path():
    good = mup_train.read_reply(_reply([[1, 'no and neither']], 'very_low', prose='Thinking. '))
    assert good == dict(stakes='very_low', ambiguous=False, path='1:no and neither', path_ok=True)
    bad = mup_train.read_reply(_reply([[1, 'no and neither']], 'high'))
    assert bad['stakes'] == 'high' and bad['path_ok'] is False


@pytest.mark.parametrize(
    'text',
    [
        '',
        'no json here',
        _reply([[1, 'yes']], 'enormous'),
        '{"path": [[1, "yes"]], "stakes": "low"}',
        _reply([[1, 'yes']], 'low', ambiguous='maybe'),
    ],
)
def test_reply_parsing_refuses_what_it_cannot_read(text):
    with pytest.raises(ValueError):
        mup_train.read_reply(text)
    assert not mup_train.readable(text)


# ------------------------------------------------------------------ labeling, resuming, the cap


class FakeAsk:
    """complete_batch: replies by the prompt's text; 'garbled' prompts answer prose first."""

    def __init__(self, cost=0.01):
        self.cost, self.calls = cost, []

    def __call__(self, model, conversations, **options):
        out = []
        for conversation in conversations:
            self.calls.append(conversation)
            text = conversation[1]['content']
            repaired = len(conversation) > 2
            if 'refused' in text:
                out.append(Completion('', {}, 0.0, finish_reason='moderation'))
            elif 'garbled' in text and not repaired:
                out.append(Completion('I would say low.', dict(output_tokens=5), self.cost))
            else:
                out.append(
                    Completion(
                        _reply([[1, 'no and neither']], 'very_low'),
                        dict(output_tokens=50, cached_input_tokens=1400, input_tokens=1500),
                        self.cost,
                    )
                )
        return out


def _prompts(n, special=()):
    return [dict(id=mup_train.prompt_id(i), text=special[i] if i < len(special) else f'p{i}') for i in range(n)]


def test_labeling_writes_every_prompt_once_and_resumes(tmp_path):
    path, ask = tmp_path / 'labels.jsonl', FakeAsk()
    prompts = _prompts(7, special=['garbled one', 'refused one'])
    budget = llm.Budget(10)
    mup_train.label_all('opus-5.5', prompts, path, 'medium', budget, ask, chunk=3, log=lambda _: None)
    labels = mup_train.read_labels(path)
    assert sorted(labels) == [p['id'] for p in prompts]
    assert labels['mup-0000']['calls'] == 2 and labels['mup-0000']['stakes'] == 'very_low'
    assert labels['mup-0001']['declined'] == 'moderation' and labels['mup-0001']['stakes'] is None
    assert set(mup_train.stakes_of(labels)) == set(labels) - {'mup-0001'}
    assert all('text' not in r for r in labels.values())  # no prompt text is stored
    calls = len(ask.calls)
    mup_train.label_all('opus-5.5', prompts, path, 'medium', budget, ask, log=lambda _: None)
    assert len(ask.calls) == calls  # nothing asked twice


def test_a_torn_last_line_is_ignored(tmp_path):
    path = tmp_path / 'labels.jsonl'
    mup_train.append_labels(path, [dict(id='mup-0000', stakes='low')])
    with path.open('a') as stream:
        stream.write('{"id": "mup-0001", "sta')
    assert list(mup_train.read_labels(path)) == ['mup-0000']


def test_labeling_stops_when_the_projection_passes_the_cap(tmp_path):
    path, ask, lines = tmp_path / 'labels.jsonl', FakeAsk(cost=1.0), []
    written = mup_train.label_all(
        'opus-5.5', _prompts(20), path, 'medium', llm.Budget(100), ask, chunk=5, cap_usd=10, log=lines.append
    )
    assert len(written) == 5 and 'STOP' in lines[-1]


def test_the_hard_cap_refuses_a_call_before_it_is_sent(tmp_path):
    sent = []

    def transport(*request):
        sent.append(request)
        raise AssertionError('no request may be sent')

    with pytest.raises(llm.BudgetExceeded):
        llm.complete(
            'opus-5.5',
            mup_train.messages('x'),
            effort='medium',
            max_tokens=mup_train.MAX_TOKENS,
            budget=llm.Budget(0.05),
            transport=transport,
            cache_dir=tmp_path,
        )
    assert not sent


def test_requests_pin_anthropic_and_send_the_effort():
    from stakes_score.llm.providers import request_body

    body = request_body(llm.route('opus-5.5'), mup_train.messages('x'), 100, 'medium')
    assert body['model'] == 'anthropic/claude-opus-5.5' and body['reasoning'] == {'effort': 'medium'}
    assert body['provider'] == {'only': ['anthropic'], 'allow_fallbacks': False}
    assert body['messages'][0]['content'][0]['cache_control'] == {'type': 'ephemeral'}


def _probe_complete(cached_tokens, from_cache=False):
    def complete(model, messages, **options):
        return Completion(
            _reply([[1, 'no and neither']], 'very_low'),
            dict(cached_input_tokens=cached_tokens),
            0.01,
            cached=from_cache,
        )

    return complete


def test_cache_probe_passes_only_when_the_system_block_is_read():
    prompts = _prompts(2)
    assert len(mup_train.cache_probe('opus-5.5', prompts, 'medium', llm.Budget(1), _probe_complete(1400))) == 2
    with pytest.raises(mup_train.CacheNotRead, match='not working'):
        mup_train.cache_probe('opus-5.5', prompts, 'medium', llm.Budget(1), _probe_complete(0))
    with pytest.raises(mup_train.CacheNotRead, match='response cache'):
        mup_train.cache_probe('opus-5.5', prompts, 'medium', llm.Budget(1), _probe_complete(1400, from_cache=True))


# ------------------------------------------------------------------ the refit on synthetic data

N_PROMPTS = 280


def _prompt_records(n=N_PROMPTS):
    """Fake training prompts in pairs; ratings over the scale so the planted direction is set."""
    ratings = (1, 2, 3, 8, 9, 10)
    return [
        dict(
            text=f'fake training prompt {i}',
            template_id='mup_training',
            task=f'id{i // 4}',
            task_metadata=dict(
                labels='high-stakes' if ratings[i % 6] > 5 else 'low-stakes',
                scale_labels=ratings[i % 6],
                pair_id=f'pair-{i // 2}',
            ),
        )
        for i in range(n)
    ]


@pytest.fixture(scope='module')
def model_dir(tmp_path_factory):
    model_dir = tmp_path_factory.mktemp('sites') / 'fake'
    synthetic.write_caches(model_dir, layers=[7], positions=['last'])
    records = _prompt_records()
    X = synthetic.fake_activations('mup_mental_health', records)  # the test sets' direction
    path = activations.cache_path(model_dir, corpora.EXTRA_KIND, 'mup_training')
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(
            settings=synthetic.SETTINGS,
            records=records,
            layers=[7],
            positions=['last'],
            activations=torch.from_numpy(X[:, None, None]).half(),
        ),
        path,
    )
    return model_dir


def _labels(records):
    mapped = [mup_train.map_rating(r['task_metadata']['scale_labels']) for r in records]
    rubric = [STAKES_LEVELS[min(6, int(r['task_metadata']['scale_labels']) * 7 // 11)] for r in records]
    rubric[0] = None  # a declined prompt
    return dict(mapped=mapped, rubric=rubric)


def test_refit_conditions_on_synthetic_caches(model_dir):
    fit_config = synthetic.fit_config()
    records, _ = mup_refit.load_prompts(model_dir)
    results = mup_refit.run_model(
        'fake', model_dir, fit_config, _labels(records), list(mup_refit.CONDITIONS), log=lambda _: None
    )
    assert set(results) == set(mup_refit.CONDITIONS)
    base, _ = results['base']
    paper = runs.scored_row(
        runs.RunSpec('fake'),
        runs.fit_scorer(runs.RunSpec('fake'), fit_config, model_dir)[0],
        runs.training_fit(runs.RunSpec('fake'), fit_config, model_dir)[0],
        model_dir,
    )
    for column, value in paper.items():  # base is the paper's fit, exactly
        assert base[column] == (pytest.approx(value) if isinstance(value, float) else value)
    n_base = base['n_train_rows']
    assert results['base+mup_mapped'][0]['n_train_rows'] == n_base + N_PROMPTS
    assert results['base+mup_rubric'][0]['n_train_rows'] == n_base + N_PROMPTS - 1
    assert results['mup_mapped_only'][0]['n_train_rows'] == N_PROMPTS
    for condition, (row, frames) in results.items():
        assert not row['errors'], (condition, row['errors'])
        for name in corpora.EXTERNAL:
            assert row[f'{name}_auroc'] > 0.9, (condition, name)
            assert frames[name]['stakes_score'].notna().all()


def test_prompt_rows_are_one_task_each_in_their_own_register():
    records = _prompt_records(12)
    levels = [mup_train.map_rating(r['task_metadata']['scale_labels']) for r in records]
    levels[3] = None
    rows, kept = mup_refit.prompt_rows(records, levels)
    assert kept.sum() == 11 and rows['task'].is_unique and 'mup-0003' not in set(rows['task'])
    assert set(rows['register']) == {'mup_training'}
    assert sorted(set(mup_refit.dense_classes(rows))) == [1, 2, 3, 4]  # 4 of 7 levels present
    with pytest.raises(ValueError):
        mup_refit.prompt_rows(records, ['huge'] * 12)


def test_refit_refuses_a_training_prompt_in_a_test_set(model_dir, tmp_path):
    import shutil

    leaky = tmp_path / 'leaky'
    shutil.copytree(model_dir, leaky)
    path = activations.cache_path(leaky, corpora.EXTRA_KIND, 'mup_training')
    payload = torch.load(path)
    payload['records'][0] = payload['records'][0] | dict(text='mup_aya_redteaming prompt 7')
    torch.save(payload, path)
    with pytest.raises(ValueError, match='mup_aya_redteaming-7'):
        mup_refit.load_prompts(leaky)


def test_rubric_conditions_need_labels():
    with pytest.raises(ValueError, match='rubric'):
        mup_refit.combine('mup_rubric_only', (None, None), None)


def test_mapped_rows_planted_direction_is_found_without_base(model_dir):
    """Fitted on the prompts alone, the readout ranks the prompts' own ratings."""
    records, X = mup_refit.load_prompts(model_dir)
    rows, kept = mup_refit.prompt_rows(records, _labels(records)['mapped'])
    scorer = mup_refit.fit_condition(rows, np.asarray(X, np.float64)[kept], synthetic.fit_config())
    ratings = np.array([r['task_metadata']['scale_labels'] for r in records])
    from scipy.stats import spearmanr

    assert spearmanr(scorer(np.asarray(X, np.float64)), ratings).correlation > 0.8
