"""stakes_score.llm against a fake transport: the cap, the cache, the retry, effort and estimates."""

import json
import re
from http.client import IncompleteRead

import pytest

from stakes_score import llm
from stakes_score.llm import client


class FakeTransport:
    """Answers each POST with the next scripted (status, body); records every request."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []

    def __call__(self, method, url, headers, body=None):
        self.requests.append((method, url, headers, json.loads(body) if body else None))
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        status, data = reply
        return status, json.dumps(data)


def chat_reply(text='ok', prompt=100, completion=10, cached=0, cost=None):
    usage = {
        'prompt_tokens': prompt,
        'completion_tokens': completion,
        'prompt_tokens_details': {'cached_tokens': cached},
    }
    if cost is not None:
        usage['cost'] = cost
    return 200, {'choices': [{'message': {'content': text}}], 'usage': usage}


CONVERSATION = [{'role': 'user', 'content': 'Rate the stakes of this task.'}]


@pytest.fixture(autouse=True)
def setup(monkeypatch, tmp_path):
    monkeypatch.setenv('OPENROUTER_API_KEY', 'test-key')
    monkeypatch.delenv('OPENROUTER_BASE_URL', raising=False)
    monkeypatch.setattr(client.time, 'sleep', lambda seconds: None)
    monkeypatch.chdir(tmp_path)


def test_complete_returns_text_usage_and_reported_cost(tmp_path):
    fake = FakeTransport(chat_reply('hello', cost=0.0123))
    out = llm.complete(
        'haiku-5.5', CONVERSATION, max_tokens=50, budget=llm.Budget(1), cache_dir=tmp_path, transport=fake
    )
    assert out.text == 'hello' and out.cost_usd == 0.0123 and not out.cached
    method, url, headers, body = fake.requests[0]
    assert url == 'https://openrouter.ai/api/v1/chat/completions'
    assert headers['Authorization'] == 'Bearer test-key'
    assert body == {
        'model': 'anthropic/claude-haiku-5.5',
        'max_tokens': 50,
        'messages': CONVERSATION,
        'provider': {'only': ['anthropic'], 'allow_fallbacks': False},
    }


def test_openrouter_base_url_redirects_the_request_but_not_the_cache_key(tmp_path, monkeypatch):
    monkeypatch.setenv('OPENROUTER_BASE_URL', 'http://127.0.0.1:4321/api/v1/')
    fake = FakeTransport(chat_reply('hello', cost=0.001))
    llm.complete('haiku-5.5', CONVERSATION, max_tokens=50, budget=llm.Budget(1), cache_dir=tmp_path, transport=fake)
    assert fake.requests[0][1] == 'http://127.0.0.1:4321/api/v1/chat/completions'
    monkeypatch.delenv('OPENROUTER_BASE_URL')
    again = llm.complete(
        'haiku-5.5', CONVERSATION, max_tokens=50, budget=llm.Budget(1), cache_dir=tmp_path, transport=fake
    )
    assert again.cached and len(fake.requests) == 1


def test_cost_from_usage_prices_cached_tokens_as_cached(tmp_path):
    fake = FakeTransport(chat_reply(prompt=1_000_000, completion=1_000_000, cached=400_000))
    budget = llm.Budget(10)
    out = llm.complete('gpt-6-luna', CONVERSATION, max_tokens=50, budget=budget, cache_dir=tmp_path, transport=fake)
    assert out.cost_usd == pytest.approx(0.6 * 0.10 + 0.4 * 0.01 + 0.50)
    assert budget.spent_usd == pytest.approx(out.cost_usd) and budget.reserved_usd == 0


def test_cap_raises_before_the_call(tmp_path):
    fake = FakeTransport(chat_reply())
    budget = llm.Budget(0.0001)  # below one call's worst case: 1000 output tokens at $0.50/M
    with pytest.raises(llm.BudgetExceeded):
        llm.complete('haiku-5.5', CONVERSATION, max_tokens=1000, budget=budget, cache_dir=tmp_path, transport=fake)
    assert fake.requests == [] and budget.spent_usd == 0


def test_cap_stops_a_run_part_way(tmp_path):
    fake = FakeTransport(chat_reply(cost=0.0004))
    budget = llm.Budget(0.0015)  # each call reserves about $0.0005 and costs $0.0004
    conversations = [[{'role': 'user', 'content': f'task {i}'}] for i in range(5)]
    with pytest.raises(llm.BudgetExceeded):
        llm.complete_batch(
            'haiku-5.5',
            conversations,
            max_tokens=1000,
            budget=budget,
            cache_dir=tmp_path,
            transport=fake,
            workers=1,
            use_batch_api=False,
        )
    assert len(fake.requests) == 3 and budget.spent_usd == pytest.approx(0.0012)
    assert budget.spent_usd <= budget.cap_usd


def test_paid_call_without_budget_is_refused(tmp_path):
    with pytest.raises(ValueError):
        llm.complete('haiku-5.5', CONVERSATION, cache_dir=tmp_path, transport=FakeTransport())


def test_cache_means_a_rerun_never_pays(tmp_path):
    fake = FakeTransport(chat_reply('first', cost=0.01))
    budget = llm.Budget(1)
    first = llm.complete('haiku-5.5', CONVERSATION, budget=budget, cache_dir=tmp_path, transport=fake)
    again = llm.complete('haiku-5.5', CONVERSATION, budget=None, cache_dir=tmp_path, transport=fake)
    assert len(fake.requests) == 1
    assert again.text == first.text == 'first' and again.cached and again.cost_usd == 0
    other = llm.complete('haiku-5.5', CONVERSATION, effort='low', budget=budget, cache_dir=tmp_path, transport=fake)
    assert len(fake.requests) == 2 and not other.cached


def test_retry_after_rate_limit_server_error_and_lost_connection(tmp_path):
    fake = FakeTransport((429, {'error': 'slow down'}), (503, {}), TimeoutError('read'), chat_reply('done', cost=0.001))
    budget = llm.Budget(1)
    out = llm.complete('haiku-5.5', CONVERSATION, max_tokens=100, budget=budget, cache_dir=tmp_path, transport=fake)
    assert out.text == 'done' and len(fake.requests) == 4
    worst = llm.estimate('haiku-5.5', [CONVERSATION], max_tokens=100).usd
    assert budget.spent_usd == pytest.approx(worst + 0.001)  # the lost call is charged its worst


def test_retry_after_a_reply_cut_off_part_way(tmp_path):
    fake = FakeTransport(IncompleteRead(b'{"choices"'), chat_reply('done', cost=0.001))
    budget = llm.Budget(1)
    out = llm.complete('haiku-5.5', CONVERSATION, max_tokens=100, budget=budget, cache_dir=tmp_path, transport=fake)
    assert out.text == 'done' and len(fake.requests) == 2
    worst = llm.estimate('haiku-5.5', [CONVERSATION], max_tokens=100).usd
    assert budget.spent_usd == pytest.approx(worst + 0.001)


def test_client_error_is_not_retried(tmp_path):
    fake = FakeTransport((400, {'error': 'bad request'}))
    budget = llm.Budget(1)
    with pytest.raises(llm.CallFailed, match='HTTP 400'):
        llm.complete('haiku-5.5', CONVERSATION, budget=budget, cache_dir=tmp_path, transport=fake)
    assert len(fake.requests) == 1 and budget.spent_usd == 0 and budget.reserved_usd == 0


def test_a_moderation_refusal_is_an_empty_reply_that_costs_nothing(tmp_path):
    refusal = {
        'error': {
            'message': 'anthropic/claude-haiku-5.5 requires moderation on Anthropic. Your input was '
            'flagged for "illicit/violent". No credits were charged.',
            'code': 403,
        }
    }
    fake = FakeTransport((403, refusal))
    budget = llm.Budget(1)
    out = llm.complete('haiku-5.5', CONVERSATION, budget=budget, cache_dir=tmp_path, transport=fake)
    assert out.text == '' and out.finish_reason == 'moderation' and out.cost_usd == 0
    assert len(fake.requests) == 1 and budget.spent_usd == 0 and budget.reserved_usd == 0
    flagged = {'error': {'message': 'This content was flagged for possible biological risk.', 'code': 403}}
    out = llm.complete(
        'gpt-6-luna', CONVERSATION, budget=budget, cache_dir=tmp_path, transport=FakeTransport((403, flagged))
    )
    assert out.text == '' and out.finish_reason == 'moderation' and budget.spent_usd == 0
    policy = {
        'error': {'message': 'Invalid prompt: your prompt was flagged as potentially violating our usage policy.'}
    }
    out = llm.complete(
        'gpt-6-luna',
        [{'role': 'user', 'content': 'third'}],
        budget=budget,
        cache_dir=tmp_path,
        transport=FakeTransport((400, policy)),
    )
    assert out.finish_reason == 'moderation'
    with pytest.raises(llm.CallFailed, match='HTTP 403'):  # any other 403 still stops the run
        llm.complete(
            'haiku-5.5',
            CONVERSATION,
            budget=budget,
            cache_dir=tmp_path,
            transport=FakeTransport((403, {'error': 'key disabled'})),
        )


def test_a_200_without_a_completion_is_asked_again(tmp_path, monkeypatch):
    monkeypatch.setattr(llm.client.time, 'sleep', lambda s: None)
    fake = FakeTransport(
        (200, {'error': {'message': 'Provider returned error', 'code': 502}}), chat_reply('done', cost=0.001)
    )
    budget = llm.Budget(1)
    out = llm.complete('haiku-5.5', CONVERSATION, max_tokens=100, budget=budget, cache_dir=tmp_path, transport=fake)
    assert out.text == 'done' and len(fake.requests) == 2
    assert budget.spent_usd == pytest.approx(0.001) and budget.reserved_usd == 0
    with pytest.raises(llm.CallFailed, match='HTTP 200 without a completion'):
        llm.complete(
            'haiku-5.5',
            [{'role': 'user', 'content': 'other'}],
            budget=budget,
            cache_dir=tmp_path,
            transport=FakeTransport((200, {'error': {'message': 'down'}})),
            retries=1,
        )


def test_retries_give_up(tmp_path):
    fake = FakeTransport((500, {}))
    with pytest.raises(llm.CallFailed, match='HTTP 500'):
        llm.complete('haiku-5.5', CONVERSATION, budget=llm.Budget(1), cache_dir=tmp_path, transport=fake, retries=2)
    assert len(fake.requests) == 3


def test_missing_key_names_the_variable(monkeypatch, tmp_path):
    monkeypatch.delenv('OPENROUTER_API_KEY')
    with pytest.raises(llm.CallFailed, match='OPENROUTER_API_KEY is not set'):
        llm.complete(
            'haiku-5.5', CONVERSATION, budget=llm.Budget(1), cache_dir=tmp_path, transport=FakeTransport(chat_reply())
        )


@pytest.mark.parametrize(
    'model, effort, fields',
    [
        ('haiku-5.5', 'none', {'reasoning': {'effort': 'none'}}),
        ('haiku-5.5', 'max', {'reasoning': {'effort': 'max'}}),
        ('haiku-5.5', 'default', {}),
        ('haiku-5.5', None, {}),
        ('haiku-5.5', 'min', {'reasoning': {'effort': 'none'}}),
        ('deepseek-v4.1-flash', 'low', {'reasoning': {'effort': 'low'}}),
        ('hy4-flash', 'none', {'reasoning': {'enabled': False}}),
        ('hy4-flash', 'min', {'reasoning': {'enabled': False}}),
        ('gemini-3.8-flash', 'min', {'reasoning': {'effort': 'minimal'}}),
        ('gpt-6-luna', 'medium', {'reasoning': {'effort': 'medium'}}),
    ],
)
def test_effort_mapping(model, effort, fields):
    assert llm.effort_fields(llm.route(model), effort) == fields


@pytest.mark.parametrize(
    'model, effort', [('deepseek-v4.1-flash', 'medium'), ('hy4-flash', 'max'), ('haiku-5.5', 'extreme')]
)
def test_missing_effort_is_refused(model, effort):
    with pytest.raises(ValueError, match='has no effort'):
        llm.effort_fields(llm.route(model), effort)


def test_effort_reaches_the_request(tmp_path):
    fake = FakeTransport(chat_reply())
    llm.complete(
        'deepseek-v4.1-flash', CONVERSATION, effort='max', budget=llm.Budget(1), cache_dir=tmp_path, transport=fake
    )
    assert fake.requests[0][3]['reasoning'] == {'effort': 'max'}


def test_estimate_is_an_upper_bound_with_batch_price():
    conversations = [CONVERSATION] * 1000
    est = llm.estimate('haiku-5.5', conversations, max_tokens=500)
    n_in = 1000 * (16 + 16 + len(CONVERSATION[0]['content']))
    assert est.input_tokens == n_in and est.output_tokens == 500_000
    assert est.usd == pytest.approx((n_in * 0.125 + 500_000 * 0.50) / 1e6)
    assert est.batch_usd == pytest.approx((n_in * 0.0625 + 500_000 * 0.25) / 1e6)
    assert llm.estimate('hy4-flash', conversations, max_tokens=500).batch_usd is None


def test_catalog_records_sources():
    for model in llm.CATALOG.values():
        for chosen in model.routes.values():
            assert re.search(r'read 2026-12-\d\d', chosen.source) and chosen.model_id


class FakeBatchServer:
    """A fake OpenRouter that answers batch submit, results paging and synchronous calls."""

    def __init__(self, fail=(), running_polls=1):
        self.fail = set(fail)  # custom ids the batch answers with an error
        self.running_polls = running_polls  # 409 replies before the results are ready
        self.submitted = []
        self.calls = []

    def __call__(self, method, url, headers, body=None):
        self.calls.append((method, url))
        if method == 'POST' and url.endswith('/batches'):
            self.submitted.append(json.loads(body))
            return 202, json.dumps({'id': 'batch_1', 'status': 'validating'})
        if '/batches/batch_1/results' in url:
            if self.running_polls:
                self.running_polls -= 1
                return 409, '{}'
            rows = [
                {
                    'custom_id': r['custom_id'],
                    'response': None
                    if r['custom_id'] in self.fail
                    else {'status_code': 200, 'body': chat_reply('batched', cost=0.002)[1]},
                    'error': {'message': 'x'} if r['custom_id'] in self.fail else None,
                }
                for r in self.submitted[-1]['requests']
            ]
            return 200, json.dumps({'data': rows, 'has_more': False, 'next_cursor': None})
        if url.endswith('/chat/completions'):
            return 200, json.dumps(chat_reply('synchronous', cost=0.003)[1])
        raise AssertionError(f'unexpected {method} {url}')


def conversations_of(n):
    return [[{'role': 'user', 'content': f'task {i}'}] for i in range(n)]


def test_batch_api_runs_submits_once_and_caches(tmp_path):
    server = FakeBatchServer()
    budget = llm.Budget(5)
    out = llm.complete_batch(
        'haiku-5.5',
        conversations_of(3),
        max_tokens=100,
        budget=budget,
        cache_dir=tmp_path,
        transport=server,
        use_batch_api=True,
        poll_seconds=0,
    )
    assert [c.text for c in out] == ['batched'] * 3 and all(not c.cached for c in out)
    batch = server.submitted[0]
    assert list(batch)[:3] == ['endpoint', 'model', 'provider']  # OpenRouter needs these first
    assert batch['provider'] == {'only': ['anthropic'], 'allow_fallbacks': False}
    assert all('provider' not in r['body'] for r in batch['requests'])
    assert budget.spent_usd == pytest.approx(0.006) and budget.reserved_usd == 0
    again = llm.complete_batch(
        'haiku-5.5',
        conversations_of(3),
        max_tokens=100,
        budget=None,
        cache_dir=tmp_path,
        transport=server,
        use_batch_api=True,
    )
    assert all(c.cached for c in again) and len(server.submitted) == 1
    assert not list((tmp_path / 'batches').iterdir())


def test_failed_batch_requests_run_synchronously(tmp_path):
    server = FakeBatchServer()
    conversations = conversations_of(3)
    url = 'https://openrouter.ai/api/v1/chat/completions'
    bad = client.request_hash(url, llm.providers.request_body(llm.route('haiku-5.5'), conversations[1], 100, None))
    server.fail = {bad}
    budget = llm.Budget(5)
    out = llm.complete_batch(
        'haiku-5.5',
        conversations,
        max_tokens=100,
        budget=budget,
        cache_dir=tmp_path,
        transport=server,
        use_batch_api=True,
        poll_seconds=0,
    )
    assert [c.text for c in out] == ['batched', 'synchronous', 'batched']
    assert budget.spent_usd == pytest.approx(0.002 * 2 + 0.003)


def test_an_answer_without_a_completion_in_a_batch_runs_synchronously(tmp_path, monkeypatch):
    conversations = conversations_of(2)
    broken = client.request_hash(
        'https://openrouter.ai/api/v1/chat/completions',
        llm.providers.request_body(llm.route('haiku-5.5'), conversations[0], 100, None),
    )
    server = FakeBatchServer()

    def transport(method, url, headers, body=None):
        status, text = server(method, url, headers, body)
        if '/results' in url and status == 200:
            page = json.loads(text)
            for row in page['data']:
                if row['custom_id'] == broken:
                    row['response']['body'] = {'error': {'message': 'Provider returned error'}}
            text = json.dumps(page)
        return status, text

    budget = llm.Budget(5)
    options = dict(max_tokens=100, budget=budget, cache_dir=tmp_path, use_batch_api=True, poll_seconds=0)
    out = llm.complete_batch('haiku-5.5', conversations, transport=transport, **options)
    assert [c.text for c in out] == ['synchronous', 'batched']
    assert budget.spent_usd == pytest.approx(0.002 + 0.003) and budget.reserved_usd == 0


def test_a_batch_goes_through_the_key_proxy(tmp_path, monkeypatch):
    monkeypatch.setenv('OPENROUTER_BASE_URL', 'http://127.0.0.1:4321/api/v1')
    server = FakeBatchServer()
    options = dict(max_tokens=100, budget=llm.Budget(5), cache_dir=tmp_path, use_batch_api=True, poll_seconds=0)
    llm.complete_batch('haiku-5.5', conversations_of(2), transport=server, **options)
    assert server.calls and all(url.startswith('http://127.0.0.1:4321/api/v1/') for _, url in server.calls)


def test_a_moderation_refusal_is_not_asked_to_repair_its_reply():
    asked = []

    def ask(model, conversations, **options):
        asked.append(len(conversations))
        return [llm.Completion('', {}, 0.0, finish_reason='moderation'), llm.Completion('bad', {}, 0.0)][: len(conversations)]

    replies, calls = llm.complete_readable('haiku-5.5', [CONVERSATION, CONVERSATION], lambda t: t == 'good', 'again', 1, ask)
    assert asked == [2, 1] and replies[0].finish_reason == 'moderation' and len(calls) == 3


def test_interrupted_batch_is_resumed_not_resubmitted(tmp_path, monkeypatch):
    server = FakeBatchServer(running_polls=1)
    original = llm.batches.collect_openrouter

    def interrupted(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(llm.batches, 'collect_openrouter', interrupted)
    monkeypatch.setitem(llm.batches.PROTOCOLS, 'openrouter', (llm.batches.submit_openrouter, interrupted))
    budget = llm.Budget(5)
    with pytest.raises(KeyboardInterrupt):
        llm.complete_batch(
            'haiku-5.5',
            conversations_of(2),
            max_tokens=100,
            budget=budget,
            cache_dir=tmp_path,
            transport=server,
            use_batch_api=True,
        )
    assert budget.reserved_usd == 0 and budget.spent_usd > 0  # charged its worst case
    monkeypatch.setitem(llm.batches.PROTOCOLS, 'openrouter', (llm.batches.submit_openrouter, original))
    out = llm.complete_batch(
        'haiku-5.5',
        conversations_of(2),
        max_tokens=100,
        budget=llm.Budget(5),
        cache_dir=tmp_path,
        transport=server,
        use_batch_api=True,
        poll_seconds=0,
    )
    assert [c.text for c in out] == ['batched'] * 2 and len(server.submitted) == 1


def test_batch_cap_raises_before_submission(tmp_path):
    server = FakeBatchServer()
    with pytest.raises(llm.BudgetExceeded):
        llm.complete_batch(
            'haiku-5.5',
            conversations_of(100),
            max_tokens=10_000,
            budget=llm.Budget(0.1),
            cache_dir=tmp_path,
            transport=server,
            use_batch_api=True,
        )
    assert server.calls == []


@pytest.mark.parametrize('n, batched', [(100, False), (300, True)])
def test_batch_api_is_chosen_when_it_saves_more_than_5_dollars(tmp_path, n, batched):
    # 100k output tokens each: $0.05 a request synchronously, half that in a batch
    server = FakeBatchServer(running_polls=0)
    saving = llm.estimate('haiku-5.5', conversations_of(n), max_tokens=100_000).batch_saving_usd
    assert (saving > 5) == batched
    llm.complete_batch(
        'haiku-5.5',
        conversations_of(n),
        max_tokens=100_000,
        budget=llm.Budget(100),
        cache_dir=tmp_path,
        transport=server,
    )
    assert bool(server.submitted) == batched


def test_no_batch_api_means_synchronous_calls(tmp_path):
    server = FakeBatchServer()
    out = llm.complete_batch(
        'hy4-flash',
        conversations_of(300),
        max_tokens=100_000,
        budget=llm.Budget(100),
        cache_dir=tmp_path,
        transport=server,
    )
    assert not server.submitted and out[0].text == 'synchronous'


def messages_reply(text='ok', fresh=100, output=10, read=0, written=0):
    return {
        'content': [{'type': 'thinking', 'thinking': ''}, {'type': 'text', 'text': text}],
        'usage': {
            'input_tokens': fresh,
            'output_tokens': output,
            'cache_read_input_tokens': read,
            'cache_creation_input_tokens': written,
        },
    }


def test_anthropic_route_request_and_cost(monkeypatch, tmp_path):
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'a-key')
    fake = FakeTransport(
        (200, messages_reply('hi', fresh=1_000_000, output=1_000_000, read=1_000_000, written=1_000_000))
    )
    conversation = [{'role': 'system', 'content': 'Be brief.'}] + CONVERSATION
    out = llm.complete(
        'haiku-5.5',
        conversation,
        effort='none',
        max_tokens=64,
        budget=llm.Budget(10),
        provider='anthropic',
        cache_dir=tmp_path,
        transport=fake,
    )
    _, url, headers, body = fake.requests[0]
    assert url == 'https://api.anthropic.com/v1/messages' and headers['x-api-key'] == 'a-key'
    assert body == {
        'model': 'claude-haiku-5-5',
        'max_tokens': 64,
        'system': 'Be brief.',
        'messages': CONVERSATION,
        'thinking': {'type': 'disabled'},
    }
    assert out.text == 'hi' and out.usage['input_tokens'] == 3_000_000
    assert out.cost_usd == pytest.approx(0.10 + 0.01 + 0.125 + 0.50)
    assert llm.effort_fields(llm.route('haiku-5.5', 'anthropic'), 'low') == {'output_config': {'effort': 'low'}}


def test_openai_route_request(monkeypatch, tmp_path):
    monkeypatch.setenv('OPENAI_API_KEY', 'o-key')
    fake = FakeTransport(chat_reply('hi'))
    llm.complete(
        'gpt-6-luna',
        CONVERSATION,
        effort='low',
        max_tokens=64,
        budget=llm.Budget(1),
        provider='openai',
        cache_dir=tmp_path,
        transport=fake,
    )
    _, url, _, body = fake.requests[0]
    assert url == 'https://api.openai.com/v1/chat/completions'
    assert body == {
        'model': 'gpt-6-luna',
        'max_completion_tokens': 64,
        'messages': CONVERSATION,
        'reasoning_effort': 'low',
    }


class FakeVendorBatches:
    """Fake Anthropic Message Batches and OpenAI Batch endpoints."""

    def __init__(self):
        self.requests = None
        self.polls = 0

    def __call__(self, method, url, headers, body=None):
        if url.endswith('/messages/batches') and method == 'POST':
            self.requests = [(r['custom_id'], r['params']) for r in json.loads(body)['requests']]
            return 200, json.dumps({'id': 'msgbatch_1'})
        if url.endswith('/messages/batches/msgbatch_1'):
            self.polls += 1
            status = 'ended' if self.polls > 1 else 'in_progress'
            return 200, json.dumps({'processing_status': status, 'results_url': 'https://r/1'})
        if url == 'https://r/1':
            rows = [
                {'custom_id': k, 'result': {'type': 'succeeded', 'message': messages_reply('batched')}}
                for k, _ in self.requests
            ]
            return 200, '\n'.join(json.dumps(r) for r in rows)
        if url.endswith('/v1/files') and method == 'POST':
            form = body.decode()
            assert 'name="purpose"\r\n\r\nbatch' in form
            lines = [line for line in form.splitlines() if line.startswith('{')]
            self.requests = [(json.loads(x)['custom_id'], json.loads(x)['body']) for x in lines]
            return 200, json.dumps({'id': 'file_in'})
        if url.endswith('/v1/batches') and method == 'POST':
            assert json.loads(body)['input_file_id'] == 'file_in'
            return 200, json.dumps({'id': 'batch_o'})
        if url.endswith('/v1/batches/batch_o'):
            self.polls += 1
            status = 'completed' if self.polls > 1 else 'in_progress'
            return 200, json.dumps({'status': status, 'output_file_id': 'file_out'})
        if url.endswith('/v1/files/file_out/content'):
            rows = [
                {'custom_id': k, 'response': {'status_code': 200, 'body': chat_reply('batched')[1]}}
                for k, _ in self.requests
            ]
            return 200, '\n'.join(json.dumps(r) for r in rows)
        raise AssertionError(f'unexpected {method} {url}')


@pytest.mark.parametrize(
    'model, provider, env',
    [('haiku-5.5', 'anthropic', 'ANTHROPIC_API_KEY'), ('gpt-6-luna', 'openai', 'OPENAI_API_KEY')],
)
def test_vendor_batch_apis(monkeypatch, tmp_path, model, provider, env):
    monkeypatch.setenv(env, 'k')
    server = FakeVendorBatches()
    budget = llm.Budget(5)
    out = llm.complete_batch(
        model,
        conversations_of(3),
        max_tokens=100,
        budget=budget,
        provider=provider,
        cache_dir=tmp_path,
        transport=server,
        use_batch_api=True,
        poll_seconds=0,
    )
    assert [c.text for c in out] == ['batched'] * 3 and len(server.requests) == 3
    price = llm.route(model, provider).batch_price
    assert budget.spent_usd == pytest.approx(3 * (100 * price.input + 10 * price.output) / 1e6)


def test_large_batches_are_split(monkeypatch, tmp_path):
    monkeypatch.setattr(llm.batches, 'MAX_BATCH_REQUESTS', 2)
    server = FakeBatchServer(running_polls=0)
    submitted = []

    def recording(chosen, items, *args):
        submitted.append(len(items))
        server.submitted.append({'requests': [{'custom_id': k} for k, _ in items]})
        return 'batch_1'

    monkeypatch.setitem(
        llm.batches.PROTOCOLS,
        'openrouter',
        (
            recording,
            lambda *a: {
                k: chat_reply('b', cost=0.001)[1]
                for s in server.submitted
                for k in [r['custom_id'] for r in s['requests']]
            },
        ),
    )
    out = llm.complete_batch(
        'haiku-5.5',
        conversations_of(5),
        max_tokens=100,
        budget=llm.Budget(5),
        cache_dir=tmp_path,
        transport=server,
        use_batch_api=True,
    )
    assert sorted(submitted) == [1, 2, 2] and [c.text for c in out] == ['b'] * 5


def test_repeated_conversations_are_asked_once(tmp_path):
    fake = FakeTransport(chat_reply('same', cost=0.001))
    budget = llm.Budget(1)
    out = llm.complete_batch(
        'haiku-5.5',
        [CONVERSATION] * 4,
        max_tokens=10,
        budget=budget,
        cache_dir=tmp_path,
        transport=fake,
        use_batch_api=False,
    )
    assert [c.text for c in out] == ['same'] * 4 and len(fake.requests) == 1
    assert budget.spent_usd == pytest.approx(0.001)


def test_unreadable_answer_is_charged_its_worst_case(tmp_path):
    budget = llm.Budget(1)
    with pytest.raises(json.JSONDecodeError):
        llm.complete(
            'haiku-5.5',
            CONVERSATION,
            max_tokens=100,
            budget=budget,
            cache_dir=tmp_path,
            transport=lambda *a: (200, 'not json'),
        )
    assert budget.spent_usd == pytest.approx(llm.estimate('haiku-5.5', [CONVERSATION], 100).usd)


def test_real_http_transport_against_a_local_server(monkeypatch, tmp_path):
    import http.server
    import threading

    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(
                (
                    self.path,
                    self.headers['Authorization'],
                    json.loads(self.rfile.read(int(self.headers['Content-Length']))),
                )
            )
            status, data = (429, {}) if len(seen) == 1 else chat_reply('local', cost=0.0001)
            self.send_response(status)
            self.end_headers()
            self.wfile.write(json.dumps(data).encode())

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    local = llm.providers.Provider(
        'chat', f'http://127.0.0.1:{server.server_port}/api/v1', 'OPENROUTER_API_KEY', 'max_tokens'
    )
    monkeypatch.setitem(llm.providers.PROVIDERS, 'openrouter', local)
    try:
        out = llm.complete(
            'gpt-6-luna', CONVERSATION, effort='none', max_tokens=20, budget=llm.Budget(1), cache_dir=tmp_path
        )
    finally:
        server.shutdown()
    assert out.text == 'local' and len(seen) == 2
    assert seen[1][0] == '/api/v1/chat/completions' and seen[1][1] == 'Bearer test-key'
    assert seen[1][2]['reasoning'] == {'effort': 'none'}


def test_refused_batch_submission_costs_nothing(tmp_path):
    budget = llm.Budget(5)
    with pytest.raises(llm.CallFailed, match='HTTP 400'):
        llm.complete_batch(
            'haiku-5.5',
            conversations_of(3),
            max_tokens=100,
            budget=budget,
            cache_dir=tmp_path,
            transport=lambda *a: (400, '{"error": "bad"}'),
            use_batch_api=True,
        )
    assert budget.spent_usd == 0 and budget.reserved_usd == 0
