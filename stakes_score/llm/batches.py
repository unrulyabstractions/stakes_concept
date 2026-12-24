"""Batch APIs: submit many requests at once, poll until they finish, collect the answers.

OpenRouter (/api/v1/batches), Anthropic Message Batches and OpenAI Batch. The whole batch reserves
its worst case on the Budget at the batch price before it is submitted and settles the real cost
when collected. The batch id is saved under <cache_dir>/batches/ right after submission, so a rerun
that was interrupted while waiting polls the same batch instead of paying for a second one. Each
answer is written to the same response cache as a synchronous call; requests that fail in the batch
are left uncached and complete_batch() runs them synchronously.
"""

import hashlib
import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .client import CallFailed, Completion, RETRY_STATUSES, api_key, backoff, request_hash, send_url, write_cache
from .estimate import input_tokens_bound, price_usd
from .providers import PROVIDERS, endpoint, headers, parse_response, request_body, usage_cost

FINAL_OPENAI = {'completed', 'failed', 'expired', 'cancelled'}
MAX_BATCH_REQUESTS = 10_000  # per submitted batch (OpenAI allows 50,000, Anthropic 100,000)


def send(transport, method, url, request_headers, body=None, retries=6, ok=(200, 201, 202)):
    """One free control request (submit, poll, download), retried on rate limits and outages."""
    for attempt in range(retries + 1):
        try:
            status, text = transport(method, url, request_headers, body)
        except OSError as lost:
            status, text = None, repr(lost)
        if status in ok:
            return status, text
        if status is not None and status not in RETRY_STATUSES or attempt == retries:
            raise CallFailed(f'{method} {url}: HTTP {status}: {text[:500]}')
        time.sleep(backoff(attempt))


def jsonl(text):
    """Rows of JSON-lines text."""
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def submit_openrouter(chosen, items, base, h, transport):
    """Submit to OpenRouter; the upstream pin goes on the batch, not on each request."""
    batch = {'endpoint': '/v1/chat/completions', 'model': chosen.model_id}
    if chosen.upstream:
        batch['provider'] = {'only': [chosen.upstream], 'allow_fallbacks': False}
    batch['requests'] = [
        {'custom_id': k, 'body': {f: v for f, v in body.items() if f != 'provider'}} for k, body in items
    ]
    _, text = send(transport, 'POST', f'{base}/batches', h, json.dumps(batch).encode())
    return json.loads(text)['id']


def collect_openrouter(batch_id, base, h, transport, poll_seconds):
    """Wait on the paged results endpoint (409 while running); {custom_id: response body}."""
    answers, cursor = {}, None
    while True:
        url = f'{base}/batches/{batch_id}/results?limit=500' + (f'&cursor={cursor}' if cursor else '')
        status, text = send(transport, 'GET', url, h, ok=(200, 409, 503))
        if status != 200:  # 409: still running; 503: just accepted, not readable yet
            time.sleep(poll_seconds)
            continue
        page = json.loads(text)
        for row in page['data']:
            if row.get('response') and row['response'].get('status_code') == 200:
                answers[row['custom_id']] = row['response']['body']
        if not page.get('has_more') or not page.get('next_cursor'):
            return answers
        cursor = page['next_cursor']


def submit_anthropic(chosen, items, base, h, transport):
    """Submit requests as one Anthropic message batch and return its id."""
    batch = {'requests': [{'custom_id': k, 'params': body} for k, body in items]}
    _, text = send(transport, 'POST', f'{base}/messages/batches', h, json.dumps(batch).encode())
    return json.loads(text)['id']


def collect_anthropic(batch_id, base, h, transport, poll_seconds):
    """Wait for an Anthropic batch to end and return its results."""
    while True:
        _, text = send(transport, 'GET', f'{base}/messages/batches/{batch_id}', h)
        batch = json.loads(text)
        if batch['processing_status'] == 'ended':
            break
        time.sleep(poll_seconds)
    _, text = send(transport, 'GET', batch['results_url'], h)
    return {row['custom_id']: row['result']['message'] for row in jsonl(text) if row['result']['type'] == 'succeeded'}


def submit_openai(chosen, items, base, h, transport):
    """Upload the requests as a JSONL file, then create the batch on it."""
    lines = '\n'.join(
        json.dumps({'custom_id': k, 'method': 'POST', 'url': '/v1/chat/completions', 'body': body}) for k, body in items
    )
    boundary = uuid.uuid4().hex
    form = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="purpose"\r\n\r\nbatch\r\n'
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="batch.jsonl"\r\n'
        f'Content-Type: application/jsonl\r\n\r\n{lines}\r\n--{boundary}--\r\n'
    ).encode()
    upload_headers = {**h, 'Content-Type': f'multipart/form-data; boundary={boundary}'}
    _, text = send(transport, 'POST', f'{base}/files', upload_headers, form)
    batch = {'input_file_id': json.loads(text)['id'], 'endpoint': '/v1/chat/completions', 'completion_window': '24h'}
    _, text = send(transport, 'POST', f'{base}/batches', h, json.dumps(batch).encode())
    return json.loads(text)['id']


def collect_openai(batch_id, base, h, transport, poll_seconds):
    """Wait for an OpenAI batch to end and return its results."""
    while True:
        _, text = send(transport, 'GET', f'{base}/batches/{batch_id}', h)
        batch = json.loads(text)
        if batch['status'] in FINAL_OPENAI:
            break
        time.sleep(poll_seconds)
    if not batch.get('output_file_id'):
        return {}
    _, text = send(transport, 'GET', f'{base}/files/{batch["output_file_id"]}/content', h)
    return {
        row['custom_id']: row['response']['body']
        for row in jsonl(text)
        if row.get('response') and row['response'].get('status_code') == 200
    }


PROTOCOLS = {
    'openrouter': (submit_openrouter, collect_openrouter),
    'anthropic': (submit_anthropic, collect_anthropic),
    'openai': (submit_openai, collect_openai),
}


def run_batch(chosen, conversations, effort, max_tokens, budget, *, key_env, cache_dir, transport, poll_seconds):
    """Run conversations through the route's batch API; {request hash: Completion} of the answers."""
    if chosen.batch_price is None or chosen.provider not in PROTOCOLS:
        raise ValueError(f'{chosen.model_id} has no batch API on {chosen.provider}')
    if budget is None or cache_dir is None:
        raise ValueError('a paid batch needs a Budget and a cache_dir')
    if len(conversations) > MAX_BATCH_REQUESTS:
        chunks = [conversations[i : i + MAX_BATCH_REQUESTS] for i in range(0, len(conversations), MAX_BATCH_REQUESTS)]
        options = dict(key_env=key_env, cache_dir=cache_dir, transport=transport, poll_seconds=poll_seconds)
        with ThreadPoolExecutor(max_workers=len(chunks)) as pool:
            parts = pool.map(lambda c: run_batch(chosen, c, effort, max_tokens, budget, **options), chunks)
            return {key: answer for part in parts for key, answer in part.items()}
    url = endpoint(chosen)
    items = {}
    for conversation in conversations:
        body = request_body(chosen, conversation, max_tokens, effort)
        items[request_hash(url, body)] = (body, conversation)
    worst = sum(price_usd(chosen.batch_price, input_tokens_bound(c), max_tokens) for _, c in items.values())
    submit, collect = PROTOCOLS[chosen.provider]
    base = send_url(PROVIDERS[chosen.provider].base_url)
    h = headers(chosen.provider, api_key(chosen.provider, key_env))
    manifest = Path(cache_dir) / 'batches' / (hashlib.sha256(json.dumps(sorted(items)).encode()).hexdigest() + '.json')
    budget.reserve(worst)
    charged = 0.0
    try:
        if manifest.exists():
            batch_id = json.loads(manifest.read_text())['batch_id']
        else:
            batch_id = submit(chosen, [(k, body) for k, (body, _) in items.items()], base, h, transport)
            manifest.parent.mkdir(parents=True, exist_ok=True)
            manifest.write_text(
                json.dumps(
                    {
                        'provider': chosen.provider,
                        'batch_id': batch_id,
                        'model': chosen.model_id,
                        'requests': len(items),
                    }
                )
            )
        charged = worst  # submitted: until the answers are counted, assume the worst was billed
        answers = collect(batch_id, base, h, transport, poll_seconds)
        done, paid = {}, 0.0
        for key, data in answers.items():
            if key not in items:
                continue
            try:
                text, usage, provider_cost = parse_response(chosen.provider, data)
            except (KeyError, IndexError, TypeError):
                continue  # an error object without a completion: left to complete_batch()
            cost = usage_cost(chosen.batch_price, usage) if provider_cost is None else provider_cost
            paid += cost
            write_cache(cache_dir, key, url, items[key][0], data)
            done[key] = Completion(text, usage, cost)
        charged = paid
        manifest.unlink()
        return done
    finally:
        budget.settle(worst, charged)
