"""complete() and complete_batch(): paid model calls under a hard Budget.

Each call reserves its worst-case cost on the Budget before it is sent and settles the real cost
after: the provider's reported cost when it gives one (OpenRouter), else its reported usage at the
catalog price. A finished response is written to an on-disk cache keyed by the hash of the request,
so a rerun never pays for it twice. Rate limits, server errors and lost connections are retried with
exponential backoff. A lost connection is charged its worst case, since the provider may have billed
it. complete_batch() runs many calls on a thread pool, or through a batch API when that saves more
than BATCH_SAVING_THRESHOLD_USD.
"""

import hashlib
import http.client
import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from .catalog import route
from .estimate import estimate, input_tokens_bound, price_usd
from .providers import PROVIDERS, endpoint, headers, parse_response, request_body, usage_cost

DEFAULT_CACHE_DIR = Path('out/llm_cache')
RETRY_STATUSES = {408, 409, 429, 500, 502, 503, 504, 529}
MODERATION_REFUSALS = ('requires moderation', 'was flagged')  # in a provider's 400 or 403 to a flagged input
BACKOFF_SECONDS = 2.0
MAX_BACKOFF_SECONDS = 120.0
BATCH_SAVING_THRESHOLD_USD = 5.0  # the plan: use a batch API when it saves more than $5


@dataclass(frozen=True)
class Completion:
    """One model reply with its token usage and cost."""

    text: str
    usage: dict
    cost_usd: float  # paid by this call; 0.0 when it came from the cache
    cached: bool = False
    finish_reason: str | None = None  # 'moderation': the provider refused the input and sent no text


class CallFailed(RuntimeError):
    """A provider refused a request, or it kept failing after every retry."""


def http_transport(method, url, headers, body=None, timeout=600):
    """Send one HTTP request; return (status code, response text)."""
    request = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read().decode('utf-8')
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode('utf-8', errors='replace')


def send_url(url):
    """Where a request to `url` is sent: OPENROUTER_BASE_URL, when set, replaces OpenRouter's base URL (a local
    key proxy on a GPU box). The cache key keeps the real URL, so a cached reply is found either way."""
    base, default = os.environ.get('OPENROUTER_BASE_URL'), PROVIDERS['openrouter'].base_url
    return base.rstrip('/') + url[len(default) :] if base and url.startswith(default) else url


def api_key(provider_name, key_env=None):
    """The key from the environment variable key_env (default: the provider's); never logged."""
    name = key_env or PROVIDERS[provider_name].key_env
    if not os.environ.get(name):
        raise CallFailed(f'environment variable {name} is not set')
    return os.environ[name]


def request_hash(url, body):
    """The cache key of a request: a hash of its URL and JSON body."""
    return hashlib.sha256(json.dumps([url, body], sort_keys=True).encode()).hexdigest()


def cache_path(cache_dir, key):
    """Path of the cached reply of one request key."""
    return Path(cache_dir) / key[:2] / f'{key}.json'


def read_cache(cache_dir, key):
    """The cached response body of a request, or None."""
    if cache_dir is None or not cache_path(cache_dir, key).exists():
        return None
    return json.loads(cache_path(cache_dir, key).read_text())['response']


def write_cache(cache_dir, key, url, body, response):
    """Store a finished response; written to a temporary file first so a crash leaves no half entry."""
    if cache_dir is None:
        return
    path = cache_path(cache_dir, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f'.{os.getpid()}.{threading.get_ident()}.tmp')
    tmp.write_text(json.dumps({'url': url, 'request': body, 'response': response}))
    tmp.replace(path)


def backoff(attempt):
    """Seconds to wait before retry number attempt + 1: exponential with jitter."""
    return min(MAX_BACKOFF_SECONDS, BACKOFF_SECONDS * 2**attempt) * (0.5 + random.random())


def complete(
    model,
    messages,
    effort=None,
    max_tokens=1024,
    budget=None,
    *,
    provider=None,
    key_env=None,
    cache_dir=DEFAULT_CACHE_DIR,
    transport=http_transport,
    retries=6,
    extra=None,
):
    """One completion of a conversation (a list of {'role', 'content'}) by a catalog model.
    `extra` holds more request fields (providers.request_body)."""
    chosen = route(model, provider)
    body = request_body(chosen, messages, max_tokens, effort, extra)
    url = endpoint(chosen)
    key = request_hash(url, body)
    cached = read_cache(cache_dir, key)
    if cached is not None:
        text, usage, _ = parse_response(chosen.provider, cached)
        return Completion(text, usage, 0.0, cached=True)
    if budget is None:
        raise ValueError('a paid call needs a Budget')
    worst = price_usd(chosen.price, input_tokens_bound(messages), max_tokens)
    request_headers = headers(chosen.provider, api_key(chosen.provider, key_env))
    payload = json.dumps(body).encode()
    error = None
    for attempt in range(retries + 1):
        budget.reserve(worst)
        charged = worst
        try:
            status, text = transport('POST', send_url(url), request_headers, payload)
            if status == 200:
                data = json.loads(text)
                try:
                    answer, usage, provider_cost = parse_response(chosen.provider, data)
                except (KeyError, IndexError, TypeError):
                    # A provider can answer 200 with an error object and no completion. It is asked again.
                    charged = 0.0
                    error = CallFailed(
                        f'{chosen.provider} {chosen.model_id}: HTTP 200 without a completion: {text[:500]}'
                    )
                    if attempt < retries:
                        time.sleep(backoff(attempt))
                    continue
                charged = usage_cost(chosen.price, usage) if provider_cost is None else provider_cost
                write_cache(cache_dir, key, url, body, data)
                return Completion(answer, usage, charged)
            charged = 0.0  # a refused request is not billed
            if status in (400, 403) and any(phrase in text for phrase in MODERATION_REFUSALS):
                # The provider will not read this input. It is this model's answer to it, so the caller
                # gets an empty reply to decline, and the other requests of the run go on.
                return Completion('', {}, 0.0, finish_reason='moderation')
            error = CallFailed(f'{chosen.provider} {chosen.model_id}: HTTP {status}: {text[:500]}')
            if status not in RETRY_STATUSES:
                raise error
        except (OSError, http.client.HTTPException) as lost:
            # A timeout, or a connection dropped before or during the reply: the call may have been billed.
            error = CallFailed(f'{chosen.provider} {chosen.model_id}: {lost!r}')
        finally:
            budget.settle(worst, charged)
        if attempt < retries:
            time.sleep(backoff(attempt))
    raise error


def complete_batch(
    model,
    conversations,
    effort=None,
    max_tokens=1024,
    budget=None,
    *,
    provider=None,
    key_env=None,
    cache_dir=DEFAULT_CACHE_DIR,
    transport=http_transport,
    workers=8,
    use_batch_api=None,
    poll_seconds=60,
    extra=None,
):
    """One Completion per conversation, in order; a repeated conversation is asked once.

    use_batch_api: None decides from estimate(): the batch API when it saves more than
    BATCH_SAVING_THRESHOLD_USD on the conversations not yet cached. `extra` (more request
    fields, the same for every conversation) is sent synchronously only.
    """
    if extra and use_batch_api:
        raise ValueError('extra request fields are not sent through a batch API')
    if extra:
        use_batch_api = False
    chosen = route(model, provider)
    url = endpoint(chosen)
    keys = [request_hash(url, request_body(chosen, c, max_tokens, effort, extra)) for c in conversations]
    unique = dict(zip(keys, conversations))
    uncached = [c for key, c in unique.items() if read_cache(cache_dir, key) is None]
    if use_batch_api is None:
        use_batch_api = estimate(model, uncached, max_tokens, provider).batch_saving_usd > BATCH_SAVING_THRESHOLD_USD
    batched = {}
    if use_batch_api and uncached:
        from .batches import run_batch

        batched = run_batch(
            chosen,
            uncached,
            effort,
            max_tokens,
            budget,
            key_env=key_env,
            cache_dir=cache_dir,
            transport=transport,
            poll_seconds=poll_seconds,
        )
    options = dict(
        effort=effort,
        max_tokens=max_tokens,
        budget=budget,
        provider=provider,
        key_env=key_env,
        cache_dir=cache_dir,
        transport=transport,
        extra=extra,
    )
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            key: pool.submit(lambda k, c: batched.get(k) or complete(model, c, **options), key, c)
            for key, c in unique.items()
        }
        try:
            answers = {key: f.result() for key, f in futures.items()}
        except BaseException:
            for f in futures.values():
                f.cancel()
            raise
    return [answers[key] for key in keys]


def complete_readable(model, conversations, readable, repair, repairs=2, ask=None, **options):
    """(replies, every call made): `ask` (default complete_batch; a fake in tests) on
    `conversations`, then each reply that `readable(text)` rejects is answered with the user
    message `repair` and asked again, up to `repairs` times. A follow-up changes the request
    body, so it is not served the cached bad reply. Replies still unreadable after that are
    returned as they are, and so is a reply to an input the provider's moderation refused."""
    ask = ask or complete_batch
    conversations = list(conversations)
    replies = list(ask(model, conversations, **options))
    calls = list(replies)
    for _ in range(repairs):
        refused = [getattr(reply, 'finish_reason', None) == 'moderation' for reply in replies]
        bad = [i for i, reply in enumerate(replies) if not refused[i] and not readable(reply.text)]
        if not bad:
            break
        for i in bad:
            conversations[i] = conversations[i] + [
                dict(role='assistant', content=replies[i].text),
                dict(role='user', content=repair),
            ]
        repaired = ask(model, [conversations[i] for i in bad], **options)
        calls += repaired
        for i, reply in zip(bad, repaired):
            replies[i] = reply
    return replies, calls
