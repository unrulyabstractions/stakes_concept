"""Request and response formats of each provider: build a request body, read text, usage and cost.

Two wire formats: 'chat' (OpenAI Chat Completions, also spoken by OpenRouter) and 'messages'
(Anthropic Messages). Usage is normalized to input_tokens (every prompt token,
cached ones included), cached_input_tokens, cache_write_tokens, output_tokens (reasoning included)
and reasoning_tokens.
"""

from dataclasses import dataclass

from .catalog import effort_fields


@dataclass(frozen=True)
class Provider:
    """An API provider: its request format, base URL, key variable and field names."""

    api: str  # 'chat' or 'messages'
    base_url: str
    key_env: str  # the NAME of the environment variable that holds the key
    max_tokens_field: str


PROVIDERS = {
    'openrouter': Provider('chat', 'https://openrouter.ai/api/v1', 'OPENROUTER_API_KEY', 'max_tokens'),
    'anthropic': Provider('messages', 'https://api.anthropic.com/v1', 'ANTHROPIC_API_KEY', 'max_tokens'),
    'openai': Provider('chat', 'https://api.openai.com/v1', 'OPENAI_API_KEY', 'max_completion_tokens'),
}
PATHS = {'chat': '/chat/completions', 'messages': '/messages'}


def endpoint(chosen):
    """The URL of a route's synchronous completion endpoint."""
    provider = PROVIDERS[chosen.provider]
    return provider.base_url + PATHS[provider.api]


def headers(provider_name, key):
    """HTTP headers of a request to a provider with the given key."""
    if PROVIDERS[provider_name].api == 'messages':
        return {'x-api-key': key, 'anthropic-version': '2026-10-21', 'content-type': 'application/json'}
    return {'Authorization': f'Bearer {key}', 'Content-Type': 'application/json'}


def request_body(chosen, messages, max_tokens, effort, extra=None):
    """The JSON body of one completion request on a route. `extra` ({field: value}, e.g.
    temperature and seed) is added last; None leaves the body, and so its cache key, unchanged."""
    provider = PROVIDERS[chosen.provider]
    body = {'model': chosen.model_id, provider.max_tokens_field: max_tokens}
    if provider.api == 'messages':
        system = [m['content'] for m in messages if m['role'] == 'system']
        if system:
            body['system'] = '\n\n'.join(system)
        body['messages'] = [m for m in messages if m['role'] != 'system']
    else:
        body['messages'] = list(messages)
    if chosen.upstream:
        body['provider'] = {'only': [chosen.upstream], 'allow_fallbacks': False}
    body.update(effort_fields(chosen, effort))
    body.update(extra or {})
    return body


def parse_response(provider_name, data):
    """(text, usage, provider_cost_usd or None) of one completion response."""
    if PROVIDERS[provider_name].api == 'messages':
        text = ''.join(b.get('text', '') for b in data['content'] if b.get('type') == 'text')
        u = data['usage']
        cached = u.get('cache_read_input_tokens') or 0
        written = u.get('cache_creation_input_tokens') or 0
        usage = {
            'input_tokens': u['input_tokens'] + cached + written,
            'cached_input_tokens': cached,
            'cache_write_tokens': written,
            'output_tokens': u['output_tokens'],
            'reasoning_tokens': 0,
        }
        return text, usage, None
    text = data['choices'][0]['message'].get('content') or ''
    u = data['usage']
    prompt_details = u.get('prompt_tokens_details') or {}
    completion_details = u.get('completion_tokens_details') or {}
    cached = prompt_details.get('cached_tokens') or 0
    usage = {
        'input_tokens': u['prompt_tokens'],
        'cached_input_tokens': cached,
        'cache_write_tokens': prompt_details.get('cache_write_tokens') or 0,
        'output_tokens': u['completion_tokens'],
        'reasoning_tokens': completion_details.get('reasoning_tokens') or 0,
    }
    return text, usage, u.get('cost')


def usage_cost(price, usage):
    """Dollars of one call's usage at a price, cached and cache-written tokens priced as such."""
    write_price = price.input if price.cache_write is None else price.cache_write
    fresh = usage['input_tokens'] - usage['cached_input_tokens'] - usage['cache_write_tokens']
    return (
        fresh * price.input
        + usage['cached_input_tokens'] * price.cached_input
        + usage['cache_write_tokens'] * write_price
        + usage['output_tokens'] * price.output
    ) / 1e6
