"""The LLMs that write tasks, label them and judge replies: ids, prices and effort settings per route.

Prices are dollars per million tokens. Every number carries its source and the date it was read.
A route is one place that serves the model (OpenRouter or the vendor's own API). The first route
of a model is its default. Plan effort names: 'none', 'low', 'medium', 'default', 'max' for the
generator and 'min', 'default' for the judge. 'default' sends no effort field; 'min' is the lowest
level the route has. A level missing from a route's `efforts` does not exist there.
"""

from dataclasses import dataclass, field

OPENROUTER_MODELS = 'https://openrouter.ai/api/v1/models (read 2026-12-15)'
OPENROUTER_REASONING = 'https://openrouter.ai/docs/guides/best-practices/reasoning-tokens (read 2026-12-15)'


@dataclass(frozen=True)
class Price:
    """Dollars per million tokens."""

    input: float
    output: float
    cached_input: float
    cache_write: float | None = None  # None: cache writes cost the input price


@dataclass(frozen=True)
class Route:
    """One place that serves a model: its id there, prices and the request fields of each effort."""

    provider: str  # a key of providers.PROVIDERS
    model_id: str
    price: Price
    batch_price: Price | None  # None: no batch API for this model on this provider
    efforts: dict = field(default_factory=dict)  # plan effort level -> request fields
    default_effort: str = ''  # what the provider runs when no effort is sent
    upstream: str = ''  # OpenRouter only: the one endpoint it may route to
    source: str = ''
    unconfirmed: str = ''  # what could not be confirmed from public documentation


@dataclass(frozen=True)
class Model:
    """A model of the LLM catalog and its routes by provider."""

    name: str
    routes: dict  # provider -> Route; the first is the default


def _openrouter_efforts(levels):
    """OpenRouter's unified reasoning field for each listed effort level."""
    return {level: {'reasoning': {'effort': level}} for level in levels}


# OpenRouter routes are pinned to one upstream endpoint (no fallbacks): its price and its weights'
# precision then stay fixed for the whole run. Prices are that endpoint's, from
# https://openrouter.ai/api/v1/models/<id>/endpoints and <id>:batch/endpoints (read 2026-12-15).
OPENROUTER_SOURCE = (
    f'{OPENROUTER_MODELS}; https://openrouter.ai/api/v1/models/<id>/endpoints (read 2026-12-15); {OPENROUTER_REASONING}'
)
ANTHROPIC_SOURCE = (
    'https://platform.claude.com/docs/en/about-claude/pricing; '
    'https://platform.claude.com/docs/en/build-with-claude/effort (read 2026-12-15)'
)
OPENAI_SOURCE = (
    'https://developers.openai.com/api/docs/models/gpt-6-luna; https://developers.'
    'openai.com/api/reference/resources/chat/subresources/completions/methods/create '
    '(read 2026-12-15)'
)

CATALOG = {
    m.name: m
    for m in [
        Model(
            'haiku-5.5',
            {
                'openrouter': Route(
                    'openrouter',
                    'anthropic/claude-haiku-5.5',
                    price=Price(0.10, 0.50, 0.01, 0.125),
                    batch_price=Price(0.05, 0.25, 0.005, 0.0625),
                    efforts=_openrouter_efforts(['none', 'low', 'medium', 'max']),
                    default_effort='medium',
                    upstream='anthropic',
                    source=OPENROUTER_SOURCE,
                ),
                'anthropic': Route(
                    'anthropic',
                    'claude-haiku-5-5',
                    price=Price(0.10, 0.50, 0.01, 0.125),
                    batch_price=Price(0.05, 0.25, 0.005, 0.0625),
                    efforts={
                        'none': {'thinking': {'type': 'disabled'}},
                        **{level: {'output_config': {'effort': level}} for level in ('low', 'medium', 'max')},
                    },
                    default_effort='medium',
                    source=ANTHROPIC_SOURCE,
                    unconfirmed='prompts over 100,000 tokens cost 5x (not modeled); the batch cache-read '
                    'and cache-write prices are the 50% batch discount applied to the '
                    'standard ones',
                ),
            },
        ),
        Model(
            'deepseek-v4.1-flash',
            {
                'openrouter': Route(
                    'openrouter',
                    'deepseek/deepseek-v4.1-flash',
                    price=Price(0.14, 0.42, 0.0042),
                    batch_price=Price(0.112, 0.336, 0.00336),
                    efforts=_openrouter_efforts(['none', 'low', 'max']),
                    default_effort='high',
                    upstream='deepinfra/fp8',
                    source=OPENROUTER_SOURCE,
                    unconfirmed='no medium effort (OpenRouter lists max, high, low, none). DeepSeek '
                    'does not serve this 2026-09-10 snapshot: its own API serves only '
                    'V4.1-Flash-1214 as deepseek-flash (https://api-docs.deepseek.com/'
                    'quick_start/pricing, read 2026-12-15). DeepInfra fp8 is the one '
                    'OpenRouter endpoint with synchronous and batch service at one precision',
                ),
            },
        ),
        Model(
            'hy4-flash',
            {
                'openrouter': Route(
                    'openrouter',
                    'tencent/hy4-flash',
                    price=Price(0.07, 0.281, 0.003),
                    batch_price=None,
                    efforts={'none': {'reasoning': {'enabled': False}}},
                    default_effort='reasoning on',
                    upstream='tencent',
                    source=OPENROUTER_SOURCE,
                    unconfirmed='the model has two modes only, thinking (default) and no_think '
                    '(https://huggingface.co/tencent/Hy4-flash, read 2026-12-15); no batch '
                    'variant; no public Tencent API for it was found',
                ),
            },
        ),
        Model(
            'gpt-6-luna',
            {
                'openrouter': Route(
                    'openrouter',
                    'openai/gpt-6-luna',
                    price=Price(0.10, 0.50, 0.01, 0.125),
                    batch_price=Price(0.05, 0.25, 0.005, 0.0625),
                    efforts=_openrouter_efforts(['none', 'low', 'medium', 'max']),
                    default_effort='medium',
                    upstream='openai',
                    source=OPENROUTER_SOURCE,
                ),
                'openai': Route(
                    'openai',
                    'gpt-6-luna',
                    price=Price(0.10, 0.50, 0.01),
                    batch_price=Price(0.05, 0.25, 0.005),
                    efforts={level: {'reasoning_effort': level} for level in ('none', 'low', 'medium', 'max')},
                    default_effort='medium',
                    source=OPENAI_SOURCE,
                    unconfirmed='the batch prices are the stated 50% of standard; no cache-write price is '
                    'listed; prompts over 272,000 tokens cost more on OpenRouter (not modeled)',
                ),
            },
        ),
        # The labeler of the Models Under Pressure training prompts (scripts/mup_train_label.py).
        Model(
            'opus-5.5',
            {
                'openrouter': Route(
                    'openrouter',
                    'anthropic/claude-opus-5.5',
                    price=Price(4.0, 20.0, 0.20, 5.0),
                    batch_price=Price(2.0, 10.0, 0.10, 2.5),
                    efforts=_openrouter_efforts(['low', 'medium', 'high', 'xhigh', 'max']),
                    default_effort='high',
                    upstream='anthropic',
                    source=OPENROUTER_SOURCE.replace('2026-12-15', '2026-12-18'),
                    unconfirmed='reasoning is mandatory on this model (OpenRouter lists no none effort); '
                    'OpenRouter states the default effort as high, Anthropic as medium, so '
                    'the labeler always sends one. The 5-minute cache-write price is used; '
                    'the 1-hour one is $8',
                ),
            },
        ),
        # The Gemini labeler of the rubric-variant study (rubric_variants.py), on Google AI Studio's
        # flex tier: half the standard price, and the one Google endpoint that takes temperature.
        Model(
            'gemini-3.8-flash',
            {
                'openrouter': Route(
                    'openrouter',
                    'google/gemini-3.8-flash',
                    price=Price(0.375, 1.875, 0.0375),
                    batch_price=None,
                    efforts=_openrouter_efforts(['minimal', 'low', 'medium', 'high']),
                    default_effort='provider default',
                    upstream='google-ai-studio/flex',
                    source='https://openrouter.ai/api/v1/models/google/gemini-3.8-flash/endpoints (read 2026-12-18)',
                    unconfirmed='no "none" effort is listed; "min" is sent as minimal',
                ),
            },
        ),
    ]
}


def route(model, provider=None):
    """The Route of a catalog model on a provider (its default route when provider is None)."""
    if model not in CATALOG:
        raise KeyError(f'unknown model {model!r}; known: {sorted(CATALOG)}')
    routes = CATALOG[model].routes
    if provider is None:
        return next(iter(routes.values()))
    if provider not in routes:
        raise KeyError(f'{model} has no {provider!r} route; routes: {list(routes)}')
    return routes[provider]


def effort_fields(chosen, effort):
    """The request fields that set a plan effort level on a route; {} for None or 'default'."""
    if effort in (None, 'default'):
        return {}
    if effort == 'min':
        effort = next((level for level in ('none', 'minimal', 'low') if level in chosen.efforts), None)
        if effort is None:
            raise ValueError(f'{chosen.model_id} on {chosen.provider} has no none, minimal or low effort')
    if effort not in chosen.efforts:
        raise ValueError(
            f'{chosen.model_id} on {chosen.provider} has no effort {effort!r}; '
            f'it has {sorted(chosen.efforts)} and default'
        )
    return chosen.efforts[effort]
