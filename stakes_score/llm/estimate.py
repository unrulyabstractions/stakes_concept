"""Tokens and dollars of a set of requests before any call is made.

Input tokens are an upper bound: the UTF-8 bytes of every message plus a chat-template allowance,
since a byte-level BPE token covers at least one byte. Output tokens are max_tokens per request
(reasoning tokens count against it) unless an expected count is given. Input is priced at the
higher of the input and cache-write prices, so the dollars are an upper bound as well.
"""

from dataclasses import dataclass

from .catalog import route

TEMPLATE_TOKENS_PER_MESSAGE = 16
TEMPLATE_TOKENS_PER_REQUEST = 16


@dataclass(frozen=True)
class Estimate:
    """Expected requests, tokens and dollars of a set of calls."""

    requests: int
    input_tokens: int
    output_tokens: int
    usd: float  # synchronous calls
    batch_usd: float | None  # the batch API; None when the route has none

    @property
    def batch_saving_usd(self):
        """Dollars the batch API saves over synchronous calls (0 when there is no batch API)."""
        return 0.0 if self.batch_usd is None else self.usd - self.batch_usd

    def __str__(self):
        batch = 'no batch API' if self.batch_usd is None else f'batch ${self.batch_usd:.2f}'
        return (
            f'{self.requests} requests, <= {self.input_tokens:,} input and '
            f'{self.output_tokens:,} output tokens: <= ${self.usd:.2f} ({batch})'
        )


def text_of(content):
    """The text of a message's content: a string, or a list of parts whose text parts count (a
    part may carry cache_control)."""
    if isinstance(content, str):
        return content
    return ''.join(part.get('text', '') for part in content)


def input_tokens_bound(messages):
    """An upper bound on the prompt tokens of one conversation."""
    return TEMPLATE_TOKENS_PER_REQUEST + sum(
        len(text_of(m['content']).encode('utf-8')) + TEMPLATE_TOKENS_PER_MESSAGE for m in messages
    )


def price_usd(price, input_tokens, output_tokens):
    """Upper-bound dollars of input and output tokens at a price."""
    input_price = max(price.input, price.cache_write or 0.0)
    return (input_tokens * input_price + output_tokens * price.output) / 1e6


def estimate(model, conversations, max_tokens, provider=None, output_tokens=None):
    """Tokens and dollars of one request per conversation, synchronous and batch."""
    chosen = route(model, provider)
    n_in = sum(input_tokens_bound(c) for c in conversations)
    n_out = len(conversations) * (max_tokens if output_tokens is None else output_tokens)
    batch = None if chosen.batch_price is None else price_usd(chosen.batch_price, n_in, n_out)
    return Estimate(len(conversations), n_in, n_out, price_usd(chosen.price, n_in, n_out), batch)
